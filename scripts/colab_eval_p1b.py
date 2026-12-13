"""Multi-regime quantitative & visual evaluation comparing Baseline (`robust_mad`) vs. Proposed (`scroll_anchored`).

Scores trained checkpoints across 4 disjoint regimes at Level 2 (~9.6 um, [17, 128, 128]):
  1. Zero-shot unseen physical scroll (`PHerc0814 / 814_46527_2um_try2`)
  2. Zero-leakage intra-scroll embargoed holdouts (`0139/w016`, `0139/w029`, `phercparis4/w00`; 256 px L2 moat)
  3. High-void / cracked / boundary validation pixels (`local 128x128 air/void fraction >= 20%`)
  4. Hard-negative guaranteed ink-free papyrus False Positive Rate (`FPR` + `p99` spurious prob)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score

from vesuvius.ink_detection.data.normalization import (
    _otsu_threshold,
    volume_anchors_from_source,
)
from vesuvius.ink_detection.inference.infer import (
    compute_importance_map_2d,
    configure_single_model,
    normalize_flat_patch,
)
from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding

DATA_ROOT = Path(os.environ.get("P1B_DATA_ROOT", "/content/ink-dataset"))
EVAL_MASKS_DIR = Path(os.environ.get("P1B_EVAL_MASKS_DIR", "/content/eval_masks"))
RUNS_ROOT = Path(os.environ.get("P1B_RUNS_ROOT", "/content/runs"))

EVAL_SEGMENTS = [
    ("814", "814_46527_2um_try2", "unseen_scroll"),
    ("0139", "w016_2025010815", "embargoed_intrascroll"),
    ("0139", "w029_202601261946", "embargoed_intrascroll"),
    ("phercparis4", "w00_20231016151002", "embargoed_intrascroll"),
]

MODELS = {
    "baseline_robust_mad": RUNS_ROOT / "p1b_baseline_robust_mad",
    "ablation_scroll_anchored": RUNS_ROOT / "p1b_ablation_scroll_anchored",
}


def _select_checkpoint(run_dir: Path, kind: str) -> Path | None:
    if kind == "best":
        p = run_dir / "best_val_balanced_accuracy.pth"
        return p if p.exists() else None
    for name in ("ckpt_004000.pth", "ckpt_final.pth"):
        p = run_dir / name
        if p.exists():
            return p
    ckpts = sorted(run_dir.glob("ckpt_*.pth"))
    return ckpts[-1] if ckpts else None


@torch.no_grad()
def infer_roi_hann(
    configured,
    zarr_path: Path,
    roi_mask: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 32,
    stride: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Hann-blended 2D probability inference strictly on tiles touching `roi_mask > 0`."""
    vol = open_volume(zarr_path, 2)
    z_dim, h, w = (int(v) for v in vol.shape)
    patch_xy = int(configured.patch_size)
    depth = int(configured.input_depth)
    z_mid = z_dim // 2
    z0 = z_mid - depth // 2
    z1 = z0 + depth

    anchors = None
    if configured.preprocessing == "scroll_anchored":
        anchors = volume_anchors_from_source(str(zarr_path))

    roi_bool = np.asarray(roi_mask) > 0
    ys, xs = np.nonzero(roi_bool)
    if ys.size == 0:
        return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.uint8)

    y_min, y_max = max(0, int(ys.min()) - patch_xy), min(h, int(ys.max()) + patch_xy)
    x_min, x_max = max(0, int(xs.min()) - patch_xy), min(w, int(xs.max()) + patch_xy)

    coords: list[tuple[int, int]] = []
    for y0 in range(y_min, y_max, stride):
        y1 = min(h, y0 + patch_xy)
        ry0 = max(0, y1 - patch_xy)
        for x0 in range(x_min, x_max, stride):
            x1 = min(w, x0 + patch_xy)
            rx0 = max(0, x1 - patch_xy)
            if np.any(roi_bool[ry0 : ry0 + patch_xy, rx0 : rx0 + patch_xy]):
                coords.append((ry0, rx0))
    coords = sorted(set(coords))

    hann = compute_importance_map_2d(patch_size=(patch_xy, patch_xy), mode="hann").numpy()
    prob_sum = np.zeros((h, w), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)

    # Also capture raw mid-slice strictly inside ROI bbox for void-fraction & visual plots.
    raw_mid = np.zeros((h, w), dtype=np.uint8)
    mid_crop, _ = read_bbox_with_padding(
        vol, (z_mid, y_min, x_min, z_mid + 1, y_max, x_max), fill_value=0
    )
    raw_mid[y_min:y_max, x_min:x_max] = np.asarray(mid_crop[0], dtype=np.uint8)

    model = configured.model.to(device).eval()
    amp_dtype = configured.amp_dtype

    for start in range(0, len(coords), batch_size):
        batch_coords = coords[start : start + batch_size]
        patches_list: list[np.ndarray] = []
        for y0, x0 in batch_coords:
            crop, _ = read_bbox_with_padding(
                vol, (z0, y0, x0, z1, y0 + patch_xy, x0 + patch_xy), fill_value=0
            )
            norm = normalize_flat_patch(
                np.asarray(crop, dtype=np.float32),
                configured.preprocessing,
                anchors=anchors,
            )
            patches_list.append(norm[None, ...])

        inp = torch.from_numpy(np.stack(patches_list, axis=0)).to(device, non_blocking=True)
        if amp_dtype is not None and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(inp)
        else:
            logits = model(inp)
        probs = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()

        for (y0, x0), p_map in zip(batch_coords, probs):
            y1 = min(h, y0 + patch_xy)
            x1 = min(w, x0 + patch_xy)
            ph, pw = y1 - y0, x1 - x0
            w_tile = hann[:ph, :pw]
            prob_sum[y0:y1, x0:x1] += p_map[:ph, :pw] * w_tile
            weight_sum[y0:y1, x0:x1] += w_tile

    out_prob = np.divide(
        prob_sum,
        np.maximum(weight_sum, 1e-6),
        out=np.zeros_like(prob_sum),
        where=weight_sum > 0,
    )
    return out_prob, raw_mid


def compute_binary_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    max_subsample: int = 500_000,
    seed: int = 42,
) -> dict[str, Any]:
    p = np.asarray(probs, dtype=np.float32).ravel()
    y = (np.asarray(labels) > 0).astype(np.uint8).ravel()
    n = int(y.size)
    pos = int(y.sum())
    if n == 0 or pos == 0 or pos == n:
        return {"n_pixels": n, "pos_pixels": pos, "status": "degenerate"}

    # Exact BCE and balanced accuracy at 0.5 on ALL pixels.
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    bce = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))

    # Threshold sweep across [0.30 .. 0.75] (remember label smoothing 0.5 maps targets to 0.25/0.75!).
    thresholds = np.linspace(0.28, 0.72, 45)
    best_f1 = -1.0
    best_thr = 0.5
    best_prec = 0.0
    best_rec = 0.0
    bacc_05 = 0.0

    for thr in thresholds:
        pred = p >= thr
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        fn = int(np.sum((~pred) & (y == 1)))
        tn = int(np.sum((~pred) & (y == 0)))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
            best_prec = tp / max(tp + fp, 1)
            best_rec = tp / max(tp + fn, 1)
        if abs(thr - 0.5) < 0.006:
            tpr = tp / max(tp + fn, 1)
            tnr = tn / max(tn + fp, 1)
            bacc_05 = 0.5 * (tpr + tnr)

    # Subsample deterministically if >500k pixels for fast exact AUROC/AUPRC.
    if n > max_subsample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_subsample, replace=False)
        p_s, y_s = p[idx], y[idx]
    else:
        p_s, y_s = p, y

    auprc = float(average_precision_score(y_s, p_s))
    auroc = float(roc_auc_score(y_s, p_s))

    return {
        "n_pixels": n,
        "pos_pixels": pos,
        "pos_rate": round(pos / n, 5),
        "auprc": round(auprc, 5),
        "auroc": round(auroc, 5),
        "bce_unsmoothed": round(bce, 5),
        "best_f1": round(best_f1, 5),
        "best_threshold": round(best_thr, 4),
        "best_precision": round(best_prec, 5),
        "best_recall": round(best_rec, 5),
        "balanced_accuracy_at_0p5": round(bacc_05, 5),
    }


def _extract_visual_crop(
    raw_mid: np.ndarray,
    ink_l2: np.ndarray,
    val_l2: np.ndarray,
    p_base: np.ndarray,
    p_ablat: np.ndarray,
    crop_size: int = 640,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select the densest held-out ink window for clean visual side-by-side comparison."""
    h, w = val_l2.shape
    ink_in_val = ((ink_l2 > 0) & (val_l2 > 0)).astype(np.float32)
    cs = min(crop_size, h, w)
    density = ndimage.uniform_filter(ink_in_val, size=cs, mode="constant")
    cy, cx = np.unravel_index(int(np.argmax(density)), density.shape)
    y0 = max(0, min(h - cs, int(cy) - cs // 2))
    x0 = max(0, min(w - cs, int(cx) - cs // 2))
    y1, x1 = y0 + cs, x0 + cs

    raw_c = raw_mid[y0:y1, x0:x1]
    ink_c = (ink_l2[y0:y1, x0:x1] > 0).astype(np.float32)
    # Rescale 0.5-label-smoothed probabilities (0.25 bg -> 0, 0.75 ink -> 1) per Vesuvius rules.
    b_c = np.clip((p_base[y0:y1, x0:x1] - 0.25) / 0.5, 0.0, 1.0)
    a_c = np.clip((p_ablat[y0:y1, x0:x1] - 0.25) / 0.5, 0.0, 1.0)
    return raw_c, ink_c, b_c, a_c


def save_visual_comparison(crops: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], out_path: Path) -> None:
    n_rows = len(crops)
    fig, axes = plt.subplots(n_rows, 4, figsize=(15.5, 3.9 * n_rows), dpi=160)
    fig.patch.set_facecolor("#111318")
    if n_rows == 1:
        axes = axes[None, :]
    col_titles = [
        "Raw CT Mid-Slice (L2 ~9.6 um)",
        "Ground-Truth Ink Labels",
        "Baseline: robust_mad (rescaled)",
        "Proposed: scroll_anchored (rescaled)",
    ]
    for r, (label, raw_c, ink_c, b_c, a_c) in enumerate(crops):
        imgs = [raw_c, ink_c, b_c, a_c]
        cmaps = ["gray", "magma", "inferno", "inferno"]
        for c in range(4):
            ax = axes[r, c]
            ax.imshow(imgs[c], cmap=cmaps[c], vmin=0 if c > 0 else None, vmax=1 if c > 0 else None)
            if r == 0:
                ax.set_title(col_titles[c], color="white", fontsize=10.5)
            if c == 0:
                ax.set_ylabel(label, color="#d8dee9", fontsize=9.5)
                # Draw a 2 mm physical scale bar (2000 um / 9.6 um = 208 px at L2).
                bar_px = min(208, raw_c.shape[1] // 3)
                y_bar = raw_c.shape[0] - 24
                ax.plot([20, 20 + bar_px], [y_bar, y_bar], color="#88c0d0", linewidth=3.0)
                ax.text(20, y_bar - 8, "2 mm", color="#88c0d0", fontsize=8.5, weight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval] Running multi-regime evaluation on {device}...", flush=True)

    results: dict[str, Any] = {"device": str(device), "checkpoints": {}, "regimes": {}}
    cached_best_maps: dict[str, dict[str, np.ndarray]] = {}
    raw_mid_by_seg: dict[str, np.ndarray] = {}
    masks_by_seg: dict[str, dict[str, np.ndarray]] = {}
    void_mask_by_seg: dict[str, np.ndarray] = {}

    for scroll, seg, _ in EVAL_SEGMENTS:
        key = f"{scroll}/{seg}"
        npz = np.load(EVAL_MASKS_DIR / f"{scroll}__{seg}.npz")
        masks_by_seg[key] = {k: npz[k] for k in npz.files}

    for ckpt_kind in ("best", "final"):
        results["regimes"][ckpt_kind] = {}
        for model_key, run_dir in MODELS.items():
            ckpt_path = _select_checkpoint(run_dir, ckpt_kind)
            if ckpt_path is None:
                continue
            results["checkpoints"].setdefault(model_key, {})[ckpt_kind] = str(ckpt_path)
            configured = configure_single_model(ckpt_path, amp_dtype="auto")
            print(
                f"[eval] Model={model_key} ({ckpt_kind}) -> {ckpt_path.name} "
                f"| preproc={configured.preprocessing}",
                flush=True,
            )

            per_seg_metrics: dict[str, Any] = {}
            intra_p_all: list[np.ndarray] = []
            intra_y_all: list[np.ndarray] = []
            high_void_p_all: list[np.ndarray] = []
            high_void_y_all: list[np.ndarray] = []
            hardneg_p_all: list[np.ndarray] = []

            for scroll, seg, role in EVAL_SEGMENTS:
                key = f"{scroll}/{seg}"
                zarr_path = DATA_ROOT / scroll / seg / f"{seg}.zarr"
                m = masks_by_seg[key]
                roi = (m["val_l2"] > 0) | (m["hardneg_l2"] > 0)
                probs, raw_mid = infer_roi_hann(
                    configured, zarr_path, roi, device=device, batch_size=32, stride=64
                )
                if ckpt_kind == "best":
                    cached_best_maps.setdefault(key, {})[model_key] = probs
                if key not in raw_mid_by_seg:
                    raw_mid_by_seg[key] = raw_mid
                    # Compute local 128x128 air/void fraction around each pixel on real CT mid-slice.
                    nz = raw_mid[raw_mid > 0].astype(np.float64)
                    otsu = _otsu_threshold(nz) if nz.size >= 64 else 50.0
                    is_void = (raw_mid <= otsu).astype(np.float32)
                    void_frac = ndimage.uniform_filter(is_void, size=128, mode="nearest")
                    void_mask_by_seg[key] = void_frac >= 0.20

                val_bool = m["val_l2"] > 0
                ink_bool = m["ink_l2"] > 0
                per_seg_metrics[key] = {
                    "role": role,
                    **compute_binary_metrics(probs[val_bool], ink_bool[val_bool]),
                }
                if role == "embargoed_intrascroll":
                    intra_p_all.append(probs[val_bool])
                    intra_y_all.append(ink_bool[val_bool])

                hv_bool = val_bool & void_mask_by_seg[key]
                if np.any(hv_bool):
                    high_void_p_all.append(probs[hv_bool])
                    high_void_y_all.append(ink_bool[hv_bool])

                hn_bool = m["hardneg_l2"] > 0
                if np.any(hn_bool):
                    hardneg_p_all.append(probs[hn_bool])

            unseen_m = per_seg_metrics["814/814_46527_2um_try2"]
            opt_thr = float(unseen_m.get("best_threshold", 0.5))
            hn_concat = np.concatenate(hardneg_p_all) if hardneg_p_all else np.empty(0, dtype=np.float32)
            hardneg_metrics = {
                "n_pixels": int(hn_concat.size),
                "fpr_at_0p5": round(float(np.mean(hn_concat >= 0.5)), 6) if hn_concat.size else None,
                "fpr_at_unseen_opt_thr": round(float(np.mean(hn_concat >= opt_thr)), 6) if hn_concat.size else None,
                "unseen_opt_thr_used": round(opt_thr, 4),
                "mean_prob": round(float(np.mean(hn_concat)), 5) if hn_concat.size else None,
                "p99_prob": round(float(np.percentile(hn_concat, 99)), 5) if hn_concat.size else None,
            }

            results["regimes"][ckpt_kind][model_key] = {
                "unseen_scroll_pherc0814": unseen_m,
                "embargoed_intrascroll_combined": compute_binary_metrics(
                    np.concatenate(intra_p_all), np.concatenate(intra_y_all)
                ),
                "high_void_cracked_val": compute_binary_metrics(
                    np.concatenate(high_void_p_all), np.concatenate(high_void_y_all)
                )
                if high_void_p_all
                else {"status": "empty"},
                "hard_negative_blank_papyrus": hardneg_metrics,
                "per_segment": per_seg_metrics,
            }

    # Generate side-by-side visual crops from the best checkpoints across 3 scrolls.
    visual_rows = []
    for scroll, seg, role in [
        ("814", "814_46527_2um_try2", "Unseen PHerc0814"),
        ("phercparis4", "w00_20231016151002", "Embargoed PHercParis4/w00"),
        ("0139", "w016_2025010815", "Embargoed PHerc0139/w016"),
    ]:
        key = f"{scroll}/{seg}"
        maps = cached_best_maps.get(key, {})
        if "baseline_robust_mad" in maps and "ablation_scroll_anchored" in maps:
            raw_c, ink_c, b_c, a_c = _extract_visual_crop(
                raw_mid_by_seg[key],
                masks_by_seg[key]["ink_l2"],
                masks_by_seg[key]["val_l2"],
                maps["baseline_robust_mad"],
                maps["ablation_scroll_anchored"],
            )
            visual_rows.append((role, raw_c, ink_c, b_c, a_c))

    if visual_rows:
        save_visual_comparison(visual_rows, RUNS_ROOT / "p1b_visual_comparison.png")

    out_json = RUNS_ROOT / "p1b_eval_comparison.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
