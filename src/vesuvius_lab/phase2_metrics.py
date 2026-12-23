"""Unified Phase-2 held-out evaluation suite: clDice, centerline truth, FA@80, tile bootstrap,
orientation-spread selection, and 3D anti-bleed / Hessian sheet-localization metrics.

Zero external ML-metric dependencies (pure NumPy + SciPy; works identically on Windows Py3.12
and Linux Colab Py3.14).

Attribution:
- Held-out unit coordinates & affines (`HELD_OUT_BENCHMARK_UNITS`): EconLearn/ink-heldout-0841 (`UNITS.json`).
- Cross-fitted `clDice` (`Shit et al., CVPR 2021`) + `FA@80`: jamiejmann CPU leaderboard contract.
- Depth-direction spread selection: @OBCD (`ScrollPrize/villa#1946`).
- 3D normal-slab anti-bleed & unsupervised 3D Hessian sheetness metrics: adapted from ElaiWK/villa
  (`vesuvius/src/vesuvius/ink_detection/prize_3d/antibleed.py`, MIT License).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import scipy.ndimage as ndi
from scipy.stats import rankdata

# Standard community held-out evaluation units (`EconLearn/ink-heldout-0841/UNITS.json`).
HELD_OUT_BENCHMARK_UNITS: dict[str, dict[str, Any]] = {
    "0841_w00": {
        "bucket": "https://vesuvius-challenge-open-data.s3.amazonaws.com/",
        "surface_volume": "PHerc0841/segments/20260220213127-w00/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr",
        "crop_y": 1408,
        "crop_x": 1920,
        "size": 2048,
        "layers": 28,
        "voxel_um": 9.366,
        "status": "never-seen scroll",
        "affine_native_to_label_raster": ((3.90006, -0.00254, 33.87), (-0.00043, 3.90086, 24.97)),
    },
    "0841_agA": {
        "bucket": "https://vesuvius-challenge-open-data.s3.amazonaws.com/",
        "surface_volume": "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr",
        "crop_y": 896,
        "crop_x": 1408,
        "size": 2048,
        "layers": 28,
        "voxel_um": 9.366,
        "status": "never-seen scroll",
        "affine_native_to_label_raster": ((3.89611, -0.00252, 33.92), (-0.00043, 3.90001, 25.18)),
    },
    "0841_agB": {
        "bucket": "https://vesuvius-challenge-open-data.s3.amazonaws.com/",
        "surface_volume": "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr",
        "crop_y": 256,
        "crop_x": 1280,
        "size": 2048,
        "layers": 28,
        "voxel_um": 9.366,
        "status": "never-seen scroll",
        "affine_native_to_label_raster": ((3.89848, -0.00259, 34.03), (-0.00034, 3.89963, 24.46)),
    },
    "1447_w058": {
        "bucket": "https://vesuvius-challenge-open-data.s3.amazonaws.com/",
        "surface_volume": "PHerc1447/segments/20260928183143-w058/surface-volumes/8.64um-1.2m-116keV-volume-20250521151220.zarr",
        "crop_y": 2432,
        "crop_x": 1152,
        "size": 2048,
        "layers": 31,
        "voxel_um": 8.640,
        "status": "never-seen scroll",
        "label_hf_dataset": "YoussefMoNader/ink-8um-pherc1447-surfaces",
        "affine_native_to_label_raster": ((1.00326, -0.03498, 87.86), (0.03503, 1.00163, -37.91)),
    },
    "0009B_125754": {
        "bucket": "https://vesuvius-challenge-open-data.s3.amazonaws.com/",
        "surface_volume": "PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/surface-volumes/8.64um-1.2m-116keV-volume-20250521125136.zarr",
        "crop_y": 4608,
        "crop_x": 1920,
        "size": 2048,
        "layers": 31,
        "voxel_um": 8.640,
        "status": "held-out segment of a seen scroll",
    },
}


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC with average tie handling."""
    y_t = np.asarray(y_true, dtype=np.int32).ravel()
    y_s = np.asarray(y_score, dtype=np.float64).ravel()
    valid = np.isfinite(y_s)
    y_t, y_s = y_t[valid], y_s[valid]
    pos = y_t == 1
    neg = y_t == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_s, method="average")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact step-function Average Precision (PR-AUC)."""
    y_t = np.asarray(y_true, dtype=np.int32).ravel()
    y_s = np.asarray(y_score, dtype=np.float64).ravel()
    valid = np.isfinite(y_s)
    y_t, y_s = y_t[valid], y_s[valid]
    n_pos = int((y_t == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_s, kind="stable")
    ordered = y_s[order]
    endpoints = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), len(order) - 1]
    tp = np.cumsum(y_t[order] == 1)[endpoints]
    precision = tp / (endpoints + 1)
    return float(np.sum(precision * np.diff(tp, prepend=0)) / n_pos)


def fa_at_recall(y_true: np.ndarray, y_score: np.ndarray, target_recall: float = 0.80) -> float:
    """False-Alarm rate (FPR) at the highest threshold achieving `recall >= target_recall` (`FA@80`)."""
    y_t = np.asarray(y_true, dtype=np.int32).ravel()
    y_s = np.asarray(y_score, dtype=np.float64).ravel()
    valid = np.isfinite(y_s)
    y_t, y_s = y_t[valid], y_s[valid]
    n_pos = int((y_t == 1).sum())
    n_neg = int((y_t == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(-y_s, kind="stable")
    ordered = y_s[order]
    endpoints = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), len(order) - 1]
    tp = np.cumsum(y_t[order] == 1)[endpoints]
    fp = np.cumsum(y_t[order] == 0)[endpoints]
    recall = tp / n_pos
    hits = np.flatnonzero(recall >= float(target_recall))
    if not len(hits):
        return 1.0
    return float(fp[hits[0]] / n_neg)


def skeletonize_2d(mask: np.ndarray, *, max_iters: int = 256) -> np.ndarray:
    """2D morphological thinning returning a 1-px boolean skeleton (Cython skimage fast path + NumPy fallback)."""
    arr = np.asarray(mask, dtype=bool)
    if not np.any(arr):
        return np.zeros(arr.shape, dtype=bool)
    try:
        from skimage.morphology import skeletonize as _sk_skeletonize

        return np.asarray(_sk_skeletonize(arr), dtype=bool)
    except ImportError:
        pass
    img = np.pad(arr, 1, mode="constant", constant_values=False)
    for _ in range(max_iters):
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            center = img[1:-1, 1:-1]

            neighbors = (
                p2.astype(np.uint8)
                + p3.astype(np.uint8)
                + p4.astype(np.uint8)
                + p5.astype(np.uint8)
                + p6.astype(np.uint8)
                + p7.astype(np.uint8)
                + p8.astype(np.uint8)
                + p9.astype(np.uint8)
            )
            transitions = (
                ((~p2) & p3).astype(np.uint8)
                + ((~p3) & p4).astype(np.uint8)
                + ((~p4) & p5).astype(np.uint8)
                + ((~p5) & p6).astype(np.uint8)
                + ((~p6) & p7).astype(np.uint8)
                + ((~p7) & p8).astype(np.uint8)
                + ((~p8) & p9).astype(np.uint8)
                + ((~p9) & p2).astype(np.uint8)
            )
            if step == 0:
                cond_a = ~(p2 & p4 & p6)
                cond_b = ~(p4 & p6 & p8)
            else:
                cond_a = ~(p2 & p4 & p8)
                cond_b = ~(p2 & p6 & p8)

            remove = center & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & cond_a & cond_b
            if np.any(remove):
                img[1:-1, 1:-1] = center & (~remove)
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1].astype(bool, copy=False)


def compute_cldice(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    *,
    gt_skel: np.ndarray | None = None,
    pred_skel: np.ndarray | None = None,
    eval_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute Shit et al. (CVPR 2021) centerline-Dice (`tprec`, `tsens`, `cldice`)."""
    p = np.asarray(pred_bin, dtype=bool)
    g = np.asarray(gt_bin, dtype=bool)
    if eval_mask is not None:
        m = np.asarray(eval_mask, dtype=bool)
        p = p & m
        g = g & m

    p_sum = int(p.sum())
    g_sum = int(g.sum())
    if p_sum == 0 and g_sum == 0:
        return {"tprec": 1.0, "tsens": 1.0, "cldice": 1.0}
    if p_sum == 0 or g_sum == 0:
        return {"tprec": 0.0, "tsens": 0.0, "cldice": 0.0}

    # Crop to the tight active bounding box of (p | g) so fold-level thinning never scans empty regions.
    ys, xs = np.nonzero(p | g)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sl = (slice(y0, y1), slice(x0, x1))
    p_c = p[sl]
    g_c = g[sl]
    m_c = np.asarray(eval_mask, dtype=bool)[sl] if eval_mask is not None else None

    if pred_skel is None:
        sp = skeletonize_2d(p_c)
    else:
        sp = np.asarray(pred_skel, dtype=bool)[sl]
        if m_c is not None:
            sp = sp & m_c
    if gt_skel is None:
        sg = skeletonize_2d(g_c)
    else:
        sg = np.asarray(gt_skel, dtype=bool)[sl]
        if m_c is not None:
            sg = sg & m_c
    sp_sum = int(sp.sum())
    sg_sum = int(sg.sum())
    if sp_sum == 0 or sg_sum == 0:
        return {"tprec": 0.0, "tsens": 0.0, "cldice": 0.0}

    tprec = float(np.logical_and(sp, g_c).sum() / sp_sum)
    tsens = float(np.logical_and(sg, p_c).sum() / sg_sum)
    denom = tprec + tsens
    cldice = float((2.0 * tprec * tsens) / denom) if denom > 0.0 else 0.0
    return {"tprec": tprec, "tsens": tsens, "cldice": cldice}


def build_centerline_truth(
    ink_mask: np.ndarray,
    supervision_mask: np.ndarray,
    *,
    gt_skel: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert thick human stroke labels into 1-px centerline positives + full supervised blanks."""
    sup = np.asarray(supervision_mask, dtype=bool)
    ink = np.asarray(ink_mask, dtype=bool) & sup
    blank = (~ink) & sup
    skel = skeletonize_2d(ink) if gt_skel is None else np.asarray(gt_skel, dtype=bool)
    ink_centerline = skel & sup
    return ink_centerline, blank


def _fbeta_from_counts(tp: int, fp: int, fn: int, beta: float = 1.0) -> float:
    b2 = beta * beta
    denom = (1.0 + b2) * tp + b2 * fn + fp
    return float(((1.0 + b2) * tp) / denom) if denom > 0 else 0.0


def score_heldout_2d_map(
    prob_map: np.ndarray,
    ink_mask: np.ndarray,
    blank_mask: np.ndarray,
    *,
    thresholds: int = 33,
    gt_skel: np.ndarray | None = None,
) -> dict[str, float]:
    """Score one 2D probability map matching jamiejmann (`clDice cv`, `Dice cv`, `F0.5 cv`, `FA@80`) & EconLearn."""
    p = np.asarray(prob_map, dtype=np.float32)
    ink = np.asarray(ink_mask, dtype=bool)
    blank = np.asarray(blank_mask, dtype=bool)
    if np.any(ink & blank):
        raise ValueError("ink_mask and blank_mask must be disjoint")
    ev = ink | blank
    if not np.any(ink) or not np.any(blank):
        raise ValueError("Both ink_mask and blank_mask must contain at least one pixel")

    y_true = ink[ev].astype(np.int32)
    y_score = p[ev]

    auc = roc_auc(y_true, y_score)
    ap = average_precision(y_true, y_score)
    fa80 = fa_at_recall(y_true, y_score, target_recall=0.80)

    # Spatial 2-fold cross-fitted thresholds (split valid bounding box along longer spatial axis).
    ys, xs = np.nonzero(ev)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    fold_a = np.zeros_like(ev, dtype=bool)
    if (y1 - y0) >= (x1 - x0):
        mid = (y0 + y1) // 2
        fold_a[y0:mid, x0:x1] = True
    else:
        mid = (x0 + x1) // 2
        fold_a[y0:y1, x0:mid] = True
    fold_b = ev & (~fold_a)
    fold_a = ev & fold_a

    # Threshold grid spanning observed finite scores on evaluated pixels.
    lo = float(np.nanpercentile(y_score, 5))
    hi = float(np.nanpercentile(y_score, 99.5))
    if hi <= lo:
        thr_grid = np.array([lo], dtype=np.float32)
    else:
        thr_grid = np.linspace(lo, hi, max(int(thresholds), 5), dtype=np.float32)

    gt_skel_full = skeletonize_2d(ink) if gt_skel is None else np.asarray(gt_skel, dtype=bool)

    def _fit_and_eval(fit_mask: np.ndarray, test_mask: np.ndarray) -> tuple[float, float, float]:
        if not np.any(ink & fit_mask) or not np.any(ink & test_mask):
            fit_mask = ev
            test_mask = ev
        best_dice_thr = float(thr_grid[0])
        best_dice_val = -1.0
        best_f05_thr = float(thr_grid[0])
        best_f05_val = -1.0
        best_cl_thr = float(thr_grid[0])
        best_cl_val = -1.0

        fit_ink = ink & fit_mask
        fit_blank = blank & fit_mask
        p_fit = p[fit_mask]
        y_fit_ink = ink[fit_mask]
        y_fit_blank = blank[fit_mask]

        for thr in thr_grid:
            pred_f = p_fit >= thr
            tp = int(np.logical_and(pred_f, y_fit_ink).sum())
            fp = int(np.logical_and(pred_f, y_fit_blank).sum())
            fn = int(np.logical_and(~pred_f, y_fit_ink).sum())
            d_val = _fbeta_from_counts(tp, fp, fn, beta=1.0)
            f05_val = _fbeta_from_counts(tp, fp, fn, beta=0.5)
            if d_val > best_dice_val:
                best_dice_val, best_dice_thr = d_val, float(thr)
            if f05_val > best_f05_val:
                best_f05_val, best_f05_thr = f05_val, float(thr)

        # Evaluate clDice on compact subset of candidate thresholds around best Dice/F0.5 for speed.
        cl_candidates = sorted(
            {
                best_dice_thr,
                best_f05_thr,
                float(thr_grid[len(thr_grid) // 2]),
            }
        )
        for thr in cl_candidates:
            c_val = compute_cldice(p >= thr, fit_ink, gt_skel=gt_skel_full, eval_mask=fit_mask)["cldice"]
            if c_val > best_cl_val:
                best_cl_val, best_cl_thr = c_val, float(thr)

        # Score test fold at fit-selected thresholds.
        def _test_fbeta(thr: float, beta: float) -> float:
            pred_t = p[test_mask] >= thr
            t_ink = ink[test_mask]
            t_blank = blank[test_mask]
            tp = int(np.logical_and(pred_t, t_ink).sum())
            fp = int(np.logical_and(pred_t, t_blank).sum())
            fn = int(np.logical_and(~pred_t, t_ink).sum())
            return _fbeta_from_counts(tp, fp, fn, beta=beta)

        dice_t = _test_fbeta(best_dice_thr, 1.0)
        f05_t = _test_fbeta(best_f05_thr, 0.5)
        cl_t = compute_cldice(p >= best_cl_thr, ink & test_mask, gt_skel=gt_skel_full, eval_mask=test_mask)["cldice"]
        return dice_t, f05_t, cl_t

    d_ab, f_ab, c_ab = _fit_and_eval(fold_a, fold_b)
    d_ba, f_ba, c_ba = _fit_and_eval(fold_b, fold_a)

    return {
        "roc_auc": round(auc, 5),
        "pr_auc": round(ap, 5),
        "fa_at_80_recall": round(fa80, 5),
        "dice_cv": round(0.5 * (d_ab + d_ba), 5),
        "f05_cv": round(0.5 * (f_ab + f_ba), 5),
        "cldice_cv": round(0.5 * (c_ab + c_ba), 5),
        "n_ink_pixels": int(ink.sum()),
        "n_blank_pixels": int(blank.sum()),
    }


def tile_bootstrap_auc_diff(
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    ink_mask: np.ndarray,
    blank_mask: np.ndarray,
    *,
    tile: int = 512,
    samples: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired non-overlapping `tile x tile` spatial block bootstrap for `ROC-AUC(A) - ROC-AUC(B)`."""
    pa = np.asarray(prob_a, dtype=np.float32)
    pb = np.asarray(prob_b, dtype=np.float32)
    ink = np.asarray(ink_mask, dtype=bool)
    blank = np.asarray(blank_mask, dtype=bool)
    ev = ink | blank
    h, w = ink.shape

    tile_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            sl = (slice(y0, min(h, y0 + tile)), slice(x0, min(w, x0 + tile)))
            ev_t = ev[sl]
            if not np.any(ev_t):
                continue
            y_t = ink[sl][ev_t].astype(np.int32)
            tile_data.append((y_t, pa[sl][ev_t], pb[sl][ev_t]))

    auc_a = roc_auc(ink[ev].astype(np.int32), pa[ev])
    auc_b = roc_auc(ink[ev].astype(np.int32), pb[ev])
    diff_point = float(auc_a - auc_b)

    if len(tile_data) < 2:
        return {
            "auc_a": round(auc_a, 5),
            "auc_b": round(auc_b, 5),
            "auc_difference": round(diff_point, 5),
            "ci95_low": round(diff_point, 5),
            "ci95_high": round(diff_point, 5),
            "n_tiles": len(tile_data),
        }

    # Exact vectorized 2048-bin per-tile histogram Mann-Whitney U bootstrap (O(samples * n_tiles * B) ~1 ms vs 48 min).
    fa = pa[ev]
    fb = pb[ev]
    fin_a = fa[np.isfinite(fa)]
    fin_b = fb[np.isfinite(fb)]
    if fin_a.size == 0 or fin_b.size == 0:
        return {
            "auc_a": round(auc_a, 5),
            "auc_b": round(auc_b, 5),
            "auc_difference": round(diff_point, 5),
            "ci95_low": round(diff_point, 5),
            "ci95_high": round(diff_point, 5),
            "n_tiles": len(tile_data),
        }
    s_min = float(min(fin_a.min(), fin_b.min()))
    s_max = float(max(fin_a.max(), fin_b.max()))
    if s_max <= s_min:
        return {
            "auc_a": round(auc_a, 5),
            "auc_b": round(auc_b, 5),
            "auc_difference": round(diff_point, 5),
            "ci95_low": round(diff_point, 5),
            "ci95_high": round(diff_point, 5),
            "n_tiles": len(tile_data),
        }

    n_bins = 2048
    scale = (n_bins - 1) / (s_max - s_min)
    n_tiles = len(tile_data)
    pos_a = np.zeros((n_tiles, n_bins), dtype=np.float64)
    neg_a = np.zeros((n_tiles, n_bins), dtype=np.float64)
    pos_b = np.zeros((n_tiles, n_bins), dtype=np.float64)
    neg_b = np.zeros((n_tiles, n_bins), dtype=np.float64)
    for t_idx, (y_t, sa_t, sb_t) in enumerate(tile_data):
        va = np.isfinite(sa_t)
        if np.any(va):
            ba = np.clip(np.rint((sa_t[va] - s_min) * scale).astype(np.int64), 0, n_bins - 1)
            ya = y_t[va] == 1
            pos_a[t_idx] = np.bincount(ba[ya], minlength=n_bins)
            neg_a[t_idx] = np.bincount(ba[~ya], minlength=n_bins)
        vb = np.isfinite(sb_t)
        if np.any(vb):
            bb = np.clip(np.rint((sb_t[vb] - s_min) * scale).astype(np.int64), 0, n_bins - 1)
            yb = y_t[vb] == 1
            pos_b[t_idx] = np.bincount(bb[yb], minlength=n_bins)
            neg_b[t_idx] = np.bincount(bb[~yb], minlength=n_bins)

    rng = np.random.default_rng(seed)
    n_s = int(samples)
    draws = rng.integers(0, n_tiles, size=(n_s, n_tiles))
    W = np.zeros((n_s, n_tiles), dtype=np.float64)
    for r_idx in range(n_s):
        W[r_idx] = np.bincount(draws[r_idx], minlength=n_tiles)

    def _hist_aucs(P: np.ndarray, N: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_tot = P.sum(axis=1)
        n_tot = N.sum(axis=1)
        valid = (p_tot > 0.0) & (n_tot > 0.0)
        cum_neg_below = np.cumsum(N, axis=1) - N
        u = ((cum_neg_below + 0.5 * N) * P).sum(axis=1)
        auc_arr = np.divide(u, p_tot * n_tot, out=np.full(n_s, np.nan, dtype=np.float64), where=valid)
        return auc_arr, valid

    aucs_a, ok_a = _hist_aucs(W @ pos_a, W @ neg_a)
    aucs_b, ok_b = _hist_aucs(W @ pos_b, W @ neg_b)
    ok_both = ok_a & ok_b
    diffs = aucs_a[ok_both] - aucs_b[ok_both]

    if diffs.size == 0:
        lo = hi = diff_point
    else:
        lo = float(np.percentile(diffs, 2.5))
        hi = float(np.percentile(diffs, 97.5))
    return {
        "auc_a": round(auc_a, 5),
        "auc_b": round(auc_b, 5),
        "auc_difference": round(diff_point, 5),
        "ci95_low": round(lo, 5),
        "ci95_high": round(hi, 5),
        "n_tiles": n_tiles,
    }


def select_orientation_by_spread(
    prob_forward: np.ndarray,
    prob_reverse: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> tuple[str, np.ndarray, dict[str, float]]:
    """Select forward (`FOR`) vs Z-reversed (`REV`) depth orientation via higher output spread (@OBCD)."""
    pf = np.asarray(prob_forward, dtype=np.float32)
    pr = np.asarray(prob_reverse, dtype=np.float32)
    if valid_mask is not None:
        m = np.asarray(valid_mask, dtype=bool)
        vf = pf[m]
        vr = pr[m]
    else:
        vf = pf.ravel()
        vr = pr.ravel()
    vf = vf[np.isfinite(vf)]
    vr = vr[np.isfinite(vr)]

    def _spread(vals: np.ndarray) -> float:
        if vals.size == 0:
            return 0.0
        p05, p25, p75, p95 = np.percentile(vals, [5.0, 25.0, 75.0, 95.0])
        return float((p95 - p05) + 0.5 * (p75 - p25))

    sp_f = _spread(vf)
    sp_r = _spread(vr)
    chosen = "FOR" if sp_f >= sp_r else "REV"
    return chosen, (pf if chosen == "FOR" else pr), {
        "spread_for": round(sp_f, 5),
        "spread_rev": round(sp_r, 5),
        "chosen": chosen,
    }


# ---------------------------------------------------------------------------
# 3D Anti-Bleed & Label-Free 3D Hessian Sheetness (adapted from ElaiWK/villa MIT)
# ---------------------------------------------------------------------------


@dataclass
class SheetGeometry:
    offsets: list[int]
    ct_profile_median: list[float]
    d_recto: int
    d_gap_neg: int | None
    d_gap_pos: int | None
    d_nbr_neg: int | None
    d_nbr_pos: int | None
    estimated_sheet_spacing_vx: float | None


@dataclass
class AntiBleedReport:
    voxel_size_um: float
    thin_slab_half_width_vx: int
    n_ink_pixels: int
    n_bg_pixels: int
    d_recto: int
    neighbor_offsets: list[int]
    recto_slab_auc: float | None
    recto_slab_ap: float | None
    nbr_neg_bleed_auc: float | None
    nbr_pos_bleed_auc: float | None
    worst_neighbor_bleed_auc: float | None
    bleed_leakage_index: float | None
    sheet_specificity_auc: float | None
    air_gap_spill_ratio: float | None
    normal_fwhm_um: float | None
    adaptive_air_gap_spill_ratio: float | None = None
    air_ray_coverage_frac: float | None = None
    local_d_gap_std_vx: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UnsupervisedLocalizationReport:
    voxel_size_um: float
    hessian_sigma_vx: float
    sheet_energy_concentration: float
    sheet_ridge_concentration: float
    air_gap_spill_ratio: float
    mean_pred_on_papyrus: float
    mean_pred_in_air_gap: float
    papyrus_voxel_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _round_finite(value: float | None, digits: int) -> float | None:
    return round(float(value), digits) if value is not None and np.isfinite(value) else None


def compute_surface_normals(
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    smooth_sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth unit normals `(nx, ny, nz)` for a 2D parametrized surface `(sx, sy, sz)`."""
    if smooth_sigma > 0:
        fx = ndi.gaussian_filter(sx.astype(np.float64), smooth_sigma)
        fy = ndi.gaussian_filter(sy.astype(np.float64), smooth_sigma)
        fz = ndi.gaussian_filter(sz.astype(np.float64), smooth_sigma)
    else:
        fx, fy, fz = sx.astype(np.float64), sy.astype(np.float64), sz.astype(np.float64)

    dx_v, dy_v, dz_v = (np.gradient(field, axis=0) if field.shape[0] >= 2 else np.zeros_like(field) for field in (fx, fy, fz))
    dx_u, dy_u, dz_u = (np.gradient(field, axis=1) if field.shape[1] >= 2 else np.zeros_like(field) for field in (fx, fy, fz))

    nx = dy_u * dz_v - dz_u * dy_v
    ny = dz_u * dx_v - dx_u * dz_v
    nz = dx_u * dy_v - dy_u * dx_v
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    return (nx / norm).astype(np.float32), (ny / norm).astype(np.float32), (nz / norm).astype(np.float32)


def sample_normal_slab(
    vol_zyx: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    offsets: Sequence[int],
    order: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample 3D volume `(Z, Y, X)` along normals -> `slab (H, W, K)`, `valid (H, W, K)`."""
    d_v, h_v, w_v = vol_zyx.shape
    h, w = sx.shape
    k_len = len(offsets)
    slab = np.zeros((h, w, k_len), dtype=np.float32)
    valid = np.zeros((h, w, k_len), dtype=bool)
    for k, d in enumerate(offsets):
        qz = sz + d * nz
        qy = sy + d * ny
        qx = sx + d * nx
        ok = (qz >= 0.0) & (qz <= d_v - 1.0) & (qy >= 0.0) & (qy <= h_v - 1.0) & (qx >= 0.0) & (qx <= w_v - 1.0)
        valid[:, :, k] = ok
        slab[:, :, k] = ndi.map_coordinates(vol_zyx, [qz, qy, qx], order=order, mode="nearest")
    return slab, valid


def detect_sheet_geometry(
    ct_slab: np.ndarray,
    valid_slab: np.ndarray,
    surface_mask: np.ndarray,
    offsets: Sequence[int],
    recto_search_radius: int = 5,
    min_neighbor_dist: int = 7,
) -> SheetGeometry:
    """Detect recto peak, inter-sheet air valleys, and neighboring papyrus sheets along the normal."""
    offs = [int(d) for d in offsets]
    prof = []
    covered = []
    for k in range(len(offs)):
        m = surface_mask & valid_slab[:, :, k]
        covered.append(bool(m.any()))
        prof.append(float(np.median(ct_slab[:, :, k][m])) if covered[-1] else 0.0)
    prof_arr = np.asarray(prof, dtype=np.float64)
    prof_s = ndi.gaussian_filter1d(prof_arr, sigma=1.0)

    zero_cands = [i for i, d in enumerate(offs) if abs(d) <= recto_search_radius]
    recto_idx = max(zero_cands, key=lambda i: (covered[i], prof_s[i], -abs(offs[i])))
    d_recto = offs[recto_idx]

    def _find_side(direction: int) -> tuple[int | None, int | None]:
        if not covered[recto_idx] or np.ptp(prof_arr[np.asarray(covered)]) <= 1e-8:
            return None, None
        idxs = [i for i, d in enumerate(offs) if covered[i] and (d - d_recto) * direction >= 2]
        if direction < 0:
            idxs = list(reversed(idxs))
        if len(idxs) < 4:
            return None, None
        gap_idx = None
        min_val = float("inf")
        for i in idxs:
            if abs(offs[i] - d_recto) > 16:
                break
            if prof_s[i] < min_val:
                min_val = prof_s[i]
                gap_idx = i
            if gap_idx is not None and (prof_s[i] - min_val) > 0.15 * max(prof_s[recto_idx] - min_val, 1.0):
                break
        if gap_idx is None:
            return None, None
        nbr_cands = [
            i
            for i in idxs
            if abs(offs[i] - d_recto) >= max(min_neighbor_dist, abs(offs[gap_idx] - d_recto) + 2)
        ]
        if not nbr_cands:
            return offs[gap_idx], None
        nbr_idx = max(nbr_cands, key=lambda i: prof_s[i])
        if prof_s[nbr_idx] - prof_s[gap_idx] <= 0.15 * max(prof_s[recto_idx] - prof_s[gap_idx], 1e-8):
            return offs[gap_idx], None
        return offs[gap_idx], offs[nbr_idx]

    d_gap_neg, d_nbr_neg = _find_side(-1)
    d_gap_pos, d_nbr_pos = _find_side(+1)
    spacings = [abs(d_recto - d) for d in (d_nbr_neg, d_nbr_pos) if d is not None]
    est = float(np.mean(spacings)) if spacings else None
    return SheetGeometry(
        offsets=offs,
        ct_profile_median=[round(x, 3) for x in prof],
        d_recto=d_recto,
        d_gap_neg=d_gap_neg,
        d_gap_pos=d_gap_pos,
        d_nbr_neg=d_nbr_neg,
        d_nbr_pos=d_nbr_pos,
        estimated_sheet_spacing_vx=round(est, 2) if est is not None else None,
    )


def _compute_normal_fwhm(offsets: Sequence[int], excess_profile: np.ndarray, d_peak: int) -> float | None:
    offs = np.asarray(offsets, dtype=np.float64)
    y = np.asarray(excess_profile, dtype=np.float64)
    near = np.where(np.abs(offs - d_peak) <= 3)[0]
    near = near[np.isfinite(y[near])]
    if not len(near):
        return None
    pk_idx = int(near[int(np.argmax(y[near]))])
    pk_val = float(y[pk_idx])
    if pk_val <= 1e-6:
        return None
    half = 0.5 * pk_val
    left_d = right_d = None
    for i in range(pk_idx - 1, -1, -1):
        if not np.isfinite(y[i]):
            break
        if y[i] <= half:
            frac = (half - y[i]) / max(y[i + 1] - y[i], 1e-12)
            left_d = offs[i] + frac * (offs[i + 1] - offs[i])
            break
    for i in range(pk_idx + 1, len(offs)):
        if not np.isfinite(y[i]):
            break
        if y[i] <= half:
            frac = (half - y[i]) / max(y[i - 1] - y[i], 1e-12)
            right_d = offs[i] - frac * (offs[i] - offs[i - 1])
            break
    if left_d is None or right_d is None:
        return None
    return float(max(0.0, right_d - left_d))


def compute_adaptive_local_air_geometry(
    ct_slab: np.ndarray,
    valid_slab: np.ndarray,
    surface_mask: np.ndarray,
    offsets: Sequence[int],
    *,
    d_recto: int = 0,
    uv_smooth_sigma: float = 2.0,
    min_gap_dist: int = 2,
    max_gap_dist: int = 12,
) -> dict[str, Any]:
    """Locate the first true per-column CT inter-sheet air valley `d_gap(u, v)` on each side of the recto sheet.

    Unlike crop-global scalar `d_gap` (which intersects neighboring papyrus wraps whenever inter-sheet
    spacing varies spatially across curved cubes), this vectorized per-column first-valley detector tracks
    local wrap undulations and excludes pressed sheet-to-sheet contact rays (`has_air = False`).
    """
    offs = [int(d) for d in offsets]
    offs_arr = np.asarray(offs, dtype=np.int32)
    h, w, _ = ct_slab.shape
    surf_m = np.asarray(surface_mask, dtype=bool)
    val_m = np.asarray(valid_slab, dtype=bool)
    recto_idx = int(np.argmin(np.abs(offs_arr - int(d_recto))))
    d_r = int(offs[recto_idx])

    empty = {
        "offsets": offs_arr,
        "d_recto": d_r,
        "neg_k_idx": np.zeros((h, w), dtype=np.int32),
        "neg_has_air": np.zeros((h, w), dtype=bool),
        "pos_k_idx": np.zeros((h, w), dtype=np.int32),
        "pos_has_air": np.zeros((h, w), dtype=bool),
        "local_d_gap_std_vx": None,
    }
    sup = val_m & surf_m[..., None]
    if not np.any(sup):
        return empty

    ct_smooth = ndi.gaussian_filter(
        np.asarray(ct_slab, dtype=np.float32),
        sigma=(float(uv_smooth_sigma), float(uv_smooth_sigma), 0.75),
    )
    ct_p15 = float(np.percentile(ct_smooth[sup], 15))
    recto_sup = surf_m & val_m[..., recto_idx]
    ct_recto_med = (
        float(np.median(ct_smooth[..., recto_idx][recto_sup]))
        if np.any(recto_sup)
        else float(np.percentile(ct_smooth[sup], 85))
    )
    contrast = max(ct_recto_med - ct_p15, 0.0)
    min_drop = max(0.25 * contrast, 8.0)
    rise_thresh = max(0.25 * contrast, 6.0)
    air_ceiling = 0.55 * ct_p15 + 0.45 * ct_recto_med
    ct_recto_map = ct_smooth[..., recto_idx]

    def _find_first_valley(direction: int) -> tuple[np.ndarray, np.ndarray]:
        cand_k = [
            k
            for k, d in enumerate(offs)
            if int(min_gap_dist) <= (d - d_r) * direction <= int(max_gap_dist)
        ]
        cand_k.sort(key=lambda k: abs(offs[k] - d_r))
        if not cand_k:
            return np.zeros((h, w), dtype=np.int32), np.zeros((h, w), dtype=bool)
        run_min = np.full((h, w), np.inf, dtype=np.float32)
        best_k = np.full((h, w), cand_k[0], dtype=np.int32)
        best_ok = np.zeros((h, w), dtype=bool)
        stopped = np.zeros((h, w), dtype=bool)
        for k in cand_k:
            vk = val_m[..., k]
            vals = ct_smooth[..., k]
            active = vk & (~stopped)
            better = active & (vals < run_min)
            run_min = np.where(better, vals, run_min)
            best_k = np.where(better, k, best_k)
            best_ok = best_ok | better
            climbed = active & best_ok & ((vals - run_min) > rise_thresh)
            stopped = stopped | climbed
        has_air = best_ok & ((ct_recto_map - run_min) >= min_drop) & (run_min <= air_ceiling)
        return best_k, has_air

    neg_k, neg_air = _find_first_valley(-1)
    pos_k, pos_air = _find_first_valley(+1)

    dists: list[np.ndarray] = []
    if np.any(neg_air & surf_m):
        dists.append(np.abs(offs_arr[neg_k[neg_air & surf_m]] - d_r).astype(np.float32))
    if np.any(pos_air & surf_m):
        dists.append(np.abs(offs_arr[pos_k[pos_air & surf_m]] - d_r).astype(np.float32))
    dgap_std = float(np.std(np.concatenate(dists))) if dists else None

    return {
        "offsets": offs_arr,
        "d_recto": d_r,
        "neg_k_idx": neg_k,
        "neg_has_air": neg_air,
        "pos_k_idx": pos_k,
        "pos_has_air": pos_air,
        "local_d_gap_std_vx": dgap_std,
    }


def score_adaptive_air_spill(
    pred_slab: np.ndarray,
    adaptive_geom: Mapping[str, Any],
    m_ink: np.ndarray,
    bg_floor: float,
    exc_recto: float,
) -> tuple[float | None, float | None, float | None]:
    """Score per-column CT-verified inter-sheet air spill at local `d_gap(u, v)`."""
    ink_m = np.asarray(m_ink, dtype=bool)
    n_ink = int(ink_m.sum())
    dgap_std = adaptive_geom.get("local_d_gap_std_vx")
    if n_ink == 0:
        return None, 0.0, dgap_std

    neg_air = np.asarray(adaptive_geom["neg_has_air"], dtype=bool) & ink_m
    pos_air = np.asarray(adaptive_geom["pos_has_air"], dtype=bool) & ink_m
    any_air = neg_air | pos_air
    cov = float(any_air.sum()) / float(n_ink)
    if not np.any(any_air):
        return None, cov, dgap_std

    h, w, _ = pred_slab.shape
    rr, cc = np.indices((h, w))
    p_neg = pred_slab[rr, cc, adaptive_geom["neg_k_idx"]]
    p_pos = pred_slab[rr, cc, adaptive_geom["pos_k_idx"]]
    cnt = neg_air.astype(np.float32) + pos_air.astype(np.float32)
    p_sum = np.where(neg_air, p_neg, 0.0) + np.where(pos_air, p_pos, 0.0)
    p_col = p_sum[any_air] / cnt[any_air]
    gap_exc = float(np.maximum(0.0, p_col - float(bg_floor)).mean())
    adap_spill = float(gap_exc / max(float(exc_recto), 1e-6))
    return adap_spill, cov, dgap_std


def evaluate_3d_antibleed(
    pred_vol_zyx: np.ndarray,
    ct_vol_zyx: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    ink_mask: np.ndarray,
    bg_mask: np.ndarray,
    *,
    voxel_size_um: float = 8.640,
    max_offset_vx: int = 16,
    thin_slab_half_width_vx: int = 2,
    smooth_normal_sigma: float = 1.5,
) -> tuple[AntiBleedReport, SheetGeometry]:
    """Evaluate 3D ink predictions for recto readability, adjacent-wrap bleed, air spill, and normal FWHM."""
    pred_vol = np.asarray(pred_vol_zyx, dtype=np.float32)
    ct_vol = np.asarray(ct_vol_zyx, dtype=np.float32)
    if ct_vol.ndim != 3 or pred_vol.shape != ct_vol.shape:
        raise ValueError("pred_vol_zyx and ct_vol_zyx must share a 3D shape")

    ink_m = np.asarray(ink_mask, dtype=bool)
    bg_m = np.asarray(bg_mask, dtype=bool)
    if np.any(ink_m & bg_m):
        raise ValueError("ink_mask and bg_mask must be disjoint")

    offsets = list(range(-max_offset_vx, max_offset_vx + 1))
    nx, ny, nz = compute_surface_normals(sx, sy, sz, smooth_sigma=smooth_normal_sigma)
    ct_slab, valid_slab = sample_normal_slab(ct_vol, sx, sy, sz, nx, ny, nz, offsets)
    pred_slab, _ = sample_normal_slab(pred_vol, sx, sy, sz, nx, ny, nz, offsets)

    geom = detect_sheet_geometry(ct_slab, valid_slab, ink_m | bg_m, offsets)
    d_recto = geom.d_recto
    nbr_centers = [
        d
        for d in (geom.d_nbr_neg, geom.d_nbr_pos)
        if d is not None
        and abs(d) + thin_slab_half_width_vx <= max_offset_vx
        and abs(d - d_recto) > 2 * thin_slab_half_width_vx
    ]

    recto_k = [k for k, d in enumerate(offsets) if abs(d - d_recto) <= thin_slab_half_width_vx]
    nbr_k = [k for k, d in enumerate(offsets) if any(abs(d - c) <= thin_slab_half_width_vx for c in nbr_centers)]
    recto_valid = np.all(valid_slab[..., recto_k], axis=-1)
    m_ink = ink_m & recto_valid
    m_bg = bg_m & recto_valid
    m_eval = m_ink | m_bg
    recto_map = pred_slab[..., recto_k].max(axis=-1)
    nbr_map = pred_slab[..., nbr_k].max(axis=-1) if nbr_k else np.zeros_like(recto_map)

    y_true = m_ink[m_eval].astype(np.int32)
    r_auc = roc_auc(y_true, recto_map[m_eval])
    r_ap = average_precision(y_true, recto_map[m_eval])

    def _side_auc(center_d: int | None) -> float | None:
        if center_d is None or center_d not in nbr_centers:
            return None
        ks = [k for k, d in enumerate(offsets) if abs(d - center_d) <= thin_slab_half_width_vx]
        ok = np.all(valid_slab[..., ks], axis=-1)
        mi, mb = ink_m & ok, bg_m & ok
        me = mi | mb
        if not (np.any(mi) and np.any(mb)):
            return None
        return roc_auc(mi[me].astype(np.int32), pred_slab[..., ks].max(axis=-1)[me])

    nbr_neg_auc = _side_auc(geom.d_nbr_neg)
    nbr_pos_auc = _side_auc(geom.d_nbr_pos)
    side_aucs = [v for v in (nbr_neg_auc, nbr_pos_auc) if v is not None and np.isfinite(v)]
    worst_nbr = max(side_aucs, default=None)
    leak_idx = None
    if worst_nbr is not None and np.isfinite(r_auc) and r_auc > 0.5:
        leak_idx = max(0.0, worst_nbr - 0.5) / max(r_auc - 0.5, 1e-4)

    spec_auc = None
    if nbr_k:
        m_paired = m_ink & np.all(valid_slab[..., nbr_k], axis=-1)
        if np.any(m_paired):
            rv = recto_map[m_paired]
            nv = nbr_map[m_paired]
            spec_auc = roc_auc(np.r_[np.ones(len(rv)), np.zeros(len(nv))], np.r_[rv, nv])

    supported = valid_slab & m_eval[..., None]
    bg_floor = float(np.percentile(pred_slab[supported], 10)) if supported.any() else 0.0
    exc_recto = float(np.maximum(0.0, recto_map[m_ink] - bg_floor).mean()) if np.any(m_ink) else 0.0
    gap_centers = [d for d in (geom.d_gap_neg, geom.d_gap_pos) if d is not None]
    air_spill = None
    if gap_centers and np.any(m_ink):
        gap_ks = [k for k, d in enumerate(offsets) if any(abs(d - g) <= 1 for g in gap_centers)]
        gap_mask = m_ink & np.all(valid_slab[..., gap_ks], axis=-1)
        if gap_ks and np.any(gap_mask):
            gap_exc = float(np.maximum(0.0, pred_slab[..., gap_ks].mean(axis=-1)[gap_mask] - bg_floor).mean())
            air_spill = float(gap_exc / max(exc_recto, 1e-6))

    adaptive_geom = compute_adaptive_local_air_geometry(
        ct_slab, valid_slab, ink_m | bg_m, offsets, d_recto=d_recto
    )
    adap_air_spill, air_cov, dgap_std = score_adaptive_air_spill(
        pred_slab, adaptive_geom, m_ink, bg_floor, exc_recto
    )

    exc_arr = []
    for k, _ in enumerate(offsets):
        vk = valid_slab[:, :, k]
        mi_k, mb_k = ink_m & vk, bg_m & vk
        if np.any(mi_k) and np.any(mb_k):
            exc_arr.append(float(pred_slab[:, :, k][mi_k].mean() - pred_slab[:, :, k][mb_k].mean()))
        else:
            exc_arr.append(float("nan"))
    fwhm_vx = _compute_normal_fwhm(offsets, np.asarray(exc_arr), d_recto)
    fwhm_um = round(fwhm_vx * voxel_size_um, 2) if fwhm_vx is not None else None

    report = AntiBleedReport(
        voxel_size_um=float(voxel_size_um),
        thin_slab_half_width_vx=int(thin_slab_half_width_vx),
        n_ink_pixels=int(m_ink.sum()),
        n_bg_pixels=int(m_bg.sum()),
        d_recto=int(d_recto),
        neighbor_offsets=nbr_centers,
        recto_slab_auc=_round_finite(r_auc, 4),
        recto_slab_ap=_round_finite(r_ap, 4),
        nbr_neg_bleed_auc=_round_finite(nbr_neg_auc, 4),
        nbr_pos_bleed_auc=_round_finite(nbr_pos_auc, 4),
        worst_neighbor_bleed_auc=_round_finite(worst_nbr, 4),
        bleed_leakage_index=_round_finite(leak_idx, 4),
        sheet_specificity_auc=_round_finite(spec_auc, 4),
        air_gap_spill_ratio=_round_finite(air_spill, 4),
        normal_fwhm_um=fwhm_um,
        adaptive_air_gap_spill_ratio=_round_finite(adap_air_spill, 4),
        air_ray_coverage_frac=_round_finite(air_cov, 4),
        local_d_gap_std_vx=_round_finite(dgap_std, 4),
    )
    return report, geom


def evaluate_unsupervised_3d_localization(
    pred_vol_zyx: np.ndarray,
    ct_vol_zyx: np.ndarray,
    *,
    voxel_size_um: float = 8.640,
    hessian_sigma_vx: float = 1.6,
) -> UnsupervisedLocalizationReport:
    """Label-free, mesh-free 3D wrap localization via 3D Hessian planar sheetness (usable on reserved scrolls)."""
    pred = np.asarray(pred_vol_zyx, dtype=np.float32)
    ct = np.asarray(ct_vol_zyx, dtype=np.float32)
    if ct.ndim != 3 or pred.shape != ct.shape:
        raise ValueError("pred_vol_zyx and ct_vol_zyx must share a 3D shape")

    # 3D Gaussian second derivatives -> symmetric Hessian eigenvalue planar sheetness.
    hz = ndi.gaussian_filter(ct, sigma=hessian_sigma_vx, order=(2, 0, 0))
    hy = ndi.gaussian_filter(ct, sigma=hessian_sigma_vx, order=(0, 2, 0))
    hx = ndi.gaussian_filter(ct, sigma=hessian_sigma_vx, order=(0, 0, 2))
    hzy = ndi.gaussian_filter(ct, sigma=hessian_sigma_vx, order=(1, 1, 0))
    hzx = ndi.gaussian_filter(ct, sigma=hessian_sigma_vx, order=(1, 0, 1))
    hyx = ndi.gaussian_filter(ct, sigma=hessian_sigma_vx, order=(0, 1, 1))

    H = np.empty(ct.shape + (3, 3), dtype=np.float32)
    H[..., 0, 0] = hz
    H[..., 1, 1] = hy
    H[..., 2, 2] = hx
    H[..., 0, 1] = H[..., 1, 0] = hzy
    H[..., 0, 2] = H[..., 2, 0] = hzx
    H[..., 1, 2] = H[..., 2, 1] = hyx

    eigvals = np.linalg.eigvalsh(H)  # sorted ascending: l0 <= l1 <= l2
    # Bright planar sheet ridges have strongly negative l0 and small |l1|, |l2|.
    l0 = eigvals[..., 0]
    neg_l0 = np.maximum(0.0, -l0)
    other = np.sqrt(eigvals[..., 1] ** 2 + eigvals[..., 2] ** 2)
    planarity = neg_l0 / (neg_l0 + other + 1e-6)
    scale_ref = float(np.percentile(neg_l0, 95)) + 1e-6
    sheetness = np.clip((neg_l0 / scale_ref) * planarity, 0.0, 1.0)

    # Bimodal air vs papyrus split via midpoint of p15 and p85 CT intensities.
    p15, p85 = np.percentile(ct, [15.0, 85.0])
    tau = 0.5 * (float(p15) + float(p85))
    papyrus = ct >= tau
    air = ~papyrus

    mean_pap = float(pred[papyrus].mean()) if np.any(papyrus) else 0.0
    mean_air = float(pred[air].mean()) if np.any(air) else 0.0
    bg_floor = float(np.percentile(pred, 10))
    excess = np.maximum(0.0, pred - bg_floor)
    tot_excess = float(excess.sum())
    sheet_energy = float(excess[papyrus].sum() / max(tot_excess, 1e-8))

    top5_thr = float(np.percentile(pred, 95))
    top5 = pred >= top5_thr
    ridge_mask = sheetness >= float(np.percentile(sheetness, 70))
    ridge_conc = float((top5 & ridge_mask).sum() / max(int(top5.sum()), 1))
    mean_exc_pap = float(excess[papyrus].mean()) if np.any(papyrus) else 0.0
    mean_exc_air = float(excess[air].mean()) if np.any(air) else 0.0
    air_spill = float(mean_exc_air / max(mean_exc_pap, 1e-6))

    return UnsupervisedLocalizationReport(
        voxel_size_um=float(voxel_size_um),
        hessian_sigma_vx=float(hessian_sigma_vx),
        sheet_energy_concentration=round(sheet_energy, 4),
        sheet_ridge_concentration=round(ridge_conc, 4),
        air_gap_spill_ratio=round(air_spill, 4),
        mean_pred_on_papyrus=round(mean_pap, 4),
        mean_pred_in_air_gap=round(mean_air, 4),
        papyrus_voxel_fraction=round(float(papyrus.mean()), 4),
    )
