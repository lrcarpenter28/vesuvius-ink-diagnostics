"""Leakage-free spatial embargo split generation and upstream patch-finder auditing."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage


def check_upstream_bitwise_invert_bug(
    supervision_patch: np.ndarray,
    validation_patch: np.ndarray,
) -> dict[str, Any]:
    """Compare upstream `supervision & ~validation` against boolean-safe masking.

    Upstream `vesuvius.ink_detection.data.patch_finding_default:128` and
    `patch_finding_subtiling:162` compute:
        np.any(np.asarray(supervision_patch) & ~np.asarray(validation_patch))
    which fails when masks are float32 (TypeError) or have mismatched nonzero
    integer encodings such as uint8 255 vs uint8 1 (255 & ~1 == 254 != 0).
    """
    sup = np.asarray(supervision_patch)
    val = np.asarray(validation_patch)
    fixed_result = bool(np.any((sup > 0) & ~(val > 0)))

    upstream_result: bool | None = None
    upstream_error: str | None = None
    try:
        upstream_result = bool(np.any(sup & ~val))
    except TypeError as exc:
        upstream_error = f"{type(exc).__name__}: {exc}"

    return {
        "supervision_dtype": str(sup.dtype),
        "validation_dtype": str(val.dtype),
        "upstream_result": upstream_result,
        "upstream_error": upstream_error,
        "fixed_result": fixed_result,
        "disagrees": upstream_error is not None or (upstream_result != fixed_result),
    }


def _labeled_patch_coverage(label_patch: np.ndarray) -> float:
    """Match `patch_finding_default.labeled_patch_coverage`."""
    if label_patch.size == 0:
        return 0.0
    ys, xs = np.nonzero(label_patch)
    if ys.size == 0:
        return 0.0
    area = (int(ys.max()) - int(ys.min()) + 1) * (int(xs.max()) - int(xs.min()) + 1)
    return float(area) / float(label_patch.size)


def _bbox_union_mask(
    shape: tuple[int, int], bboxes: list[tuple[int, int, int, int]]
) -> np.ndarray:
    """Exact 2D union mask of `(y0, x0, y1, x1)` boxes in O(H*W) via 2D difference array."""
    h, w = shape
    if not bboxes:
        return np.zeros((h, w), dtype=bool)
    diff = np.zeros((h + 1, w + 1), dtype=np.int32)
    for y0, x0, y1, x1 in bboxes:
        yy0 = max(0, min(h, y0))
        xx0 = max(0, min(w, x0))
        yy1 = max(0, min(h, y1))
        xx1 = max(0, min(w, x1))
        if yy1 <= yy0 or xx1 <= xx0:
            continue
        diff[yy0, xx0] += 1
        diff[yy1, xx0] -= 1
        diff[yy0, xx1] -= 1
        diff[yy1, xx1] += 1
    counts = np.cumsum(np.cumsum(diff, axis=0), axis=1)
    return counts[:h, :w] > 0


def _block_any(mask: np.ndarray, stride: int) -> np.ndarray:
    """Downsample a 2D bool mask to `(ceil(H/stride), ceil(W/stride))` cell occupancy."""
    h, w = mask.shape
    gh = (h + stride - 1) // stride
    gw = (w + stride - 1) // stride
    pad_h = gh * stride - h
    pad_w = gw * stride - w
    if pad_h or pad_w:
        padded = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
    else:
        padded = mask
    return padded.reshape(gh, stride, gw, stride).any(axis=(1, 3))


def _window_any_from_cells(cell_mask: np.ndarray, win_h: int, win_w: int) -> np.ndarray:
    """For each cell `(r, c)`, True iff any cell in `[r:r+win_h, c:c+win_w]` is True."""
    gh, gw = cell_mask.shape
    cs = np.zeros((gh + 1, gw + 1), dtype=np.int32)
    cs[1:, 1:] = np.cumsum(np.cumsum(cell_mask.astype(np.int32), axis=0), axis=1)
    r0 = np.arange(gh)
    c0 = np.arange(gw)
    r1 = np.minimum(gh, r0 + win_h)
    c1 = np.minimum(gw, c0 + win_w)
    sums = cs[np.ix_(r1, c1)] - cs[np.ix_(r0, c1)] - cs[np.ix_(r1, c0)] + cs[np.ix_(r0, c0)]
    return sums > 0


def audit_sliding_window_leakage(
    supervision_mask: np.ndarray,
    inklabels: np.ndarray,
    validation_mask: np.ndarray,
    *,
    patch_yx: tuple[int, int] = (256, 256),
    overlap: float = 0.5,
    min_labeled_coverage: float = 0.05,
    use_upstream_bitwise: bool = False,
) -> dict[str, Any]:
    """Measure exact sliding-window CT receptive-field leakage under upstream patch discovery."""
    sup = np.asarray(supervision_mask)
    ink = np.asarray(inklabels)
    val = np.asarray(validation_mask)
    if not (sup.shape == ink.shape == val.shape) or sup.ndim != 2:
        raise ValueError(
            f"Masks must be 2D with matching shapes, got {sup.shape}, {ink.shape}, {val.shape}"
        )

    h, w = sup.shape
    ph, pw = int(patch_yx[0]), int(patch_yx[1])
    stride = max(1, int(round(ph * float(overlap))))

    sup_bool = sup > 0
    val_bool = val > 0
    support = sup_bool | val_bool
    if not np.any(support):
        return {
            "patch_yx": [ph, pw],
            "overlap": float(overlap),
            "stride": stride,
            "min_labeled_coverage": float(min_labeled_coverage),
            "num_train_patches": 0,
            "num_val_patches": 0,
            "identical_bbox_count": 0,
            "overlapping_val_patches": 0,
            "overlapping_val_patch_fraction": 0.0,
            "val_union_ct_pixels": 0,
            "leaked_ct_pixels": 0,
            "val_ct_voxel_leak_fraction": 0.0,
            "sup_val_pixel_overlap": 0,
        }

    # Fast exact grid-aligned path when patch dimensions are exact multiples of stride.
    if ph % stride == 0 and pw % stride == 0:
        win_h, win_w = ph // stride, pw // stride
        occ_cells = _block_any(support, stride)
        sup_cells = _block_any(sup_bool, stride)
        val_cells = _block_any(val_bool, stride)
        if use_upstream_bitwise:
            pure_train_mask = (sup & ~val) > 0
        else:
            pure_train_mask = sup_bool & ~val_bool
        pure_train_cells = _block_any(pure_train_mask, stride)
        ink_cells = _block_any(ink > 0, stride)

        win_has_sup = _window_any_from_cells(sup_cells, win_h, win_w) & occ_cells
        win_has_val = _window_any_from_cells(val_cells, win_h, win_w) & occ_cells
        win_has_pure_train = _window_any_from_cells(pure_train_cells, win_h, win_w) & occ_cells
        win_has_ink = _window_any_from_cells(ink_cells, win_h, win_w) & occ_cells

        win_train_cand = np.where(win_has_sup & win_has_val, win_has_pure_train, win_has_sup)
        if min_labeled_coverage <= 0.0:
            win_train = win_train_cand
        else:
            win_train = np.zeros_like(win_train_cand)
            cand_rc = np.argwhere(win_train_cand & win_has_ink)
            for r, c in cand_rc.tolist():
                y0, x0 = r * stride, c * stride
                y1, x1 = min(h, y0 + ph), min(w, x0 + pw)
                if _labeled_patch_coverage(ink[y0:y1, x0:x1]) >= min_labeled_coverage:
                    win_train[r, c] = True

        num_train = int(np.sum(win_train))
        num_val = int(np.sum(win_has_val))
        identical_count = int(np.sum(win_train & win_has_val))

        # Exact cell-level CT union masks (each cell represents a stride x stride CT tile; clip edge weights).
        gh, gw = occ_cells.shape
        train_diff = np.zeros((gh + 1, gw + 1), dtype=np.int32)
        val_diff = np.zeros((gh + 1, gw + 1), dtype=np.int32)
        for grid_flag, diff in ((win_train, train_diff), (win_has_val, val_diff)):
            rc = np.argwhere(grid_flag)
            if rc.size:
                r0 = rc[:, 0]
                c0 = rc[:, 1]
                r1 = np.minimum(gh, r0 + win_h)
                c1 = np.minimum(gw, c0 + win_w)
                np.add.at(diff, (r0, c0), 1)
                np.add.at(diff, (r1, c0), -1)
                np.add.at(diff, (r0, c1), -1)
                np.add.at(diff, (r1, c1), 1)

        train_cell_union = np.cumsum(np.cumsum(train_diff, axis=0), axis=1)[:gh, :gw] > 0
        val_cell_union = np.cumsum(np.cumsum(val_diff, axis=0), axis=1)[:gh, :gw] > 0

        # A validation window at (r, c) overlaps training CT voxels iff any cell in [r:r+win_h, c:c+win_w] is in train_cell_union.
        val_touches_train = _window_any_from_cells(train_cell_union, win_h, win_w) & win_has_val
        overlapping_val = int(np.sum(val_touches_train))

        row_heights = np.full(gh, stride, dtype=np.int64)
        row_heights[-1] = h - (gh - 1) * stride
        col_widths = np.full(gw, stride, dtype=np.int64)
        col_widths[-1] = w - (gw - 1) * stride
        cell_areas = np.outer(row_heights, col_widths)

        val_union_pixels = int(np.sum(cell_areas[val_cell_union]))
        leaked_pixels = int(np.sum(cell_areas[train_cell_union & val_cell_union]))
        leak_frac = float(leaked_pixels / val_union_pixels) if val_union_pixels > 0 else 0.0
        val_patch_leak_frac = float(overlapping_val / num_val) if num_val > 0 else 0.0

        return {
            "patch_yx": [ph, pw],
            "overlap": float(overlap),
            "stride": stride,
            "min_labeled_coverage": float(min_labeled_coverage),
            "num_train_patches": num_train,
            "num_val_patches": num_val,
            "identical_bbox_count": identical_count,
            "overlapping_val_patches": overlapping_val,
            "overlapping_val_patch_fraction": round(val_patch_leak_frac, 6),
            "val_union_ct_pixels": val_union_pixels,
            "leaked_ct_pixels": leaked_pixels,
            "val_ct_voxel_leak_fraction": round(leak_frac, 6),
            "sup_val_pixel_overlap": int(np.sum(sup_bool & val_bool)),
        }

    ys, xs = np.nonzero(support)
    occupied = np.zeros((h // stride + 1, w // stride + 1), dtype=bool)
    occupied[ys // stride, xs // stride] = True
    corners = np.argwhere(occupied) * stride

    train_bboxes: list[tuple[int, int, int, int]] = []
    val_bboxes: list[tuple[int, int, int, int]] = []
    train_set: set[tuple[int, int, int, int]] = set()

    for y0_raw, x0_raw in corners.tolist():
        y0, x0 = int(y0_raw), int(x0_raw)
        y1, x1 = min(h, y0 + ph), min(w, x0 + pw)
        sup_patch = sup[y0:y1, x0:x1]
        val_patch = val[y0:y1, x0:x1]
        has_train = bool(sup_patch.size and np.any(sup_patch > 0))
        has_val = bool(val_patch.size and np.any(val_patch > 0))
        if has_train and has_val:
            if use_upstream_bitwise:
                has_train = bool(np.any(sup_patch & ~val_patch))
            else:
                has_train = bool(np.any((sup_patch > 0) & ~(val_patch > 0)))

        bbox = (y0, x0, y1, x1)
        if has_val:
            val_bboxes.append(bbox)
        if has_train:
            ink_patch = ink[y0:y1, x0:x1]
            if _labeled_patch_coverage(ink_patch) >= min_labeled_coverage:
                train_bboxes.append(bbox)
                train_set.add(bbox)

    identical_count = sum(1 for b in val_bboxes if b in train_set)
    train_union = _bbox_union_mask((h, w), train_bboxes)
    val_union = _bbox_union_mask((h, w), val_bboxes)

    overlapping_val = 0
    for y0, x0, y1, x1 in val_bboxes:
        if np.any(train_union[y0:y1, x0:x1]):
            overlapping_val += 1

    val_union_pixels = int(np.sum(val_union))
    leaked_pixels = int(np.sum(train_union & val_union))
    leak_frac = float(leaked_pixels / val_union_pixels) if val_union_pixels > 0 else 0.0
    val_patch_leak_frac = (
        float(overlapping_val / len(val_bboxes)) if val_bboxes else 0.0
    )

    return {
        "patch_yx": [ph, pw],
        "overlap": float(overlap),
        "stride": stride,
        "min_labeled_coverage": float(min_labeled_coverage),
        "num_train_patches": len(train_bboxes),
        "num_val_patches": len(val_bboxes),
        "identical_bbox_count": identical_count,
        "overlapping_val_patches": overlapping_val,
        "overlapping_val_patch_fraction": round(val_patch_leak_frac, 6),
        "val_union_ct_pixels": val_union_pixels,
        "leaked_ct_pixels": leaked_pixels,
        "val_ct_voxel_leak_fraction": round(leak_frac, 6),
        "sup_val_pixel_overlap": int(np.sum(sup_bool & val_bool)),
    }


def _dilate_1d_axis0(mask: np.ndarray, radius: int, chunk_cols: int = 2048) -> np.ndarray:
    h, w = mask.shape
    out = np.empty((h, w), dtype=bool)
    idx = np.arange(h)
    hi = np.minimum(h, idx + radius + 1)
    lo = np.maximum(0, idx - radius)
    for x0 in range(0, w, chunk_cols):
        x1 = min(w, x0 + chunk_cols)
        cs = np.zeros((h + 1, x1 - x0), dtype=np.int32)
        np.cumsum(mask[:, x0:x1], axis=0, out=cs[1:])
        out[:, x0:x1] = (cs[hi] - cs[lo]) > 0
    return out


def _dilate_1d_axis1(mask: np.ndarray, radius: int, chunk_rows: int = 2048) -> np.ndarray:
    h, w = mask.shape
    out = np.empty((h, w), dtype=bool)
    idx = np.arange(w)
    hi = np.minimum(w, idx + radius + 1)
    lo = np.maximum(0, idx - radius)
    for y0 in range(0, h, chunk_rows):
        y1 = min(h, y0 + chunk_rows)
        cs = np.zeros((y1 - y0, w + 1), dtype=np.int32)
        np.cumsum(mask[y0:y1, :], axis=1, out=cs[:, 1:])
        out[y0:y1, :] = (cs[:, hi] - cs[:, lo]) > 0
    return out


def _chebyshev_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Exact O(H*W) L_inf (square) dilation of radius `radius` via separable 1D prefix sums."""
    b = np.asarray(mask, dtype=bool)
    if radius <= 0 or not np.any(b):
        return b.copy()
    tmp = _dilate_1d_axis0(b, int(radius))
    return _dilate_1d_axis1(tmp, int(radius))


def _find_hard_negative_block(
    eligible_zero_ink: np.ndarray,
    *,
    min_side: int = 512,
    cell_size: int = 64,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Locate the largest square ink-free supervised papyrus region via coarse-grid DP."""
    h, w = eligible_zero_ink.shape
    step = max(1, min(int(cell_size), max(1, min(h, w) // 8)))
    gh, gw = h // step, w // step
    if gh == 0 or gw == 0:
        return np.zeros((h, w), dtype=bool), {"found": False, "side_px": 0}

    trimmed = eligible_zero_ink[: gh * step, : gw * step]
    # A coarse cell is valid only if 100% of its pixels are eligible zero-ink supervised papyrus.
    grid = trimmed.reshape(gh, step, gw, step).all(axis=(1, 3))

    dp = np.zeros((gh, gw), dtype=np.int32)
    best_side = 0
    best_br = (0, 0)
    for r in range(gh):
        for c in range(gw):
            if grid[r, c]:
                if r == 0 or c == 0:
                    dp[r, c] = 1
                else:
                    dp[r, c] = 1 + min(dp[r - 1, c], dp[r, c - 1], dp[r - 1, c - 1])
                if dp[r, c] > best_side:
                    best_side = int(dp[r, c])
                    best_br = (r, c)

    if best_side == 0:
        return np.zeros((h, w), dtype=bool), {"found": False, "side_px": 0}

    target_cells = max(1, min(best_side, int(np.ceil(min_side / step))))
    # Prefer a square of size at least min_side (capped at 2 * min_side so we don't starve training).
    cap_cells = max(target_cells, int(np.ceil((2 * min_side) / step)))
    chosen_cells = min(best_side, cap_cells)
    br_r, br_c = best_br
    y0 = (br_r - chosen_cells + 1) * step
    x0 = (br_c - chosen_cells + 1) * step
    y1 = (br_r + 1) * step
    x1 = (br_c + 1) * step

    hardneg = np.zeros((h, w), dtype=bool)
    hardneg[y0:y1, x0:x1] = True
    return hardneg, {
        "found": True,
        "bbox_yxyx": [int(y0), int(x0), int(y1), int(x1)],
        "side_px": int(y1 - y0),
        "meets_min_side": int(y1 - y0) >= int(min_side),
        "pixels": int(np.sum(hardneg)),
    }


def generate_embargoed_split(
    supervision_mask: np.ndarray,
    inklabels: np.ndarray,
    *,
    patch_yx: tuple[int, int] = (256, 256),
    embargo_px: int | None = None,
    target_val_ink_fraction: float = 0.18,
    hardneg_min_side: int = 512,
    overlap: float = 0.5,
    min_labeled_coverage: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a component-preserving, zero-voxel-leakage embargoed split + hard-negative mask.

    To guarantee zero shared raw CT input pixels between ANY training patch and ANY
    validation patch under sliding-window patch discovery (`patch_finding_default.py`),
    the Chebyshev (L_inf) moat width defaults to `2 * max(patch_yx)`.
    """
    sup_bool_full = np.asarray(supervision_mask) > 0
    ink_bool_full = (np.asarray(inklabels) > 0) & sup_bool_full
    if sup_bool_full.shape != ink_bool_full.shape or sup_bool_full.ndim != 2:
        raise ValueError("supervision_mask and inklabels must be 2D arrays of matching shape")

    full_h, full_w = sup_bool_full.shape
    ph, pw = int(patch_yx[0]), int(patch_yx[1])
    moat = int(2 * max(ph, pw)) if embargo_px is None else int(embargo_px)

    # Crop internal component/dilation math to the tight bounding box of `supervision_mask > 0`
    # (Herculaneum segment canvases are often 80-95% empty zero padding).
    sup_row_any = np.any(sup_bool_full, axis=1)
    sup_col_any = np.any(sup_bool_full, axis=0)
    if not np.any(sup_row_any):
        raise ValueError("No supervised pixels found to split")
    r_idx = np.flatnonzero(sup_row_any)
    c_idx = np.flatnonzero(sup_col_any)
    by0, by1 = int(r_idx[0]), int(r_idx[-1]) + 1
    bx0, bx1 = int(c_idx[0]), int(c_idx[-1]) + 1

    sup_bool = sup_bool_full[by0:by1, bx0:bx1]
    ink_bool = ink_bool_full[by0:by1, bx0:bx1]
    total_ink = int(np.sum(ink_bool))
    if total_ink == 0:
        raise ValueError("No supervised ink pixels found to split")

    # Label 8-connected ink components so no letter/stroke component is ever cut across a boundary.
    structure8 = np.ones((3, 3), dtype=np.int8)
    comp_map, num_comps = ndimage.label(ink_bool, structure=structure8)
    slices = ndimage.find_objects(comp_map)

    # Order components along the longest supervised spatial axis (contiguous strip holdout
    # minimizes embargo perimeter area compared to checkerboard tiles).
    span_y = by1 - by0
    span_x = bx1 - bx0
    split_axis = 0 if span_y >= span_x else 1

    # Fast vectorized component areas via np.bincount instead of Python sum per slice!
    areas = np.bincount(comp_map.ravel(), minlength=num_comps + 1)
    comp_records: list[tuple[float, int, int, tuple[slice, slice]]] = []
    for cid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        area = int(areas[cid])
        if area == 0:
            continue
        center = 0.5 * (sl[split_axis].start + sl[split_axis].stop)
        comp_records.append((center, cid, area, sl))

    comp_records.sort(key=lambda item: item[0])

    # Select a contiguous block at one end of the dominant axis totaling ~target_val_ink_fraction.
    rng = np.random.default_rng(seed)
    from_high_end = bool(rng.integers(0, 2) == 1)
    ordered = list(reversed(comp_records)) if from_high_end else comp_records

    target_ink_px = max(1, int(round(total_ink * float(target_val_ink_fraction))))
    val_cids: set[int] = set()
    acc_ink = 0
    for _, cid, area, _ in ordered:
        val_cids.add(cid)
        acc_ink += area
        if acc_ink >= target_ink_px:
            break

    # Vectorized boolean LUT for selected validation components (instant even with 50k components).
    val_lut = np.zeros(num_comps + 1, dtype=bool)
    if val_cids:
        val_lut[list(val_cids)] = True
    val_ink_mask = val_lut[comp_map]

    # Expand validation mask into supervised non-ink papyrus context around selected components
    # without swallowing any non-validation ink component.
    context_pad = max(32, min(ph // 2, 128))
    val_candidate = _chebyshev_dilate(val_ink_mask, context_pad) & sup_bool
    other_ink_mask = ink_bool & ~val_ink_mask
    val_mask_bool = val_candidate & ~_chebyshev_dilate(other_ink_mask, 4)
    val_mask_bool |= val_ink_mask

    # Compute embargo moat around validation mask first, then locate a hard-negative ink-free block.
    val_moat = _chebyshev_dilate(val_mask_bool, moat)
    ink_cushion = _chebyshev_dilate(ink_bool, 16)
    eligible_hardneg = sup_bool & ~val_moat & ~ink_cushion
    hardneg_bool, hardneg_info = _find_hard_negative_block(
        eligible_hardneg, min_side=hardneg_min_side
    )
    if hardneg_info.get("found") and "bbox_yxyx" in hardneg_info:
        hy0, hx0, hy1, hx1 = hardneg_info["bbox_yxyx"]
        hardneg_info["bbox_yxyx"] = [hy0 + by0, hx0 + bx0, hy1 + by0, hx1 + bx0]

    # Full holdout embargo: dilate union of validation mask and hard-negative block by `moat`.
    full_holdout_bool = val_mask_bool | hardneg_bool
    full_moat = _chebyshev_dilate(full_holdout_bool, moat)
    train_sup_bool = sup_bool & ~full_moat
    embargo_zone_bool = sup_bool & full_moat & ~full_holdout_bool

    # Verify zero split ink components between train_sup_bool and val_mask_bool.
    train_cids = set(np.unique(comp_map[train_sup_bool & ink_bool]).tolist()) - {0}
    actual_val_cids = set(np.unique(comp_map[val_mask_bool & ink_bool]).tolist()) - {0}
    split_components = sorted(train_cids & actual_val_cids)
    assert not split_components, f"Split ink components detected: {split_components[:10]}"
    assert not np.any(train_sup_bool & val_mask_bool)
    assert not np.any(train_sup_bool & hardneg_bool)
    assert not np.any(val_mask_bool & hardneg_bool)

    train_u8 = np.zeros((full_h, full_w), dtype=np.uint8)
    val_u8 = np.zeros((full_h, full_w), dtype=np.uint8)
    hardneg_u8 = np.zeros((full_h, full_w), dtype=np.uint8)
    embargo_u8 = np.zeros((full_h, full_w), dtype=np.uint8)
    train_u8[by0:by1, bx0:bx1] = train_sup_bool.astype(np.uint8) * 255
    val_u8[by0:by1, bx0:bx1] = val_mask_bool.astype(np.uint8) * 255
    hardneg_u8[by0:by1, bx0:bx1] = hardneg_bool.astype(np.uint8) * 255
    embargo_u8[by0:by1, bx0:bx1] = embargo_zone_bool.astype(np.uint8) * 255

    # Run sliding-window audit against the generated train + val masks to mathematically verify 0 leakage!
    audit = audit_sliding_window_leakage(
        train_u8,
        inklabels,
        val_u8,
        patch_yx=(ph, pw),
        overlap=overlap,
        min_labeled_coverage=min_labeled_coverage,
        use_upstream_bitwise=False,
    )
    if moat >= 2 * max(ph, pw):
        assert audit["val_ct_voxel_leak_fraction"] == 0.0, (
            f"Expected 0.0 CT voxel leak with moat={moat}, got {audit}"
        )
        assert audit["overlapping_val_patches"] == 0

    return {
        "train_supervision_mask": train_u8,
        "validation_mask": val_u8,
        "hard_negative_mask": hardneg_u8,
        "embargo_deadzone_mask": embargo_u8,
        "metrics": {
            "shape_yx": [int(full_h), int(full_w)],
            "active_bbox_yxyx": [by0, bx0, by1, bx1],
            "patch_yx": [ph, pw],
            "embargo_px": moat,
            "split_axis": "y" if split_axis == 0 else "x",
            "total_ink_components": int(num_comps),
            "train_ink_components": len(train_cids),
            "val_ink_components": len(actual_val_cids),
            "split_ink_components": len(split_components),
            "total_supervised_ink_px": total_ink,
            "train_ink_px": int(np.sum(train_sup_bool & ink_bool)),
            "val_ink_px": int(np.sum(val_mask_bool & ink_bool)),
            "embargo_ink_px": int(np.sum(embargo_zone_bool & ink_bool)),
            "val_ink_fraction": round(float(np.sum(val_mask_bool & ink_bool) / total_ink), 4),
            "train_supervised_px": int(np.sum(train_sup_bool)),
            "val_supervised_px": int(np.sum(val_mask_bool)),
            "embargo_deadzone_px": int(np.sum(embargo_zone_bool)),
            "hard_negative": hardneg_info,
            "post_embargo_leakage_audit": audit,
        },
    }
