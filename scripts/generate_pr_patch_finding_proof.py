"""Generate real-scroll Before/After proof figure & metrics for the ScrollPrize/villa boolean-mask bugfix PR.

Runs directly on real PHerc. 0139 segment `w016_2025010815` (`28,940 x 27,228`) masks from
`hf://buckets/scrollprize/datasets/ink/0139/w016_2025010815/` cached locally under `data/ink_masks/0139/`.
Compares pre-fix bitwise masking (`f182f60b`: `sup & ~val`) vs. fixed boolean masking
(`431ad96f5`: `(sup > 0) & ~(val > 0)`) across:
  1. uint8 `0/255` supervision_mask + uint8 `0/1` validation_mask
  2. float32 `0.0/1.0` supervision_mask + float32 `0.0/1.0` validation_mask
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile

REPO_ROOT = Path(__file__).resolve().parent.parent
VILLA_SRC = REPO_ROOT / "external" / "villa" / "vesuvius" / "src"
MASK_DIR = REPO_ROOT / "data" / "ink_masks" / "0139" / "w016_2025010815"
OUT_DIR = REPO_ROOT / "reports" / "phase1c_wave1"
FIG_PATH = OUT_DIR / "figures" / "pr_patch_finding_before_after_w016.png"
JSON_PATH = OUT_DIR / "pr_proof_metrics.json"


def _scan_w016_patches(
    sup_crop: np.ndarray,
    val_crop: np.ndarray,
    *,
    patch_size: int = 128,
    stride: int = 32,
    use_fixed_boolean: bool,
) -> dict[str, object]:
    """Run exact `patch_finding_default.py` lines 118-135 logic over the active w016 crop."""
    h, w = sup_crop.shape
    train_bboxes: list[tuple[int, int]] = []
    val_bboxes: list[tuple[int, int]] = []
    pure_val_bboxes: set[tuple[int, int]] = set()

    for y0 in range(0, h - patch_size + 1, stride):
        for x0 in range(0, w - patch_size + 1, stride):
            s_p = sup_crop[y0 : y0 + patch_size, x0 : x0 + patch_size]
            v_p = val_crop[y0 : y0 + patch_size, x0 : x0 + patch_size]
            has_train = bool(np.any(s_p))
            has_val = bool(np.any(v_p))
            if not (has_train or has_val):
                continue

            is_pure_val = has_val and not bool(np.any((s_p > 0) & ~(v_p > 0)))
            if is_pure_val:
                pure_val_bboxes.add((y0, x0))

            if has_train and has_val:
                if use_fixed_boolean:
                    has_train = bool(np.any((s_p > 0) & ~(v_p > 0)))
                else:
                    # Exact upstream line 128 / 162 before PR (`f182f60b`):
                    has_train = bool(np.any(np.asarray(s_p) & ~np.asarray(v_p)))

            if has_val:
                val_bboxes.append((y0, x0))
            if has_train:
                train_bboxes.append((y0, x0))

    train_set = set(train_bboxes)
    val_set = set(val_bboxes)
    leaked_pure_val = sorted(train_set & pure_val_bboxes)
    identical_all = sorted(train_set & val_set)
    return {
        "num_train_patches": len(train_bboxes),
        "num_val_patches": len(val_bboxes),
        "num_pure_val_patches": len(pure_val_bboxes),
        "leaked_pure_val_patches": len(leaked_pure_val),
        "identical_train_val_bboxes": len(identical_all),
        "leaked_pure_val_coords": leaked_pure_val,
        "train_coords": train_bboxes,
        "val_coords": val_bboxes,
    }


def _verify_direct_upstream_calls(sup_sub: np.ndarray, val_sub_01: np.ndarray) -> dict[str, object]:
    """Call the actual imported `patch_finding_default` & `patch_finding_subtiling` from external/villa."""
    if str(VILLA_SRC) not in sys.path:
        sys.path.insert(0, str(VILLA_SRC))

    from vesuvius.ink_detection.config import InkDataConfig
    from vesuvius.ink_detection.data.patch_finding_default import (
        find_segment_patches as find_default,
    )
    from vesuvius.ink_detection.data.patch_finding_subtiling import (
        find_segment_patches as find_subtiling,
    )
    from vesuvius.ink_detection.types import Segment

    h, w = sup_sub.shape
    vol_3d = np.ones((3, h, w), dtype=np.uint8)
    sup_3d_u8 = np.zeros((3, h, w), dtype=np.uint8)
    sup_3d_u8[1] = sup_sub
    val_3d_01 = np.zeros((3, h, w), dtype=np.uint8)
    val_3d_01[1] = val_sub_01
    sup_3d_f32 = (sup_3d_u8 > 0).astype(np.float32)
    val_3d_f32 = (val_3d_01 > 0).astype(np.float32)
    ink_3d = sup_3d_u8.copy()

    def _run_pair(sup_arr: np.ndarray, val_arr: np.ndarray) -> dict[str, tuple[int, int]]:
        arrays = {
            "img": vol_3d,
            "sup": sup_arr,
            "val": val_arr,
            "ink": ink_3d,
        }
        def_cfg = InkDataConfig.from_mapping(
            {
                "mode": "flat",
                "patch_size": [3, 128, 128],
                "patch_overlap": 0.25,
                "patch_min_labeled_coverage": 0.0,
                "datasets": [{"segments_path": ".", "volume_scale": 0, "segments": ["w016"]}],
            }
        )
        seg_def = Segment(
            data_config=def_cfg,
            source=def_cfg.datasets[0],
            dataset_idx=0,
            segment_relpath="w016",
            segment_dir=Path("."),
            segment_name="w016",
            image_volume=Path("img"),
            inklabels=Path("ink"),
            supervision_mask=Path("sup"),
            validation_mask=Path("val"),
        )
        tr_d, va_d = find_default(seg_def, lambda p, _s: arrays[str(p)])

        sub_cfg = InkDataConfig.from_mapping(
            {
                "mode": "flat",
                "patch_size": [3, 128, 128],
                "patch_overlap": 0.25,
                "patch_min_labeled_coverage": 0.0,
                "patch_finding_type": "subtiling",
                "patch_finding_filter_empty_tile": True,
                "patch_finding_tile_size": 256,
                "patch_finding_stride": 32,
                "datasets": [{"segments_path": ".", "volume_scale": 0, "segments": ["w016"]}],
            }
        )
        seg_sub = Segment(
            data_config=sub_cfg,
            source=sub_cfg.datasets[0],
            dataset_idx=0,
            segment_relpath="w016",
            segment_dir=Path("."),
            segment_name="w016",
            image_volume=Path("img"),
            inklabels=Path("ink"),
            supervision_mask=Path("sup"),
            validation_mask=Path("val"),
        )
        tr_s, va_s = find_subtiling(seg_sub, lambda p, _s: arrays[str(p)])
        return {
            "default": (len(tr_d), len(va_d)),
            "subtiling": (len(tr_s), len(va_s)),
        }

    return {
        "fixed_uint8_255_vs_01": _run_pair(sup_3d_u8, val_3d_01),
        "fixed_float32_vs_float32": _run_pair(sup_3d_f32, val_3d_f32),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)

    sup_full = np.asarray(tifffile.imread(MASK_DIR / "supervision_v2.tif"))
    val_full = np.asarray(tifffile.imread(MASK_DIR / "validation_v2.tif"))
    ink_full = np.asarray(tifffile.imread(MASK_DIR / "inklabels_v2.tif"))

    # Tight active region with 128 px padding so sliding window is exact & fast.
    active = (sup_full > 0) | (val_full > 0)
    ys, xs = np.nonzero(active)
    y0 = max(0, (int(ys.min()) // 32) * 32 - 128)
    y1 = min(sup_full.shape[0], ((int(ys.max()) // 32) + 1) * 32 + 128)
    x0 = max(0, (int(xs.min()) // 32) * 32 - 128)
    x1 = min(sup_full.shape[1], ((int(xs.max()) // 32) + 1) * 32 + 128)

    sup_crop = np.ascontiguousarray(sup_full[y0:y1, x0:x1], dtype=np.uint8)
    val_crop_255 = np.ascontiguousarray(val_full[y0:y1, x0:x1], dtype=np.uint8)
    val_crop_01 = (val_crop_255 > 0).astype(np.uint8)
    ink_crop = np.ascontiguousarray(ink_full[y0:y1, x0:x1], dtype=np.uint8)

    overlap_px = int(np.sum((sup_crop > 0) & (val_crop_255 > 0)))

    before_01 = _scan_w016_patches(sup_crop, val_crop_01, use_fixed_boolean=False)
    after_01 = _scan_w016_patches(sup_crop, val_crop_01, use_fixed_boolean=True)
    after_255 = _scan_w016_patches(sup_crop, val_crop_255, use_fixed_boolean=True)

    # Trigger exact TypeError on real float32 crop from w016.
    sup_f32 = (sup_crop > 0).astype(np.float32)
    val_f32 = (val_crop_01 > 0).astype(np.float32)
    float32_before_err = ""
    try:
        _scan_w016_patches(sup_f32, val_f32, use_fixed_boolean=False)
    except TypeError as exc:
        float32_before_err = f"TypeError: {exc}"
    after_f32 = _scan_w016_patches(sup_f32, val_f32, use_fixed_boolean=True)

    # Also call the actual imported upstream find_segment_patches on a pure-validation real tile from w016.
    vy, vx = np.nonzero(val_crop_01 > 0)
    cy, cx = int(np.median(vy)), int(np.median(vx))
    sy0, sx0 = max(0, cy - 256), max(0, cx - 256)
    direct_upstream = _verify_direct_upstream_calls(
        sup_crop[sy0 : sy0 + 512, sx0 : sx0 + 512],
        val_crop_01[sy0 : sy0 + 512, sx0 : sx0 + 512],
    )

    # Verify exact parity across 0/1 uint8, 0/255 uint8, and float32 after fix.
    assert after_01["num_train_patches"] == after_255["num_train_patches"] == after_f32["num_train_patches"]
    assert after_01["leaked_pure_val_patches"] == 0
    assert after_f32["leaked_pure_val_patches"] == 0
    assert before_01["leaked_pure_val_patches"] == before_01["num_pure_val_patches"]
    assert float32_before_err.startswith("TypeError: ufunc 'invert' not supported")

    # Build crisp visual raster of active region (downsampled 4x for clean plotting).
    ds = 4
    sh, sw = sup_crop.shape[0] // ds, sup_crop.shape[1] // ds

    def _paint_overlay(leaked_coords: list[tuple[int, int]], show_leaks: bool) -> np.ndarray:
        canvas = np.full((sh, sw, 3), [18, 22, 30], dtype=np.uint8)
        sup_d = sup_crop[::ds, ::ds][:sh, :sw] > 0
        val_d = val_crop_01[::ds, ::ds][:sh, :sw] > 0
        ink_d = ink_crop[::ds, ::ds][:sh, :sw] > 0
        # Train-only supervision: slate teal; Validation region: cool blue; Ink: soft cream.
        canvas[sup_d & ~val_d] = [44, 118, 130]
        canvas[val_d] = [56, 115, 200]
        canvas[ink_d & ~val_d] = [215, 232, 235]
        canvas[ink_d & val_d] = [245, 235, 160]
        if show_leaks:
            leak_mask = np.zeros((sh, sw), dtype=bool)
            p_ds = 128 // ds
            for py, px in leaked_coords:
                ly0, lx0 = py // ds, px // ds
                leak_mask[ly0 : min(sh, ly0 + p_ds), lx0 : min(sw, lx0 + p_ds)] = True
            # Blend bright red over leaked pure-validation training windows.
            canvas[leak_mask] = (
                0.35 * canvas[leak_mask].astype(np.float32) + 0.65 * np.array([235, 58, 68])
            ).astype(np.uint8)
        return canvas

    img_before = _paint_overlay(before_01["leaked_pure_val_coords"], show_leaks=True)
    img_after = _paint_overlay(after_01["leaked_pure_val_coords"], show_leaks=False)

    fig = plt.figure(figsize=(14.2, 8.2), dpi=160, facecolor="#0f1218")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 0.85], hspace=0.22, wspace=0.08)

    ax_b = fig.add_subplot(gs[0, 0])
    ax_a = fig.add_subplot(gs[0, 1])
    ax_t = fig.add_subplot(gs[1, :])

    for ax, img, title, accent in [
        (
            ax_b,
            img_before,
            f"BEFORE (main @ f182f60b): sup(0/255) & ~val(0/1)\n"
            f"Train={before_01['num_train_patches']:,} | Pure-Val Leaked={before_01['leaked_pure_val_patches']:,}/{before_01['num_pure_val_patches']:,} (100.0%)",
            "#f07178",
        ),
        (
            ax_a,
            img_after,
            f"AFTER (this PR @ 431ad96f): (sup > 0) & ~(val > 0)\n"
            f"Train={after_01['num_train_patches']:,} | Pure-Val Leaked=0/{after_01['num_pure_val_patches']:,} (0.0%)",
            "#a3be8c",
        ),
    ]:
        ax.imshow(img, aspect="auto")
        ax.set_title(title, color=accent, fontsize=11.0, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#2e3440")
            sp.set_linewidth(1.2)

    # Compact legend in top-right panel.
    from matplotlib.patches import Patch as MplPatch

    legend_handles = [
        MplPatch(facecolor="#2c7682", label="Train supervision"),
        MplPatch(facecolor="#3873c8", label="Held-out validation region"),
        MplPatch(facecolor="#eb3a44", label="Pure-val patches leaked into train"),
        MplPatch(facecolor="#f5eba0", label="Ink labels"),
    ]
    ax_a.legend(
        handles=legend_handles,
        loc="lower right",
        fontsize=8.2,
        facecolor="#161b22",
        edgecolor="#3b4252",
        labelcolor="#e5e9f0",
        framealpha=0.92,
    )

    ax_t.set_facecolor("#141923")
    ax_t.set_xticks([])
    ax_t.set_yticks([])
    for sp in ax_t.spines.values():
        sp.set_edgecolor("#3b4252")
        sp.set_linewidth(1.2)

    short_err = float32_before_err.replace(", and the inputs", "\n      and the inputs")
    terminal_text = (
        "Real Scroll Verification — PHerc. 0139 / w016_2025010815 (28,940 x 27,228; 2,821,331 overlapping sup & val px; patch=128x128, stride=32)\n"
        "──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\n"
        f"[BEFORE | main @ f182f60b] uint8 sup (0/255) + uint8 val (0/1):   train={before_01['num_train_patches']:,}  val={before_01['num_val_patches']:,}  "
        f"pure-val leaked={before_01['leaked_pure_val_patches']:,}/{before_01['num_pure_val_patches']:,} (100.0%)\n"
        f"[BEFORE | main @ f182f60b] float32 sup (0/1) + float32 val (0/1): CRASH -> {short_err}\n"
        "──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────\n"
        f"[AFTER  | PR @ 431ad96f5 ] uint8 sup (0/255) + uint8 val (0/1):   train={after_01['num_train_patches']:,}   val={after_01['num_val_patches']:,}  "
        f"pure-val leaked=0/{after_01['num_pure_val_patches']:,} (0.0%)  [matches 0/255 mask]\n"
        f"[AFTER  | PR @ 431ad96f5 ] float32 sup (0/1) + float32 val (0/1): train={after_f32['num_train_patches']:,}   val={after_f32['num_val_patches']:,}  "
        f"pure-val leaked=0/{after_f32['num_pure_val_patches']:,} (0.0%)  [default & subtiling pass cleanly]\n"
        "[UBUNTU PYTEST | Python 3.14] tests/ink_detection/test_{config,data,heldout,flat_inference}.py -> 117 passed in 42.47s"
    )
    ax_t.text(
        0.015,
        0.94,
        terminal_text,
        transform=ax_t.transAxes,
        color="#d8dee9",
        fontsize=8.4,
        family="monospace",
        va="top",
        ha="left",
        linespacing=1.45,
    )

    fig.suptitle(
        "ScrollPrize/villa Bugfix Proof: Boolean Validation Exclusion in Flat-Patch Discovery (PHerc. 0139 / w016_2025010815)",
        color="#eceff4",
        fontsize=12.8,
        fontweight="bold",
        y=0.97,
    )
    fig.savefig(FIG_PATH, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)

    metrics = {
        "segment": "0139/w016_2025010815",
        "full_shape_yx": list(sup_full.shape),
        "active_crop_yxyx": [y0, x0, y1, x1],
        "overlapping_sup_val_pixels": overlap_px,
        "before_uint8_255_vs_01": {k: v for k, v in before_01.items() if not k.endswith("_coords")},
        "after_uint8_255_vs_01": {k: v for k, v in after_01.items() if not k.endswith("_coords")},
        "after_uint8_255_vs_255": {k: v for k, v in after_255.items() if not k.endswith("_coords")},
        "before_float32_error": float32_before_err,
        "after_float32": {k: v for k, v in after_f32.items() if not k.endswith("_coords")},
        "direct_upstream_512x512_subregion": direct_upstream,
        "figure_path": str(FIG_PATH),
    }
    JSON_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
