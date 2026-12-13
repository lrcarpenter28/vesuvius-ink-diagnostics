"""Audit real Hugging Face `scrollprize/datasets/ink` masks and build zero-leakage embargo splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from huggingface_hub import HfFileSystem

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from vesuvius_lab.embargo import (
    audit_sliding_window_leakage,
    check_upstream_bitwise_invert_bug,
    generate_embargoed_split,
)

CACHE_DIR = REPO_ROOT / "data" / "ink_masks"
OUT_SPLITS_DIR = REPO_ROOT / "data" / "embargoed_splits"
REPORT_DIR = REPO_ROOT / "reports" / "phase1a_radiometry_and_embargo"
FIGURES_DIR = REPORT_DIR / "figures"


def _download_if_missing(fs: HfFileSystem, remote_path: str, local_path: Path) -> Path:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if not local_path.exists():
        data = fs.cat_file(remote_path)
        local_path.write_bytes(data)
    return local_path


def _downsample_rgb_overlay(
    sup: np.ndarray,
    ink: np.ndarray,
    val: np.ndarray,
    *,
    embargo: np.ndarray | None = None,
    hardneg: np.ndarray | None = None,
    max_dim: int = 1200,
) -> np.ndarray:
    h, w = sup.shape
    step = max(1, int(np.ceil(max(h, w) / max_dim)))
    s = (sup[::step, ::step] > 0)
    k = (ink[::step, ::step] > 0)
    v = (val[::step, ::step] > 0)
    rgb = np.zeros((s.shape[0], s.shape[1], 3), dtype=np.float32)
    # Dark slate background
    rgb[:, :] = [0.08, 0.09, 0.11]
    # Train supervision = muted teal/green
    rgb[s] = [0.18, 0.52, 0.44]
    if embargo is not None:
        e = embargo[::step, ::step] > 0
        rgb[e] = [0.95, 0.72, 0.18]  # Amber dead-zone embargo moat
    if hardneg is not None:
        hn = hardneg[::step, ::step] > 0
        rgb[hn] = [0.58, 0.35, 0.85]  # Purple hard-negative ink-free papyrus
    # Validation region = crisp cyan/blue
    rgb[v] = [0.16, 0.56, 0.92]
    # Ink strokes = bright crimson
    rgb[k] = [0.98, 0.18, 0.25]
    return rgb


def _save_w016_figure(
    sup_raw: np.ndarray,
    ink_raw: np.ndarray,
    val_raw: np.ndarray,
    embargo_result: dict[str, Any],
    leak_before: dict[str, Any],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), dpi=160)
    fig.patch.set_facecolor("#111318")

    img_before = _downsample_rgb_overlay(sup_raw, ink_raw, val_raw)
    img_after = _downsample_rgb_overlay(
        embargo_result["train_supervision_mask"],
        ink_raw,
        embargo_result["validation_mask"],
        embargo=embargo_result["embargo_deadzone_mask"],
        hardneg=embargo_result["hard_negative_mask"],
    )

    axes[0].imshow(img_before)
    axes[0].set_title(
        f"Stock 0139/w016 v2 Masks (128x128 overlap=0.25)\n"
        f"Identical Train+Val BBoxes: {leak_before['identical_bbox_count']} | "
        f"Val CT Voxel Leak: {leak_before['val_ct_voxel_leak_fraction'] * 100:.1f}%",
        color="white",
        fontsize=10.5,
    )
    axes[0].axis("off")

    post = embargo_result["metrics"]["post_embargo_leakage_audit"]
    axes[1].imshow(img_after)
    axes[1].set_title(
        f"Embargoed 0139/w016 (moat={embargo_result['metrics']['embargo_px']} px, "
        f"0 split components)\n"
        f"Overlapping Val Patches: {post['overlapping_val_patches']} | "
        f"Val CT Voxel Leak: {post['val_ct_voxel_leak_fraction'] * 100:.1f}%",
        color="white",
        fontsize=10.5,
    )
    axes[1].axis("off")

    fig.suptitle(
        "Teal: Train Supervision | Blue: Held-Out Val | Amber: Spatial Embargo Moat | Purple: Hard-Neg Papyrus | Red: Ink",
        color="#d8dee9",
        fontsize=9.5,
        y=0.03,
    )
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _save_w00_figure(
    ink_raw: np.ndarray,
    embargo_result: dict[str, Any],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(10.5, 6.2), dpi=160)
    fig.patch.set_facecolor("#111318")
    img = _downsample_rgb_overlay(
        embargo_result["train_supervision_mask"],
        ink_raw,
        embargo_result["validation_mask"],
        embargo=embargo_result["embargo_deadzone_mask"],
        hardneg=embargo_result["hard_negative_mask"],
    )
    m = embargo_result["metrics"]
    post = m["post_embargo_leakage_audit"]
    ax.imshow(img)
    ax.set_title(
        f"PHercParis4 / w00_20231016151002 Zero-Leakage Split (patch=256x256, moat={m['embargo_px']} px)\n"
        f"Val Ink: {m['val_ink_fraction'] * 100:.1f}% ({m['val_ink_components']} whole components, 0 split) | "
        f"Hard-Neg Side: {m['hard_negative']['side_px']} px | Val CT Leak: {post['val_ct_voxel_leak_fraction'] * 100:.1f}%",
        color="white",
        fontsize=10.5,
    )
    ax.axis("off")
    fig.suptitle(
        "Teal: Train Supervision | Blue: Held-Out Val | Amber: 512 px Embargo Moat | Purple: Hard-Neg Blank Papyrus | Red: Ink",
        color="#d8dee9",
        fontsize=9.5,
        y=0.03,
    )
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _write_lzw_tif(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.asarray(arr, dtype=np.uint8), compression="lzw")


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()

    # 1. Repro proof of upstream bitwise-invert bug (`patch_finding_default.py:128` & `patch_finding_subtiling.py:162`).
    bug_proof = {
        "uint8_255_vs_uint8_1_pure_val_patch": check_upstream_bitwise_invert_bug(
            np.full((16, 16), 255, dtype=np.uint8),
            np.full((16, 16), 1, dtype=np.uint8),
        ),
        "float32_1p0_vs_float32_1p0_pure_val_patch": check_upstream_bitwise_invert_bug(
            np.ones((16, 16), dtype=np.float32),
            np.ones((16, 16), dtype=np.float32),
        ),
        "uint8_255_vs_uint8_255_pure_val_patch": check_upstream_bitwise_invert_bug(
            np.full((16, 16), 255, dtype=np.uint8),
            np.full((16, 16), 255, dtype=np.uint8),
        ),
    }

    # 2. Download & audit real 0139/w016_2025010815 v2 masks + check additional 0139 segments for validation masks.
    w016_remote = "buckets/scrollprize/datasets/ink/0139/w016_2025010815"
    w016_local = CACHE_DIR / "0139" / "w016_2025010815"
    w016_sup = tifffile.imread(
        _download_if_missing(
            fs, f"{w016_remote}/w016_2025010815_supervision_mask_v2.tif", w016_local / "supervision_v2.tif"
        )
    )
    w016_val = tifffile.imread(
        _download_if_missing(
            fs, f"{w016_remote}/w016_2025010815_validation_mask_v2.tif", w016_local / "validation_v2.tif"
        )
    )
    w016_ink = tifffile.imread(
        _download_if_missing(
            fs, f"{w016_remote}/w016_2025010815_inklabels_v2.tif", w016_local / "inklabels_v2.tif"
        )
    )
    _download_if_missing(fs, f"{w016_remote}/meta.json", w016_local / "meta.json")

    w016_audit_128 = audit_sliding_window_leakage(
        w016_sup, w016_ink, w016_val, patch_yx=(128, 128), overlap=0.25, min_labeled_coverage=0.0
    )
    w016_audit_256 = audit_sliding_window_leakage(
        w016_sup, w016_ink, w016_val, patch_yx=(256, 256), overlap=0.5, min_labeled_coverage=0.05
    )

    # Check if real w016 masks also fail when validation mask is encoded as binary 0/1 uint8.
    w016_val_bin01 = (w016_val > 0).astype(np.uint8)
    w016_audit_128_bin01_bug = audit_sliding_window_leakage(
        w016_sup,
        w016_ink,
        w016_val_bin01,
        patch_yx=(128, 128),
        overlap=0.25,
        min_labeled_coverage=0.0,
        use_upstream_bitwise=True,
    )

    # Check additional 0139 segments for existing validation masks.
    print("[audit] Auditing extra 0139 segments with validation masks...", flush=True)
    extra_0139_audits: dict[str, Any] = {}
    for seg_name in ("w017_2025010815", "w028_20260115221", "w029_202601261946"):
        seg_remote = f"buckets/scrollprize/datasets/ink/0139/{seg_name}"
        try:
            entries = [p.split("/")[-1] for p in fs.ls(seg_remote, detail=False)]
        except Exception:
            continue
        val_tifs = sorted([e for e in entries if "validation_mask" in e and e.endswith(".tif")])
        sup_tifs = sorted([e for e in entries if "supervision_mask" in e and e.endswith(".tif")])
        ink_tifs = sorted([e for e in entries if "inklabels" in e and e.endswith(".tif")])
        if val_tifs and sup_tifs and ink_tifs:
            seg_local = CACHE_DIR / "0139" / seg_name
            s_arr = tifffile.imread(_download_if_missing(fs, f"{seg_remote}/{sup_tifs[-1]}", seg_local / sup_tifs[-1]))
            v_arr = tifffile.imread(_download_if_missing(fs, f"{seg_remote}/{val_tifs[-1]}", seg_local / val_tifs[-1]))
            i_arr = tifffile.imread(_download_if_missing(fs, f"{seg_remote}/{ink_tifs[-1]}", seg_local / ink_tifs[-1]))
            extra_0139_audits[seg_name] = {
                "files": {"sup": sup_tifs[-1], "val": val_tifs[-1], "ink": ink_tifs[-1]},
                "shape_yx": list(s_arr.shape),
                "aligned21_128_overlap025": audit_sliding_window_leakage(
                    s_arr, i_arr, v_arr, patch_yx=(128, 128), overlap=0.25, min_labeled_coverage=0.0
                ),
            }
            print(f"[audit] {seg_name}: {extra_0139_audits[seg_name]['aligned21_128_overlap025']['val_ct_voxel_leak_fraction']*100:.2f}% val CT leak", flush=True)
            del s_arr, v_arr, i_arr

    # 3. Build zero-leakage embargoed splits for 0139/w016 (128x128 & 256x256) and phercparis4/w00 (256x256).
    print("[split] Generating 0139/w016 embargoed split (128x128, moat=256)...", flush=True)
    w016_embargo_128 = generate_embargoed_split(
        w016_sup,
        w016_ink,
        patch_yx=(128, 128),
        embargo_px=256,
        target_val_ink_fraction=0.18,
        hardneg_min_side=512,
        overlap=0.25,
        min_labeled_coverage=0.0,
        seed=42,
    )
    w016_out = OUT_SPLITS_DIR / "0139_w016_2025010815"
    _write_lzw_tif(w016_out / "w016_2025010815_supervision_mask_embargo256.tif", w016_embargo_128["train_supervision_mask"])
    _write_lzw_tif(w016_out / "w016_2025010815_validation_mask_embargo256.tif", w016_embargo_128["validation_mask"])
    _write_lzw_tif(w016_out / "w016_2025010815_hardneg_mask_embargo256.tif", w016_embargo_128["hard_negative_mask"])
    _save_w016_figure(
        w016_sup,
        w016_ink,
        w016_val,
        w016_embargo_128,
        w016_audit_128,
        FIGURES_DIR / "w016_leakage_before_after.png",
    )
    w016_embargo_128_metrics = w016_embargo_128["metrics"]
    del w016_embargo_128

    print("[split] Generating 0139/w016 embargoed split (256x256, moat=512)...", flush=True)
    w016_embargo_256 = generate_embargoed_split(
        w016_sup,
        w016_ink,
        patch_yx=(256, 256),
        embargo_px=512,
        target_val_ink_fraction=0.18,
        hardneg_min_side=512,
        overlap=0.5,
        min_labeled_coverage=0.05,
        seed=42,
    )
    _write_lzw_tif(w016_out / "w016_2025010815_supervision_mask_embargo512.tif", w016_embargo_256["train_supervision_mask"])
    _write_lzw_tif(w016_out / "w016_2025010815_validation_mask_embargo512.tif", w016_embargo_256["validation_mask"])
    w016_embargo_256_metrics = w016_embargo_256["metrics"]
    w016_meta_summary = {
        "shape_yx": list(w016_sup.shape),
        "sup_dtype": str(w016_sup.dtype),
        "sup_unique": [int(x) for x in np.unique(w016_sup)],
        "val_dtype": str(w016_val.dtype),
        "val_unique": [int(x) for x in np.unique(w016_val)],
        "ink_unique": [int(x) for x in np.unique(w016_ink)],
    }
    del w016_embargo_256, w016_sup, w016_val, w016_ink, w016_val_bin01

    # Tutorial 5 segment: phercparis4/w00_20231016151002 (has zero validation mask upstream!)
    print("[split] Downloading & generating phercparis4/w00 embargoed split (256x256, moat=512)...", flush=True)
    w00_remote = "buckets/scrollprize/datasets/ink/phercparis4/w00_20231016151002"
    w00_local = CACHE_DIR / "phercparis4" / "w00_20231016151002"
    w00_sup = tifffile.imread(
        _download_if_missing(
            fs, f"{w00_remote}/w00_20231016151002_supervision_mask.tif", w00_local / "supervision.tif"
        )
    )
    w00_ink = tifffile.imread(
        _download_if_missing(
            fs, f"{w00_remote}/w00_20231016151002_inklabels.tif", w00_local / "inklabels.tif"
        )
    )
    _download_if_missing(fs, f"{w00_remote}/meta.json", w00_local / "meta.json")

    w00_embargo_256 = generate_embargoed_split(
        w00_sup,
        w00_ink,
        patch_yx=(256, 256),
        embargo_px=512,
        target_val_ink_fraction=0.18,
        hardneg_min_side=512,
        overlap=0.5,
        min_labeled_coverage=0.05,
        seed=42,
    )
    w00_out = OUT_SPLITS_DIR / "phercparis4_w00_20231016151002"
    _write_lzw_tif(w00_out / "w00_20231016151002_supervision_mask_embargo512.tif", w00_embargo_256["train_supervision_mask"])
    _write_lzw_tif(w00_out / "w00_20231016151002_validation_mask_embargo512.tif", w00_embargo_256["validation_mask"])
    _write_lzw_tif(w00_out / "w00_20231016151002_hardneg_mask_embargo512.tif", w00_embargo_256["hard_negative_mask"])
    _save_w00_figure(w00_ink, w00_embargo_256, FIGURES_DIR / "w00_embargo_split.png")

    report = {
        "upstream_bitwise_invert_bug_proof": bug_proof,
        "real_w016_2025010815": {
            **w016_meta_summary,
            "stock_v2_aligned21_128_overlap025": w016_audit_128,
            "stock_v2_tutorial5_256_overlap05": w016_audit_256,
            "stock_v2_if_val_binary01_upstream_bug": w016_audit_128_bin01_bug,
            "embargo_128_moat256": w016_embargo_128_metrics,
            "embargo_256_moat512": w016_embargo_256_metrics,
        },
        "extra_0139_segments_with_val_mask": extra_0139_audits,
        "real_phercparis4_w00_20231016151002": {
            "shape_yx": list(w00_sup.shape),
            "sup_unique": [int(x) for x in np.unique(w00_sup)],
            "ink_unique": [int(x) for x in np.unique(w00_ink)],
            "upstream_has_validation_mask": False,
            "embargo_256_moat512": w00_embargo_256["metrics"],
        },
    }

    out_json = REPORT_DIR / "leakage_audit.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
