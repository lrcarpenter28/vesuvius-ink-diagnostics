"""Zero-429 direct-HTTPS Level-2 + Level-4 segment harvester and embargoed label builder.

Downloads directly from Hugging Face's CDN/Xet resolver (`resolve/ink/...`) instead of
`/api/buckets/.../tree` (avoiding the 1,000 req / 5 min API quota limit), builds zero-leakage
Level-2 embargoed splits (`embargo_px=256` at Level 2 == `1,024 px` at Level 0, guaranteeing
0.00% shared CT voxels across `128x128` windows), and writes native `vc_reader` Zarr label stores.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
from scipy import ndimage

# Allow importing our bundled `vesuvius_lab` modules on Colab (`/content/p1b/src`).
for candidate_src in (Path("/content/p1b/src"), Path(__file__).resolve().parent.parent / "src"):
    if candidate_src.exists() and str(candidate_src) not in sys.path:
        sys.path.insert(0, str(candidate_src))

from vesuvius_lab.embargo import _chebyshev_dilate, _find_hard_negative_block, generate_embargoed_split

HF_RESOLVE_BASE = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink"
DATA_ROOT = Path(os.environ.get("P1B_DATA_ROOT", "/content/ink-dataset"))
EVAL_MASKS_DIR = Path(os.environ.get("P1B_EVAL_MASKS_DIR", "/content/eval_masks"))

SEGMENTS: list[dict[str, Any]] = [
    {
        "scroll": "0139",
        "name": "w016_2025010815",
        "split": "train",
        "ink_tif": "w016_2025010815_inklabels_v2.tif",
        "sup_tif": "w016_2025010815_supervision_mask_v2.tif",
        "val_tif": None,
        "mode": "generate_embargo",
    },
    {
        "scroll": "0139",
        "name": "w029_202601261946",
        "split": "train",
        "ink_tif": "w029_202601261946_inklabels_v2.tif",
        "sup_tif": "w029_202601261946_supervision_mask_v2.tif",
        "val_tif": "w029_202601261946_validation_mask_v2.tif",
        "mode": "embargo_existing_val",
    },
    {
        "scroll": "phercparis4",
        "name": "w00_20231016151002",
        "split": "train",
        "ink_tif": "w00_20231016151002_inklabels.tif",
        "sup_tif": "w00_20231016151002_supervision_mask.tif",
        "val_tif": None,
        "mode": "generate_embargo",
    },
    {
        "scroll": "814",
        "name": "814_46527_2um_try2",
        "split": "validation",
        "ink_tif": "814_46527_2um_try2_inklabels.tif",
        "sup_tif": "814_46527_2um_try2_supervision_mask.tif",
        "val_tif": None,
        "mode": "whole_scroll_validation",
    },
]


def _make_session() -> requests.Session:
    session = requests.Session()
    token = os.environ.get("HF_TOKEN")
    if token:
        session.headers["Authorization"] = f"Bearer {token}"
    adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
    session.mount("https://", adapter)
    return session


def _download_bytes(
    session: requests.Session,
    url: str,
    *,
    allow_404: bool = False,
    retries: int = 4,
) -> bytes | None:
    for attempt in range(retries):
        try:
            resp = session.get(url, timeout=60)
            if resp.status_code == 200:
                return resp.content
            if resp.status_code == 404 and allow_404:
                return None
            if resp.status_code in {429, 500, 502, 503, 504}:
                time.sleep(min(2.0 * (2**attempt), 15.0))
                continue
            resp.raise_for_status()
        except requests.RequestException:
            if attempt + 1 >= retries:
                if allow_404:
                    return None
                raise
            time.sleep(min(1.5 * (2**attempt), 10.0))
    if allow_404:
        return None
    raise RuntimeError(f"Failed downloading {url} after {retries} retries")


def _read_2d_tif(path: Path) -> np.ndarray:
    try:
        from vc_reader import images as vc_images

        arr = np.squeeze(np.asarray(vc_images.read(path, page=0)))
    except Exception:
        import tifffile

        arr = np.squeeze(np.asarray(tifffile.imread(path)))
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask at {path}, got {arr.shape}")
    return arr


def _downsample_to_level2(mask_2d: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbor 4x downsample matching `create_label_zarrs` ceil-halving pyramid."""
    l1 = mask_2d[::2, ::2]
    l2 = l1[::2, ::2]
    th, tw = int(target_hw[0]), int(target_hw[1])
    out = np.zeros((th, tw), dtype=np.uint8)
    ch = min(th, l2.shape[0])
    cw = min(tw, l2.shape[1])
    out[:ch, :cw] = (l2[:ch, :cw] > 0).astype(np.uint8) * 255
    return out


def _write_label_zarr_level2(output_path: Path, mask_l2: np.ndarray) -> None:
    """Write a native `vc_reader` Zarr-v2 label group with level '2' at mid-plane Z=32."""
    from vc_reader.reader import create_group, ome_multiscales

    h2, w2 = int(mask_l2.shape[0]), int(mask_l2.shape[1])
    multiscales = ome_multiscales(
        name=output_path.stem, levels=5, factors=(1, 2, 2), reduction="nearest"
    )
    group = create_group(
        output_path, attrs={"multiscales": [multiscales]}, overwrite=True, auth=None
    )
    arr = group.create_array(
        "2",
        shape=(65, h2, w2),
        chunks=(65, 128, 128),
        dtype=np.uint8,
        fill_value=0,
        separator="/",
        overwrite=True,
        skip_empty=True,
        cname="zstd",
        level=3,
        shuffle=2,
    )
    arr.attrs["_ARRAY_DIMENSIONS"] = ["z", "y", "x"]
    # Write row bands of 1024 px to keep peak RAM tiny even for large segments.
    mask_u8 = np.ascontiguousarray(mask_l2, dtype=np.uint8)
    for y0 in range(0, h2, 1024):
        y1 = min(h2, y0 + 1024)
        band = np.zeros((65, y1 - y0, w2), dtype=np.uint8)
        band[32] = mask_u8[y0:y1, :]
        arr[:, y0:y1, :] = band


def _download_chunk_batch(
    session: requests.Session,
    base_url: str,
    dest_dir: Path,
    chunk_keys: list[str],
    *,
    max_workers: int = 16,
) -> tuple[int, int]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    total_bytes = 0

    def fetch_one(key: str) -> int:
        out_file = dest_dir / key
        if out_file.exists():
            return out_file.stat().st_size
        data = _download_bytes(session, f"{base_url}/{key}", allow_404=True)
        if data is None:
            return 0
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(data)
        return len(data)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for nbytes in pool.map(fetch_one, chunk_keys):
            if nbytes > 0:
                downloaded += 1
                total_bytes += nbytes
    return downloaded, total_bytes


def stage_segment(session: requests.Session, spec: dict[str, Any]) -> dict[str, Any]:
    scroll = spec["scroll"]
    name = spec["name"]
    seg_url = f"{HF_RESOLVE_BASE}/{scroll}/{name}"
    seg_dir = DATA_ROOT / scroll / name
    zarr_dir = seg_dir / f"{name}.zarr"
    tif_cache = seg_dir / "_raw_tifs"
    tif_cache.mkdir(parents=True, exist_ok=True)
    zarr_dir.mkdir(parents=True, exist_ok=True)

    print(f"[stage] === {scroll}/{name} ({spec['mode']}) ===", flush=True)

    # 1. Fetch Zarr metadata files (.zgroup, .zattrs, 2/.zarray, 4/.zarray).
    for rel in (".zgroup", ".zattrs", "2/.zarray", "4/.zarray"):
        raw = _download_bytes(session, f"{seg_url}/{name}.zarr/{rel}", allow_404=(rel == ".zattrs"))
        if raw is not None:
            out_p = zarr_dir / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(raw)

    l2_meta = json.loads((zarr_dir / "2" / ".zarray").read_text(encoding="utf-8"))
    l4_meta = json.loads((zarr_dir / "4" / ".zarray").read_text(encoding="utf-8"))
    l2_shape = tuple(int(v) for v in l2_meta["shape"])
    l2_chunks = tuple(int(v) for v in l2_meta["chunks"])
    l4_shape = tuple(int(v) for v in l4_meta["shape"])
    l4_chunks = tuple(int(v) for v in l4_meta["chunks"])
    l2_sep = str(l2_meta.get("dimension_separator", "."))
    l4_sep = str(l4_meta.get("dimension_separator", "."))

    # 2. Fetch raw TIFF masks and downsample to exact Level-2 YX grid.
    tif_names = [spec["ink_tif"], spec["sup_tif"]]
    if spec["val_tif"]:
        tif_names.append(spec["val_tif"])
    for fname in tif_names:
        out_f = tif_cache / fname
        if not out_f.exists():
            out_f.write_bytes(_download_bytes(session, f"{seg_url}/{fname}"))

    ink_l2 = _downsample_to_level2(_read_2d_tif(tif_cache / spec["ink_tif"]), (l2_shape[1], l2_shape[2]))
    sup_l2 = _downsample_to_level2(_read_2d_tif(tif_cache / spec["sup_tif"]), (l2_shape[1], l2_shape[2]))

    split_info: dict[str, Any]
    if spec["mode"] == "generate_embargo":
        res = generate_embargoed_split(
            sup_l2,
            ink_l2,
            patch_yx=(128, 128),
            embargo_px=256,
            target_val_ink_fraction=0.20,
            hardneg_min_side=160,
            overlap=0.5,
            min_labeled_coverage=0.02,
            seed=42,
        )
        train_sup_l2 = res["train_supervision_mask"]
        val_l2 = res["validation_mask"]
        hardneg_l2 = res["hard_negative_mask"]
        split_info = res["metrics"]
    elif spec["mode"] == "embargo_existing_val":
        val_l2 = _downsample_to_level2(_read_2d_tif(tif_cache / spec["val_tif"]), (l2_shape[1], l2_shape[2]))
        val_moat = _chebyshev_dilate(val_l2 > 0, 256)
        ink_cush = _chebyshev_dilate(ink_l2 > 0, 8)
        eligible_hn = (sup_l2 > 0) & ~val_moat & ~ink_cush
        hn_bool, hn_info = _find_hard_negative_block(eligible_hn, min_side=160, cell_size=32)
        full_moat = _chebyshev_dilate((val_l2 > 0) | hn_bool, 256)
        train_sup_l2 = (((sup_l2 > 0) & ~full_moat).astype(np.uint8)) * 255
        hardneg_l2 = (hn_bool.astype(np.uint8)) * 255
        split_info = {
            "mode": "embargo_existing_val",
            "embargo_px_l2": 256,
            "train_supervised_px": int(np.sum(train_sup_l2 > 0)),
            "val_supervised_px": int(np.sum(val_l2 > 0)),
            "hard_negative": hn_info,
        }
    else:
        # Whole unseen scroll held out for zero-shot validation (PHerc0814).
        train_sup_l2 = sup_l2.copy()
        val_l2 = sup_l2.copy()
        hardneg_l2 = np.zeros_like(sup_l2)
        split_info = {
            "mode": "whole_scroll_validation",
            "val_supervised_px": int(np.sum(val_l2 > 0)),
            "val_ink_px": int(np.sum((ink_l2 > 0) & (val_l2 > 0))),
        }

    # 3. Save evaluation masks for multi-regime post-training evaluation.
    EVAL_MASKS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        EVAL_MASKS_DIR / f"{scroll}__{name}.npz",
        sup_train_l2=train_sup_l2,
        val_l2=val_l2,
        hardneg_l2=hardneg_l2,
        ink_l2=ink_l2,
    )

    # 4. Write native vc_reader Zarr-v2 label stores for Level 2.
    _write_label_zarr_level2(seg_dir / f"{name}_inklabels.zarr", ink_l2)
    _write_label_zarr_level2(seg_dir / f"{name}_supervision_mask.zarr", train_sup_l2)

    # 5. Harvest ALL Level-4 chunks (tiny full-segment coarse distribution for scroll_anchored!).
    n_z4 = (l4_shape[0] + l4_chunks[0] - 1) // l4_chunks[0]
    n_y4 = (l4_shape[1] + l4_chunks[1] - 1) // l4_chunks[1]
    n_x4 = (l4_shape[2] + l4_chunks[2] - 1) // l4_chunks[2]
    l4_keys = [
        l4_sep.join((str(cz), str(cy), str(cx)))
        for cz in range(n_z4)
        for cy in range(n_y4)
        for cx in range(n_x4)
    ]
    n_l4, b_l4 = _download_chunk_batch(session, f"{seg_url}/{name}.zarr/4", zarr_dir / "4", l4_keys)

    # 6. Harvest ONLY occupied Level-2 chunks overlapping (train | val | hardneg) + 128 px halo.
    active = _chebyshev_dilate((train_sup_l2 > 0) | (val_l2 > 0) | (hardneg_l2 > 0), 128)
    cz_count = (l2_shape[0] + l2_chunks[0] - 1) // l2_chunks[0]
    cy_count = (l2_shape[1] + l2_chunks[1] - 1) // l2_chunks[1]
    cx_count = (l2_shape[2] + l2_chunks[2] - 1) // l2_chunks[2]
    # Include only Z chunks intersecting the centered 17-slice window [mid-8, mid+9].
    mid_z = l2_shape[0] // 2
    z_lo, z_hi = max(0, mid_z - 8), min(l2_shape[0], mid_z + 9)
    z_chunk_ids = sorted(set(range(z_lo // l2_chunks[0], (z_hi - 1) // l2_chunks[0] + 1)))

    l2_keys: list[str] = []
    for cy in range(cy_count):
        y0, y1 = cy * l2_chunks[1], min(l2_shape[1], (cy + 1) * l2_chunks[1])
        row_slice = active[y0:y1, :]
        if not np.any(row_slice):
            continue
        for cx in range(cx_count):
            x0, x1 = cx * l2_chunks[2], min(l2_shape[2], (cx + 1) * l2_chunks[2])
            if np.any(row_slice[:, x0:x1]):
                for cz in z_chunk_ids:
                    if cz < cz_count:
                        l2_keys.append(l2_sep.join((str(cz), str(cy), str(cx))))

    n_l2, b_l2 = _download_chunk_batch(session, f"{seg_url}/{name}.zarr/2", zarr_dir / "2", l2_keys)
    print(
        f"[stage] {scroll}/{name}: L4={n_l4} chunks ({b_l4/1e6:.1f} MB), "
        f"L2={n_l2}/{len(l2_keys)} chunks ({b_l2/1e6:.1f} MB)",
        flush=True,
    )
    if n_l2 == 0 or n_l4 == 0:
        raise RuntimeError(f"Harvested empty chunks for {scroll}/{name}: n_l2={n_l2}, n_l4={n_l4}")

    return {
        "scroll": scroll,
        "segment": name,
        "l2_shape": list(l2_shape),
        "l4_shape": list(l4_shape),
        "l4_chunks_downloaded": n_l4,
        "l4_mb": round(b_l4 / 1e6, 2),
        "l2_chunks_requested": len(l2_keys),
        "l2_chunks_downloaded": n_l2,
        "l2_mb": round(b_l2 / 1e6, 2),
        "split_info": split_info,
    }


def main() -> int:
    session = _make_session()
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for spec in SEGMENTS:
        summary.append(stage_segment(session, spec))
    elapsed = round(time.perf_counter() - t0, 1)
    total_mb = round(sum(s["l2_mb"] + s["l4_mb"] for s in summary), 2)
    out = {"elapsed_sec": elapsed, "total_mb": total_mb, "segments": summary}
    Path("/content/runs").mkdir(parents=True, exist_ok=True)
    Path("/content/runs/staging_manifest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[stage] Complete: {total_mb} MB in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
