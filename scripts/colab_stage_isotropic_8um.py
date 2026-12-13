"""Zero-429 physically scale-matched isotropic (~7.91-9.60 um) multi-scroll segment harvester.

Fixes the 4x physical voxel-size mismatch uncovered in Phase 1B:
  - `phercparis4 / w00_20231016151002` (7.91 um native) -> `volume_scale: 0` (7.91 um isotropic;
    selects a deterministic 4,096 x 4,096 ink-dense Level-0 ROI with 256 px embargo moat +
    256x256 hard-negative block, downloading only ~450 MB of Level-0 chunks + Level-4)
  - `0139 / w016_2025010815` & `w029_202601261946` (2.4 um native) -> `volume_scale: 2` (9.60 um isotropic)
  - `814 / 814_46527_2um_try2` (2.0 um native, unseen scroll) -> `volume_scale: 2` (8.00 um isotropic)

All 3 scrolls align to 7.91-9.60 um isotropic voxels (1.01x-1.21x physical parity in Z, Y, X).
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

for candidate_src in (Path("/content/p1c/src"), Path("/content/p1b/src"), Path(__file__).resolve().parent.parent / "src"):
    if candidate_src.exists() and str(candidate_src) not in sys.path:
        sys.path.insert(0, str(candidate_src))

from vesuvius_lab.embargo import _chebyshev_dilate, _find_hard_negative_block, generate_embargoed_split

HF_RESOLVE_BASE = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink"
DATA_ROOT = Path(os.environ.get("P1C_DATA_ROOT", "/content/ink-dataset-iso8um"))
EVAL_MASKS_DIR = Path(os.environ.get("P1C_EVAL_MASKS_DIR", "/content/eval_masks_iso8um"))

ISOTROPIC_SEGMENTS: list[dict[str, Any]] = [
    {
        "scroll": "phercparis4",
        "name": "w00_20231016151002",
        "split": "train",
        "target_scale": 0,
        "effective_um": 7.91,
        "roi_side": 4096,
        "ink_tif": "w00_20231016151002_inklabels.tif",
        "sup_tif": "w00_20231016151002_supervision_mask.tif",
        "val_tif": None,
        "mode": "generate_embargo_roi_l0",
    },
    {
        "scroll": "0139",
        "name": "w016_2025010815",
        "split": "train",
        "target_scale": 2,
        "effective_um": 9.60,
        "roi_side": None,
        "ink_tif": "w016_2025010815_inklabels_v2.tif",
        "sup_tif": "w016_2025010815_supervision_mask_v2.tif",
        "val_tif": None,
        "mode": "generate_embargo",
    },
    {
        "scroll": "0139",
        "name": "w029_202601261946",
        "split": "train",
        "target_scale": 2,
        "effective_um": 9.60,
        "roi_side": None,
        "ink_tif": "w029_202601261946_inklabels_v2.tif",
        "sup_tif": "w029_202601261946_supervision_mask_v2.tif",
        "val_tif": "w029_202601261946_validation_mask_v2.tif",
        "mode": "embargo_existing_val",
    },
    {
        "scroll": "814",
        "name": "814_46527_2um_try2",
        "split": "validation",
        "target_scale": 2,
        "effective_um": 8.00,
        "roi_side": None,
        "ink_tif": "814_46527_2um_try2_inklabels.tif",
        "sup_tif": "814_46527_2um_try2_supervision_mask.tif",
        "val_tif": None,
        "mode": "whole_scroll_validation",
    },
]


def select_dense_l0_roi(
    sup_2d: np.ndarray,
    ink_2d: np.ndarray,
    *,
    roi_side: int = 4096,
    grid_step: int = 128,
) -> tuple[int, int, int, int]:
    """Select a chunk-aligned `[y0, x0, y1, x1]` Level-0 ROI maximizing supervised ink density
    while retaining >= 35% ink-free supervised papyrus for a guaranteed hard-negative block.

    Uses a coarse `grid_step`-binned 2D integral image so 32k x 51k masks solve in <0.5s.
    """
    h, w = int(sup_2d.shape[0]), int(sup_2d.shape[1])
    side = min(int(roi_side), h, w)
    step = int(grid_step)
    gh, gw = h // step, w // step
    win_cells = max(1, side // step)

    # Reshape into exact (gh, step, gw, step) blocks and count supervised & ink pixels per 128x128 chunk.
    sup_b = (np.asarray(sup_2d[: gh * step, : gw * step]) > 0).reshape(gh, step, gw, step)
    ink_b = (np.asarray(ink_2d[: gh * step, : gw * step]) > 0).reshape(gh, step, gw, step)
    sup_grid = sup_b.sum(axis=(1, 3), dtype=np.int64)
    ink_grid = (sup_b & ink_b).sum(axis=(1, 3), dtype=np.int64)

    def _window_sum(grid: np.ndarray, k: int) -> np.ndarray:
        cs = np.zeros((grid.shape[0] + 1, grid.shape[1] + 1), dtype=np.int64)
        cs[1:, 1:] = np.cumsum(np.cumsum(grid, axis=0), axis=1)
        return cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]

    sup_win = _window_sum(sup_grid, win_cells)
    ink_win = _window_sum(ink_grid, win_cells)
    non_ink_win = sup_win - ink_win

    # Prefer windows with both rich ink AND substantial ink-free papyrus (>= 35% of supervised area).
    eligible = (sup_win > 0) & (non_ink_win >= 0.35 * sup_win) & (ink_win >= 0.08 * sup_win)
    score = np.where(eligible, ink_win, -1)
    if int(score.max()) <= 0:
        score = ink_win
    by, bx = np.unravel_index(int(np.argmax(score)), score.shape)
    y0, x0 = int(by) * step, int(bx) * step
    y1, x1 = min(h, y0 + side), min(w, x0 + side)
    return y0, x0, y1, x1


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


def _downsample_to_scale(mask_2d: np.ndarray, scale: int, target_hw: tuple[int, int]) -> np.ndarray:
    arr = mask_2d
    for _ in range(int(scale)):
        arr = arr[::2, ::2]
    th, tw = int(target_hw[0]), int(target_hw[1])
    out = np.zeros((th, tw), dtype=np.uint8)
    ch, cw = min(th, arr.shape[0]), min(tw, arr.shape[1])
    out[:ch, :cw] = (arr[:ch, :cw] > 0).astype(np.uint8) * 255
    return out


def _write_label_zarr_at_scale(
    output_path: Path,
    mask_2d: np.ndarray,
    *,
    scale: int,
    full_hw: tuple[int, int] | None = None,
    roi_yxyx: tuple[int, int, int, int] | None = None,
) -> None:
    """Write a native `vc_reader` Zarr-v2 label group at `scale` (mid-plane Z=32).

    When `roi_yxyx` is provided, writes only the occupied ROI bands onto the full `(65, H, W)`
    canvas with `skip_empty=True`, keeping disk footprint and RAM tiny even for 32k x 51k L0 grids.
    """
    from vc_reader.reader import create_group, ome_multiscales

    h_full, w_full = full_hw if full_hw is not None else (int(mask_2d.shape[0]), int(mask_2d.shape[1]))
    multiscales = ome_multiscales(
        name=output_path.stem, levels=5, factors=(1, 2, 2), reduction="nearest"
    )
    group = create_group(
        output_path, attrs={"multiscales": [multiscales]}, overwrite=True, auth=None
    )
    arr = group.create_array(
        str(int(scale)),
        shape=(65, h_full, w_full),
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
    mask_u8 = np.ascontiguousarray(mask_2d, dtype=np.uint8)

    if roi_yxyx is not None:
        ry0, rx0, ry1, rx1 = roi_yxyx
        for dy in range(0, ry1 - ry0, 1024):
            y0 = ry0 + dy
            y1 = min(ry1, y0 + 1024)
            band = np.zeros((65, y1 - y0, rx1 - rx0), dtype=np.uint8)
            band[32] = mask_u8[dy : dy + (y1 - y0), :]
            arr[:, y0:y1, rx0:rx1] = band
    else:
        for y0 in range(0, h_full, 1024):
            y1 = min(h_full, y0 + 1024)
            band = np.zeros((65, y1 - y0, w_full), dtype=np.uint8)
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
    scale = int(spec["target_scale"])
    seg_url = f"{HF_RESOLVE_BASE}/{scroll}/{name}"
    seg_dir = DATA_ROOT / scroll / name
    zarr_dir = seg_dir / f"{name}.zarr"
    tif_cache = seg_dir / "_raw_tifs"
    tif_cache.mkdir(parents=True, exist_ok=True)
    zarr_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[stage-iso] === {scroll}/{name} (scale={scale}, ~{spec['effective_um']:.2f} um isotropic, mode={spec['mode']}) ===",
        flush=True,
    )

    for rel in (".zgroup", ".zattrs", f"{scale}/.zarray", "4/.zarray"):
        raw = _download_bytes(session, f"{seg_url}/{name}.zarr/{rel}", allow_404=(rel == ".zattrs"))
        if raw is not None:
            out_p = zarr_dir / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(raw)

    s_meta = json.loads((zarr_dir / str(scale) / ".zarray").read_text(encoding="utf-8"))
    l4_meta = json.loads((zarr_dir / "4" / ".zarray").read_text(encoding="utf-8"))
    s_shape = tuple(int(v) for v in s_meta["shape"])
    s_chunks = tuple(int(v) for v in s_meta["chunks"])
    l4_shape = tuple(int(v) for v in l4_meta["shape"])
    l4_chunks = tuple(int(v) for v in l4_meta["chunks"])
    s_sep = str(s_meta.get("dimension_separator", "."))
    l4_sep = str(l4_meta.get("dimension_separator", "."))

    tif_names = [spec["ink_tif"], spec["sup_tif"]]
    if spec["val_tif"]:
        tif_names.append(spec["val_tif"])
    for fname in tif_names:
        out_f = tif_cache / fname
        if not out_f.exists():
            out_f.write_bytes(_download_bytes(session, f"{seg_url}/{fname}"))

    ink_raw = _read_2d_tif(tif_cache / spec["ink_tif"])
    sup_raw = _read_2d_tif(tif_cache / spec["sup_tif"])

    roi_yxyx: tuple[int, int, int, int] | None = None
    if spec["mode"] == "generate_embargo_roi_l0":
        ry0, rx0, ry1, rx1 = select_dense_l0_roi(sup_raw, ink_raw, roi_side=int(spec["roi_side"]))
        roi_yxyx = (ry0, rx0, ry1, rx1)
        sup_roi = ((sup_raw[ry0:ry1, rx0:rx1] > 0).astype(np.uint8)) * 255
        ink_roi = ((ink_raw[ry0:ry1, rx0:rx1] > 0).astype(np.uint8)) * 255
        res = generate_embargoed_split(
            sup_roi,
            ink_roi,
            patch_yx=(128, 128),
            embargo_px=256,
            target_val_ink_fraction=0.20,
            hardneg_min_side=256,
            overlap=0.5,
            min_labeled_coverage=0.02,
            seed=42,
        )
        train_sup_s = res["train_supervision_mask"]
        val_s = res["validation_mask"]
        hardneg_s = res["hard_negative_mask"]
        ink_s = ink_roi
        split_info = {"roi_yxyx": list(roi_yxyx), **res["metrics"]}
    else:
        ink_s = _downsample_to_scale(ink_raw, scale, (s_shape[1], s_shape[2]))
        sup_s = _downsample_to_scale(sup_raw, scale, (s_shape[1], s_shape[2]))
        if spec["mode"] == "generate_embargo":
            res = generate_embargoed_split(
                sup_s,
                ink_s,
                patch_yx=(128, 128),
                embargo_px=256,
                target_val_ink_fraction=0.20,
                hardneg_min_side=160,
                overlap=0.5,
                min_labeled_coverage=0.02,
                seed=42,
            )
            train_sup_s = res["train_supervision_mask"]
            val_s = res["validation_mask"]
            hardneg_s = res["hard_negative_mask"]
            split_info = res["metrics"]
        elif spec["mode"] == "embargo_existing_val":
            val_s = _downsample_to_scale(_read_2d_tif(tif_cache / spec["val_tif"]), scale, (s_shape[1], s_shape[2]))
            val_moat = _chebyshev_dilate(val_s > 0, 256)
            ink_cush = _chebyshev_dilate(ink_s > 0, 8)
            eligible_hn = (sup_s > 0) & ~val_moat & ~ink_cush
            hn_bool, hn_info = _find_hard_negative_block(eligible_hn, min_side=160, cell_size=32)
            full_moat = _chebyshev_dilate((val_s > 0) | hn_bool, 256)
            train_sup_s = (((sup_s > 0) & ~full_moat).astype(np.uint8)) * 255
            hardneg_s = (hn_bool.astype(np.uint8)) * 255
            split_info = {
                "mode": "embargo_existing_val",
                "embargo_px": 256,
                "train_supervised_px": int(np.sum(train_sup_s > 0)),
                "val_supervised_px": int(np.sum(val_s > 0)),
                "hard_negative": hn_info,
            }
        else:
            train_sup_s = sup_s.copy()
            val_s = sup_s.copy()
            hardneg_s = np.zeros_like(sup_s)
            split_info = {
                "mode": "whole_scroll_validation",
                "val_supervised_px": int(np.sum(val_s > 0)),
                "val_ink_px": int(np.sum((ink_s > 0) & (val_s > 0))),
            }

    EVAL_MASKS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        EVAL_MASKS_DIR / f"{scroll}__{name}.npz",
        target_scale=np.int32(scale),
        effective_um=np.float32(spec["effective_um"]),
        roi_yxyx=np.array(roi_yxyx if roi_yxyx is not None else [0, 0, s_shape[1], s_shape[2]], dtype=np.int32),
        sup_train=train_sup_s,
        val=val_s,
        hardneg=hardneg_s,
        ink=ink_s,
    )

    _write_label_zarr_at_scale(
        seg_dir / f"{name}_inklabels.zarr",
        ink_s,
        scale=scale,
        full_hw=(s_shape[1], s_shape[2]),
        roi_yxyx=roi_yxyx,
    )
    _write_label_zarr_at_scale(
        seg_dir / f"{name}_supervision_mask.zarr",
        train_sup_s,
        scale=scale,
        full_hw=(s_shape[1], s_shape[2]),
        roi_yxyx=roi_yxyx,
    )

    # 1. Harvest ALL Level-4 chunks for global scroll radiometric anchors.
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

    # 2. Harvest ONLY occupied target-scale chunks overlapping (train | val | hardneg) + 128 px halo.
    active_local = _chebyshev_dilate((train_sup_s > 0) | (val_s > 0) | (hardneg_s > 0), 128)
    oy0, ox0 = (roi_yxyx[0], roi_yxyx[1]) if roi_yxyx is not None else (0, 0)
    cz_count = (s_shape[0] + s_chunks[0] - 1) // s_chunks[0]
    cy_count = (s_shape[1] + s_chunks[1] - 1) // s_chunks[1]
    cx_count = (s_shape[2] + s_chunks[2] - 1) // s_chunks[2]
    mid_z = s_shape[0] // 2
    z_lo, z_hi = max(0, mid_z - 8), min(s_shape[0], mid_z + 9)
    z_chunk_ids = sorted(set(range(z_lo // s_chunks[0], (z_hi - 1) // s_chunks[0] + 1)))

    cy_lo = max(0, oy0 // s_chunks[1])
    cy_hi = min(cy_count, (oy0 + active_local.shape[0] + s_chunks[1] - 1) // s_chunks[1])
    cx_lo = max(0, ox0 // s_chunks[2])
    cx_hi = min(cx_count, (ox0 + active_local.shape[1] + s_chunks[2] - 1) // s_chunks[2])

    s_keys: list[str] = []
    for cy in range(cy_lo, cy_hi):
        y0 = max(0, cy * s_chunks[1] - oy0)
        y1 = min(active_local.shape[0], (cy + 1) * s_chunks[1] - oy0)
        if y1 <= y0 or not np.any(active_local[y0:y1, :]):
            continue
        row_slice = active_local[y0:y1, :]
        for cx in range(cx_lo, cx_hi):
            x0 = max(0, cx * s_chunks[2] - ox0)
            x1 = min(active_local.shape[1], (cx + 1) * s_chunks[2] - ox0)
            if x1 > x0 and np.any(row_slice[:, x0:x1]):
                for cz in z_chunk_ids:
                    if cz < cz_count:
                        s_keys.append(s_sep.join((str(cz), str(cy), str(cx))))

    n_s, b_s = _download_chunk_batch(session, f"{seg_url}/{name}.zarr/{scale}", zarr_dir / str(scale), s_keys)
    print(
        f"[stage-iso] {scroll}/{name}: L4={n_l4} ({b_l4/1e6:.1f} MB), "
        f"L{scale}={n_s}/{len(s_keys)} ({b_s/1e6:.1f} MB)",
        flush=True,
    )
    if n_s == 0 or n_l4 == 0:
        raise RuntimeError(f"Harvested empty chunks for {scroll}/{name}: n_s={n_s}, n_l4={n_l4}")

    return {
        "scroll": scroll,
        "segment": name,
        "target_scale": scale,
        "effective_um": spec["effective_um"],
        "target_shape": list(s_shape),
        "l4_shape": list(l4_shape),
        "l4_chunks_downloaded": n_l4,
        "l4_mb": round(b_l4 / 1e6, 2),
        "target_chunks_requested": len(s_keys),
        "target_chunks_downloaded": n_s,
        "target_mb": round(b_s / 1e6, 2),
        "split_info": split_info,
    }


def main() -> int:
    session = _make_session()
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for spec in ISOTROPIC_SEGMENTS:
        summary.append(stage_segment(session, spec))
    elapsed = round(time.perf_counter() - t0, 1)
    total_mb = round(sum(s["target_mb"] + s["l4_mb"] for s in summary), 2)
    out = {"elapsed_sec": elapsed, "total_mb": total_mb, "segments": summary}
    Path("/content/runs").mkdir(parents=True, exist_ok=True)
    Path("/content/runs/staging_iso8um_manifest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[stage-iso] Complete: {total_mb} MB in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
