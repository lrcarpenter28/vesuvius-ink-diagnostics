"""Stage the prize-legal Phase-2 multi-scroll training corpus & zero-shot benchmarks on Colab.

Training corpus (100% prize-legal: 0 of 13 restricted GP scrolls, 0 overlap with 0841/1447/0814/0009B):
  1. Phase-1C continuity segments (`colab_stage_isotropic_8um.py`):
     - `phercparis4/w00_20231016151002` (native 7.91 um L0 embargoed 4096x4096 ROI)
     - `0139/w016_2025010815` & `0139/w029_202601261946` (pooled 9.60 um L2 embargoed)
     - `814/814_46527_2um_try2` (unseen validation scroll, pooled 8.00 um L2)
  2. Expanded `ink_9um` real-scroll segments (supervised-tile-filtered for fast staging & <15 GB disk):
     - Native 9.362 um (`113 keV`, `is_pooled_highres=False`): `0139/{w035, w040, w041, w044}`
     - Pooled 9.60 um (`78 keV`, `is_pooled_highres=True`): `phercparis4-{w01, w05}`, `pherc1667-{w023, w029}`

Held-out zero-shot benchmarks (NEVER trained on):
  1. `PHerc. 0841` (`9.366 um` native): `0841_w00`, `0841_agA`, `0841_agB` (`EconLearn/ink-heldout-0841` `UNITS.json` exact 4x4 affine)
  2. `PHerc. 1447` (`8.64 um` native): `1447_w058`, `1447_w060` (`YoussefMoNader/ink-8um-pherc1447-surfaces`)
  3. Track-A `incrop-3d-ink` (`256^3` crops, `atlas-mini-h-allowed`, `reader-v3`, `PHerc1447` & `PHerc0841` strips)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
import tifffile

S3_BASE = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
HF_BUCKET_API = "https://huggingface.co/api/buckets/scrollprize/datasets/tree"
HF_BUCKET_RESOLVE = "https://huggingface.co/buckets/scrollprize/datasets/resolve"

P2_DATA_ROOT = Path(os.environ.get("P2_DATA_ROOT", "/content/ink-dataset-p2"))
BENCH_ROOT = Path(os.environ.get("P2_BENCH_ROOT", "/content/benchmarks_p2"))
TILE_XY = 512
MAX_SUP_TILES_ALIGNED = int(os.environ.get("P2_MAX_SUP_TILES", "64"))

NATIVE9_SEGMENTS: dict[str, str] = {
    "w035": "PHerc0139/segments/20260317000000-w035_2026031718/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
    "w040": "PHerc0139/segments/20250831000000-w040_2025083102/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
    "w041": "PHerc0139/segments/20260108000000-w041_2026010816/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
    "w044": "PHerc0139/segments/20260115000000-w044_2026011522/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
}

ALIGNED21_SEGMENTS: dict[str, str] = {
    "phercparis4-w01": "PHercParis4/segments/20230702185753/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
    "phercparis4-w05": "PHercParis4/segments/20231012184424/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
    "pherc1667-w023": "PHerc1667/segments/20240304161941-w023_20240304161941_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr",
    "pherc1667-w029": "PHerc1667/segments/20251212185248-w029_20251212185248662_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr",
}

HELDOUT_0841_UNITS: dict[str, dict[str, Any]] = {
    "0841_w00": {
        "segment": "20260220213127-w00",
        "surface_volume": "PHerc0841/segments/20260220213127-w00/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr",
        "label_prefix": "PHerc0841/segments/20260220213127-w00/ink-labels/2.403um-volume-20260319124803/20260918",
        "crop_y": 1408,
        "crop_x": 1920,
        "size": 2048,
        "voxel_um": 9.366,
        "affine": [[3.90006, -0.00254, 33.87], [-0.00043, 3.90086, 24.97]],
    },
    "0841_agA": {
        "segment": "20260220214732-auto_grown_20260220144552896",
        "surface_volume": "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr",
        "label_prefix": "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/ink-labels/2.403um-volume-20260319124803/20260918",
        "crop_y": 896,
        "crop_x": 1408,
        "size": 2048,
        "voxel_um": 9.366,
        "affine": [[3.89611, -0.00252, 33.92], [-0.00043, 3.90001, 25.18]],
    },
    "0841_agB": {
        "segment": "20260221022814-auto_grown_20260220174252405",
        "surface_volume": "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr",
        "label_prefix": "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/ink-labels/2.403um-volume-20260319124803/20260918",
        "crop_y": 256,
        "crop_x": 1280,
        "size": 2048,
        "voxel_um": 9.366,
        "affine": [[3.89848, -0.00259, 34.03], [-0.00034, 3.89963, 24.46]],
    },
}


_TLS = threading.local()


def _session() -> requests.Session:
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
        sess.mount("https://", adapter)
        _TLS.session = sess
    return sess


def _reset_thread_session() -> requests.Session:
    old = getattr(_TLS, "session", None)
    if old is not None:
        try:
            old.close()
        except Exception:
            pass
    _TLS.session = None
    return _session()


def _get_bytes(sess: requests.Session | None, url: str, *, retries: int = 8, allow_404: bool = False) -> bytes | None:
    cur = _session() if sess is None else sess
    for attempt in range(retries):
        try:
            r = cur.get(url, timeout=90)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404 and allow_404:
                return None
            if r.status_code in {429, 500, 502, 503, 504}:
                time.sleep(min(1.5 * (2**attempt), 20.0) + random.uniform(0.0, 0.7))
                continue
            r.raise_for_status()
        except Exception:
            cur = _reset_thread_session()
            if attempt + 1 >= retries:
                if allow_404:
                    return None
                raise
            time.sleep(min(1.5 * (2**attempt), 20.0) + random.uniform(0.0, 0.7))
    return None


def _list_hf_bucket_files(sess: requests.Session, prefix: str) -> list[str]:
    files: list[str] = []
    cursor = None
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else None
    while True:
        url = f"{HF_BUCKET_API}/{prefix}?recursive=true"
        if cursor:
            url += f"&cursor={cursor}"
        r = sess.get(url, headers=headers, timeout=60)
        r.raise_for_status()
        payload = r.json()
        if isinstance(payload, list):
            for item in payload:
                if item.get("type", "file") == "file" and "path" in item:
                    files.append(item["path"])
            link = r.headers.get("Link", "")
            if 'rel="next"' in link and "cursor=" in link:
                cursor = link.split("cursor=")[1].split("&")[0].split(">")[0]
            else:
                break
        else:
            break
    return files


def _resolve_hf_cli() -> list[str]:
    cand = Path(sys.executable).parent / "hf"
    if cand.is_file() and os.access(cand, os.X_OK):
        return [str(cand)]
    found = shutil.which("hf")
    if found:
        return [found]
    return ["uvx", "--from", "huggingface_hub", "hf"]


def _download_hf_bucket_dir(sess: requests.Session, bucket_prefix: str, dst_dir: Path, workers: int = 6) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    hf_cmd = _resolve_hf_cli()
    src_uri = f"hf://buckets/scrollprize/datasets/{bucket_prefix.strip('/')}"
    cmd = [
        *hf_cmd,
        "buckets",
        "sync",
        src_uri,
        str(dst_dir),
        "--exclude",
        "*_validation_mask.zarr/*",
        "--exclude",
        "*/1/*",
        "--exclude",
        "*/2/*",
        "--exclude",
        "*/3/*",
        "--exclude",
        "*/4/*",
        "--exclude",
        "*/5/*",
        "--exclude",
        "*/6/*",
        "--ignore-existing",
        "--quiet",
    ]
    env = {**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            subprocess.run(cmd, check=True, env=env)
            return sum(1 for p in dst_dir.rglob("*") if p.is_file())
        except Exception as exc:
            last_exc = exc
            time.sleep(min(3.0 * (2**attempt), 15.0))
    raise RuntimeError(f"hf buckets sync failed for {src_uri}: {last_exc}") from last_exc


def _open_s3_zarr_array(s3_rel_path: str, level: str):
    from vesuvius.ink_detection.volume_io import open_volume_root

    url = f"{S3_BASE}/{s3_rel_path.strip('/')}"
    root = open_volume_root(url)
    return root[level]


def _write_vc_zarr_with_overview(
    dst_zarr: Path,
    *,
    shape_zyx: tuple[int, int, int],
    tiles: list[tuple[int, int, int, int]],
    read_tile_fn,
    workers: int = 12,
) -> dict[str, Any]:
    """Write selected tiles into a `vc_reader` Zarr-v2 group (`0` + 8x overview `3`) with `skip_empty=True`."""
    from vc_reader.reader import create_group

    partial = dst_zarr.with_name(dst_zarr.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    if dst_zarr.exists():
        shutil.rmtree(dst_zarr)

    z_len, h, w = shape_zyx
    group = create_group(partial, overwrite=True, auth=None)
    arr0 = group.create_array(
        "0",
        shape=(z_len, h, w),
        chunks=(z_len, min(128, h), min(128, w)),
        dtype=np.uint8,
        fill_value=0,
        separator="/",
        overwrite=True,
        skip_empty=True,
        cname="zstd",
        level=3,
        shuffle=2,
    )
    arr0.attrs["_ARRAY_DIMENSIONS"] = ["z", "y", "x"]

    # Coarse 8x XY overview so `volume_anchors_from_source` computes scroll anchors in <5ms.
    oh, ow = max(1, (h + 7) // 8), max(1, (w + 7) // 8)
    overview = np.zeros((z_len, oh, ow), dtype=np.uint8)

    def _fetch(tile: tuple[int, int, int, int]):
        y0, y1, x0, x1 = tile
        return tile, read_tile_fn(y0, y1, x0, x1)

    written_tiles = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for (y0, y1, x0, x1), block in pool.map(_fetch, tiles):
            block_u8 = np.ascontiguousarray(block, dtype=np.uint8)
            arr0[:, y0:y1, x0:x1] = block_u8
            sub = block_u8[:, ::8, ::8]
            oy0, ox0 = y0 // 8, x0 // 8
            oy1 = min(oh, oy0 + sub.shape[1])
            ox1 = min(ow, ox0 + sub.shape[2])
            overview[:, oy0:oy1, ox0:ox1] = sub[:, : oy1 - oy0, : ox1 - ox0]
            written_tiles += 1

    arr3 = group.create_array(
        "3",
        shape=overview.shape,
        chunks=overview.shape,
        dtype=np.uint8,
        fill_value=0,
        separator="/",
        overwrite=True,
        cname="zstd",
        level=3,
    )
    arr3.attrs["_ARRAY_DIMENSIONS"] = ["z", "y", "x"]
    arr3[:] = overview
    os.replace(partial, dst_zarr)
    return {"shape_zyx": list(shape_zyx), "written_tiles": written_tiles}


def _select_supervised_tiles(
    sup_2d: np.ndarray,
    ink_2d: np.ndarray,
    *,
    tile_xy: int = TILE_XY,
    max_tiles: int | None = None,
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """Return `(tiles_with_halo, active_tile_mask_2d)` covering supervised regions."""
    h, w = sup_2d.shape
    candidates: list[tuple[int, int, tuple[int, int, int, int]]] = []
    for y0 in range(0, h, tile_xy):
        y1 = min(h, y0 + tile_xy)
        for x0 in range(0, w, tile_xy):
            x1 = min(w, x0 + tile_xy)
            s_cnt = int(np.count_nonzero(sup_2d[y0:y1, x0:x1]))
            if s_cnt <= 0:
                continue
            i_cnt = int(np.count_nonzero((sup_2d[y0:y1, x0:x1] > 0) & (ink_2d[y0:y1, x0:x1] > 0)))
            # Rank by ink presence + supervised coverage so balanced ink & blank tiles are kept.
            score = i_cnt * 4 + s_cnt
            candidates.append((score, s_cnt, (y0, y1, x0, x1)))

    candidates.sort(key=lambda item: item[0], reverse=True)
    if max_tiles is not None and len(candidates) > max_tiles:
        selected_core = [c[2] for c in candidates[:max_tiles]]
    else:
        selected_core = [c[2] for c in candidates]

    active_mask = np.zeros((h, w), dtype=bool)
    tile_set: set[tuple[int, int, int, int]] = set()
    for y0, y1, x0, x1 in selected_core:
        active_mask[y0:y1, x0:x1] = True
        tile_set.add((y0, y1, x0, x1))

    return sorted(tile_set), active_mask


def _mask_unloaded_supervision(sup_zarr: Path, sup_2d: np.ndarray, active_mask: np.ndarray, z_len: int, mid_z: int) -> None:
    """Rewrite supervision Zarr cleanly with zeros outside staged tiles so InkDataset NEVER samples unloaded CT."""
    from vc_reader.reader import create_group, ome_multiscales

    h, w = active_mask.shape
    masked = np.where(active_mask, sup_2d, 0).astype(np.uint8, copy=False)
    partial = sup_zarr.with_name(sup_zarr.name + ".masked_partial")
    if partial.exists():
        shutil.rmtree(partial)
    multiscales = ome_multiscales(name=sup_zarr.stem, levels=1, factors=(1, 2, 2), reduction="nearest")
    grp = create_group(partial, attrs={"multiscales": [multiscales]}, overwrite=True, auth=None)
    arr = grp.create_array(
        "0",
        shape=(z_len, h, w),
        chunks=(z_len, min(128, h), min(128, w)),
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
    for y0 in range(0, h, 1024):
        y1 = min(h, y0 + 1024)
        band = np.zeros((z_len, y1 - y0, w), dtype=np.uint8)
        band[mid_z] = masked[y0:y1, :]
        arr[:, y0:y1, :] = band
    if sup_zarr.exists():
        shutil.rmtree(sup_zarr)
    os.replace(partial, sup_zarr)


def _stage_ink9um_group(
    sess: requests.Session,
    *,
    kind: str,
    hf_label_root: str,
    segments: dict[str, str],
    out_group_dir: Path,
    max_tiles: int | None,
) -> dict[str, Any]:
    from vc_reader.reader import open_group

    manifest: dict[str, Any] = {}
    for seg_name, s3_rel in segments.items():
        seg_dir = out_group_dir / seg_name
        surf_dst = seg_dir / "surface-volume.zarr"
        if (surf_dst / "3").exists() and (seg_dir / f"{seg_name}_inklabels.zarr").exists():
            print(f"[p2-stage] Reusing existing {kind}/{seg_name}", flush=True)
            manifest[seg_name] = {"reused": True}
            continue

        t0 = time.time()
        print(f"[p2-stage] Fetching labels for {kind}/{seg_name}...", flush=True)
        n_dl = _download_hf_bucket_dir(sess, f"{hf_label_root}/{seg_name}", seg_dir, workers=6)

        sup_zarr = seg_dir / f"{seg_name}_supervision_mask.zarr"
        ink_zarr = seg_dir / f"{seg_name}_inklabels.zarr"
        sup_arr = open_group(sup_zarr)["0"]
        ink_arr = open_group(ink_zarr)["0"]
        z_lbl, h_lbl, w_lbl = (int(v) for v in sup_arr.shape)
        mid_z = 14 if kind == "native9" else 10
        sup_2d = np.asarray(sup_arr[mid_z, :, :], dtype=np.uint8)
        ink_2d = np.asarray(ink_arr[mid_z, :, :], dtype=np.uint8)

        tiles, active_mask = _select_supervised_tiles(
            sup_2d, ink_2d, tile_xy=TILE_XY, max_tiles=max_tiles
        )
        if max_tiles is not None:
            _mask_unloaded_supervision(sup_zarr, sup_2d, active_mask, z_lbl, mid_z)

        if kind == "native9":
            src = _open_s3_zarr_array(s3_rel, "0")
            src_shape = tuple(int(v) for v in src.shape)
            assert src_shape[0] == z_lbl, f"Depth mismatch {src_shape} vs {z_lbl}"

            def _read_native(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
                out = np.zeros((z_lbl, y1 - y0, x1 - x0), dtype=np.uint8)
                sy1 = min(y1, src_shape[1])
                sx1 = min(x1, src_shape[2])
                if sy1 > y0 and sx1 > x0:
                    out[:, : sy1 - y0, : sx1 - x0] = np.asarray(
                        src[:, y0:sy1, x0:sx1], dtype=np.uint8
                    )
                return out

            info = _write_vc_zarr_with_overview(
                surf_dst,
                shape_zyx=(z_lbl, h_lbl, w_lbl),
                tiles=tiles,
                read_tile_fn=_read_native,
                workers=12,
            )
        else:
            src = _open_s3_zarr_array(s3_rel, "2")
            src_shape = tuple(int(v) for v in src.shape)
            z_start = math.ceil((src_shape[0] - 84) / 2)
            z_end = z_start + 84

            def _read_pooled(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
                out = np.zeros((21, y1 - y0, x1 - x0), dtype=np.uint8)
                sy1 = min(y1, src_shape[1])
                sx1 = min(x1, src_shape[2])
                if sy1 > y0 and sx1 > x0:
                    blk = np.asarray(src[z_start:z_end, y0:sy1, x0:sx1], dtype=np.float32)
                    pooled = np.rint(blk.reshape(21, 4, sy1 - y0, sx1 - x0).mean(axis=1)).astype(np.uint8)
                    out[:, : sy1 - y0, : sx1 - x0] = pooled
                return out

            info = _write_vc_zarr_with_overview(
                surf_dst,
                shape_zyx=(21, h_lbl, w_lbl),
                tiles=tiles,
                read_tile_fn=_read_pooled,
                workers=12,
            )

        elapsed = round(time.time() - t0, 1)
        info["label_files_downloaded"] = n_dl
        info["elapsed_s"] = elapsed
        manifest[seg_name] = info
        print(
            f"[p2-stage] Ready {kind}/{seg_name}: {info['shape_zyx']} "
            f"({info['written_tiles']} tiles) in {elapsed}s",
            flush=True,
        )
    return manifest


def _decode_sharded_zarr_v3_2d(sess: requests.Session, base_url: str) -> np.ndarray:
    """Decode a one-shard 2D Zarr v3 uint8 array from S3 (matches EconLearn / incrop-3d-ink)."""
    from numcodecs import Blosc

    meta = json.loads(_get_bytes(sess, f"{base_url}/0/zarr.json").decode("utf-8"))
    raw = _get_bytes(sess, f"{base_url}/0/c/0/0")
    ch_y, ch_x = (int(v) for v in meta["chunk_grid"]["configuration"]["chunk_shape"])
    a, b = ch_y // 512, ch_x // 512
    index = np.frombuffer(raw[-(a * b * 16 + 4) : -4], "<u8").reshape(a, b, 2)
    fill = int(meta.get("fill_value", 0))
    out = np.full((a * 512, b * 512), fill, dtype=np.uint8)
    codec = Blosc()
    for i in range(a):
        for j in range(b):
            start, size = int(index[i, j, 0]), int(index[i, j, 1])
            if start != (1 << 64) - 1:
                tile = np.frombuffer(codec.decode(raw[start : start + size]), dtype=np.uint8)
                out[i * 512 : i * 512 + 512, j * 512 : j * 512 + 512] = tile.reshape(512, 512)
    return out[: int(meta["shape"][0]), : int(meta["shape"][1])]


def _stage_heldout_0841(sess: requests.Session) -> dict[str, Any]:
    out_dir = BENCH_ROOT / "0841"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for unit_name, spec in HELDOUT_0841_UNITS.items():
        unit_dir = out_dir / unit_name
        npz_path = unit_dir / "labels.npz"
        vol_path = unit_dir / "stack_u8.npy"
        if npz_path.is_file() and vol_path.is_file():
            d = np.load(npz_path)
            summary[unit_name] = {
                "reused": True,
                "ink_px": int(d["pos"].sum()),
                "blank_px": int(d["neg"].sum()),
            }
            continue

        t0 = time.time()
        unit_dir.mkdir(parents=True, exist_ok=True)
        cy, cx, sz = int(spec["crop_y"]), int(spec["crop_x"]), int(spec["size"])
        src = _open_s3_zarr_array(spec["surface_volume"], "0")
        stack = np.asarray(src[:, cy : cy + sz, cx : cx + sz], dtype=np.uint8)
        np.save(vol_path, stack)

        # Exact EconLearn UNITS.json 4x4 sub-sampled affine onto 2.403 um human labels.
        ink_hi = _decode_sharded_zarr_v3_2d(sess, f"{S3_BASE}/{spec['label_prefix']}/inklabels.zarr")
        sup_hi = _decode_sharded_zarr_v3_2d(sess, f"{S3_BASE}/{spec['label_prefix']}/supervision.zarr")
        aff = spec["affine"]
        a00, a01, a02 = float(aff[0][0]), float(aff[0][1]), float(aff[0][2])
        a10, a11, a12 = float(aff[1][0]), float(aff[1][1]), float(aff[1][2])
        lh, lw = ink_hi.shape

        ys = (np.arange(sz, dtype=np.float64) + cy)[:, None]
        xs = (np.arange(sz, dtype=np.float64) + cx)[None, :]
        ink_votes = np.zeros((sz, sz), dtype=np.uint8)
        blank_votes = np.zeros((sz, sz), dtype=np.uint8)
        offsets = (0.125, 0.375, 0.625, 0.875)
        for dy in offsets:
            for dx in offsets:
                yy = ys + dy
                xx = xs + dx
                ry = np.rint(a00 * yy + a01 * xx + a02).astype(np.int64)
                rx = np.rint(a10 * yy + a11 * xx + a12).astype(np.int64)
                inb = (ry >= 0) & (ry < lh) & (rx >= 0) & (rx < lw)
                ry_c = np.clip(ry, 0, lh - 1)
                rx_c = np.clip(rx, 0, lw - 1)
                s_ok = inb & (sup_hi[ry_c, rx_c] > 0)
                i_ok = s_ok & (ink_hi[ry_c, rx_c] > 127)
                ink_votes += i_ok.astype(np.uint8)
                blank_votes += (s_ok & (~i_ok)).astype(np.uint8)

        pos = ink_votes >= 8
        neg = blank_votes > 8
        np.savez_compressed(npz_path, pos=pos, neg=neg, voxel_um=np.float32(spec["voxel_um"]))
        summary[unit_name] = {
            "shape": list(stack.shape),
            "ink_px": int(pos.sum()),
            "blank_px": int(neg.sum()),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(
            f"[p2-stage] Held-out {unit_name}: stack={stack.shape}, "
            f"ink={int(pos.sum())}, blank={int(neg.sum())} ({summary[unit_name]['elapsed_s']}s)",
            flush=True,
        )
    return summary


def _stage_heldout_1447(sess: requests.Session) -> dict[str, Any]:
    from PIL import Image

    out_dir = BENCH_ROOT / "1447"
    out_dir.mkdir(parents=True, exist_ok=True)
    base = "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/main"
    summary: dict[str, Any] = {}

    for seg in ("w058", "w060"):
        seg_dir = out_dir / seg
        npz_path = seg_dir / "labels.npz"
        vol_path = seg_dir / "stack_u8.npy"
        if npz_path.is_file() and vol_path.is_file():
            d = np.load(npz_path)
            summary[f"1447_{seg}"] = {
                "reused": True,
                "ink_px": int(d["pos"].sum()),
                "blank_px": int(d["neg"].sum()),
            }
            continue

        t0 = time.time()
        seg_dir.mkdir(parents=True, exist_ok=True)
        ink_bytes = _get_bytes(sess, f"{base}/{seg}/labels/inklabels.png")
        mask_bytes = _get_bytes(sess, f"{base}/{seg}/labels/mask.png")
        ink_p = seg_dir / "inklabels.png"
        mask_p = seg_dir / "mask.png"
        ink_p.write_bytes(ink_bytes)
        mask_p.write_bytes(mask_bytes)
        ink = np.asarray(Image.open(ink_p).convert("L")) > 127
        msk = np.asarray(Image.open(mask_p).convert("L")) > 0
        pos_full = ink & msk
        neg_full = (~ink) & msk

        # Crop to bounding box of supervised mask (padded to multiple of 128) for fast GPU eval.
        ys, xs = np.nonzero(msk)
        y0 = max(0, (int(ys.min()) // 128) * 128)
        x0 = max(0, (int(xs.min()) // 128) * 128)
        y1 = min(msk.shape[0], ((int(ys.max()) + 128) // 128) * 128)
        x1 = min(msk.shape[1], ((int(xs.max()) + 128) // 128) * 128)

        # Download all 24 native layers (00.tif..23.tif) for PHerc. 1447 surfaces.
        layer_indices = list(range(0, 24))
        def _dl_layer(idx: int) -> tuple[int, np.ndarray]:
            b = _get_bytes(None, f"{base}/{seg}/layers/{idx:02d}.tif", retries=8)
            tp = seg_dir / f"tmp_{idx:02d}.tif"
            tp.write_bytes(b)
            arr = np.asarray(tifffile.imread(tp), dtype=np.uint8)
            tp.unlink(missing_ok=True)
            return idx, arr[y0:y1, x0:x1]

        layers_dict: dict[int, np.ndarray] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            for idx, arr in pool.map(_dl_layer, layer_indices):
                layers_dict[idx] = arr
        stack = np.stack([layers_dict[i] for i in layer_indices], axis=0)
        np.save(vol_path, stack)
        pos = pos_full[y0:y1, x0:x1]
        neg = neg_full[y0:y1, x0:x1]
        np.savez_compressed(npz_path, pos=pos, neg=neg, voxel_um=np.float32(8.64))
        summary[f"1447_{seg}"] = {
            "shape": list(stack.shape),
            "bbox_yxyx": [y0, x0, y1, x1],
            "ink_px": int(pos.sum()),
            "blank_px": int(neg.sum()),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(
            f"[p2-stage] Held-out 1447_{seg}: stack={stack.shape}, "
            f"ink={int(pos.sum())}, blank={int(neg.sum())} ({summary[f'1447_{seg}']['elapsed_s']}s)",
            flush=True,
        )
    return summary


def _stage_incrop_3d_ink() -> dict[str, Any]:
    repo_dir = BENCH_ROOT / "incrop-3d-ink"
    data_dir = BENCH_ROOT / "incrop_data"
    if not (repo_dir / "incrop_3d_ink.py").is_file():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/Grudgeboy/incrop-3d-ink.git", str(repo_dir)],
            check=True,
        )
    t0 = time.time()
    subprocess.run([sys.executable, str(repo_dir / "fetch_weights.py")], cwd=str(repo_dir), check=True)
    subprocess.run(
        [sys.executable, str(repo_dir / "benchmark" / "fetch_data.py"), "--data", str(data_dir)],
        cwd=str(repo_dir),
        check=True,
    )
    return {
        "repo_dir": str(repo_dir),
        "data_dir": str(data_dir),
        "elapsed_s": round(time.time() - t0, 1),
    }


def _try_restore_hf_cache() -> bool:
    repo_id = os.environ.get("VESUVIUS_HF_REPO")
    token = os.environ.get("HF_TOKEN")
    if not repo_id:
        return False
    try:
        from huggingface_hub import hf_hub_download

        tar_path = hf_hub_download(
            repo_id=repo_id,
            repo_type="model",
            filename="phase2_cache/phase2_corpus_and_flat_bench.tar.gz",
            token=token,
        )
        print(f"[p2-stage] Restoring cached Phase-2 corpus from {repo_id}...", flush=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(path="/content")
        return (P2_DATA_ROOT / "native9" / "w044" / "surface-volume.zarr").exists() and (
            BENCH_ROOT / "0841" / "0841_w00" / "stack_u8.npy"
        ).exists()
    except Exception as exc:
        print(f"[p2-stage] No existing HF phase2_cache to restore ({exc}); staging fresh from S3/HF.", flush=True)
        return False


def _upload_hf_cache() -> None:
    repo_id = os.environ.get("VESUVIUS_HF_REPO")
    token = os.environ.get("HF_TOKEN")
    if not repo_id or not token:
        return
    cache_tar = Path("/content/phase2_corpus_and_flat_bench.tar.gz")
    if not cache_tar.is_file():
        print("[p2-stage] Packing Phase-2 corpus & flat benchmarks for private HF cache...", flush=True)
        with tarfile.open(cache_tar, "w:gz", compresslevel=3) as tf:
            if P2_DATA_ROOT.exists():
                tf.add(P2_DATA_ROOT, arcname="ink-dataset-p2")
            for sub in ("0841", "1447"):
                p = BENCH_ROOT / sub
                if p.exists():
                    tf.add(p, arcname=f"benchmarks_p2/{sub}")
            p1c_data = Path(os.environ.get("P1C_DATA_ROOT", "/content/ink-dataset-iso8um"))
            p1c_masks = Path(os.environ.get("P1C_EVAL_MASKS_DIR", "/content/eval_masks_iso8um"))
            p1c_manifest = Path("/content/runs/staging_iso8um_manifest.json")
            if p1c_data.exists():
                tf.add(p1c_data, arcname="ink-dataset-iso8um")
            if p1c_masks.exists():
                tf.add(p1c_masks, arcname="eval_masks_iso8um")
            if p1c_manifest.is_file():
                tf.add(p1c_manifest, arcname="runs/staging_iso8um_manifest.json")
        size_gb = cache_tar.stat().st_size / (1024**3)
        print(f"[p2-stage] Packed phase2_cache tarball: {size_gb:.2f} GB", flush=True)
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.upload_file(
        path_or_fileobj=str(cache_tar),
        path_in_repo="phase2_cache/phase2_corpus_and_flat_bench.tar.gz",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Cache prize-legal Phase-2 multi-scroll corpus & 0841/1447 flat benchmarks",
    )
    cache_tar.unlink(missing_ok=True)
    print(f"[p2-stage] Uploaded phase2_cache tarball to private {repo_id}.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-incrop",
        action="store_true",
        help="Skip cloning/downloading incrop-3d-ink (used during CPU-only corpus caching).",
    )
    args = parser.parse_args()

    t_all = time.time()
    sess = _session()
    restored = _try_restore_hf_cache()
    manifest: dict[str, Any] = {"restored_from_hf_cache": restored}

    if not restored:
        manifest["native9"] = _stage_ink9um_group(
            sess,
            kind="native9",
            hf_label_root="ink_9um/labels/native9-scrollprizeorg-21slices",
            segments=NATIVE9_SEGMENTS,
            out_group_dir=P2_DATA_ROOT / "native9",
            max_tiles=None,
        )
        manifest["aligned21"] = _stage_ink9um_group(
            sess,
            kind="aligned21",
            hf_label_root="ink_9um/labels/aligned-scrollprizeorg-21slices",
            segments=ALIGNED21_SEGMENTS,
            out_group_dir=P2_DATA_ROOT / "aligned21",
            max_tiles=MAX_SUP_TILES_ALIGNED,
        )
        manifest["heldout_0841"] = _stage_heldout_0841(sess)
        manifest["heldout_1447"] = _stage_heldout_1447(sess)
        _upload_hf_cache()

    if not args.skip_incrop:
        manifest["incrop_3d_ink"] = _stage_incrop_3d_ink()
    else:
        manifest["incrop_3d_ink"] = {"skipped": True}
    manifest["total_elapsed_s"] = round(time.time() - t_all, 1)
    out_manifest = Path("/content/runs_p2/staging_phase2_manifest.json")
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[p2-stage] Staging complete in {manifest['total_elapsed_s']}s -> {out_manifest}", flush=True)


if __name__ == "__main__":
    main()
