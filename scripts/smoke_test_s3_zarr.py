"""Zero-TB anonymous S3 OME-Zarr v3 streaming & radiometric summary smoke test.

Connects read-only to `s3://vesuvius-challenge-open-data/` via Zarr-Python v3
(`zarr.storage.FsspecStore.from_url`), inspects available multiscale arrays,
streams a single downsampled central Z-slice (<2 MB), and prints basic
radiometric percentiles (air background vs. scroll/case density).
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import zarr

DEFAULT_S3_ZARR_URI = (
    "s3://vesuvius-challenge-open-data/PHerc0009B/volumes/"
    "20250521125136-8.640um-1.2m-116keV-masked.zarr"
)


def _open_ome_zarr_group(uri: str) -> zarr.Group:
    store = zarr.storage.FsspecStore.from_url(
        uri,
        read_only=True,
        storage_options={"anon": True},
    )
    try:
        return zarr.open_group(store=store, mode="r")
    except Exception:
        return zarr.open_group(store=store, mode="r", zarr_format=2)


def stream_slice_stats(uri: str = DEFAULT_S3_ZARR_URI, level: str = "auto") -> dict[str, Any]:
    """Stream one central 2D Z-slice from an S3 OME-Zarr volume and compute stats."""
    root = _open_ome_zarr_group(uri)
    array_keys = sorted(
        list(root.array_keys()),
        key=lambda k: (0, int(k)) if k.isdigit() else (1, k),
    )
    if not array_keys:
        raise RuntimeError(f"No Zarr arrays found at root of {uri}")

    levels_info = {k: list(root[k].shape) for k in array_keys}
    selected_level = array_keys[-1] if level == "auto" else str(level)
    if selected_level not in levels_info:
        raise KeyError(
            f"Requested level {selected_level!r} not in available levels {array_keys}"
        )

    arr = root[selected_level]
    z_idx = arr.shape[0] // 2
    slice_2d = np.asarray(arr[z_idx, :, :])
    vals = slice_2d.astype(np.float64, copy=False)

    pct_keys = [1, 5, 50, 95, 99]
    pct_vals = np.percentile(vals, pct_keys)
    nonzero_frac = float(np.mean(slice_2d > 0))

    return {
        "uri": uri,
        "zarr_python_version": zarr.__version__,
        "available_levels": levels_info,
        "selected_level": selected_level,
        "z_index": int(z_idx),
        "slice_shape": list(slice_2d.shape),
        "dtype": str(slice_2d.dtype),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "nonzero_fraction": round(nonzero_frac, 6),
        "percentiles": {f"p{k:02d}": round(float(v), 3) for k, v in zip(pct_keys, pct_vals)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stream one downsampled OME-Zarr slice anonymously from S3 and print radiometric stats."
    )
    parser.add_argument("--uri", default=DEFAULT_S3_ZARR_URI, help="S3 OME-Zarr root URI.")
    parser.add_argument(
        "--level",
        default="auto",
        help="Multiscale level key (default 'auto' picks coarsest available level).",
    )
    args = parser.parse_args(argv)
    stats = stream_slice_stats(uri=args.uri, level=args.level)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
