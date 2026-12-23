"""Tier-1 Local RTX 3080 (0.00 CU) Launcher for Phase 4 Wave-7A Real-Scroll GT Calibration.

Runs the exact `colab_run_phase4_wave7_calibration.py` pipeline locally on Windows Py3.12 +
NVIDIA GeForce RTX 3080 (10 GB VRAM, cu128) with ZERO modifications to `external/villa/`
(`VILLA_CLEAN`) by registering a pure-Python `zarr`-backed `vc_reader` / `volume_io` shim
in `sys.modules` before importing `vesuvius.ink_detection`.
"""

from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path
from typing import Any


def _install_local_zarr_shims(repo_root: Path) -> None:
    """Register pure-Python zarr shims for `vc_reader` and `vesuvius.ink_detection.volume_io`."""
    for p in (
        repo_root / "src",
        repo_root / "scripts",
        repo_root / "external" / "villa" / "vesuvius" / "src",
        repo_root / "external" / "villa" / "dinovol",
    ):
        sp = str(p)
        if p.exists() and sp not in sys.path:
            sys.path.insert(0, sp)

    # 1. Pure-Python `vc_reader` package shim (only imported for unused TIFF/ZarrWriter/transform helpers)
    if "vc_reader" not in sys.modules:
        vc_mod = types.ModuleType("vc_reader")
        vc_mod.__path__ = []  # type: ignore[attr-defined]
        for sub in ("images", "reader", "transforms", "geometry", "tifxyz", "resident"):
            sub_mod = types.ModuleType(f"vc_reader.{sub}")
            setattr(vc_mod, sub, sub_mod)
            sys.modules[f"vc_reader.{sub}"] = sub_mod
        vc_mod.reader.ZarrWriter = object  # type: ignore[attr-defined]
        sys.modules["vc_reader"] = vc_mod

    # 2. Pure-Python `vesuvius.ink_detection.volume_io` shim backed directly by `zarr` (v2/v3)
    if "vesuvius.ink_detection.volume_io" not in sys.modules:
        import zarr

        vol_mod = types.ModuleType("vesuvius.ink_detection.volume_io")

        def open_volume_root(path: str | Path, **kwargs: Any) -> Any:
            return zarr.open(str(path), mode="r")

        def select_volume_level(root: Any, level: int | str = 0) -> Any:
            if hasattr(root, "keys"):
                key = str(level)
                if key in root:
                    return root[key]
                keys = sorted(root.keys())
                if keys:
                    return root[keys[0]]
            return root

        def open_volume(path: str | Path, level: int | str = 0, **kwargs: Any) -> Any:
            root = open_volume_root(path, **kwargs)
            return select_volume_level(root, level)

        vol_mod.open_volume_root = open_volume_root  # type: ignore[attr-defined]
        vol_mod.select_volume_level = select_volume_level  # type: ignore[attr-defined]
        vol_mod.open_volume = open_volume  # type: ignore[attr-defined]
        sys.modules["vesuvius.ink_detection.volume_io"] = vol_mod


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    bench_root = (repo_root / "data" / "benchmarks_p2").resolve()
    ckpt_root = (repo_root / "data" / "phase4_wave7_ckpts").resolve()
    out_default = (repo_root / "data" / "phase3_3d_scout" / "wave7_calibration").resolve()

    os.environ["MPLBACKEND"] = "Agg"
    os.environ["P2_BENCH_ROOT"] = str(bench_root)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canvas-pad-mode", type=str, default="none")
    parser.add_argument("--max-stage0-cubes", type=int, default=16)
    parser.add_argument("--n-pos-per-scroll", type=int, default=3)
    parser.add_argument("--n-neg-per-scroll", type=int, default=3)
    parser.add_argument("--max-extra-cubes-per-scroll", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, default=out_default)
    parser.add_argument("--upload-hf-repo", type=str, default=None)
    args = parser.parse_args(argv)

    _install_local_zarr_shims(repo_root)

    from colab_run_phase4_wave7_calibration import run_wave7a_calibration

    weights_dir = bench_root / "incrop-3d-ink" / "weights"
    reader_v3 = weights_dir / "reader-v3.pth"
    backbone = weights_dir / "dinovol_teacher_backbone.pt"
    t3_2 = ckpt_root / "t3_2_flat_physical256" / "swa_final.pth"
    t3_2b = ckpt_root / "t3_2b_fast_conv3d" / "best_ema.pth"

    for fp in (reader_v3, backbone, t3_2, t3_2b):
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required staged weight: {fp}")

    run_wave7a_calibration(
        reader_v3_ckpt=reader_v3,
        backbone_ckpt=backbone,
        t3_2_ckpt=t3_2,
        t3_2b_ckpt=t3_2b,
        canvas_pad_mode=str(args.canvas_pad_mode),
        max_stage0_cubes=int(args.max_stage0_cubes),
        n_pos_per_scroll=int(args.n_pos_per_scroll),
        n_neg_per_scroll=int(args.n_neg_per_scroll),
        max_extra_cubes_per_scroll=int(args.max_extra_cubes_per_scroll),
        out_dir=args.out_dir,
        upload_hf_repo=args.upload_hf_repo,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
