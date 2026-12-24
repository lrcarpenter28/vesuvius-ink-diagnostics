"""Optional selective-Rust (`vesuvius_fast`, PyO3 + maturin) discovery & metadata bridge.

Python (`vesuvius_lab.round10_foundation`) remains the canonical scientific reference
implementation. This helper exposes graceful detection and metadata inspection when the
compiled `vesuvius_fast` `abi3-py312` extension module is installed.
"""

from __future__ import annotations

import importlib
import multiprocessing
import os
from types import ModuleType
from typing import Any

_CACHED_MOD: ModuleType | None | bool = False


def get_vesuvius_fast_module(*, required: bool = False) -> ModuleType | None:
    """Return the compiled `vesuvius_fast` module if installed, else None (or raise if required).

    Multi-worker pool safety: when imported inside a spawned `multiprocessing` child worker and
    `RAYON_NUM_THREADS` is not explicitly set, defaults `RAYON_NUM_THREADS=1` before initializing
    Rayon's global pool so `N` worker processes never oversubscribe `N * n_cores` OS threads.
    """
    global _CACHED_MOD
    if _CACHED_MOD is False:
        if "RAYON_NUM_THREADS" not in os.environ:
            try:
                if multiprocessing.current_process().name != "MainProcess":
                    os.environ["RAYON_NUM_THREADS"] = "1"
            except Exception:
                pass
        try:
            _CACHED_MOD = importlib.import_module("vesuvius_fast")
        except ImportError:
            _CACHED_MOD = None
    if _CACHED_MOD is None and required:
        raise RuntimeError(
            "Rust backend 'vesuvius_fast' is not installed in this Python environment. "
            "Build and install it via maturin from crates/vesuvius_fast/ or use backend='python'/'auto'."
        )
    return _CACHED_MOD if isinstance(_CACHED_MOD, ModuleType) else None


def has_vesuvius_fast() -> bool:
    """Return True when the compiled `vesuvius_fast` Rust extension is importable."""
    return get_vesuvius_fast_module(required=False) is not None


def vesuvius_fast_status() -> dict[str, Any]:
    """Return a coordinate-free status dictionary describing the Rust accelerator backend."""
    mod = get_vesuvius_fast_module(required=False)
    if mod is None:
        return {
            "available": False,
            "module_file": None,
            "metadata": None,
        }
    meta = mod.build_metadata() if hasattr(mod, "build_metadata") else {}
    return {
        "available": True,
        "module_file": str(getattr(mod, "__file__", "")),
        "metadata": dict(meta),
    }
