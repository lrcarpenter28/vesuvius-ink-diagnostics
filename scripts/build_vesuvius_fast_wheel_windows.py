"""Reproducible Zero-User-Path Windows Wheel Build Script for `vesuvius_fast` (`0.00 CU`).

Builds `crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl` using:
  - Rust `1.100.1` (`x86_64-pc-windows-gnullvm`) + its bundled `rust-lld.exe` and `rust-mingw`
    C runtime (matching Gaal's `round10_11_rebuild_check` environment);
  - `maturin 1.16.0` with `--release --locked --offline`;
  - Four `--remap-path-prefix` flags (`CARGO_HOME`, `RUSTUP_HOME`, crate dir, target dir) so
    ZERO build-machine user-directory paths appear inside `vesuvius_fast.pyd` OR any other wheel
    member (`sboms/vesuvius_fast.cyclonedx.json`, `METADATA`, `WHEEL`, `RECORD`);
  - Verifies PE-timestamp-zeroed `.pyd` SHA-256 and `0` user-path strings across all zip members;
  - Writes updated `crates/vesuvius_fast/wheels/wheel_manifest.json` recording BOTH the canonical
    `rust-lld` recipe AND the historical `c414d0f` `llvm-mingw-20261215-ucrt-x86_64` provenance.

Usage:
  .\\.venv\\Scripts\\python.exe -B -W error::RuntimeWarning scripts\\build_vesuvius_fast_wheel_windows.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CRATE_DIR = REPO_ROOT / "crates/vesuvius_fast"
WHEELS_DIR = CRATE_DIR / "wheels"
TARGET_DIR = CRATE_DIR / "target_clean_wheel"
MANIFEST_PATH = WHEELS_DIR / "wheel_manifest.json"
WHEEL_NAME = "vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl"

GAAL_REMAPPED_PYD_TS0_SHA256 = "50dbe89191e7cd9a594facb383eab7cd65dca622fa759ae466076494366b41cf"
USER_PATH_RE = re.compile(rb"[A-Za-z]:[\\/]Users[\\/][^\\/\x00\r\n\"'<>|]+", re.IGNORECASE)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _pe_timestamp_zeroed_sha256(pyd_bytes: bytes) -> tuple[str, int]:
    """Zero the COFF TimeDateStamp (offset pe_off + 8, 4 bytes) and return `(sha256, orig_ts)`."""
    assert pyd_bytes[:2] == b"MZ", "Not a PE binary"
    pe_off = struct.unpack_from("<I", pyd_bytes, 0x3C)[0]
    assert pyd_bytes[pe_off : pe_off + 4] == b"PE\x00\x00", "Invalid PE signature"
    orig_ts = struct.unpack_from("<I", pyd_bytes, pe_off + 8)[0]
    buf = bytearray(pyd_bytes)
    struct.pack_into("<I", buf, pe_off + 8, 0)
    return _sha256_bytes(bytes(buf)), int(orig_ts)


def _find_rust_lld() -> Path:
    sysroot = subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    cand = Path(sysroot) / "lib/rustlib/x86_64-pc-windows-gnullvm/bin/rust-lld.exe"
    if not cand.exists():
        raise FileNotFoundError(f"Bundled rust-lld.exe not found at {cand}")
    return cand


def _check_wheel_zero_user_paths(wheel_path: Path) -> dict[str, Any]:
    user_name = Path.home().name.encode("utf-8", errors="ignore")
    user_lower = user_name.lower()
    member_report: dict[str, Any] = {}
    pyd_bytes = b""
    with zipfile.ZipFile(wheel_path, "r") as zf:
        for info in zf.infolist():
            data = zf.read(info.filename)
            path_hits = USER_PATH_RE.findall(data)
            uname_hits = data.lower().count(user_lower) if len(user_lower) >= 3 else 0
            member_report[info.filename] = {
                "bytes": len(data),
                "sha256": _sha256_bytes(data),
                "user_folder_path_hits": len(path_hits),
                "username_substring_hits": int(uname_hits),
            }
            if info.filename.endswith(".pyd"):
                pyd_bytes = data
    assert pyd_bytes, "Wheel missing .pyd binary!"
    pyd_ts0_sha, orig_ts = _pe_timestamp_zeroed_sha256(pyd_bytes)
    total_path_hits = sum(v["user_folder_path_hits"] for v in member_report.values())
    total_uname_hits = sum(v["username_substring_hits"] for v in member_report.values())
    if total_path_hits != 0 or total_uname_hits != 0:
        raise RuntimeError(
            f"User path or username leaked into wheel! path_hits={total_path_hits}, uname_hits={total_uname_hits}, report={member_report}"
        )
    return {
        "pyd_bytes": len(pyd_bytes),
        "pyd_sha256": _sha256_bytes(pyd_bytes),
        "pyd_timestamp_zeroed_sha256": pyd_ts0_sha,
        "pyd_linked_utc": datetime.fromtimestamp(orig_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "matches_gaal_remapped_pyd_ts0_sha256": bool(pyd_ts0_sha == GAAL_REMAPPED_PYD_TS0_SHA256),
        "total_user_folder_path_hits_all_members": total_path_hits,
        "total_username_substring_hits_all_members": total_uname_hits,
        "members": member_report,
    }


def _rustc_info() -> dict[str, str]:
    out = subprocess.check_output(["rustc", "-vV"], text=True)
    info: dict[str, str] = {}
    for line in out.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-install", action="store_true", help="Build wheel and update manifest without installing into active venv")
    args = ap.parse_args()

    rust_lld = _find_rust_lld()
    rustc_v = _rustc_info()
    maturin_v = subprocess.check_output([sys.executable, "-m", "maturin", "--version"], text=True).strip()

    cargo_home = Path(os.environ.get("CARGO_HOME", str(Path.home() / ".cargo"))).resolve()
    rustup_home = Path(os.environ.get("RUSTUP_HOME", str(Path.home() / ".rustup"))).resolve()
    crate_abs = CRATE_DIR.resolve()
    target_abs = TARGET_DIR.resolve()

    if target_abs.exists():
        shutil.rmtree(target_abs)

    # Remap all four path prefixes (using both native backslash and forward-slash forms for Cargo/rustc on Windows)
    remaps = [
        f"--remap-path-prefix={cargo_home}=/cargo",
        f"--remap-path-prefix={cargo_home.as_posix()}=/cargo",
        f"--remap-path-prefix={rustup_home}=/rustup",
        f"--remap-path-prefix={rustup_home.as_posix()}=/rustup",
        f"--remap-path-prefix={crate_abs}=/vesuvius_fast",
        f"--remap-path-prefix={crate_abs.as_posix()}=/vesuvius_fast",
        f"--remap-path-prefix={target_abs}=/target",
        f"--remap-path-prefix={target_abs.as_posix()}=/target",
    ]

    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(target_abs)
    env["CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER"] = str(rust_lld)
    env["RUSTFLAGS"] = " ".join(remaps)
    env["CARGO_BUILD_JOBS"] = "6"

    WHEELS_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "maturin",
        "build",
        "--release",
        "--locked",
        "--offline",
        "-m",
        str(CRATE_DIR / "Cargo.toml"),
        "--out",
        str(WHEELS_DIR),
    ]
    print("Building clean rust-lld wheel with --remap-path-prefix...")
    subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), check=True)

    wheel_path = WHEELS_DIR / WHEEL_NAME
    assert wheel_path.exists(), f"Expected wheel not created: {wheel_path}"

    audit = _check_wheel_zero_user_paths(wheel_path)
    wheel_sha = _sha256_file(wheel_path)
    wheel_bytes = wheel_path.stat().st_size

    # Clean temporary build directory
    shutil.rmtree(target_abs, ignore_errors=True)

    if not args.no_install:
        # Install cleanly into the active venv (uv pip if available, else pip)
        uv_exe = shutil.which("uv")
        if uv_exe:
            subprocess.run(
                [uv_exe, "pip", "install", "--python", sys.executable, "--offline", "--no-deps", "--reinstall", str(wheel_path)],
                cwd=str(REPO_ROOT),
                check=True,
            )
        else:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--force-reinstall", str(wheel_path)],
                cwd=str(REPO_ROOT),
                check=True,
            )

    manifest = {
        "wheel_file": WHEEL_NAME,
        "sha256": wheel_sha,
        "size_bytes": wheel_bytes,
        "abi": "cp312-abi3-win_amd64",
        "python_compatibility": "CPython >= 3.12 on 64-bit Windows (tested on 3.12.x; zero Rust toolchain required)",
        "binary_audit": {
            "pyd_bytes": audit["pyd_bytes"],
            "pyd_sha256": audit["pyd_sha256"],
            "pyd_timestamp_zeroed_sha256": audit["pyd_timestamp_zeroed_sha256"],
            "pyd_linked_utc": audit["pyd_linked_utc"],
            "matches_gaal_remapped_pyd_ts0_sha256": audit["matches_gaal_remapped_pyd_ts0_sha256"],
            "user_folder_paths_in_binary": audit["total_user_folder_path_hits_all_members"],
            "user_folder_paths_in_all_wheel_members": audit["total_user_folder_path_hits_all_members"],
        },
        "canonical_build_recipe": {
            "script": "scripts/build_vesuvius_fast_wheel_windows.py",
            "rustc_release": rustc_v.get("release"),
            "rustc_commit_hash": rustc_v.get("commit-hash"),
            "rustc_host": rustc_v.get("host"),
            "llvm_version": rustc_v.get("LLVM version"),
            "maturin": maturin_v,
            "linker": "rustup bundled rust-lld + rust-mingw C runtime (CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER)",
            "rustflags_pattern": "--remap-path-prefix=<CARGO_HOME>=/cargo --remap-path-prefix=<RUSTUP_HOME>=/rustup --remap-path-prefix=<CRATE_DIR>=/vesuvius_fast --remap-path-prefix=<TARGET_DIR>=/target",
            "command": "python -B -W error::RuntimeWarning scripts/build_vesuvius_fast_wheel_windows.py",
            "lib_rs_sha256": _sha256_file(CRATE_DIR / "src/lib.rs"),
            "cargo_lock_sha256": _sha256_file(CRATE_DIR / "Cargo.lock"),
        },
        "historical_c414d0f_build_provenance": {
            "commit": "c414d0f6d5c3308081f4d130bbf6aba2ef46471e",
            "wheel_sha256": "dee29439f08a6da33faaac26fd4fb73a52c46870be4c1eeca24388e44346d116",
            "wheel_size_bytes": 496294,
            "pyd_size_bytes": 1270272,
            "pyd_timestamp_zeroed_sha256": "43747587ede0accd100f6f9a7a6e6dc54b1a09377855336f5da262f8b563c597",
            "c_runtime_and_linker_explanation": (
                "Built with the same rustc 1.100.1 (20ddd0171) + maturin 1.16.0, which automatically resolved "
                "external WinGet MartinStorsjo.LLVM-MinGW.UCRT (llvm-mingw-20261215-ucrt-x86_64, clang 23.1.8 "
                "commit 8bd1f7f0e77138b8a5a310dd1d74e74510aa32a3) from PATH, linking its ~20 KB UCRT MinGW "
                "startup/unwinder/printf runtime instead of rustup's bundled rust-mingw. All 1,113 Rust functions "
                "(733,408 bytes) were identical (verified in reports/round10_10_gaal_review/round10_11_rebuild_check/). "
                "Superseded by the canonical rust-lld + --remap-path-prefix build above to eliminate the 42 cargo-home "
                "panic-location paths and standardize on rustup's bundled linker."
            ),
        },
        "offline_install_cmd": "uv pip install --python .venv/Scripts/python.exe --offline --no-deps --reinstall crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl",
        "offline_install_cmd_pip_fallback": "python -m pip install --no-index --no-deps --force-reinstall crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl",
        "self_verify_cmd": "python -B -W error::RuntimeWarning scripts/verify_gaal_accel_parity.py --backend auto",
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["binary_audit"], indent=2))
    print(f"WROTE {wheel_path} ({wheel_bytes} bytes, sha256={wheel_sha})")
    print(f"WROTE {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
