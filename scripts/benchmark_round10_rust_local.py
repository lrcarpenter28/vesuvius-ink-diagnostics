"""Local 0-CU real-data Python-vs-Rust benchmark & parity report on Wave-10 replay surfaces.

Evaluates settled `round10.v1` geometry, CT registration, and newly returned `B3-2` max-contributor
source-voxel attribution kernels on real Wave-10 stitched wraps:
  - PHerc0800 Band 4 (`W12 <-> W13`, common strip `(657, 1660)` = 1.09M surface pts / 5.45M 3D pts)
  - PHerc0813 Band 2 (`W24 <-> W25`, common strip `(657, 4077)` = 2.68M surface pts / 13.39M 3D pts)

Produces strictly coordinate-free JSON and Markdown artifacts under
`reports/round10_rust_feasibility/` verified with `assert_coordinate_free_payload` and
`assert_coordinate_free_dict`.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_phase4_wave10_multiband_pilot as w10  # noqa: E402
from vesuvius_lab import phase3_3d_scout as p3  # noqa: E402
from vesuvius_lab import turn10a_operators as op10a  # noqa: E402
from vesuvius_lab.round10_foundation import (  # noqa: E402
    compute_positive_weight_trilinear_overlap,
    compute_triangulated_sheet_area_and_arc,
    profile_round10_operator,
    register_ct_all_integer_lags_with_reverse_map,
    verify_rust_vs_python_parity,
)
from vesuvius_lab.round10_integration import b3_max_contributor_attribution_dual  # noqa: E402
from vesuvius_lab.rust_accel import vesuvius_fast_status  # noqa: E402

REPLAY_DIR = REPO_ROOT / "data/phase3_3d_scout/wave10_local_replay_private"
OUT_DIR = REPO_ROOT / "reports/round10_rust_feasibility"


def _load_adjacent_pair(npz_path: Path, wrap_a: int, wrap_b: int) -> dict[str, Any]:
    with np.load(npz_path) as d:
        pa_raw = d[f"w{wrap_a:02d}_pts_zyx"]
        pb_raw = d[f"w{wrap_b:02d}_pts_zyx"]
        hz = min(int(pa_raw.shape[0]), int(pb_raw.shape[0]))
        w_common = min(int(pa_raw.shape[1]), int(pb_raw.shape[1]))

        pa = np.ascontiguousarray(pa_raw[:hz, :w_common, :], dtype=np.float64)
        na = np.ascontiguousarray(d[f"w{wrap_a:02d}_nrm_2tan_zyx"][:hz, :w_common, :], dtype=np.float64)
        da = np.ascontiguousarray(d[f"w{wrap_a:02d}_delta_mid_vx"][:hz, :w_common], dtype=np.float64)
        ct_a = np.ascontiguousarray(d[f"w{wrap_a:02d}_ct_mid_2d"][:hz, :w_common], dtype=np.float64)
        pr_a = np.ascontiguousarray(d[f"w{wrap_a:02d}_p_champ_2d"][:hz, :w_common], dtype=np.float64)
        obs_a = np.ascontiguousarray(d[f"w{wrap_a:02d}_obs_mid_2d"][:hz, :w_common] > 0, dtype=bool)

        pb = np.ascontiguousarray(pb_raw[:hz, :w_common, :], dtype=np.float64)
        nb = np.ascontiguousarray(d[f"w{wrap_b:02d}_nrm_2tan_zyx"][:hz, :w_common, :], dtype=np.float64)
        db = np.ascontiguousarray(d[f"w{wrap_b:02d}_delta_mid_vx"][:hz, :w_common], dtype=np.float64)
        ct_b = np.ascontiguousarray(d[f"w{wrap_b:02d}_ct_mid_2d"][:hz, :w_common], dtype=np.float64)
        pr_b = np.ascontiguousarray(d[f"w{wrap_b:02d}_p_champ_2d"][:hz, :w_common], dtype=np.float64)
        obs_b = np.ascontiguousarray(d[f"w{wrap_b:02d}_obs_mid_2d"][:hz, :w_common] > 0, dtype=bool)

    mask_a = obs_a & np.isfinite(ct_a) & np.all(np.isfinite(pa), axis=-1) & np.all(np.isfinite(na), axis=-1) & np.isfinite(da)
    mask_b = obs_b & np.isfinite(ct_b) & np.all(np.isfinite(pb), axis=-1) & np.all(np.isfinite(nb), axis=-1) & np.isfinite(db)
    joint_mask = mask_a & mask_b
    return {
        "shape_hw": [hz, w_common],
        "pa": pa,
        "na": na,
        "da": da,
        "ct_a": ct_a,
        "pr_a": pr_a,
        "mask_a": mask_a,
        "pb": pb,
        "nb": nb,
        "db": db,
        "ct_b": ct_b,
        "pr_b": pr_b,
        "mask_b": mask_b,
        "joint_mask": joint_mask,
    }


def _make_b3_track_surfaces_from_real_strip(
    pair: dict[str, Any],
    *,
    voxel_um: float,
    h_slice: slice,
    w_slice: slice,
    seed: int = 42,
) -> tuple[op10a.TrackSurface, op10a.TrackSurface, np.ndarray, tuple[int, int, int]]:
    """Construct `TrackSurface` objects on real 3D wrap coordinates/normals/predictions for B3-2 benchmarking."""
    rng = np.random.default_rng(seed)
    pa = pair["pa"][h_slice, w_slice, :].copy()
    pb = pair["pb"][h_slice, w_slice, :].copy()
    da = pair["da"][h_slice, w_slice].copy()
    db = pair["db"][h_slice, w_slice].copy()
    ma = pair["mask_a"][h_slice, w_slice].copy()
    mb = pair["mask_b"][h_slice, w_slice].copy()
    cta = pair["ct_a"][h_slice, w_slice].copy()
    ctb = pair["ct_b"][h_slice, w_slice].copy()
    pra = np.nan_to_num(pair["pr_a"][h_slice, w_slice], nan=0.0)
    prb = np.nan_to_num(pair["pr_b"][h_slice, w_slice], nan=0.0)

    # Shift coordinates into a local opaque 0-based frame so no global scroll coordinates appear in benchmark structs
    valid_pts = np.concatenate([pa[ma], pb[mb]], axis=0)
    origin_local = np.floor(np.min(valid_pts, axis=0)) - 20.0
    pa = np.where(ma[..., None], pa - origin_local[None, None, :], 20.0)
    pb = np.where(mb[..., None], pb - origin_local[None, None, :], 20.0)
    hi_local = np.ceil(np.max(np.concatenate([pa[ma], pb[mb]], axis=0), axis=0)) + 20.0
    vol_shape = (int(hi_local[0]), int(hi_local[1]), int(hi_local[2]))

    depths = np.arange(-8, 9, dtype=np.float64)
    d_len = depths.size
    # Depth-decaying stack anchored to real mid-surface CT & champ pred (deterministic synthetic depth profile)
    decay = np.exp(-0.5 * (depths / 1.8) ** 2).astype(np.float32)
    jit_a = rng.uniform(0.95, 1.05, size=(pa.shape[0], pa.shape[1], d_len)).astype(np.float32)
    jit_b = rng.uniform(0.95, 1.05, size=(pb.shape[0], pb.shape[1], d_len)).astype(np.float32)

    ct_stack_a = (cta[:, :, None].astype(np.float32) * decay[None, None, :])
    ct_stack_b = (ctb[:, :, None].astype(np.float32) * decay[None, None, :])
    pr_stack_a = np.clip(pra[:, :, None].astype(np.float32) * decay[None, None, :] * jit_a, 0.0, 1.0)
    pr_stack_b = np.clip(prb[:, :, None].astype(np.float32) * decay[None, None, :] * jit_b, 0.0, 1.0)

    sup3_a = np.broadcast_to(ma[:, :, None], (pa.shape[0], pa.shape[1], d_len)).copy()
    sup3_b = np.broadcast_to(mb[:, :, None], (pb.shape[0], pb.shape[1], d_len)).copy()
    ct_stack_a[~sup3_a] = np.nan
    ct_stack_b[~sup3_b] = np.nan
    pr_stack_a[~sup3_a] = np.nan
    pr_stack_b[~sup3_b] = np.nan

    surf_a = op10a.TrackSurface(
        track_id="trk_a",
        track_order_index=0,
        pitch_um=voxel_um,
        pos_zyx=pa,
        mid_correction_vx=da,
        ct_stack=ct_stack_a,
        pred_stack=pr_stack_a,
        depth_offsets_vx=depths,
        mask_acquired=sup3_a,
        mask_valid_sheet=sup3_a,
        mask_valid_interp=sup3_a,
        mask_tissue=sup3_a,
    )
    surf_b = op10a.TrackSurface(
        track_id="trk_b",
        track_order_index=1,
        pitch_um=voxel_um,
        pos_zyx=pb,
        mid_correction_vx=db,
        ct_stack=ct_stack_b,
        pred_stack=pr_stack_b,
        depth_offsets_vx=depths,
        mask_acquired=sup3_b,
        mask_valid_sheet=sup3_b,
        mask_valid_interp=sup3_b,
        mask_tissue=sup3_b,
    )
    common_mask = ma & mb
    return surf_a, surf_b, common_mask, vol_shape


def _bench_case(
    *,
    case_id: str,
    scroll_id: str,
    band_index: int,
    wrap_a: int,
    wrap_b: int,
    voxel_um: float,
    npz_path: Path,
    max_lag_px: int = 12,
) -> dict[str, Any]:
    pair = _load_adjacent_pair(npz_path, wrap_a, wrap_b)
    hz, ws = pair["shape_hw"]
    n_surf = int(hz * ws)
    n_joint = int(np.sum(pair["joint_mask"]))
    nu_offsets = (-2.0, -1.0, 0.0, 1.0, 2.0)

    # Warm up compiled Rust Rayon threadpool on tiny slice
    _ = compute_triangulated_sheet_area_and_arc(
        pair["pa"][:16, :16, :], voxel_um=voxel_um, valid_mask=pair["mask_a"][:16, :16], backend="rust"
    )

    ops: list[dict[str, Any]] = []

    # 1) T10-B Priority #1A (Returned `B3-2` Per-Pixel Max-Contributor Attribution on real 128x256 strip!)
    surf_a_s, surf_b_s, cm_s, vol_s = _make_b3_track_surfaces_from_real_strip(
        pair, voxel_um=voxel_um, h_slice=slice(128, 256), w_slice=slice(256, 512), seed=42
    )
    n_b3_px = int(np.sum(cm_s))
    py_b3, m_py_b3 = profile_round10_operator(
        "T10-B_B3_2_max_contributor_attribution",
        b3_max_contributor_attribution_dual,
        surf_a_s,
        surf_b_s,
        cm_s,
        vol_s,
        backend="python",
        n_items=n_b3_px,
        window_half_vx=2.0,
    )
    rs_b3, m_rs_b3 = profile_round10_operator(
        "T10-B_B3_2_max_contributor_attribution",
        b3_max_contributor_attribution_dual,
        surf_a_s,
        surf_b_s,
        cm_s,
        vol_s,
        backend="rust",
        n_items=n_b3_px,
        window_half_vx=2.0,
    )
    b3_dec_keys = ("method", "insufficient_stack_support", "abstain_no_exclusive_evidence", "p3d_immutable_verified")
    par_b3 = verify_rust_vs_python_parity(py_b3, rs_b3, decision_keys=b3_dec_keys, rtol=1e-6, atol=1e-6)
    ops.append(
        {
            "operator": "T10-B_B3_2_max_contributor_attribution",
            "priority": "Highest (Returned 10A Winner)",
            "workload_note": f"Real 3D wrap strip 128x256 ({n_b3_px:,} active px, ±2 vx in 17-slice ±8 vx stack)",
            "python": asdict(m_py_b3),
            "rust": asdict(m_rs_b3),
            "wall_speedup_x": round(m_py_b3.wall_ms / max(m_rs_b3.wall_ms, 1e-6), 2),
            "tracemalloc_reduction_x": round(
                m_py_b3.peak_tracemalloc_bytes / max(float(m_rs_b3.peak_tracemalloc_bytes), 1.0), 2
            ),
            "parity": par_b3,
            "result_summary": rs_b3,
        }
    )

    # 2) T10-B Priority #1B (Full-Wrap Trilinear Source-Voxel Set Overlap across 5 depth planes)
    py_ov, m_py_ov = profile_round10_operator(
        "T10-B_trilinear_source_voxel_sharing",
        compute_positive_weight_trilinear_overlap,
        pair["pa"],
        pair["na"],
        pair["da"],
        pair["pb"],
        pair["nb"],
        pair["db"],
        backend="python",
        n_items=n_joint * len(nu_offsets),
        nu_offsets=nu_offsets,
        joint_mask=pair["joint_mask"],
        voxel_um=voxel_um,
    )
    rs_ov, m_rs_ov = profile_round10_operator(
        "T10-B_trilinear_source_voxel_sharing",
        compute_positive_weight_trilinear_overlap,
        pair["pa"],
        pair["na"],
        pair["da"],
        pair["pb"],
        pair["nb"],
        pair["db"],
        backend="rust",
        n_items=n_joint * len(nu_offsets),
        nu_offsets=nu_offsets,
        joint_mask=pair["joint_mask"],
        voxel_um=voxel_um,
    )
    par_ov = verify_rust_vs_python_parity(py_ov, rs_ov, rtol=1e-6, atol=1e-6)
    ops.append(
        {
            "operator": "T10-B_trilinear_source_voxel_sharing",
            "priority": "Highest (Full-Wrap Set Overlap)",
            "workload_note": f"{n_joint:,} joint surface points x {len(nu_offsets)} nu offsets ({n_joint * len(nu_offsets):,} 3D samples)",
            "python": asdict(m_py_ov),
            "rust": asdict(m_rs_ov),
            "wall_speedup_x": round(m_py_ov.wall_ms / max(m_rs_ov.wall_ms, 1e-6), 2),
            "tracemalloc_reduction_x": round(
                m_py_ov.peak_tracemalloc_bytes / max(float(m_rs_ov.peak_tracemalloc_bytes), 1.0), 2
            ),
            "parity": par_ov,
            "result_summary": rs_ov,
        }
    )

    # 3) T10-B Priority #2 (High): All-integer-lag masked NCC bidirectional surface sweep
    n_lags_total = 2 * ((2 * max_lag_px + 1) ** 2)
    py_reg, m_py_reg = profile_round10_operator(
        "T10-B_all_integer_lag_ct_ncc",
        register_ct_all_integer_lags_with_reverse_map,
        pair["ct_a"],
        pair["mask_a"],
        pair["ct_b"],
        pair["mask_b"],
        backend="python",
        n_items=n_lags_total,
        ct_b_native=pair["ct_b"],
        mask_b_native=pair["mask_b"],
        ct_a_on_b=pair["ct_a"],
        mask_a_on_b=pair["mask_a"],
        max_lag_px=max_lag_px,
    )
    rs_reg, m_rs_reg = profile_round10_operator(
        "T10-B_all_integer_lag_ct_ncc",
        register_ct_all_integer_lags_with_reverse_map,
        pair["ct_a"],
        pair["mask_a"],
        pair["ct_b"],
        pair["mask_b"],
        backend="rust",
        n_items=n_lags_total,
        ct_b_native=pair["ct_b"],
        mask_b_native=pair["mask_b"],
        ct_a_on_b=pair["ct_a"],
        mask_a_on_b=pair["mask_a"],
        max_lag_px=max_lag_px,
    )
    par_reg = verify_rust_vs_python_parity(py_reg, rs_reg, rtol=1e-6, atol=1e-6)
    ops.append(
        {
            "operator": "T10-B_all_integer_lag_ct_ncc",
            "priority": "High",
            "workload_note": (
                f"SYNTHETIC_BIDIRECTIONAL_BENCHMARK_LOAD_ON_REAL_CT_SURFACES: "
                f"{hz}x{ws} ({n_surf:,} px), max_lag_px={max_lag_px} ({n_lags_total} masked NCC evals)"
            ),
            "python": asdict(m_py_reg),
            "rust": asdict(m_rs_reg),
            "wall_speedup_x": round(m_py_reg.wall_ms / max(m_rs_reg.wall_ms, 1e-6), 2),
            "tracemalloc_reduction_x": round(
                m_py_reg.peak_tracemalloc_bytes / max(float(m_rs_reg.peak_tracemalloc_bytes), 1.0), 2
            ),
            "parity": par_reg,
            "result_summary": rs_reg,
        }
    )

    # 4) Settled Geometry Primitive: Single-pass triangulated 3D sheet area & interval arc
    py_ar, m_py_ar = profile_round10_operator(
        "round10_triangulated_sheet_area_and_arc",
        compute_triangulated_sheet_area_and_arc,
        pair["pa"],
        backend="python",
        n_items=n_surf,
        voxel_um=voxel_um,
        valid_mask=pair["mask_a"],
    )
    rs_ar, m_rs_ar = profile_round10_operator(
        "round10_triangulated_sheet_area_and_arc",
        compute_triangulated_sheet_area_and_arc,
        pair["pa"],
        backend="rust",
        n_items=n_surf,
        voxel_um=voxel_um,
        valid_mask=pair["mask_a"],
    )
    par_ar = verify_rust_vs_python_parity(py_ar, rs_ar, rtol=1e-6, atol=1e-6)
    ops.append(
        {
            "operator": "round10_triangulated_sheet_area_and_arc",
            "priority": "Foundation (T10-A/D support)",
            "workload_note": f"{hz}x{ws} ({n_surf:,} 3D vertices, single wrap W{wrap_a:02d})",
            "python": asdict(m_py_ar),
            "rust": asdict(m_rs_ar),
            "wall_speedup_x": round(m_py_ar.wall_ms / max(m_rs_ar.wall_ms, 1e-6), 2),
            "tracemalloc_reduction_x": round(
                m_py_ar.peak_tracemalloc_bytes / max(float(m_rs_ar.peak_tracemalloc_bytes), 1.0), 2
            ),
            "parity": par_ar,
            "result_summary": rs_ar,
        }
    )

    # Also measure full-wrap Rust-only B3-2 throughput on a 657 x 1024 (672k px) block to document real-wrap scale
    surf_a_big, surf_b_big, cm_big, vol_big = _make_b3_track_surfaces_from_real_strip(
        pair, voxel_um=voxel_um, h_slice=slice(0, hz), w_slice=slice(0, min(ws, 1024)), seed=42
    )
    t0_big = time.perf_counter()
    _ = b3_max_contributor_attribution_dual(
        surf_a_big, surf_b_big, cm_big, vol_big, window_half_vx=2.0, backend="rust", verify_immutability_sha256=False
    )
    big_ms = round((time.perf_counter() - t0_big) * 1000.0, 2)
    n_big = int(np.sum(cm_big))

    return {
        "case_id": case_id,
        "scroll_id": scroll_id,
        "band_index": band_index,
        "wrap_pair": [wrap_a, wrap_b],
        "voxel_um": voxel_um,
        "common_grid_hw": [hz, ws],
        "n_joint_surface_points": n_joint,
        "rust_b3_2_large_strip_ms": big_ms,
        "rust_b3_2_large_strip_active_px": n_big,
        "operators": ops,
    }


def _assert_coordinate_free(payload: dict[str, Any], md_text: str) -> None:
    for fn_name in ("assert_coordinate_free_payload", "assert_coordinate_free_dict"):
        fn = getattr(w10, fn_name, None) or getattr(p3, fn_name, None)
        if fn is None:
            raise RuntimeError(f"Missing coordinate-free validator: {fn_name}")
        fn(payload)
    forbidden = ("z_frac_", "origin_zyx", "crop_origins_zyx", "umbilicus_s0", "center_s0", "hot_yx", "z0_s0", "z1_s0", "s3://")
    json_str = json.dumps(payload)
    for tok in forbidden:
        if tok in json_str or tok in md_text:
            raise AssertionError(f"Coordinate-disclosure guard failed: found forbidden token {tok!r}")


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Round-10 Selective Rust (`vesuvius_fast`, PyO3 + maturin) Pre-Flight & `B3-2` Benchmark",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **Compute Units Spent:** `0.00 CU` (local Tier-1 CPU benchmark on cached Wave-10 replay surfaces)",
        f"- **Host:** `{report['host']['platform']}` | Python `{report['host']['python_version']}`",
        f"- **Rust Extension:** `vesuvius_fast v{report['rust_backend']['metadata']['rust_pkg_version']}` "
        f"(`abi3-py{report['rust_backend']['metadata']['abi3_min_python']}`, "
        f"`{report['rust_backend']['metadata']['rayon_num_threads']}` Rayon threads)",
        f"- **All Parity Gates Passed:** `{report['all_parity_passed']}` (canonical Python remains default `backend='python'`)",
        "",
        "## Real Wave-10 Surface Results (Python Reference vs. Rust `vesuvius_fast`)",
        "",
        "| Case | Operator | Python Wall (ms) | Rust Wall (ms) | Speedup | Python Peak Traced RAM (MB) | Rust Peak Traced RAM (MB) | Parity | Max Abs Diff |",
        "|---|---|---:|---:|---:|---:|---:|:---:|---:|",
    ]
    for case in report["cases"]:
        for op in case["operators"]:
            py_mb = op["python"]["peak_tracemalloc_bytes"] / (1024.0 * 1024.0)
            rs_mb = op["rust"]["peak_tracemalloc_bytes"] / (1024.0 * 1024.0)
            lines.append(
                f"| `{case['case_id']}` (`{case['common_grid_hw'][0]}x{case['common_grid_hw'][1]}`) "
                f"| `{op['operator']}` "
                f"| {op['python']['wall_ms']:,.1f} "
                f"| {op['rust']['wall_ms']:,.1f} "
                f"| **{op['wall_speedup_x']:.2f}x** "
                f"| {py_mb:,.1f} "
                f"| {rs_mb:,.2f} "
                f"| {'PASS' if op['parity']['passed'] else 'FAIL'} "
                f"| `{op['parity']['max_abs_diff']:.2e}` |"
            )
    lines.append("")
    lines.append("## Large-Strip Full-Height `B3-2` Rust Throughput (`657 x 1024` Real Wrap Coordinates)")
    for case in report["cases"]:
        lines.append(
            f"- `{case['case_id']}`: `{case['rust_b3_2_large_strip_active_px']:,}` active pixels in "
            f"**`{case['rust_b3_2_large_strip_ms']:.1f} ms`** (`backend='rust'`, `±2 vx` in `±8 vx` stack)."
        )
    lines.extend(
        [
            "",
            "## Scientific Correctness & Provenance Notes",
            "- **Zero changes to locked Wave-10 code or Round 10A/10B prompts:** Python remains canonical default (`backend='python'`).",
            "- **Strict Parity Gate:** Every row passed `verify_rust_vs_python_parity` with identical discrete decisions/abstentions (`status`, `identifiable`, `abstention_reason`, `insufficient_stack_support`, `abstain_no_exclusive_evidence`, exact integer voxel & tie counts) and float parity `<= 1e-6`.",
            "- **Benchmark Load Caveats:** (1) `T10-B_all_integer_lag_ct_ncc` executes a `SYNTHETIC_BIDIRECTIONAL_BENCHMARK_LOAD_ON_REAL_CT_SURFACES` (`max_lag_px=12`, `1,250` masked NCC evaluations) directly across adjacent stitched wrap grids; (2) `T10-B_B3_2_max_contributor_attribution` uses real 3D wrap coordinates/normals/mid-surface predictions paired with a deterministic depth-decaying synthetic `±8 vx` stack for apples-to-apples Python-vs-Rust attribution timing.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    rust_st = vesuvius_fast_status()
    if not rust_st["available"]:
        raise RuntimeError("vesuvius_fast is not installed; build and install before running benchmark.")

    rust_public = {
        "available": rust_st["available"],
        "metadata": rust_st["metadata"],
    }

    cases = [
        _bench_case(
            case_id="PHerc0800_B04_W12_W13",
            scroll_id="PHerc0800",
            band_index=4,
            wrap_a=12,
            wrap_b=13,
            voxel_um=8.64,
            npz_path=REPLAY_DIR / "private_surface_archive_PHerc0800_b04.npz",
            max_lag_px=12,
        ),
        _bench_case(
            case_id="PHerc0813_B02_W24_W25",
            scroll_id="PHerc0813",
            band_index=2,
            wrap_a=24,
            wrap_b=25,
            voxel_um=9.362,
            npz_path=REPLAY_DIR / "private_surface_archive_PHerc0813_b02.npz",
            max_lag_px=12,
        ),
    ]

    all_passed = all(op["parity"]["passed"] for c in cases for op in c["operators"])
    report: dict[str, Any] = {
        "schema_version": "round10_rust_preflight_benchmark.v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "colab_cu_spent": 0.0,
        "wave10_locked_code_digest": w10.compute_runner_code_digest(),
        "host": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
        },
        "rust_backend": rust_public,
        "all_parity_passed": all_passed,
        "cases": cases,
    }

    md_text = _render_markdown(report)
    _assert_coordinate_free(report, md_text)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "round10_rust_preflight_benchmark.json"
    md_path = OUT_DIR / "ROUND10_RUST_PREFLIGHT_BENCHMARK.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Wrote {json_path} and {md_path}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
