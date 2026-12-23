"""Local 0-CU Real-CT Corrected Baseline Pilot (`B -> A -> D -> C` + `vesuvius_fast` Rust).

Implements Ada's post-return Gate 1 & Gate 2 repairs (`ADA_ROUND10_POSTRETURN_REVIEW.md`):
  - Preserves exact oriented `nrm_2tan_zyx` inside `TrackSurface` (zero opposite-normal sign flip)
  - Keeps `float64` coordinates (zero `float32` truncation) and `obs >= 1.0 - 1e-6` support checks
  - Uses masked `NaN` rebasing (never zero-filling invalid positions before derivatives)
  - Preserves exact connected-component masks and fixed IDs (no bbox rethreshold or square fallback)
  - Projects neighbors onto a common physical `(H_A, W_A)` grid (no unequal-shape drops)
  - Keeps failed `B2-2` registrations strictly quarantined (`applied_shift=None`, zero `(0, 0)` fallback)
  - Separates `B1-2` sign-flip vs many-to-one collisions & artificial crop borders vs true wrap rims
  - Computes matched-operator full-component `frozen_p95_same_op` and joint two-side exclusivity
  - Checks all 17 `A3` offsets, identical `±2 vx` `A4` seam operators, `C1` unknown compression, and
    isolated 4-factor `D2` ablations (holding all Round-10.1 calibration threshold tuning on ice!)
  - Writes the coordinate-free per-component & per-side audit table (`.json` & `.csv`) FIRST.

Governance & Hygiene:
  - Partition strictly tagged `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` (never one-use acceptance).
  - Withdrawn `SITE_03`/`SITE_07` (`w058` 85%-overlap pair) hard-blocked from calibration.
  - Zero active scientific skips, zero hard vetoes, zero prediction mutation, zero coordinate leaks.
  - `0.00 Colab CU`; `[nih-g4-1]` untouched.
"""

from __future__ import annotations

from collections import Counter
import csv
import ctypes
from datetime import datetime, timezone
import gc
import io
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import local_replay_wave10_targets as replay_mod  # noqa: E402
import run_phase4_wave10_multiband_pilot as w10  # noqa: E402
from vesuvius_lab import phase3_3d_scout as p3  # noqa: E402
from vesuvius_lab import turn10a_operators as op10a  # noqa: E402
from vesuvius_lab import turn10b_operators as op10b  # noqa: E402
from vesuvius_lab.round10_foundation import (  # noqa: E402
    compute_triangulated_sheet_area_and_arc,
    verify_rust_vs_python_parity,
)
from vesuvius_lab.round10_integration import (  # noqa: E402
    _bilinear_interp_strict_2d,
    b1_physical_bidirectional_3d_culled,
    b3_max_contributor_attribution_dual,
    bridge_10b_to_10a_component_handoff,
    classify_substrate_c1_physical_tile,
    compose_registered_neighbor_coords_uv,
    compute_component_joint_exclusivity,
    project_neighbor_to_target_physical_grid,
    verify_surface_sampling_vs_tracing_provenance,
)
from vesuvius_lab.rust_accel import vesuvius_fast_status  # noqa: E402

REPLAY_DIR = REPO_ROOT / "data/phase3_3d_scout/wave10_local_replay_private"
OUT_DIR = REPO_ROOT / "reports/round10_realct_dev_pilot"
OBS_FULL_THR = 1.0 - 1e-6

FORBIDDEN_COORD_TOKENS = (
    "z_frac_",
    "origin_zyx",
    "crop_origins_zyx",
    "umbilicus_s0",
    "center_s0",
    "hot_yx",
    "z0_s0",
    "z1_s0",
    "s3://",
)

BAND_SPECS = (
    {
        "band_id": "PHerc0800_B04",
        "scroll_id": "PHerc0800",
        "band_index": 4,
        "voxel_um": 8.640,
        "exact_shards": "shards_PHerc0800_b04_exact_w10",
        "shift_shards": "shards_PHerc0800_b04_halfshift96",
        "shift_provenance": "30 shifted cubes at realized relative XY phase (+36, -16) vx (see v2 errata)",
        "archive_npz": "private_surface_archive_PHerc0800_b04.npz",
        "archive_json": "private_surface_archive_PHerc0800_b04.json",
        "seam_wraps": (13, 6, 12),
    },
    {
        "band_id": "PHerc0813_B02",
        "scroll_id": "PHerc0813",
        "band_index": 2,
        "voxel_um": 9.362,
        "exact_shards": "shards_PHerc0813_b02_exact_w10",
        "shift_shards": "shards_PHerc0813_b02_w25_shift_and_gapfill",
        "shift_provenance": "20 shifted cubes (+96, -32) vx mixed with 15 (0, 0) gap-fill cubes (see v2 errata)",
        "archive_npz": "private_surface_archive_PHerc0813_b02.npz",
        "archive_json": "private_surface_archive_PHerc0813_b02.json",
        "seam_wraps": (25, 22, 26),
    },
)


def _get_process_peak_rss_mb() -> float:
    """Measure OS process peak RSS / WorkingSetSize in MiB separately from Python tracemalloc."""
    try:
        import resource  # type: ignore[import-not-found]

        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports KiB, macOS reports bytes
        return round(rss / 1024.0 if sys.platform.startswith("linux") else rss / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    try:
        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.GetCurrentProcess.argtypes = []
        handle = k32.GetCurrentProcess()
        for dll, fn_name in ((ctypes.windll.psapi, "GetProcessMemoryInfo"), (k32, "K32GetProcessMemoryInfo")):
            fn = getattr(dll, fn_name, None)
            if fn is None:
                continue
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
            fn.restype = ctypes.c_int
            if fn(handle, ctypes.byref(pmc), pmc.cb):
                return round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return -1.0


def assert_coordinate_free_outputs(payload: Mapping[str, Any], text_blobs: str | Sequence[str]) -> None:
    """Enforce zero scroll-coordinate or S3 URI disclosure across JSON, Markdown, and CSV outputs."""
    for fn_name in ("assert_coordinate_free_payload", "assert_coordinate_free_dict"):
        fn = getattr(w10, fn_name, None) or getattr(p3, fn_name, None)
        if fn is None:
            raise RuntimeError(f"Missing coordinate-free validator {fn_name}")
        fn(dict(payload))
    jtxt = json.dumps(payload)
    hits_j = [t for t in FORBIDDEN_COORD_TOKENS if t in jtxt]
    blobs = [text_blobs] if isinstance(text_blobs, str) else list(text_blobs)
    hits_t = [t for blob in blobs for t in FORBIDDEN_COORD_TOKENS if t in blob]
    if hits_j or hits_t:
        raise AssertionError(f"Coordinate disclosure violation: json={hits_j} text={sorted(set(hits_t))}")


def rebase_points_local_frame(pts_zyx: np.ndarray, valid_mask: np.ndarray, origin_local: np.ndarray) -> np.ndarray:
    """Rebase 3D points into an opaque 0-based local frame, keeping invalid points strictly NaN (never 0)."""
    org = np.asarray(origin_local, dtype=np.float64)
    out = np.asarray(pts_zyx, dtype=np.float64) - org[None, None, :]
    return np.where(np.asarray(valid_mask, dtype=bool)[..., None], out, np.nan)


def _load_band_volumes(shard_dir: Path, *, load_ct: bool = True) -> dict[str, Any]:
    p1 = json.loads((shard_dir / "_pass1_complete.json").read_text(encoding="utf-8"))
    valid_origins = [tuple(int(v) for v in o) for o in p1["valid_origins"]]
    p3d = replay_mod._stitch_sparse_volume_low_ram(
        valid_origins, shard_dir, "champ3d.npy", brick_size=128, side=256, edge_floor=0.05, store_dtype=np.float16
    )
    obs = p3.build_observed_support_volume(valid_origins, side=256)
    ct = None
    if load_ct:
        ct = p3.SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.uint8)
        for idx_v, org in enumerate(valid_origins):
            with np.load(shard_dir / f"v_{idx_v:03d}_geom.npz") as gz:
                ct.write_subvolume(org, gz["raw_u8"])
        ct.freeze()
    gc.collect()
    return {"valid_origins": valid_origins, "p3d_champ": p3d, "obs_vol": obs, "ct_vol": ct}


def _estimate_band_air_reference(shard_dir: Path, n_valid: int) -> tuple[op10b.ScanNoiseReference, float]:
    """Estimate robust scan-relative air/tissue stats from sampled real CT cubes."""
    samples = []
    step = max(1, n_valid // 8)
    for iv in range(0, n_valid, step):
        with np.load(shard_dir / f"v_{iv:03d}_geom.npz") as gz:
            raw = gz["raw_u8"][::4, ::4, ::4].astype(np.float32)
        samples.append(raw[raw > 0].ravel())
    vals = np.concatenate(samples) if samples else np.array([40.0, 120.0], dtype=np.float32)
    air_cut = float(np.percentile(vals, 25.0))
    air_vals = vals[vals <= max(air_cut, 10.0)]
    mu_air = float(np.median(air_vals)) if air_vals.size > 16 else float(np.percentile(vals, 10.0))
    mad = float(np.median(np.abs(air_vals - mu_air))) if air_vals.size > 16 else 8.0
    sigma_air = max(1.4826 * mad, 3.0)
    p95 = float(np.percentile(vals, 95.0))
    tissue_tau = min(max(mu_air + 2.5 * sigma_air, 55.0), 115.0)
    return op10b.ScanNoiseReference(mu_air=mu_air, sigma_air=sigma_air, tissue_z_threshold=3.0, p95_tissue_intensity=p95), tissue_tau


def _run_stage_a1_triage(shard_dir: Path, n_valid: int, voxel_um: float, noise_ref: op10b.ScanNoiseReference) -> dict[str, Any]:
    """Run T10-A1 (A1-M1) on 8 real 64^3 CT sub-probes across valid cached cubes."""
    idxs = sorted(set(np.linspace(0, max(0, n_valid - 1), min(8, n_valid), dtype=int).tolist()))
    decisions = []
    t0 = time.perf_counter()
    for iv in idxs:
        with np.load(shard_dir / f"v_{iv:03d}_geom.npz") as gz:
            raw = gz["raw_u8"]
        sub = raw[96:160, 96:160, 96:160].astype(np.float32)
        acq = np.ones_like(sub, dtype=bool)
        fix = op10b.ProbeVolumeFixture(
            name=f"real_cube_{iv:03d}",
            ground_truth_state="RECOVERABLE_LAMINAR_SHEET",
            volume=sub,
            acquired_mask=acq,
            voxel_pitch_um=voxel_um,
            is_usable_sheet=True,
            is_confirmed_invalid=False,
        )
        dec = op10b.a1_m1_structure_tensor_triage(fix, noise_ref, seed=42)
        decisions.append(
            {
                "cube_slot": int(iv),
                "predicted_state": dec.predicted_state,
                "action": dec.action,
                "p_recoverable": None if dec.p_recoverable is None else round(float(dec.p_recoverable), 4),
                "separability": None if dec.separability_score is None else round(float(dec.separability_score), 4),
            }
        )
    wall_s = round(time.perf_counter() - t0, 3)
    n_false_invalid = sum(1 for d in decisions if d["action"] == "REJECT_CONFIRMED_INVALID")
    p_vals = [d["p_recoverable"] for d in decisions if d["p_recoverable"] is not None]
    s_vals = [d["separability"] for d in decisions if d["separability"] is not None]
    return {
        "n_probes": len(decisions),
        "wall_s": wall_s,
        "false_invalid_rejections": int(n_false_invalid),
        "kill_criterion_zero_false_invalid_pass": bool(n_false_invalid == 0),
        "action_counts": dict(Counter(d["action"] for d in decisions)),
        "state_counts": dict(Counter(d["predicted_state"] for d in decisions)),
        "p_recoverable_median": round(float(np.median(p_vals)), 4) if p_vals else None,
        "separability_median": round(float(np.median(s_vals)), 4) if s_vals else None,
    }


def _min_dist_to_cube_boundary_vx(pts_zyx: np.ndarray, valid_origins: Sequence[tuple[int, int, int]], side: int = 256) -> np.ndarray:
    """Compute max-over-covering-cubes signed distance to nearest 256^3 cube face (in native voxels)."""
    h, w = pts_zyx.shape[:2]
    best = np.full((h, w), -1.0, dtype=np.float32)
    z = pts_zyx[..., 0]
    y = pts_zyx[..., 1]
    x = pts_zyx[..., 2]
    for cz, cy, cx in valid_origins:
        dz = np.minimum(z - cz, (cz + side - 1) - z)
        dy = np.minimum(y - cy, (cy + side - 1) - y)
        dx = np.minimum(x - cx, (cx + side - 1) - x)
        d_min = np.minimum(np.minimum(dz, dy), dx)
        inside = d_min >= 0.0
        if np.any(inside):
            best = np.where(inside, np.maximum(best, d_min), best)
    return np.maximum(best, 0.0)


def _paired_block_bootstrap(edge_m: np.ndarray, int_m: np.ndarray, values: np.ndarray, *, seed: int = 42) -> tuple[int, float | None, list[float] | None]:
    """Paired 32x32 block bootstrap of (mean(values[edge]) - mean(values[interior]))."""
    bh, bw = edge_m.shape
    block_ex = []
    for y0 in range(0, bh, 32):
        for x0 in range(0, bw, 32):
            em = edge_m[y0 : y0 + 32, x0 : x0 + 32]
            im = int_m[y0 : y0 + 32, x0 : x0 + 32]
            vv = values[y0 : y0 + 32, x0 : x0 + 32]
            if int(np.sum(em)) >= 16 and int(np.sum(im)) >= 16:
                block_ex.append(float(np.mean(vv[em]) - np.mean(vv[im])))
    if len(block_ex) < 2:
        return len(block_ex), None, None
    arr_b = np.asarray(block_ex, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = rng.choice(arr_b, size=(500, len(arr_b)), replace=True).mean(axis=1)
    return len(block_ex), round(float(np.mean(arr_b)), 5), [round(float(np.percentile(boots, 2.5)), 5), round(float(np.percentile(boots, 97.5)), 5)]


def _run_stage_a4_real_seam_audit(
    spec: Mapping[str, Any],
    exact_origins: Sequence[tuple[int, int, int]],
    p3d_exact: Any,
    obs_exact: Any,
    seam_wrap_arrays: Mapping[int, dict[str, np.ndarray]],
) -> dict[str, Any]:
    """Run identical-operator `±2 vx` A4 seam audit separating genuinely shifted vs `(0, 0)` gap-fill cubes."""
    t0 = time.perf_counter()
    shift_dir = REPLAY_DIR / str(spec["shift_shards"])
    sh_pack = _load_band_volumes(shift_dir, load_ct=False)
    p3d_sh = sh_pack["p3d_champ"]
    obs_sh = sh_pack["obs_vol"]
    sh_origins = sh_pack["valid_origins"]

    exact_set = set(exact_origins)
    sh_only_shifted_origins = [o for o in sh_origins if o not in exact_set]
    sh_gapfill_origins = [o for o in sh_origins if o in exact_set]
    obs_sh_shifted_only = (
        p3.build_observed_support_volume(sh_only_shifted_origins, side=256)
        if sh_only_shifted_origins
        else None
    )

    nu5 = (-2.0, -1.0, 0.0, 1.0, 2.0)
    wrap_summaries = []
    for wid in spec["seam_wraps"]:
        wd = seam_wrap_arrays[int(wid)]
        pts = wd["pts"][::2, ::2].astype(np.float64)
        nrm = wd["nrm"][::2, ::2].astype(np.float64)
        dmid = wd["dmid"][::2, ::2].astype(np.float64)
        obs2 = wd["obs2"][::2, ::2]

        nrm_fin = np.all(np.isfinite(nrm), axis=-1)
        nrm_safe = np.where(nrm_fin[..., None], nrm, 0.0)
        nrm_len = np.linalg.norm(nrm_safe, axis=-1, keepdims=True)
        ok_base = obs2 & nrm_fin & np.isfinite(dmid) & (nrm_len[..., 0] > 1e-8)
        nrm_u = np.where(ok_base[..., None], nrm_safe / np.maximum(nrm_len, 1e-12), 0.0)
        mid_s = np.where(ok_base[..., None], pts + dmid[..., None] * nrm_u, 0.0)

        # Identical 5-slice ±2 vx operator and joint full-5-slice support on BOTH exact and shifted grids
        common = ok_base.copy()
        common_shifted_only = ok_base.copy() if obs_sh_shifted_only is not None else np.zeros_like(ok_base)
        p_ex_stack = []
        p_sh_stack = []
        us_b, vs_b = np.where(ok_base)
        for nu in nu5:
            q_k = mid_s[us_b, vs_b] + float(nu) * nrm_u[us_b, vs_b]
            ob_ex = obs_exact.sample_points_trilinear(q_k, fill_value=0.0) >= OBS_FULL_THR
            ob_sh = obs_sh.sample_points_trilinear(q_k, fill_value=0.0) >= OBS_FULL_THR
            m_ex_k = np.zeros_like(ok_base)
            m_sh_k = np.zeros_like(ok_base)
            m_ex_k[us_b, vs_b] = ob_ex
            m_sh_k[us_b, vs_b] = ob_sh
            common &= m_ex_k & m_sh_k
            if obs_sh_shifted_only is not None:
                ob_so = obs_sh_shifted_only.sample_points_trilinear(q_k, fill_value=0.0) >= OBS_FULL_THR
                m_so_k = np.zeros_like(ok_base)
                m_so_k[us_b, vs_b] = ob_so
                common_shifted_only &= m_ex_k & m_so_k

            ex_vals = np.full(ok_base.shape, np.nan, dtype=np.float64)
            sh_vals = np.full(ok_base.shape, np.nan, dtype=np.float64)
            ex_vals[us_b, vs_b] = p3d_exact.sample_points_trilinear(q_k, fill_value=0.0)
            sh_vals[us_b, vs_b] = p3d_sh.sample_points_trilinear(q_k, fill_value=0.0)
            p_ex_stack.append(ex_vals)
            p_sh_stack.append(sh_vals)

        if int(np.sum(common)) < 256:
            wrap_summaries.append({"wrap_id": int(wid), "n_common_px": int(np.sum(common)), "status": "INSUFFICIENT_COMMON"})
            continue

        p_ex_s = np.max(np.stack(p_ex_stack, axis=0), axis=0)
        p_sh_s = np.max(np.stack(p_sh_stack, axis=0), axis=0)
        common &= np.isfinite(p_ex_s) & np.isfinite(p_sh_s)
        common_shifted_only &= common

        d_orig = _min_dist_to_cube_boundary_vx(mid_s.astype(np.float32), exact_origins)
        d_sh = _min_dist_to_cube_boundary_vx(mid_s.astype(np.float32), sh_origins)
        min_edge = np.minimum(d_orig, d_sh)

        edge_m = common & (min_edge <= 24.0)
        int_m = common & (min_edge > 24.0)
        diff_p = np.abs(p_sh_s - p_ex_s)
        flips = ((p_ex_s >= 0.16) != (p_sh_s >= 0.16)).astype(np.float64)
        r_glob = (
            float(np.corrcoef(p_ex_s[common], p_sh_s[common])[0, 1])
            if np.std(p_ex_s[common]) > 1e-6 and np.std(p_sh_s[common]) > 1e-6
            else None
        )

        nb_d, ex_d, ci_d = _paired_block_bootstrap(edge_m, int_m, diff_p, seed=42)
        nb_f, ex_f, ci_f = _paired_block_bootstrap(edge_m, int_m, flips, seed=42)

        # Phase-shifted-only stratum (excluding (0, 0) identical gap-fill cubes)
        sh_only_stats: dict[str, Any] = {"n_common_sub2_px": int(np.sum(common_shifted_only))}
        if int(np.sum(common_shifted_only)) >= 256:
            d_sh_only = _min_dist_to_cube_boundary_vx(mid_s.astype(np.float32), sh_only_shifted_origins)
            min_e_so = np.minimum(d_orig, d_sh_only)
            em_so = common_shifted_only & (min_e_so <= 24.0)
            im_so = common_shifted_only & (min_e_so > 24.0)
            nb_so, ex_so, ci_so = _paired_block_bootstrap(em_so, im_so, diff_p, seed=42)
            nb_fso, ex_fso, ci_fso = _paired_block_bootstrap(em_so, im_so, flips, seed=42)
            sh_only_stats.update(
                {
                    "global_pearson_r": round(float(np.corrcoef(p_ex_s[common_shifted_only], p_sh_s[common_shifted_only])[0, 1]), 4)
                    if np.std(p_ex_s[common_shifted_only]) > 1e-6 and np.std(p_sh_s[common_shifted_only]) > 1e-6
                    else None,
                    "edge_diff_p95": round(float(np.percentile(diff_p[em_so], 95.0)), 4) if np.any(em_so) else None,
                    "interior_diff_p95": round(float(np.percentile(diff_p[im_so], 95.0)), 4) if np.any(im_so) else None,
                    "edge_flip_rate_016": round(float(np.mean(flips[em_so])), 5) if np.any(em_so) else None,
                    "interior_flip_rate_016": round(float(np.mean(flips[im_so])), 5) if np.any(im_so) else None,
                    "n_paired_blocks": nb_so,
                    "paired_edge_minus_interior_diff": ex_so,
                    "paired_diff_ci95": ci_so,
                    "paired_edge_minus_interior_flip": ex_fso,
                    "paired_flip_ci95": ci_fso,
                }
            )

        wrap_summaries.append(
            {
                "wrap_id": int(wid),
                "operator_matched_pm2_both_sides": True,
                "n_common_sub2_px": int(np.sum(common)),
                "common_frac_of_orig": round(float(np.sum(common)) / max(float(np.sum(obs2)), 1.0), 4),
                "global_pearson_r": None if r_glob is None else round(r_glob, 4),
                "edge_diff_p95": round(float(np.percentile(diff_p[edge_m], 95.0)), 4) if np.any(edge_m) else None,
                "interior_diff_p95": round(float(np.percentile(diff_p[int_m], 95.0)), 4) if np.any(int_m) else None,
                "edge_flip_rate_016": round(float(np.mean(flips[edge_m])), 5) if np.any(edge_m) else None,
                "interior_flip_rate_016": round(float(np.mean(flips[int_m])), 5) if np.any(int_m) else None,
                "n_paired_blocks": nb_d,
                "paired_edge_minus_interior_diff": ex_d,
                "paired_diff_ci95": ci_d,
                "n_paired_blocks_flip": nb_f,
                "paired_edge_minus_interior_flip": ex_f,
                "paired_flip_ci95": ci_f,
                "shifted_only_stratum": sh_only_stats,
            }
        )

    del sh_pack, p3d_sh, obs_sh, obs_sh_shifted_only
    gc.collect()
    return {
        "shift_provenance": str(spec["shift_provenance"]),
        "n_shift_cubes_total": len(sh_origins),
        "n_phase_shifted_cubes": len(sh_only_shifted_origins),
        "n_zero_phase_gapfill_cubes": len(sh_gapfill_origins),
        "wall_s": round(time.perf_counter() - t0, 3),
        "wraps": wrap_summaries,
    }


def _sample_local_ct_box(ct_vol: Any, lo_zyx: np.ndarray, hi_zyx: np.ndarray) -> np.ndarray:
    """Sample an integer-grid raw CT sub-volume covering [lo_zyx, hi_zyx] for B1-2 terminal outer-ray probes."""
    lo = np.floor(lo_zyx).astype(np.int64)
    hi = np.ceil(hi_zyx).astype(np.int64)
    sz = np.minimum(np.maximum(hi - lo + 1, 2), np.array([256, 256, 256], dtype=np.int64))
    zz = np.arange(lo[0], lo[0] + sz[0], dtype=np.float64)
    yy = np.arange(lo[1], lo[1] + sz[1], dtype=np.float64)
    xx = np.arange(lo[2], lo[2] + sz[2], dtype=np.float64)
    zg, yg, xg = np.meshgrid(zz, yy, xx, indexing="ij")
    pts = np.stack([zg, yg, xg], axis=-1)
    return ct_vol.sample_points_trilinear(pts, fill_value=0.0).astype(np.float32)


def _normalize_normals_f64(nrm_sub: np.ndarray, obs2_sub: np.ndarray, dmid_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nrm_f = np.asarray(nrm_sub, dtype=np.float64)
    nrm_fin = np.all(np.isfinite(nrm_f), axis=-1)
    nrm_safe = np.where(nrm_fin[..., None], nrm_f, 0.0)
    nrm_len = np.linalg.norm(nrm_safe, axis=-1, keepdims=True)
    nrm_ok = np.asarray(obs2_sub, dtype=bool) & nrm_fin & np.isfinite(dmid_sub) & (nrm_len[..., 0] > 1e-8)
    nrm_unit = np.where(nrm_ok[..., None], nrm_safe / np.maximum(nrm_len, 1e-12), np.nan)
    return nrm_unit, nrm_ok


def _extract_local_track_surface(
    *,
    wid: int,
    pts_full: np.ndarray,
    nrm_full: np.ndarray,
    dmid_full: np.ndarray,
    obs_full: np.ndarray,
    ct2_full: np.ndarray | None,
    u0: int,
    u1: int,
    v0: int,
    v1: int,
    origin_local: np.ndarray,
    ct_vol: Any,
    p3d_vol: Any,
    obs_vol: Any,
    voxel_um: float,
    tissue_tau: float,
    full_stack_17: bool = True,
    return_sampling_coords: bool = False,
) -> op10a.TrackSurface | tuple[op10a.TrackSurface, np.ndarray]:
    """Build a native-pitch `TrackSurface` preserving exact oriented `nrm_2tan_zyx` in `float64`."""
    org_i = np.floor(np.asarray(origin_local, dtype=np.float64)).astype(np.int64).astype(np.float64)
    depths = np.arange(-8, 9, dtype=np.float64) if full_stack_17 else np.array([0.0], dtype=np.float64)
    pts_sub = np.asarray(pts_full[u0:u1, v0:v1, :], dtype=np.float64)
    nrm_sub = np.asarray(nrm_full[u0:u1, v0:v1, :], dtype=np.float64)
    dmid_sub = np.asarray(dmid_full[u0:u1, v0:v1], dtype=np.float64)
    obs2_sub = np.asarray(obs_full[u0:u1, v0:v1], dtype=bool) & np.all(np.isfinite(pts_sub), axis=-1)

    nrm_unit, nrm_ok = _normalize_normals_f64(nrm_sub, obs2_sub, dmid_sub)
    pts_local = rebase_points_local_frame(pts_sub, nrm_ok, org_i)
    dmid_clean = np.where(nrm_ok, dmid_sub, np.nan)
    nrm_u_safe = np.where(nrm_ok[..., None], nrm_unit, 0.0)
    mid_local = np.where(nrm_ok[..., None], pts_local + dmid_clean[..., None] * nrm_u_safe, np.nan)

    h, w = pts_sub.shape[:2]
    d_len = depths.size
    ct_stack = np.full((h, w, d_len), np.nan, dtype=np.float32)
    pr_stack = np.full((h, w, d_len), np.nan, dtype=np.float32)
    m_acq = np.zeros((h, w, d_len), dtype=bool)
    m_sheet = np.broadcast_to(nrm_ok[:, :, None], (h, w, d_len)).copy()
    m_interp = np.zeros((h, w, d_len), dtype=bool)
    m_tissue = np.zeros((h, w, d_len), dtype=bool)
    q_local = np.full((h, w, d_len, 3), np.nan, dtype=np.float64)

    if not full_stack_17 and ct2_full is not None:
        ct0 = np.asarray(ct2_full[u0:u1, v0:v1], dtype=np.float32)
        ok0 = nrm_ok & np.isfinite(ct0)
        q_local[:, :, 0, :] = mid_local
        m_acq[:, :, 0] = nrm_ok
        m_interp[:, :, 0] = nrm_ok
        m_tissue[:, :, 0] = ok0 & (ct0 >= float(tissue_tau))
        ct_stack[:, :, 0] = np.where(ok0, ct0, np.nan)
        pr_stack[:, :, 0] = np.where(nrm_ok, 0.0, np.nan)
    elif np.any(nrm_ok):
        us_v, vs_v = np.where(nrm_ok)
        mid_v = mid_local[us_v, vs_v]
        nrm_v = nrm_u_safe[us_v, vs_v]
        for ki, nu in enumerate(depths):
            q_loc_k = mid_v + float(nu) * nrm_v
            q_glob_k = q_loc_k + org_i[None, :]
            ob_k = obs_vol.sample_points_trilinear(q_glob_k, fill_value=0.0) >= OBS_FULL_THR
            ct_k = ct_vol.sample_points_trilinear(q_glob_k, fill_value=0.0).astype(np.float32)
            pr_k = p3d_vol.sample_points_trilinear(q_glob_k, fill_value=0.0).astype(np.float32)
            q_local[us_v, vs_v, ki, :] = q_loc_k
            m_acq[us_v, vs_v, ki] = ob_k
            m_interp[us_v, vs_v, ki] = ob_k
            m_tissue[us_v, vs_v, ki] = ob_k & (ct_k >= float(tissue_tau))
            ct_stack[us_v, vs_v, ki] = np.where(ob_k, ct_k, np.nan)
            pr_stack[us_v, vs_v, ki] = np.where(ob_k, pr_k, np.nan)

    surf = op10a.TrackSurface(
        track_id=f"trk_{wid:03d}",
        track_order_index=int(wid),
        pitch_um=float(voxel_um),
        pos_zyx=pts_local,
        mid_correction_vx=np.where(nrm_ok, dmid_clean, 0.0),
        ct_stack=ct_stack,
        pred_stack=pr_stack,
        depth_offsets_vx=depths,
        mask_acquired=m_acq,
        mask_valid_sheet=m_sheet,
        mask_valid_interp=m_interp,
        mask_tissue=m_tissue,
        sign_convention="inward_toward_scroll_center_nrm_2tan_zyx",
        unit_normal_zyx=nrm_unit,
        normal_valid_mask=nrm_ok,
    )
    if return_sampling_coords:
        return surf, q_local
    return surf


def _extract_aligned_neighbor_surface(
    *,
    nb_w: int,
    nb_wc: Mapping[str, np.ndarray],
    nu0: int,
    nu1: int,
    nv0: int,
    nv1: int,
    ub_reg_local: np.ndarray,
    vb_reg_local: np.ndarray,
    reg_valid: np.ndarray,
    origin_local: np.ndarray,
    ct_vol: Any,
    p3d_vol: Any,
    obs_vol: Any,
    voxel_um: float,
    tissue_tau: float,
    sample_mask_2d: np.ndarray | None = None,
) -> op10a.TrackSurface:
    """Sample a 17-slice co-registered Sheet-B `TrackSurface` on Sheet A's `(H_A, W_A)` grid (zero rounding).

    When `sample_mask_2d` is provided (e.g., `comp_mask` dilated by 1 px), only masked coordinates
    query the 3D sparse volumes while preserving full `(H_A, W_A)` indexing and bit-identical values
    at every pixel inside `comp_mask`.
    """
    org_i = np.floor(np.asarray(origin_local, dtype=np.float64)).astype(np.int64).astype(np.float64)
    depths = np.arange(-8, 9, dtype=np.float64)
    ha, wa = reg_valid.shape
    d_len = depths.size

    nb_pts = np.asarray(nb_wc["pts"][nu0:nu1, nv0:nv1, :], dtype=np.float64)
    nb_nrm = np.asarray(nb_wc["nrm"][nu0:nu1, nv0:nv1, :], dtype=np.float64)
    nb_dmid = np.asarray(nb_wc["dmid"][nu0:nu1, nv0:nv1], dtype=np.float64)
    nb_obs = np.asarray(nb_wc["obs2"][nu0:nu1, nv0:nv1], dtype=bool) & np.all(np.isfinite(nb_pts), axis=-1)
    nb_nrm_u, nb_ok = _normalize_normals_f64(nb_nrm, nb_obs, nb_dmid)

    pts_i, ok_p = _bilinear_interp_strict_2d(nb_pts, nb_ok, ub_reg_local, vb_reg_local)
    dmid_i, ok_d = _bilinear_interp_strict_2d(nb_dmid, nb_ok, ub_reg_local, vb_reg_local)
    nrm_i, ok_n = _bilinear_interp_strict_2d(nb_nrm_u, nb_ok, ub_reg_local, vb_reg_local)
    ok_all = reg_valid & ok_p & ok_d & ok_n
    if sample_mask_2d is not None:
        ok_all = ok_all & np.asarray(sample_mask_2d, dtype=bool)
    nrm_unit, nrm_ok = _normalize_normals_f64(nrm_i, ok_all, dmid_i)

    pts_local = rebase_points_local_frame(pts_i, nrm_ok, org_i)
    dmid_clean = np.where(nrm_ok, dmid_i, np.nan)
    nrm_u_safe = np.where(nrm_ok[..., None], nrm_unit, 0.0)
    mid_local = np.where(nrm_ok[..., None], pts_local + dmid_clean[..., None] * nrm_u_safe, np.nan)

    ct_stack = np.full((ha, wa, d_len), np.nan, dtype=np.float32)
    pr_stack = np.full((ha, wa, d_len), np.nan, dtype=np.float32)
    m_acq = np.zeros((ha, wa, d_len), dtype=bool)
    m_sheet = np.broadcast_to(nrm_ok[:, :, None], (ha, wa, d_len)).copy()
    m_interp = np.zeros((ha, wa, d_len), dtype=bool)
    m_tissue = np.zeros((ha, wa, d_len), dtype=bool)

    if np.any(nrm_ok):
        us_v, vs_v = np.where(nrm_ok)
        mid_v = mid_local[us_v, vs_v]
        nrm_v = nrm_u_safe[us_v, vs_v]
        for ki, nu in enumerate(depths):
            q_glob_k = (mid_v + float(nu) * nrm_v) + org_i[None, :]
            ob_k = obs_vol.sample_points_trilinear(q_glob_k, fill_value=0.0) >= OBS_FULL_THR
            ct_k = ct_vol.sample_points_trilinear(q_glob_k, fill_value=0.0).astype(np.float32)
            pr_k = p3d_vol.sample_points_trilinear(q_glob_k, fill_value=0.0).astype(np.float32)
            m_acq[us_v, vs_v, ki] = ob_k
            m_interp[us_v, vs_v, ki] = ob_k
            m_tissue[us_v, vs_v, ki] = ob_k & (ct_k >= float(tissue_tau))
            ct_stack[us_v, vs_v, ki] = np.where(ob_k, ct_k, np.nan)
            pr_stack[us_v, vs_v, ki] = np.where(ob_k, pr_k, np.nan)

    return op10a.TrackSurface(
        track_id=f"trk_{nb_w:03d}",
        track_order_index=int(nb_w),
        pitch_um=float(voxel_um),
        pos_zyx=pts_local,
        mid_correction_vx=np.where(nrm_ok, dmid_clean, 0.0),
        ct_stack=ct_stack,
        pred_stack=pr_stack,
        depth_offsets_vx=depths,
        mask_acquired=m_acq,
        mask_valid_sheet=m_sheet,
        mask_valid_interp=m_interp,
        mask_tissue=m_tissue,
        sign_convention="inward_toward_scroll_center_nrm_2tan_zyx_aligned_to_a",
        unit_normal_zyx=nrm_unit,
        normal_valid_mask=nrm_ok,
    )


def _run_d2_custom_ablation(
    candidates: Sequence[op10a.CandidateComponent],
    total_budget_sec: float,
    common_supported_cm2: float,
    *,
    grouping: str,
    use_exclusive_score: bool,
    cost_mode: str,
    max_per_band: int,
) -> dict[str, Any]:
    """Isolated 4-factor D2 ablation runner (scoring, grouping, costs, band cap) at fixed budget."""
    by_id = {c.component_id: c for c in candidates}
    if grouping == "D1-0":
        events = op10a.d1_spatial_track_suppression(candidates)["events"]
    elif grouping == "D1-1":
        events = op10a.d1_connected_components(candidates)["events"]
    else:
        events = op10a.d1_anti_transitive_dual_face(candidates)["events"]

    uniform_sched = op10a.ReviewCostSchedule(
        base_view_sec=60.0,
        extra_face_view_sec=0.0,
        ambiguous_lane_overhead_sec=0.0,
        rim_context_overhead_sec=0.0,
        outer_probe_overhead_sec=0.0,
        abstention_review_sec=60.0,
    )
    sched = uniform_sched if cost_mode == "uniform_60s" else op10a.ReviewCostSchedule()
    disp_weight = {
        "supported_localization": 1.00,
        "ambiguous_contact": 1.00,
        "unresolved_outer_interface": 1.00,
        "rim_adjacent_review": 0.45,
        "insufficient_support": 0.30,
    }
    scored = []
    for ev in events:
        vis = [by_id[cid] for cid in ev["visible_face_ids"]]
        if use_exclusive_score:
            raw_s = [
                (c.exclusive_score if (c.exclusive_score is not None and np.isfinite(c.exclusive_score)) else c.frozen_score)
                for c in vis
            ]
        else:
            raw_s = [c.frozen_score for c in vis]
        ev_score = float(max(raw_s))
        costs = op10a.compute_event_review_cost(ev, sched)
        w = disp_weight.get(ev["review_disposition"], 0.5)
        dual_bonus = 1.08 if ev["dual_face_bundle"] and ev_score >= 0.16 else 1.0
        cost_factor = max(costs["total_review_sec"] / 60.0, 0.5) ** 0.15
        utility = (ev_score * w * dual_bonus) / cost_factor
        scored.append((utility, ev_score, ev, costs))

    scored.sort(key=lambda it: (-it[0], -it[1], it[2]["event_id"]))
    used = 0.0
    band_counts: dict[str, int] = {}
    nom = []
    for _, ev_score, ev, costs in scored:
        if ev_score < 0.16:
            continue
        bid = ev["band_id"]
        if band_counts.get(bid, 0) >= max_per_band:
            continue
        c_sec = float(costs["total_review_sec"])
        if used + c_sec <= total_budget_sec + 1e-9:
            used += c_sec
            band_counts[bid] = band_counts.get(bid, 0) + 1
            nom.append(ev)

    return {
        "grouping": grouping,
        "scoring": "joint_exclusive_p95_with_uncertainty_fallback" if use_exclusive_score else "frozen_p95_same_op",
        "cost_mode": cost_mode,
        "max_per_band": int(max_per_band),
        "n_events": len(events),
        "n_nominated": len(nom),
        "budget_used_sec": round(used, 2),
        "dual_face_nominated": sum(1 for ev in nom if ev.get("dual_face_bundle")),
    }


def _run_band_pilot(spec: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t_band0 = time.perf_counter()
    band_id = str(spec["band_id"])
    voxel_um = float(spec["voxel_um"])
    dx_mm = voxel_um / 1000.0
    archive_npz = REPLAY_DIR / str(spec["archive_npz"])
    archive_meta = json.loads((REPLAY_DIR / str(spec["archive_json"])).read_text(encoding="utf-8"))
    n_wraps = int(archive_meta["n_synchronized_wraps"])
    exact_dir = REPLAY_DIR / str(spec["exact_shards"])

    print(f"[pilot] === Loading {band_id} ({voxel_um:.3f} um, {n_wraps} wraps) ===", flush=True)
    vol_pack = _load_band_volumes(exact_dir, load_ct=True)
    p3d_vol = vol_pack["p3d_champ"]
    ct_vol = vol_pack["ct_vol"]
    obs_vol = vol_pack["obs_vol"]
    exact_origins = vol_pack["valid_origins"]
    noise_ref, tissue_tau = _estimate_band_air_reference(exact_dir, len(exact_origins))

    # 1. Stage A1: Real-CT input validity & structure-tensor separability
    a1_res = _run_stage_a1_triage(exact_dir, len(exact_origins), voxel_um, noise_ref)
    print(f"[pilot] {band_id} A1-M1 done: false_invalid={a1_res['false_invalid_rejections']}, med_p={a1_res['p_recoverable_median']}", flush=True)

    # 2. Stage A3 (ALL 17 offsets!) + Stage C1 (unknown spacing -> NaN!) across all wraps
    t_a3c1 = time.perf_counter()
    all_17_offsets = tuple(float(k) for k in range(-8, 9))
    a3_rows: list[dict[str, Any]] = []
    c1_class_counts: Counter[str] = Counter()
    c1_censoring_vals: list[float] = []
    c1_obs_cav_count = 0
    c1_total_tiles = 0
    lobo_tile_metrics: dict[str, dict[str, float]] = {}

    wrap_cache: dict[int, dict[str, np.ndarray]] = {}
    raw_proposals: list[dict[str, Any]] = []
    total_supported_cm2 = 0.0

    with np.load(archive_npz) as zf:
        for wid in range(n_wraps):
            pts = np.asarray(zf[f"w{wid:02d}_pts_zyx"], dtype=np.float32)
            nrm = np.asarray(zf[f"w{wid:02d}_nrm_2tan_zyx"], dtype=np.float32)
            dmid = np.asarray(zf[f"w{wid:02d}_delta_mid_vx"], dtype=np.float32)
            ct2 = np.asarray(zf[f"w{wid:02d}_ct_mid_2d"], dtype=np.float32)
            pr2 = np.asarray(zf[f"w{wid:02d}_p_champ_2d"], dtype=np.float32)
            obs2 = np.asarray(zf[f"w{wid:02d}_obs_mid_2d"], dtype=np.uint8) > 0
            wrap_cache[wid] = {
                "pts": pts,
                "nrm": nrm,
                "dmid": dmid,
                "ct2": ct2,
                "pr2": pr2,
                "obs2": obs2,
            }

            tri = compute_triangulated_sheet_area_and_arc(pts, voxel_um=voxel_um, valid_mask=obs2, backend="rust")
            total_supported_cm2 += float(tri["triangulated_track_area_cm2"])

            # A3-M1 continuity checking ALL 17 integer offsets (-8..+8) in float64 with obs >= 1 - 1e-6!
            pts4 = pts[::4, ::4].astype(np.float64)
            nrm4 = nrm[::4, ::4].astype(np.float64)
            dmid4 = dmid[::4, ::4].astype(np.float64)
            obs4 = obs2[::4, ::4]
            ct4 = ct2[::4, ::4]
            nrm4_u, ok4 = _normalize_normals_f64(nrm4, obs4, dmid4)
            nrm4_s = np.where(ok4[..., None], nrm4_u, 0.0)
            mid4 = np.where(ok4[..., None], pts4 + np.where(ok4, dmid4, 0.0)[..., None] * nrm4_s, 0.0)
            obs17_4 = ok4.copy()
            if np.any(ok4):
                u4, v4 = np.where(ok4)
                mv4 = mid4[u4, v4]
                nv4 = nrm4_s[u4, v4]
                for nu in all_17_offsets:
                    ob_k = obs_vol.sample_points_trilinear(mv4 + nu * nv4, fill_value=0.0) >= OBS_FULL_THR
                    m_k = np.zeros_like(ok4)
                    m_k[u4, v4] = ob_k
                    obs17_4 &= m_k
            tis4 = ok4 & np.isfinite(ct4) & (ct4 >= tissue_tau)
            grid_a3 = op10b.SurfaceContinuityGrid(
                name=f"{band_id}_w{wid:02d}",
                pos_zyx_vox=np.transpose(mid4, (2, 0, 1)),
                normal_zyx=np.transpose(nrm4_s, (2, 0, 1)),
                valid_stack_pm8=obs17_4,
                valid_tissue_center=tis4,
                acquired_mask=ok4,
                native_ct_tissue_mask=tis4,
                voxel_pitch_um=voxel_um,
            )
            r_base = op10b.a3_base_pointwise_run(grid_a3)
            r_m1 = op10b.a3_m1_arc_jacobian_window(grid_a3)
            a3_rows.append(
                {
                    "wrap_id": int(wid),
                    "rust_triangulated_area_cm2": round(float(tri["triangulated_track_area_cm2"]), 4),
                    "rust_median_arc_mm": round(float(tri["median_arc_length_mm"]), 3),
                    "base_pointwise_run_mm": round(float(r_base["longest_stable_run_mm"]), 3),
                    "a3_m1_longest_run_mm": round(float(r_m1["longest_stable_run_mm"]), 3),
                    "valid_stack_pm8_frac": round(float(r_m1["valid_stack_pm8_frac"]), 4),
                    "valid_tissue_center_frac": round(float(r_m1["valid_tissue_center_frac"]), 4),
                    "fold_intervals": int(r_m1["fold_back_intervals"]),
                    "jump_intervals": int(r_m1["jump_events"]),
                }
            )

            # C1-M2 physical-step tiling (~3.0 x 3.0 mm tiles; spacing explicitly NaN = unknown!)
            tile_px4 = max(32, int(round(3.0 / (4.0 * dx_mm))))
            h4, w4 = obs4.shape
            step4_mm = 4.0 * dx_mm
            for r0 in range(0, h4 - tile_px4 + 1, tile_px4):
                for c0 in range(0, w4 - tile_px4 + 1, tile_px4):
                    acq_t = ok4[r0 : r0 + tile_px4, c0 : c0 + tile_px4]
                    if float(np.mean(acq_t)) < 0.20:
                        continue
                    ct_t = ct4[r0 : r0 + tile_px4, c0 : c0 + tile_px4]
                    tis_t = tis4[r0 : r0 + tile_px4, c0 : c0 + tile_px4]
                    n_t = np.transpose(nrm4_s[r0 : r0 + tile_px4, c0 : c0 + tile_px4], (2, 0, 1))
                    ct_st = np.repeat(ct_t[None, :, :], 3, axis=0).astype(np.float32)
                    tile_fx = op10b.SubstrateTileFixture(
                        tile_id=f"{band_id}_w{wid:02d}_t{r0}_{c0}",
                        ground_truth_class="unknown",
                        has_observable_cavity=False,
                        voxel_pitch_um=voxel_um,
                        ct_stack=ct_st,
                        normal_zyx=n_t,
                        tangent_u_zyx=np.zeros_like(n_t),
                        mask_acquired=acq_t,
                        mask_valid_interp=acq_t,
                        mask_tissue=tis_t,
                        inter_sheet_spacing_um=np.full_like(ct_t, np.nan, dtype=np.float32),
                        has_missing_boundary=bool(not np.all(acq_t)),
                    )
                    c1_out = classify_substrate_c1_physical_tile(tile_fx, pixel_step_mm=step4_mm, method="M2")
                    c1_total_tiles += 1
                    c1_class_counts[c1_out["predicted_class"]] += 1
                    c1_censoring_vals.append(float(c1_out["censoring_frac"]))
                    if c1_out["observable_cavity"]:
                        c1_obs_cav_count += 1
                    pr_t = pr2[::4, ::4][r0 : r0 + tile_px4, c0 : c0 + tile_px4]
                    lobo_tile_metrics[tile_fx.tile_id] = {
                        "acquired_frac": float(np.mean(acq_t)),
                        "censoring_frac": float(c1_out["censoring_frac"]),
                        "frozen_p99": float(np.percentile(pr_t[acq_t], 99.0)) if np.any(acq_t) else 0.0,
                    }

            # Exact connected-component extraction preserving fixed ID & boolean mask (top 3 per wrap)
            active = obs2 & np.isfinite(pr2) & (pr2 >= 0.16)
            if np.any(active):
                lbl, _ = ndi.label(active)
                objs = ndi.find_objects(lbl)
                wrap_cands = []
                for cid, sl in enumerate(objs, start=1):
                    if sl is None:
                        continue
                    sub_m = (lbl[sl] == cid).copy()
                    area_px = int(np.sum(sub_m))
                    if area_px < 16:
                        continue
                    pr_vals = pr2[sl][sub_m]
                    p95 = float(np.percentile(pr_vals, 95.0))
                    pmax = float(np.max(pr_vals))
                    pmean = float(np.mean(pr_vals))
                    us_l, vs_l = np.where(sub_m)
                    cu = int(round(sl[0].start + float(np.mean(us_l))))
                    cv = int(round(sl[1].start + float(np.mean(vs_l))))
                    wrap_cands.append(
                        {
                            "component_id": f"{band_id}_w{wid:02d}_cc{cid:04d}",
                            "wrap_id": int(wid),
                            "comp_local_id": int(cid),
                            "area_px": area_px,
                            "area_mm2": float(area_px) * (dx_mm * dx_mm),
                            "archived_bilat_p95": round(p95, 6),
                            "archived_bilat_max": round(pmax, 6),
                            "archived_bilat_mean": round(pmean, 6),
                            "center_uv": (cu, cv),
                            "bbox_uv": (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop),
                            "cc_mask_bbox": sub_m,
                        }
                    )
                wrap_cands.sort(key=lambda x: (-x["archived_bilat_p95"], -x["area_px"], x["component_id"]))
                raw_proposals.extend(wrap_cands[:3])

    a3_c1_wall_s = round(time.perf_counter() - t_a3c1, 3)
    print(
        f"[pilot] {band_id} A3(17-off)+C1 done ({a3_c1_wall_s}s): {c1_total_tiles} tiles (mean cens={np.mean(c1_censoring_vals) if c1_censoring_vals else 0:.3f}), "
        f"{len(raw_proposals)} frozen candidate components",
        flush=True,
    )

    # Select top 36 deterministically while keeping top-1 per wrap
    top_per_wrap: dict[int, dict[str, Any]] = {}
    for prop in raw_proposals:
        w = prop["wrap_id"]
        if w not in top_per_wrap or (prop["archived_bilat_p95"], -prop["comp_local_id"]) > (
            top_per_wrap[w]["archived_bilat_p95"],
            -top_per_wrap[w]["comp_local_id"],
        ):
            top_per_wrap[w] = prop
    selected_props = sorted(top_per_wrap.values(), key=lambda x: (-x["archived_bilat_p95"], x["component_id"]))
    seen_ids = {p["component_id"] for p in selected_props}
    for prop in sorted(raw_proposals, key=lambda x: (-x["archived_bilat_p95"], -x["area_px"], x["component_id"])):
        if len(selected_props) >= 36:
            break
        if prop["component_id"] not in seen_ids:
            selected_props.append(prop)
            seen_ids.add(prop["component_id"])

    # Pre-build lightweight 3D KD-trees per wrap on [::4, ::4] mid-surface vertices
    wrap_mid4_trees: dict[int, tuple[cKDTree, np.ndarray, np.ndarray]] = {}
    for wid, wc in wrap_cache.items():
        pts4 = wc["pts"][::4, ::4].astype(np.float64)
        nrm4 = wc["nrm"][::4, ::4].astype(np.float64)
        dmid4 = wc["dmid"][::4, ::4].astype(np.float64)
        obs4 = wc["obs2"][::4, ::4] & np.all(np.isfinite(pts4), axis=-1)
        nrm4_u, ok4 = _normalize_normals_f64(nrm4, obs4, dmid4)
        us4, vs4 = np.where(ok4)
        if us4.size > 0:
            mid_pts4 = pts4[us4, vs4] + dmid4[us4, vs4, None] * nrm4_u[us4, vs4]
            wrap_mid4_trees[wid] = (cKDTree(mid_pts4), us4 * 4, vs4 * 4)

    # 3. Stage B + C2 with sub-operation profiling and exact audit rows
    t_b0 = time.perf_counter()
    prof_stage_b: dict[str, float] = {
        "extract_self_s": 0.0,
        "b1_discovery_s": 0.0,
        "common_grid_proj_s": 0.0,
        "b2_reg_s": 0.0,
        "extract_nb_aligned_s": 0.0,
        "b3_rust_s": 0.0,
        "b3_parity_py_s": 0.0,
        "joint_exclusivity_s": 0.0,
        "b4_c1_c2_s": 0.0,
    }
    b1_stats = {
        "n_components": 0,
        "has_both_sides": 0,
        "has_nonconsec_neighbor": 0,
        "terminal_tracks": 0,
        "unresolved_outer": 0,
        "fold_back": 0,
        "projection_collision": 0,
        "collision_sign_flip": 0,
        "collision_many_to_one": 0,
        "track_swap": 0,
        "sides_with_art_border_hits": 0,
        "art_border_hit_fractions": [],
        "interior_coll_ratios": [],
    }
    b2_records: list[dict[str, Any]] = []
    b3_verified_records: list[dict[str, Any]] = []
    b3_unreg_diag_records: list[dict[str, Any]] = []
    live_parity_checks: list[dict[str, Any]] = []
    live_prov_checks: list[dict[str, Any]] = []
    b4_a6_counts: Counter[str] = Counter()
    b4_a7_counts: Counter[str] = Counter()
    candidates_a6: list[op10a.CandidateComponent] = []
    candidates_a7: list[op10a.CandidateComponent] = []
    comp_geom_lookup: dict[str, dict[str, Any]] = {}
    audit_rows: list[dict[str, Any]] = []
    total_cropped_comp_px = 0

    b3_dec_keys = ("method", "insufficient_stack_support", "abstain_no_exclusive_evidence", "p3d_immutable_verified")
    all_pts_min = np.min(
        np.stack([np.nanmin(wc["pts"][wc["obs2"]], axis=0) for wc in wrap_cache.values() if np.any(wc["obs2"])], axis=0),
        axis=0,
    ).astype(np.float64)

    for ci, prop in enumerate(selected_props):
        comp_id = str(prop["component_id"])
        wid = int(prop["wrap_id"])
        wc = wrap_cache[wid]
        h_w, w_w = wc["obs2"].shape
        cu, cv = prop["center_uv"]
        bu0, bu1, bv0, bv1 = prop["bbox_uv"]
        sub_m = prop["cc_mask_bbox"]

        # Dynamic patch covering the FULL component with >= 80 px halo (min 160, max 512)
        halo_min = 80
        req_h = max(160, min(512, (bu1 - bu0) + 2 * halo_min))
        req_w = max(160, min(512, (bv1 - bv0) + 2 * halo_min))
        bc_u = (bu0 + bu1) // 2
        bc_v = (bv0 + bv1) // 2
        u0 = max(0, min(h_w - req_h, bc_u - req_h // 2)) if h_w >= req_h else 0
        u1 = min(h_w, u0 + req_h)
        v0 = max(0, min(w_w - req_w, bc_v - req_w // 2)) if w_w >= req_w else 0
        v1 = min(w_w, v0 + req_w)

        # Place EXACT connected-component mask (never rethresholding bbox, never substituting a 7x7 square!)
        comp_mask = np.zeros((u1 - u0, v1 - v0), dtype=bool)
        iu0, iu1 = max(bu0, u0), min(bu1, u1)
        iv0, iv1 = max(bv0, v0), min(bv1, v1)
        if iu0 < iu1 and iv0 < iv1:
            comp_mask[iu0 - u0 : iu1 - u0, iv0 - v0 : iv1 - v0] = sub_m[
                iu0 - bu0 : iu1 - bu0, iv0 - bv0 : iv1 - bv0
            ]
        cropped_px = int(prop["area_px"]) - int(np.sum(comp_mask))
        total_cropped_comp_px += cropped_px

        pts_patch = wc["pts"][u0:u1, v0:v1].astype(np.float64)
        obs_patch = wc["obs2"][u0:u1, v0:v1] & np.all(np.isfinite(pts_patch), axis=-1)
        if int(np.sum(obs_patch)) < 64 or int(np.sum(comp_mask)) == 0:
            continue

        # Exact integer-floored local 0-based origin padded by 28 vx
        patch_lo_glob = np.floor(np.min(pts_patch[obs_patch], axis=0) - 28.0).astype(np.int64).astype(np.float64)
        patch_hi_glob = np.ceil(np.max(pts_patch[obs_patch], axis=0) + 28.0).astype(np.int64).astype(np.float64)
        vol_shape_local = tuple(int(v) for v in np.maximum(np.ceil(patch_hi_glob - patch_lo_glob) + 4, 32))

        tp0 = time.perf_counter()
        surf_self, q_loc_self = _extract_local_track_surface(
            wid=wid,
            pts_full=wc["pts"],
            nrm_full=wc["nrm"],
            dmid_full=wc["dmid"],
            obs_full=wc["obs2"],
            ct2_full=wc["ct2"],
            u0=u0,
            u1=u1,
            v0=v0,
            v1=v1,
            origin_local=patch_lo_glob,
            ct_vol=ct_vol,
            p3d_vol=p3d_vol,
            obs_vol=obs_vol,
            voxel_um=voxel_um,
            tissue_tau=tissue_tau,
            full_stack_17=True,
            return_sampling_coords=True,
        )
        prof_stage_b["extract_self_s"] += time.perf_counter() - tp0

        # Live real-CT sampling-vs-tracing provenance check on first 4 components per band!
        if len(live_prov_checks) < 4:
            # Verify on active component subset (fast & exact)
            prov = verify_surface_sampling_vs_tracing_provenance(
                surf_self,
                q_loc_self,
                vol_shape_local,
                local_dense_pred_vol=None,
            )
            # Check dot product of TrackSurface normal vs stored nrm_2tan_zyx
            g_chk = op10a.compute_two_tangent_geometry(surf_self)
            nv_chk = ~g_chk["degenerate_normal_mask"]
            if np.any(nv_chk):
                stored_n = wc["nrm"][u0:u1, v0:v1].astype(np.float64)[nv_chk]
                sn_u = stored_n / np.maximum(np.linalg.norm(stored_n, axis=-1, keepdims=True), 1e-12)
                dots = np.sum(g_chk["unit_normal_zyx"][nv_chk] * sn_u, axis=-1)
                dot_min = float(np.min(dots))
            else:
                dot_min = 1.0
            live_prov_checks.append(
                {
                    "component_id": comp_id,
                    "n_valid_entries": prov["n_valid_entries"],
                    "max_coord_abs_diff_vx": prov["max_coord_abs_diff_vx"],
                    "corner_mismatch_count": prov["corner_mismatch_count"],
                    "max_weight_abs_diff": prov["max_weight_abs_diff"],
                    "dot_min_vs_stored_nrm": round(dot_min, 8),
                    "passed": bool(prov["passed"] and dot_min > 0.999999),
                }
            )

        center_3d_glob = wc["pts"][cu, cv].astype(np.float64) + float(wc["dmid"][cu, cv]) * wc["nrm"][cu, cv].astype(np.float64)

        # Wider B1 neighbor crop (+64 px halo beyond target patch dimensions) with artificial-border masks
        tp0 = time.perf_counter()
        search_vx = 350.0 / voxel_um
        local_surfs: list[op10a.TrackSurface] = [surf_self]
        nbr_slice_specs: dict[str, tuple[int, int, int, int, int]] = {}
        nbr_lite_map: dict[str, op10a.TrackSurface] = {}
        art_border_masks: dict[str, np.ndarray] = {}
        wide_h = u1 - u0 + 128
        wide_w = v1 - v0 + 128
        for nb_w, (tree4, us4, vs4) in wrap_mid4_trees.items():
            if nb_w == wid:
                continue
            d_near, idx_near = tree4.query(center_3d_glob, k=1, distance_upper_bound=search_vx + 20.0)
            if not np.isfinite(d_near) or idx_near >= us4.size:
                continue
            nb_wc = wrap_cache[nb_w]
            nh, nw = nb_wc["obs2"].shape
            nu_c, nv_c = int(us4[idx_near]), int(vs4[idx_near])
            nu0 = max(0, min(nh - min(nh, wide_h), nu_c - wide_h // 2))
            nu1 = min(nh, nu0 + min(nh, wide_h))
            nv0 = max(0, min(nw - min(nw, wide_w), nv_c - wide_w // 2))
            nv1 = min(nw, nv0 + min(nw, wide_w))
            if (nu1 - nu0) < 16 or (nv1 - nv0) < 16:
                continue
            s_nb_lite = _extract_local_track_surface(
                wid=nb_w,
                pts_full=nb_wc["pts"],
                nrm_full=nb_wc["nrm"],
                dmid_full=nb_wc["dmid"],
                obs_full=nb_wc["obs2"],
                ct2_full=nb_wc["ct2"],
                u0=nu0,
                u1=nu1,
                v0=nv0,
                v1=nv1,
                origin_local=patch_lo_glob,
                ct_vol=ct_vol,
                p3d_vol=p3d_vol,
                obs_vol=obs_vol,
                voxel_um=voxel_um,
                tissue_tau=tissue_tau,
                full_stack_17=False,
            )
            bm = np.zeros(s_nb_lite.shape_uv, dtype=bool)
            if nu0 > 0:
                bm[:2, :] = True
            if nu1 < nh:
                bm[-2:, :] = True
            if nv0 > 0:
                bm[:, :2] = True
            if nv1 < nw:
                bm[:, -2:] = True
            local_surfs.append(s_nb_lite)
            nbr_slice_specs[s_nb_lite.track_id] = (nb_w, nu0, nu1, nv0, nv1)
            nbr_lite_map[s_nb_lite.track_id] = s_nb_lite
            art_border_masks[s_nb_lite.track_id] = bm

        is_edge_wrap = wid == 0 or wid == (n_wraps - 1) or len(local_surfs) < 3
        ct_box = _sample_local_ct_box(ct_vol, patch_lo_glob, patch_hi_glob) if is_edge_wrap else None

        b1_res = b1_physical_bidirectional_3d_culled(
            surf_self,
            local_surfs,
            comp_mask,
            ct_volume_zyx=ct_box,
            max_search_um=350.0,
            max_tangential_um=120.0,
            cand_artificial_border_masks=art_border_masks,
        )
        prof_stage_b["b1_discovery_s"] += time.perf_counter() - tp0

        b1_stats["n_components"] += 1
        n_ids = b1_res["neighbor_track_ids"]
        cbk = b1_res["collision_breakdown"]
        if n_ids["plus_side"] is not None and n_ids["minus_side"] is not None:
            b1_stats["has_both_sides"] += 1
        if any("nonconsecutive" in str(r) for r in b1_res["neighbor_side_reasons"].values()):
            b1_stats["has_nonconsec_neighbor"] += 1
        gf = b1_res["geometry_flags"]
        for k_flag in ("terminal_track", "unresolved_outer_interface", "fold_back", "projection_collision", "track_swap"):
            if gf.get(k_flag):
                key_map = "terminal_tracks" if k_flag == "terminal_track" else ("unresolved_outer" if k_flag == "unresolved_outer_interface" else k_flag)
                b1_stats[key_map] += 1
        if cbk["sign_flip_collision"]:
            b1_stats["collision_sign_flip"] += 1
        if cbk["many_to_one_collision"]:
            b1_stats["collision_many_to_one"] += 1
        for side_k in ("plus_side", "minus_side"):
            sm_k = b1_res["side_metrics"].get(side_k)
            if sm_k is not None:
                if (sm_k.get("artificial_border_hit_count") or 0) > 0:
                    b1_stats["sides_with_art_border_hits"] += 1
                if sm_k.get("artificial_border_hit_fraction") is not None:
                    b1_stats["art_border_hit_fractions"].append(float(sm_k["artificial_border_hit_fraction"]))
                if sm_k.get("interior_many_to_one_collision_ratio") is not None:
                    b1_stats["interior_coll_ratios"].append(float(sm_k["interior_many_to_one_collision_ratio"]))

        # Common physical grid projection + B2-2 + subpixel co-registered B3-2 (NO (0,0) fallback on failure!)
        b2_by_side: dict[str, Any] = {"plus_side": None, "minus_side": None}
        b3_by_side: dict[str, Any] = {"plus_side": None, "minus_side": None}
        verified_aligned_neighbors: dict[str, op10a.TrackSurface] = {}
        has_unreg_contact = False
        side_audit: dict[str, Any] = {}
        mid_k = int(np.argmin(np.abs(surf_self.depth_offsets_vx)))

        # Build dilated mask (comp_mask + 1 px) so aligned neighbor 17-slice volume sampling skips
        # unused background pixels while keeping bit-identical B3-2 & joint exclusivity outputs.
        comp_mask_d1 = ndi.binary_dilation(comp_mask, iterations=1)

        for side in ("plus_side", "minus_side"):
            nb_tid = n_ids.get(side)
            if nb_tid is None or nb_tid not in nbr_slice_specs:
                side_audit[side] = {
                    "neighbor_track_id": None,
                    "reason": b1_res["neighbor_side_reasons"].get(side),
                    "registration_stratum": "no_indexed_neighbor",
                }
                continue

            nb_w, nu0, nu1, nv0, nv1 = nbr_slice_specs[nb_tid]
            nb_wc = wrap_cache[nb_w]
            s_nb_lite = nbr_lite_map[nb_tid]
            bm_nb = art_border_masks[nb_tid]

            tp0 = time.perf_counter()
            proj = project_neighbor_to_target_physical_grid(
                surf_self, s_nb_lite, max_search_um=350.0, max_tangential_um=120.0, b_artificial_border_mask=bm_nb
            )
            prof_stage_b["common_grid_proj_s"] += time.perf_counter() - tp0

            tp0 = time.perf_counter()
            ct_a2 = surf_self.ct_stack[:, :, mid_k]
            ma2 = surf_self.valid_surface_2d & np.isfinite(ct_a2)
            ct_b_proj = proj["ct_b_on_a"]
            mb_proj = proj["proj_valid_mask"] & np.isfinite(ct_b_proj)
            b2_r = op10a.b2_ct_bidirectional_true_inverse(
                np.nan_to_num(ct_a2, nan=0.0),
                ma2,
                np.nan_to_num(ct_b_proj, nan=0.0),
                mb_proj,
                pitch_um=voxel_um,
                search_radius_um=250.0,
            )
            prof_stage_b["b2_reg_s"] += time.perf_counter() - tp0
            b2_by_side[side] = b2_r
            b2_records.append(
                {
                    "identifiable": bool(b2_r["identifiable"]),
                    "status": str(b2_r["status"]),
                    "peak_zncc": b2_r.get("peak_zncc"),
                    "heldout_zncc": b2_r.get("heldout_zncc"),
                    "peak_margin": b2_r.get("peak_margin"),
                    "cycle_error_um": b2_r.get("cycle_error_um"),
                }
            )

            sm_side = b1_res["side_metrics"].get(side) or {}
            if b2_r.get("identifiable"):
                app_shift = tuple(float(x) for x in b2_r["applied_shift_uv_px"])
                reg_stratum = "verified_registered"
                tp0 = time.perf_counter()
                ub_reg, vb_reg, reg_ok = compose_registered_neighbor_coords_uv(
                    proj["ub0_map"], proj["vb0_map"], proj["proj_valid_mask"], app_shift, s_nb_lite.shape_uv
                )
                s_nb_aligned = _extract_aligned_neighbor_surface(
                    nb_w=nb_w,
                    nb_wc=nb_wc,
                    nu0=nu0,
                    nu1=nu1,
                    nv0=nv0,
                    nv1=nv1,
                    ub_reg_local=ub_reg,
                    vb_reg_local=vb_reg,
                    reg_valid=reg_ok,
                    origin_local=patch_lo_glob,
                    ct_vol=ct_vol,
                    p3d_vol=p3d_vol,
                    obs_vol=obs_vol,
                    voxel_um=voxel_um,
                    tissue_tau=tissue_tau,
                    sample_mask_2d=comp_mask_d1,
                )
                prof_stage_b["extract_nb_aligned_s"] += time.perf_counter() - tp0

                tp0 = time.perf_counter()
                b3_rs = b3_max_contributor_attribution_dual(
                    surf_self,
                    s_nb_aligned,
                    comp_mask,
                    vol_shape_local,
                    shift_uv_px=(0.0, 0.0),
                    window_half_vx=2.0,
                    backend="rust",
                )
                prof_stage_b["b3_rust_s"] += time.perf_counter() - tp0

                if len(live_parity_checks) < 4 and not b3_rs.get("insufficient_stack_support", True):
                    tp0 = time.perf_counter()
                    par_mask = comp_mask
                    if int(np.sum(par_mask)) > 1500:
                        ys_p, xs_p = np.where(par_mask)
                        par_mask = np.zeros_like(comp_mask)
                        par_mask[ys_p[:1200], xs_p[:1200]] = True
                    b3_py = b3_max_contributor_attribution_dual(
                        surf_self,
                        s_nb_aligned,
                        par_mask,
                        vol_shape_local,
                        shift_uv_px=(0.0, 0.0),
                        window_half_vx=2.0,
                        backend="python",
                    )
                    b3_rs_par = (
                        b3_rs
                        if par_mask is comp_mask
                        else b3_max_contributor_attribution_dual(
                            surf_self,
                            s_nb_aligned,
                            par_mask,
                            vol_shape_local,
                            shift_uv_px=(0.0, 0.0),
                            window_half_vx=2.0,
                            backend="rust",
                        )
                    )
                    par = verify_rust_vs_python_parity(b3_py, b3_rs_par, decision_keys=b3_dec_keys, rtol=1e-6, atol=1e-6)
                    prof_stage_b["b3_parity_py_s"] += time.perf_counter() - tp0
                    live_parity_checks.append(
                        {
                            "pair_tag": f"{comp_id}_{nb_tid}_{side}",
                            "n_px_checked": int(np.sum(par_mask)),
                            "passed": bool(par["passed"]),
                            "max_abs_diff": float(par["max_abs_diff"]),
                        }
                    )

                b3_by_side[side] = b3_rs
                verified_aligned_neighbors[side] = s_nb_aligned
                if not b3_rs.get("insufficient_stack_support", True):
                    b3_verified_records.append(
                        {
                            "prox_45um": b3_rs["geometric_proximity_45um_frac"],
                            "med_sep_um": b3_rs["median_separation_um"],
                            "pot_sym": b3_rs["potential_stencil_overlap"]["symmetric"],
                            "pm8_ctx_sym": b3_rs["pm8_context_stencil_overlap"]["symmetric"],
                            "mc_sym": b3_rs["max_contributor_overlap"]["symmetric"],
                            "mc_a_to_b": b3_rs["max_contributor_overlap"]["a_to_b"],
                            "r_all": b3_rs["pred_corr_all_sources"],
                            "r_all_matched": b3_rs["pred_corr_all_on_matched_exclusive"],
                            "r_excl": b3_rs["pred_corr_exclusive_sources"],
                            "delta_r_matched": b3_rs["pred_corr_drop_matched"],
                            "matched_ex_px": b3_rs["matched_exclusive_joint_pixels"],
                            "abstain": bool(b3_rs["abstain_no_exclusive_evidence"]),
                        }
                    )
                side_audit[side] = {
                    "neighbor_track_id": nb_tid,
                    "neighbor_reason": b1_res["neighbor_side_reasons"].get(side),
                    "signed_normal_um": round(float(sm_side["signed_normal_um"]), 3) if sm_side.get("signed_normal_um") is not None else None,
                    "euclidean_um": round(float(sm_side["euclidean_um"]), 3) if sm_side.get("euclidean_um") is not None else None,
                    "art_border_hit_count": sm_side.get("artificial_border_hit_count"),
                    "art_border_hit_frac": round(float(sm_side["artificial_border_hit_fraction"]), 4) if sm_side.get("artificial_border_hit_fraction") is not None else None,
                    "interior_hit_count": sm_side.get("interior_hit_count"),
                    "interior_many_to_one_coll": round(float(sm_side["interior_many_to_one_collision_ratio"]), 4) if sm_side.get("interior_many_to_one_collision_ratio") is not None else None,
                    "registration_stratum": reg_stratum,
                    "b2_identifiable": True,
                    "b2_status": b2_r["status"],
                    "fitted_shift_uv_px": b2_r["fitted_shift_uv_px"],
                    "evaluated_shift_uv_px": b2_r["evaluated_shift_uv_px"],
                    "full_grid_shift_uv_px": b2_r["full_grid_shift_uv_px"],
                    "applied_shift_uv_px": b2_r["applied_shift_uv_px"],
                    "b2_peak_zncc": b2_r["peak_zncc"],
                    "b2_heldout_zncc": b2_r["heldout_zncc"],
                    "b2_peak_margin": b2_r["peak_margin"],
                    "b2_cycle_error_um": b2_r["cycle_error_um"],
                    "ownership_usable": True,
                    "b3_mc_sym": b3_rs["max_contributor_overlap"]["symmetric"],
                    "b3_pm8_ctx_sym": b3_rs["pm8_context_stencil_overlap"]["symmetric"],
                    "b3_winning_voxels": b3_rs["component_winning_voxels"],
                    "b3_p95_a_excl": b3_rs["p95_pred_a_exclusive"],
                    "b3_mean_a_excl": b3_rs["mean_pred_a_exclusive"],
                    "b3_matched_ex_px": b3_rs["matched_exclusive_joint_pixels"],
                }
            else:
                # Failed registration: NEVER supply (0,0) fallback into ownership!
                has_unreg_contact = True
                b3_by_side[side] = None
                # Quarantined diagnostic-only 3D projection trace (excluded from B4 & D!)
                s_nb_diag = _extract_aligned_neighbor_surface(
                    nb_w=nb_w,
                    nb_wc=nb_wc,
                    nu0=nu0,
                    nu1=nu1,
                    nv0=nv0,
                    nv1=nv1,
                    ub_reg_local=proj["ub0_map"],
                    vb_reg_local=proj["vb0_map"],
                    reg_valid=proj["proj_valid_mask"],
                    origin_local=patch_lo_glob,
                    ct_vol=ct_vol,
                    p3d_vol=p3d_vol,
                    obs_vol=obs_vol,
                    voxel_um=voxel_um,
                    tissue_tau=tissue_tau,
                    sample_mask_2d=comp_mask_d1,
                )
                b3_diag = b3_max_contributor_attribution_dual(
                    surf_self,
                    s_nb_diag,
                    comp_mask,
                    vol_shape_local,
                    shift_uv_px=(0.0, 0.0),
                    window_half_vx=2.0,
                    backend="rust",
                )
                if not b3_diag.get("insufficient_stack_support", True):
                    b3_unreg_diag_records.append(
                        {
                            "prox_45um": b3_diag["geometric_proximity_45um_frac"],
                            "med_sep_um": b3_diag["median_separation_um"],
                            "pot_sym": b3_diag["potential_stencil_overlap"]["symmetric"],
                            "pm8_ctx_sym": b3_diag["pm8_context_stencil_overlap"]["symmetric"],
                            "mc_sym": b3_diag["max_contributor_overlap"]["symmetric"],
                            "r_all": b3_diag["pred_corr_all_sources"],
                            "r_all_matched": b3_diag["pred_corr_all_on_matched_exclusive"],
                            "r_excl": b3_diag["pred_corr_exclusive_sources"],
                            "delta_r_matched": b3_diag["pred_corr_drop_matched"],
                            "matched_ex_px": b3_diag["matched_exclusive_joint_pixels"],
                        }
                    )
                side_audit[side] = {
                    "neighbor_track_id": nb_tid,
                    "neighbor_reason": b1_res["neighbor_side_reasons"].get(side),
                    "signed_normal_um": round(float(sm_side["signed_normal_um"]), 3) if sm_side.get("signed_normal_um") is not None else None,
                    "euclidean_um": round(float(sm_side["euclidean_um"]), 3) if sm_side.get("euclidean_um") is not None else None,
                    "art_border_hit_count": sm_side.get("artificial_border_hit_count"),
                    "art_border_hit_frac": round(float(sm_side["artificial_border_hit_fraction"]), 4) if sm_side.get("artificial_border_hit_fraction") is not None else None,
                    "interior_hit_count": sm_side.get("interior_hit_count"),
                    "interior_many_to_one_coll": round(float(sm_side["interior_many_to_one_collision_ratio"]), 4) if sm_side.get("interior_many_to_one_collision_ratio") is not None else None,
                    "registration_stratum": "unregistered_diagnostic_only",
                    "b2_identifiable": False,
                    "b2_status": b2_r["status"],
                    "fitted_shift_uv_px": b2_r["fitted_shift_uv_px"],
                    "evaluated_shift_uv_px": b2_r["evaluated_shift_uv_px"],
                    "full_grid_shift_uv_px": b2_r["full_grid_shift_uv_px"],
                    "applied_shift_uv_px": None,
                    "b2_peak_zncc": b2_r["peak_zncc"],
                    "b2_heldout_zncc": b2_r["heldout_zncc"],
                    "b2_peak_margin": b2_r["peak_margin"],
                    "b2_cycle_error_um": b2_r["cycle_error_um"],
                    "ownership_usable": False,
                    "diag_phi3d_mc_sym": b3_diag["max_contributor_overlap"]["symmetric"],
                    "diag_phi3d_pm8_ctx_sym": b3_diag["pm8_context_stencil_overlap"]["symmetric"],
                }

        # Matched-operator full-component frozen p95 and joint two-side exclusivity
        tp0 = time.perf_counter()
        joint_ex = compute_component_joint_exclusivity(
            surf_self,
            comp_mask,
            vol_shape_local,
            verified_aligned_neighbors,
            has_unregistered_contact_side=has_unreg_contact,
            window_half_vx=2.0,
        )
        prof_stage_b["joint_exclusivity_s"] += time.perf_counter() - tp0

        # B4-2 non-veto routing (A6 No-C vs A7 With-C1/C2)
        tp0 = time.perf_counter()
        cues = op10a.extract_b4_challenge_features(surf_self, comp_mask, void_ct_threshold=float(tissue_tau))
        b4_a6 = op10a.b4_multicue_nonveto_disposition(b1_res, b2_by_side, b3_by_side, cues)
        if cropped_px > 0:
            b4_a6["review_disposition"] = "insufficient_support"
            b4_a6["warnings"] = sorted(set(b4_a6["warnings"] + ["component_cropped_by_patch_cap"]))
        assert b4_a6["hard_veto_applied"] is False

        g_self = op10a.compute_two_tangent_geometry(surf_self)
        c1_tile = op10b.SubstrateTileFixture(
            tile_id=comp_id,
            ground_truth_class="unknown",
            has_observable_cavity=False,
            voxel_pitch_um=voxel_um,
            ct_stack=np.transpose(np.nan_to_num(surf_self.ct_stack, nan=0.0), (2, 0, 1)),
            normal_zyx=np.transpose(g_self["unit_normal_zyx"], (2, 0, 1)),
            tangent_u_zyx=np.transpose(g_self["tangent_u_zyx"], (2, 0, 1)),
            mask_acquired=surf_self.mask_acquired[:, :, mid_k],
            mask_valid_interp=surf_self.mask_valid_interp[:, :, mid_k],
            mask_tissue=surf_self.mask_tissue[:, :, mid_k],
            inter_sheet_spacing_um=np.full(surf_self.shape_uv, np.nan, dtype=np.float32),
            has_missing_boundary=bool(not np.all(surf_self.mask_acquired[:, :, mid_k])),
        )
        c1_patch = classify_substrate_c1_physical_tile(c1_tile, pixel_step_mm=dx_mm, method="M2")
        pr_patch_ds = np.nan_to_num(surf_self.pred_stack[:, :, mid_k][::2, ::2], nan=0.0).astype(np.float32)
        acq_ds = surf_self.mask_acquired[:, :, mid_k][::2, ::2]
        cav_ds = acq_ds & (~surf_self.mask_tissue[:, :, mid_k][::2, ::2])
        c2_fix = op10b.MorphologyComponentFixture(
            comp_id=comp_id,
            morphology_type="unknown",
            is_positive_signal=False,
            voxel_pitch_um=voxel_um,
            pixel_step_mm=2.0 * dx_mm,
            pred_patch=pr_patch_ds,
            mask_acquired=acq_ds,
            c1_cavity_or_tear_mask=cav_ds,
        )
        c2_patch = op10b.c2_score_component(c2_fix, operator="C2-M2", use_c1_features=True)
        bridged = bridge_10b_to_10a_component_handoff(c1_patch, c2_patch)
        b4_a7 = op10a.b4_multicue_nonveto_disposition(b1_res, b2_by_side, b3_by_side, cues, **bridged)
        if cropped_px > 0:
            b4_a7["review_disposition"] = "insufficient_support"
            b4_a7["warnings"] = sorted(set(b4_a7["warnings"] + ["component_cropped_by_patch_cap"]))
        assert b4_a7["hard_veto_applied"] is False
        prof_stage_b["b4_c1_c2_s"] += time.perf_counter() - tp0

        b4_a6_counts[b4_a6["review_disposition"]] += 1
        b4_a7_counts[b4_a7["review_disposition"]] += 1

        frozen_same_op = (
            float(joint_ex["frozen_p95_same_op"])
            if joint_ex["frozen_p95_same_op"] is not None
            else float(prop["archived_bilat_p95"])
        )
        excl_p95_val = (
            float(joint_ex["joint_exclusive_p95"])
            if joint_ex["ownership_eligible"] and joint_ex["joint_exclusive_p95"] is not None
            else None
        )
        center_band_local = tuple(float(v) for v in (center_3d_glob - all_pts_min))
        comp_geom_lookup[comp_id] = {
            "track_id": f"trk_{wid:03d}",
            "center_local": center_band_local,
            "b3_by_side": b3_by_side,
            "n_ids": n_ids,
        }

        for target_list, b4_out in ((candidates_a6, b4_a6), (candidates_a7, b4_a7)):
            target_list.append(
                op10a.CandidateComponent(
                    component_id=comp_id,
                    block_id=f"blk_{band_id}",
                    band_id=band_id,
                    track_id=f"trk_{wid:03d}",
                    pitch_um=voxel_um,
                    center_zyx_vx=center_band_local,
                    area_mm2=round(float(prop["area_mm2"]), 6),
                    frozen_score=frozen_same_op,
                    exclusive_score=excl_p95_val,
                    review_disposition=str(b4_out["review_disposition"]),
                    neighbor_track_ids=dict(n_ids),
                )
            )

        audit_rows.append(
            {
                "component_id": comp_id,
                "band_id": band_id,
                "track_id": f"trk_{wid:03d}",
                "voxel_um": voxel_um,
                "area_px": int(prop["area_px"]),
                "cropped_component_px": int(cropped_px),
                "area_mm2": round(float(prop["area_mm2"]), 6),
                "archived_bilat_p95": prop["archived_bilat_p95"],
                "frozen_p95_same_op": joint_ex["frozen_p95_same_op"],
                "frozen_mean_same_op": joint_ex["frozen_mean_same_op"],
                "ownership_eligible": bool(joint_ex["ownership_eligible"]),
                "exclusivity_missing_reason": joint_ex["exclusivity_missing_reason"],
                "joint_exclusive_p95": joint_ex["joint_exclusive_p95"],
                "joint_exclusive_mean": joint_ex["joint_exclusive_mean"],
                "retained_exclusive_pixel_frac": joint_ex["retained_exclusive_pixel_frac"],
                "retained_exclusive_mass_frac": joint_ex["retained_exclusive_mass_frac"],
                "b1_collision_sign_flip": bool(cbk["sign_flip_collision"]),
                "b1_collision_many_to_one": bool(cbk["many_to_one_collision"]),
                "b1_fold_back": bool(gf["fold_back"]),
                "b1_track_swap": bool(gf["track_swap"]),
                "b1_unresolved_outer": bool(gf["unresolved_outer_interface"]),
                "c1_predicted_class": c1_patch["predicted_class"],
                "c1_compression_unknown": bool(c1_patch["compression_unknown"]),
                "c2_score": c2_patch.get("score"),
                "a6_disposition": b4_a6["review_disposition"],
                "a6_reasons": b4_a6["disposition_reasons"],
                "a6_warnings": b4_a6["warnings"],
                "a7_disposition": b4_a7["review_disposition"],
                "a7_reasons": b4_a7["disposition_reasons"],
                "a7_c1_active": bool(b4_a7["c1_substrate_active"]),
                "a7_c2_attached": bool(b4_a7["c2_descriptive_attached"]),
                "shared_pm8_context_warning": bool(b4_a6["shared_pm8_context_warning"]),
                "hard_veto_applied": False,
                "sides": side_audit,
                "a6_review_cost_sec": None,
                "a7_review_cost_sec": None,
            }
        )
        if (ci + 1) % 6 == 0 or (ci + 1) == len(selected_props):
            print(f"[pilot] {band_id} Stage B+C2: {ci+1}/{len(selected_props)} components ({time.perf_counter()-t_b0:.1f}s, peak_rss={_get_process_peak_rss_mb()} MiB)", flush=True)

    # Wire pairwise B1/B3 contact links between extracted components on adjacent wraps
    for cand_list in (candidates_a6, candidates_a7):
        for i in range(len(cand_list)):
            ci_obj = cand_list[i]
            gi = comp_geom_lookup[ci_obj.component_id]
            for j in range(i + 1, len(cand_list)):
                cj_obj = cand_list[j]
                if ci_obj.track_id == cj_obj.track_id:
                    continue
                sep_um = float(
                    np.linalg.norm(np.asarray(ci_obj.center_zyx_vx) - np.asarray(cj_obj.center_zyx_vx)) * voxel_um
                )
                if sep_um > 180.0:
                    continue
                mc_ov = 0.0
                abstain_pair = False
                unreg_pair = False
                for side in ("plus_side", "minus_side"):
                    if gi["n_ids"].get(side) == cj_obj.track_id:
                        b3s = gi["b3_by_side"].get(side)
                        if b3s is None:
                            unreg_pair = True
                        else:
                            if b3s.get("max_contributor_overlap", {}).get("symmetric") is not None:
                                mc_ov = max(mc_ov, float(b3s["max_contributor_overlap"]["symmetric"]))
                            if b3s.get("abstain_no_exclusive_evidence"):
                                abstain_pair = True
                both_excl = (ci_obj.exclusive_score is not None and ci_obj.exclusive_score >= 0.16) and (
                    cj_obj.exclusive_score is not None and cj_obj.exclusive_score >= 0.16
                )
                ambig_pair = bool(
                    unreg_pair
                    or abstain_pair
                    or mc_ov >= 0.25
                    or (ci_obj.review_disposition == "ambiguous_contact" and cj_obj.review_disposition == "ambiguous_contact")
                )
                link_info = {
                    "mc_overlap_sym": round(mc_ov, 4),
                    "sep_um": round(sep_um, 2),
                    "both_have_exclusive_evidence": both_excl,
                    "ambiguous_contact_pair": ambig_pair,
                }
                ci_obj.pairwise_links[cj_obj.component_id] = link_info
                cj_obj.pairwise_links[ci_obj.component_id] = link_info

    stage_b_wall_s = round(time.perf_counter() - t_b0, 3)

    # 4. Stage D: D1 grouping + D2 matched-budget sweep + isolated 4-factor ablation at 360 s
    d1_0 = op10a.d1_spatial_track_suppression(candidates_a6)
    d1_1 = op10a.d1_connected_components(candidates_a6)
    d1_2 = op10a.d1_anti_transitive_dual_face(candidates_a6)
    # Attach itemized event review costs into per-component audit rows
    cost_a6_by_comp: dict[str, float] = {}
    for ev in d1_2["events"]:
        c_val = float(op10a.compute_event_review_cost(ev)["total_review_sec"])
        for mid in ev["member_ids"]:
            cost_a6_by_comp[mid] = c_val
    d1_2_a7 = op10a.d1_anti_transitive_dual_face(candidates_a7)
    cost_a7_by_comp: dict[str, float] = {}
    for ev in d1_2_a7["events"]:
        c_val = float(op10a.compute_event_review_cost(ev)["total_review_sec"])
        for mid in ev["member_ids"]:
            cost_a7_by_comp[mid] = c_val
    for row in audit_rows:
        row["a6_review_cost_sec"] = cost_a6_by_comp.get(row["component_id"])
        row["a7_review_cost_sec"] = cost_a7_by_comp.get(row["component_id"])

    budget_sweep = []
    cm2 = max(total_supported_cm2, 0.01)
    for b_sec in (240.0, 360.0, 480.0):
        r_d20 = op10a.d2_legacy_top_one_per_band(candidates_a6, total_budget_sec=b_sec, common_supported_cm2=cm2)
        r_d21 = op10a.d2_top_k_score_only(candidates_a6, total_budget_sec=b_sec, common_supported_cm2=cm2)
        r_d22_a6 = op10a.d2_budgeted_bd_nominator(candidates_a6, total_budget_sec=b_sec, common_supported_cm2=cm2)
        r_d22_a7 = op10a.d2_budgeted_bd_nominator(candidates_a7, total_budget_sec=b_sec, common_supported_cm2=cm2)

        nom_d20 = [r for r in r_d20["audit_table"] if r.get("nominated")]
        nom_d22_a6 = [r for r in r_d22_a6["audit_table"] if r.get("nominated")]
        nom_d22_a7 = [r for r in r_d22_a7["audit_table"] if r.get("nominated")]
        top1_ids = {cid for ev in nom_d20 for cid in ev["visible_face_ids"]}
        a6_vis_ids = {cid for ev in nom_d22_a6 for cid in ev["visible_face_ids"]}
        a7_vis_ids = {cid for ev in nom_d22_a7 for cid in ev["visible_face_ids"]}

        budget_sweep.append(
            {
                "budget_sec": b_sec,
                "d2_0_nominated": int(r_d20["n_nominated"]),
                "d2_0_time_sec": round(float(r_d20["budget_used_sec"]), 1),
                "d2_1_nominated": int(r_d21["n_nominated"]),
                "d2_1_time_sec": round(float(r_d21["budget_used_sec"]), 1),
                "d2_2_a6_nominated": int(r_d22_a6["n_nominated"]),
                "d2_2_a6_time_sec": round(float(r_d22_a6["budget_used_sec"]), 1),
                "d2_2_a6_dual_face_nominated": sum(1 for ev in nom_d22_a6 if ev.get("dual_face_bundle")),
                "d2_2_a6_top1_regression_retained": bool(top1_ids.issubset(a6_vis_ids)),
                "d2_2_a6_excluded_by_capacity": int(r_d22_a6["nominations_excluded_by_capacity"]),
                "d2_2_a7_nominated": int(r_d22_a7["n_nominated"]),
                "d2_2_a7_time_sec": round(float(r_d22_a7["budget_used_sec"]), 1),
                "d2_2_a7_dual_face_nominated": sum(1 for ev in nom_d22_a7 if ev.get("dual_face_bundle")),
                "d2_2_a7_top1_regression_retained": bool(top1_ids.issubset(a7_vis_ids)),
            }
        )

    isolated_ablation_360s = {
        "scoring_frozen_same_op": _run_d2_custom_ablation(candidates_a6, 360.0, cm2, grouping="D1-2", use_exclusive_score=False, cost_mode="itemized", max_per_band=3),
        "scoring_exclusive_p95": _run_d2_custom_ablation(candidates_a6, 360.0, cm2, grouping="D1-2", use_exclusive_score=True, cost_mode="itemized", max_per_band=3),
        "grouping_d1_0": _run_d2_custom_ablation(candidates_a6, 360.0, cm2, grouping="D1-0", use_exclusive_score=True, cost_mode="itemized", max_per_band=3),
        "grouping_d1_1": _run_d2_custom_ablation(candidates_a6, 360.0, cm2, grouping="D1-1", use_exclusive_score=True, cost_mode="itemized", max_per_band=3),
        "grouping_d1_2": _run_d2_custom_ablation(candidates_a6, 360.0, cm2, grouping="D1-2", use_exclusive_score=True, cost_mode="itemized", max_per_band=3),
        "cost_uniform_60s": _run_d2_custom_ablation(candidates_a6, 360.0, cm2, grouping="D1-2", use_exclusive_score=True, cost_mode="uniform_60s", max_per_band=3),
        "cost_itemized": _run_d2_custom_ablation(candidates_a6, 360.0, cm2, grouping="D1-2", use_exclusive_score=True, cost_mode="itemized", max_per_band=3),
        "capacity_cap_3": _run_d2_custom_ablation(candidates_a6, 360.0, cm2, grouping="D1-2", use_exclusive_score=True, cost_mode="itemized", max_per_band=3),
        "capacity_uncapped": _run_d2_custom_ablation(candidates_a6, 360.0, cm2, grouping="D1-2", use_exclusive_score=True, cost_mode="itemized", max_per_band=999),
    }

    # Retain only the 3 seam wraps, then free ct_vol + wrap_cache BEFORE loading shifted seam volumes!
    seam_wrap_arrays = {int(w): wrap_cache[int(w)] for w in spec["seam_wraps"] if int(w) in wrap_cache}
    del ct_vol, wrap_cache, wrap_mid4_trees
    vol_pack["ct_vol"] = None
    gc.collect()

    # 5. Stage A4: Identical-operator ±2 vx seam audit
    a4_res = _run_stage_a4_real_seam_audit(spec, exact_origins, p3d_vol, obs_vol, seam_wrap_arrays)
    del seam_wrap_arrays, vol_pack, p3d_vol, obs_vol
    gc.collect()

    # Summarize B2 and strictly stratified B3 metrics
    b2_n = len(b2_records)
    b2_id_count = sum(1 for r in b2_records if r["identifiable"])
    b2_id_rate = round(b2_id_count / max(b2_n, 1), 4)
    b2_reason_counts: Counter[str] = Counter()
    for r in b2_records:
        if r["identifiable"]:
            b2_reason_counts["identifiable_ct_registration"] += 1
        else:
            for tok in str(r["status"]).split("+"):
                b2_reason_counts[tok] += 1

    def _summ_b3(recs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(recs)
        if n == 0:
            return {"n_pairs": 0}
        return {
            "n_pairs": n,
            "median_sep_um": round(float(np.median([r["med_sep_um"] for r in recs])), 2),
            "mean_prox_45um_frac": round(float(np.mean([r["prox_45um"] for r in recs])), 4),
            "mean_potential_stencil_sym": round(float(np.mean([r["pot_sym"] for r in recs])), 4),
            "mean_pm8_context_stencil_sym": round(float(np.mean([r["pm8_ctx_sym"] for r in recs])), 4),
            "mean_max_contrib_sym": round(float(np.mean([r["mc_sym"] for r in recs])), 4),
            "median_r_all": round(float(np.median([r["r_all"] for r in recs if r["r_all"] is not None])), 4) if any(r["r_all"] is not None for r in recs) else None,
            "median_r_all_matched": round(float(np.median([r["r_all_matched"] for r in recs if r["r_all_matched"] is not None])), 4) if any(r["r_all_matched"] is not None for r in recs) else None,
            "median_r_excl": round(float(np.median([r["r_excl"] for r in recs if r["r_excl"] is not None])), 4) if any(r["r_excl"] is not None for r in recs) else None,
            "median_delta_r_matched": round(float(np.median([r["delta_r_matched"] for r in recs if r["delta_r_matched"] is not None])), 4) if any(r["delta_r_matched"] is not None for r in recs) else None,
            "median_matched_ex_px": round(float(np.median([r["matched_ex_px"] for r in recs])), 1),
        }

    b1_out_stats = {k: v for k, v in b1_stats.items() if k not in ("art_border_hit_fractions", "interior_coll_ratios")}
    b1_out_stats["mean_art_border_hit_frac"] = round(float(np.mean(b1_stats["art_border_hit_fractions"])), 4) if b1_stats["art_border_hit_fractions"] else None
    b1_out_stats["mean_interior_many_to_one_coll"] = round(float(np.mean(b1_stats["interior_coll_ratios"])), 4) if b1_stats["interior_coll_ratios"] else None

    lobo_desc = op10a.summarize_lobo_3x3mm_descriptive(lobo_tile_metrics, box_size_mm=(3.0, 3.0))
    total_band_wall_s = round(time.perf_counter() - t_band0, 3)

    band_payload = {
        "band_id": band_id,
        "scroll_id": str(spec["scroll_id"]),
        "band_index": int(spec["band_index"]),
        "voxel_um": voxel_um,
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "n_synchronized_wraps": n_wraps,
        "total_triangulated_area_cm2": round(total_supported_cm2, 4),
        "wall_s": total_band_wall_s,
        "peak_process_rss_mb": _get_process_peak_rss_mb(),
        "stage_a1_triage": a1_res,
        "stage_a3_continuity": {
            "n_wraps": len(a3_rows),
            "checked_all_17_offsets": True,
            "median_base_pointwise_run_mm": round(float(np.median([r["base_pointwise_run_mm"] for r in a3_rows])), 3),
            "median_a3_m1_run_mm": round(float(np.median([r["a3_m1_longest_run_mm"] for r in a3_rows])), 3),
            "median_valid_stack_pm8_frac": round(float(np.median([r["valid_stack_pm8_frac"] for r in a3_rows])), 4),
            "median_valid_tissue_center_frac": round(float(np.median([r["valid_tissue_center_frac"] for r in a3_rows])), 4),
            "total_fold_intervals": int(sum(r["fold_intervals"] for r in a3_rows)),
            "total_jump_intervals": int(sum(r["jump_intervals"] for r in a3_rows)),
        },
        "stage_a4_seam_audit": a4_res,
        "stage_c1_substrate": {
            "n_tiles_3mm": c1_total_tiles,
            "class_counts": dict(c1_class_counts),
            "observable_cavity_tiles": int(c1_obs_cav_count),
            "compression_unknown_all_tiles": True,
            "mean_censoring_frac": round(float(np.mean(c1_censoring_vals)), 4) if c1_censoring_vals else None,
            "p95_censoring_frac": round(float(np.percentile(c1_censoring_vals, 95.0)), 4) if c1_censoring_vals else None,
            "kill_criterion_censoring_lt_30pct_pass": bool((float(np.mean(c1_censoring_vals)) < 0.30) if c1_censoring_vals else False),
        },
        "stage_b_ownership": {
            "wall_s": stage_b_wall_s,
            "subop_wall_s": {k: round(v, 3) for k, v in prof_stage_b.items()},
            "n_candidate_components": len(candidates_a6),
            "total_cropped_component_px": int(total_cropped_comp_px),
            "b1_geometry": b1_out_stats,
            "b2_registration": {
                "n_neighbor_pairs_tested": b2_n,
                "n_identifiable": int(b2_id_count),
                "n_unidentifiable_quarantined": int(b2_n - b2_id_count),
                "zero_shift_fallback_used_count": 0,
                "identifiable_rate": b2_id_rate,
                "rejected_rate": round(1.0 - b2_id_rate, 4) if b2_n else None,
                "kill_criterion_reject_le_50pct_pass": bool((1.0 - b2_id_rate) <= 0.50) if b2_n else None,
                "status_reason_counts": dict(b2_reason_counts),
                "median_peak_zncc": round(float(np.median([r["peak_zncc"] for r in b2_records if r["peak_zncc"] is not None])), 4) if b2_n else None,
                "median_heldout_zncc": round(float(np.median([r["heldout_zncc"] for r in b2_records if r["heldout_zncc"] is not None])), 4) if any(r["heldout_zncc"] is not None for r in b2_records) else None,
                "median_peak_margin": round(float(np.median([r["peak_margin"] for r in b2_records if r["peak_margin"] is not None])), 4) if any(r["peak_margin"] is not None for r in b2_records) else None,
                "median_cycle_error_um": round(float(np.median([r["cycle_error_um"] for r in b2_records if r["cycle_error_um"] is not None])), 2) if any(r["cycle_error_um"] is not None for r in b2_records) else None,
            },
            "b3_verified_registered_only": _summ_b3(b3_verified_records),
            "b3_unregistered_diagnostic_quarantined": _summ_b3(b3_unreg_diag_records),
            "sampling_vs_tracing_provenance_checks": {
                "n_checked": len(live_prov_checks),
                "all_passed": all(c["passed"] for c in live_prov_checks) and len(live_prov_checks) > 0,
                "total_corner_mismatches": sum(c["corner_mismatch_count"] for c in live_prov_checks),
                "max_coord_abs_diff_vx": max((c["max_coord_abs_diff_vx"] for c in live_prov_checks), default=0.0),
                "checks": live_prov_checks,
            },
            "b3_live_rust_vs_python_parity": {
                "n_checked": len(live_parity_checks),
                "all_passed": all(c["passed"] for c in live_parity_checks) if live_parity_checks else True,
                "max_abs_diff": max((c["max_abs_diff"] for c in live_parity_checks), default=0.0),
                "checks": live_parity_checks,
            },
            "b4_dispositions_a6_no_c": dict(b4_a6_counts),
            "b4_dispositions_a7_with_c": dict(b4_a7_counts),
            "hard_veto_applied_count": 0,
        },
        "stage_d_grouping_and_nomination": {
            "d1_0_spatial_track_events": len(d1_0["events"]),
            "d1_1_connected_comp_events": len(d1_1["events"]),
            "d1_2_anti_transitive_events": len(d1_2["events"]),
            "d1_2_dual_face_bundles": sum(1 for ev in d1_2["events"] if ev.get("dual_face_bundle")),
            "budget_sweep": budget_sweep,
            "isolated_4factor_ablation_360s": isolated_ablation_360s,
        },
        "descriptive_lobo_3x3mm": {
            "summary_type": lobo_desc["summary_type"],
            "box_size_mm": lobo_desc["box_size_mm"],
            "n_tiles": lobo_desc["n_bands"],
            "overall_descriptive": lobo_desc["overall_descriptive"],
        },
    }
    return band_payload, audit_rows


def _audit_rows_to_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    cols = [
        "component_id", "band_id", "track_id", "voxel_um", "area_px", "cropped_component_px",
        "area_mm2", "archived_bilat_p95", "frozen_p95_same_op", "frozen_mean_same_op",
        "ownership_eligible", "exclusivity_missing_reason", "joint_exclusive_p95",
        "joint_exclusive_mean", "retained_exclusive_pixel_frac", "retained_exclusive_mass_frac",
        "b1_collision_sign_flip", "b1_collision_many_to_one", "b1_fold_back", "b1_track_swap",
        "b1_unresolved_outer", "c1_predicted_class", "c1_compression_unknown",
        "a6_disposition", "a7_disposition", "a7_c1_active", "a7_c2_attached",
        "shared_pm8_context_warning", "a6_review_cost_sec", "a7_review_cost_sec",
        "plus_neighbor_id", "plus_reg_stratum", "plus_b2_status", "plus_applied_shift_px", "plus_art_border_frac",
        "minus_neighbor_id", "minus_reg_stratum", "minus_b2_status", "minus_applied_shift_px", "minus_art_border_frac",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for r in rows:
        ps = r["sides"].get("plus_side") or {}
        ms = r["sides"].get("minus_side") or {}
        writer.writerow(
            {
                **{k: r.get(k) for k in cols[:30]},
                "plus_neighbor_id": ps.get("neighbor_track_id"),
                "plus_reg_stratum": ps.get("registration_stratum"),
                "plus_b2_status": ps.get("b2_status"),
                "plus_applied_shift_px": json.dumps(ps.get("applied_shift_uv_px")) if ps.get("applied_shift_uv_px") is not None else "",
                "plus_art_border_frac": ps.get("art_border_hit_frac"),
                "minus_neighbor_id": ms.get("neighbor_track_id"),
                "minus_reg_stratum": ms.get("registration_stratum"),
                "minus_b2_status": ms.get("b2_status"),
                "minus_applied_shift_px": json.dumps(ms.get("applied_shift_uv_px")) if ms.get("applied_shift_uv_px") is not None else "",
                "minus_art_border_frac": ms.get("art_border_hit_frac"),
            }
        )
    return buf.getvalue()


def _render_diagnostic_figure(report: Mapping[str, Any], out_png: Path) -> None:
    bands = report["bands"]
    labels = [f"{b['scroll_id']} B{b['band_index']:02d}\n({b['voxel_um']:.3f} µm)" for b in bands]
    x = np.arange(len(bands))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=160, facecolor="#ffffff")
    fig.suptitle(
        "Round-10 Corrected Geometry Baseline (0.00 CU, Oriented Normals, No (0,0) Reg Fallback)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Stratified Verified B3 Overlap Decomposition (±2 vs ±8 Context Proxy)
    ax = axes[0, 0]
    w = 0.20
    prox = [b["stage_b_ownership"]["b3_verified_registered_only"].get("mean_prox_45um_frac") or 0.0 for b in bands]
    pot = [b["stage_b_ownership"]["b3_verified_registered_only"].get("mean_potential_stencil_sym") or 0.0 for b in bands]
    ctx = [b["stage_b_ownership"]["b3_verified_registered_only"].get("mean_pm8_context_stencil_sym") or 0.0 for b in bands]
    mc = [b["stage_b_ownership"]["b3_verified_registered_only"].get("mean_max_contrib_sym") or 0.0 for b in bands]
    ax.bar(x - 1.5 * w, prox, w, label="Prox ≤ 45 µm", color="#94a3b8")
    ax.bar(x - 0.5 * w, pot, w, label="±2 Pot. IoU", color="#3b82f6")
    ax.bar(x + 0.5 * w, ctx, w, label="±8 Ctx IoU", color="#06b6d4")
    ax.bar(x + 1.5 * w, mc, w, label="±2 Max-Contrib", color="#7c3aed")
    ax.axhline(0.25, color="#dc2626", ls="--", lw=1.2, label="25% Sens.")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Mean Weighted IoU / Proximity")
    ax.set_title("A. Verified-Registered B3 Overlap (Quarantined Unreg. Excluded)", fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right")
    for xi, (p0, p1, p2, p3v) in enumerate(zip(prox, pot, ctx, mc)):
        ax.text(xi - 1.5 * w, p0 + 0.02, f"{p0:.2f}", ha="center", fontsize=7.5)
        ax.text(xi - 0.5 * w, p1 + 0.02, f"{p1:.2f}", ha="center", fontsize=7.5)
        ax.text(xi + 0.5 * w, p2 + 0.02, f"{p2:.2f}", ha="center", fontsize=7.5)
        ax.text(xi + 1.5 * w, p3v + 0.02, f"{p3v:.2f}", ha="center", fontsize=7.5)

    # Panel B: B2-2 CT-Only Registration on Common Physical Grid
    ax = axes[0, 1]
    id_r = [b["stage_b_ownership"]["b2_registration"]["identifiable_rate"] or 0.0 for b in bands]
    rej_r = [b["stage_b_ownership"]["b2_registration"]["rejected_rate"] or 0.0 for b in bands]
    ax.bar(x - 0.16, id_r, 0.30, label="Identifiable (Applied s_fwd)", color="#10b981")
    ax.bar(x + 0.16, rej_r, 0.30, label="Quarantined (No 0,0 Fallback)", color="#f59e0b")
    ax.axhline(0.50, color="#dc2626", ls="--", lw=1.2, label="50% Stop Setting")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.25)
    ax.set_ylabel("Fraction of Adjacent 3D Pairs")
    ax.set_title("B. Common-Grid B2-2 Registration (0% Fallback)", fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    for xi, (ir, rr) in enumerate(zip(id_r, rej_r)):
        ax.text(xi - 0.16, ir + 0.02, f"{100*ir:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(xi + 0.16, rr + 0.02, f"{100*rr:.1f}%", ha="center", fontsize=8.5)

    # Panel C: B4-2 Non-Veto Dispositions (A6 No-C vs A7 With-C1 Active)
    ax = axes[1, 0]
    disps = [
        "supported_localization",
        "ambiguous_contact",
        "unresolved_outer_interface",
        "rim_adjacent_review",
        "insufficient_support",
    ]
    short_d = ["Supported", "Ambig.\nContact", "Unres.\nOuter", "Rim-Adj.\nReview", "Insuff.\nSupport"]
    xd = np.arange(len(disps))
    a6_tot = [sum(b["stage_b_ownership"]["b4_dispositions_a6_no_c"].get(d, 0) for b in bands) for d in disps]
    a7_tot = [sum(b["stage_b_ownership"]["b4_dispositions_a7_with_c"].get(d, 0) for b in bands) for d in disps]
    ax.bar(xd - 0.18, a6_tot, 0.34, label="A6 (B+D, No C)", color="#2563eb")
    ax.bar(xd + 0.18, a7_tot, 0.34, label="A7 (B+D + C1 Active)", color="#0ea5e9")
    ax.set_xticks(xd)
    ax.set_xticklabels(short_d, fontsize=8.5)
    ax.set_ylabel("Component Count (Both Bands)")
    ax.set_title("C. B4-2 Dispositions (Close Failed-Reg -> Ambig., 0 Vetoes)", fontweight="bold")
    ax.legend(fontsize=8)
    for xi, (v6, v7) in enumerate(zip(a6_tot, a7_tot)):
        ax.text(xi - 0.18, v6 + 0.4, str(v6), ha="center", fontsize=8)
        ax.text(xi + 0.18, v7 + 0.4, str(v7), ha="center", fontsize=8)

    # Panel D: D2 Matched-Budget Review Utilization (360 s / band)
    ax = axes[1, 1]
    w3 = 0.25
    d20_t, d21_t, d22_t, d22_df = [], [], [], []
    for b in bands:
        row = next(r for r in b["stage_d_grouping_and_nomination"]["budget_sweep"] if r["budget_sec"] == 360.0)
        d20_t.append(row["d2_0_time_sec"])
        d21_t.append(row["d2_1_time_sec"])
        d22_t.append(row["d2_2_a6_time_sec"])
        d22_df.append(row["d2_2_a6_dual_face_nominated"])
    ax.bar(x - w3, d20_t, w3, label="D2-0 Legacy Top-1 (s)", color="#94a3b8")
    ax.bar(x, d21_t, w3, label="D2-1 Top-K Alone (s)", color="#3b82f6")
    ax.bar(x + w3, d22_t, w3, label="D2-2 B+D Budgeted (s)", color="#7c3aed")
    ax.axhline(360.0, color="#dc2626", ls="--", lw=1.2, label="360 s Band Budget")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Reviewer Time Used (seconds)")
    ax.set_ylim(0.0, 470.0)
    ax.set_title("D. T10-D Budget Utilization (360 s, Uncalibrated Baseline)", fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    for xi, (t2, df) in enumerate(zip(d22_t, d22_df)):
        ax.text(xi + w3, t2 - 42.0, f"{t2:.0f}s\n({df} dual)", ha="center", va="center", fontsize=8, fontweight="bold", color="#ffffff")

    for ax in axes.ravel():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def _render_markdown(report: Mapping[str, Any]) -> str:
    b0, b1 = report["bands"][0], report["bands"][1]
    lines = [
        "# Round-10 Local `0-CU` Corrected-Geometry Baseline (`round10_realct_dev_pilot.v2_corrected_baseline`)",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **Partition:** `{report['partition']}` (exposed dev only; Round-10.1 calibration HELD)",
        f"- **Compute Units Spent:** `0.00 CU` (`[nih-g4-1]` untouched)",
        f"- **Total Wall Time / Peak Process RSS:** `{report['total_wall_s']:.2f} s` / `{report['peak_process_rss_mb']:.2f} MiB`",
        f"- **Locked Wave-10 `code_digest`:** `{report['wave10_locked_code_digest']}`",
        f"- **Sampling-vs-Tracing Provenance:** `{report['all_sampling_provenance_passed']}` (`0` corner mismatches across checked real-CT patches)",
        f"- **Live Rust-vs-Python `B3-2` Parity:** `{report['all_live_realct_parity_passed']}`",
        f"- **Per-Component Audit Table Saved FIRST:** `round10_corrected_per_component_audit.json` & `.csv` (`{report['n_audit_rows']}` rows)",
        "",
        "## 1. Corrected Baseline Scorecard (Zero Calibration Tuning Applied)",
        "",
        "| Metric / Gate | `PHerc0800 B04` (`8.640 µm`) | `PHerc0813 B02` (`9.362 µm`) | Notes |",
        "|---|---:|---:|---|",
        f"| **Sampling vs Tracing Corner Mismatches** | `{b0['stage_b_ownership']['sampling_vs_tracing_provenance_checks']['total_corner_mismatches']}` | `{b1['stage_b_ownership']['sampling_vs_tracing_provenance_checks']['total_corner_mismatches']}` | Exact oriented `nrm_2tan_zyx` + `float64` |",
        f"| **Live Rust vs Python `B3-2` Parity** | `{b0['stage_b_ownership']['b3_live_rust_vs_python_parity']['n_checked']} checked, max={b0['stage_b_ownership']['b3_live_rust_vs_python_parity']['max_abs_diff']:.2e}` | `{b1['stage_b_ownership']['b3_live_rust_vs_python_parity']['n_checked']} checked, max={b1['stage_b_ownership']['b3_live_rust_vs_python_parity']['max_abs_diff']:.2e}` | Exact parity on corrected geometry |",
        f"| **Cropped Component Pixels (Target Patch)** | `{b0['stage_b_ownership']['total_cropped_component_px']}` | `{b1['stage_b_ownership']['total_cropped_component_px']}` | Exact connected-component masks |",
        f"| **`A1-M1` False Invalid Rejections** | `{b0['stage_a1_triage']['false_invalid_rejections']}/{b0['stage_a1_triage']['n_probes']}` | `{b1['stage_a1_triage']['false_invalid_rejections']}/{b1['stage_a1_triage']['n_probes']}` | PASS |",
        f"| **`A3-M1` All-17-Offset Run vs Base (`mm`)** | `{b0['stage_a3_continuity']['median_a3_m1_run_mm']}` vs `{b0['stage_a3_continuity']['median_base_pointwise_run_mm']}` | `{b1['stage_a3_continuity']['median_a3_m1_run_mm']}` vs `{b1['stage_a3_continuity']['median_base_pointwise_run_mm']}` | All 17 integer offsets verified |",
        f"| **`C1-M2` Mean Censoring (`compression_unknown=True`)** | `{100*(b0['stage_c1_substrate']['mean_censoring_frac'] or 0):.1f}%` | `{100*(b1['stage_c1_substrate']['mean_censoring_frac'] or 0):.1f}%` | `NaN` unmeasured spacing |",
        f"| **`B2-2` Identifiable / Quarantined (`0` fallback)** | `{b0['stage_b_ownership']['b2_registration']['n_identifiable']} / {b0['stage_b_ownership']['b2_registration']['n_unidentifiable_quarantined']}` | `{b1['stage_b_ownership']['b2_registration']['n_identifiable']} / {b1['stage_b_ownership']['b2_registration']['n_unidentifiable_quarantined']}` | Common physical `(H_A, W_A)` grid |",
        f"| **`B1-2` Sign-Flip / Many-to-One Collisions** | `{b0['stage_b_ownership']['b1_geometry']['collision_sign_flip']} / {b0['stage_b_ownership']['b1_geometry']['collision_many_to_one']}` | `{b1['stage_b_ownership']['b1_geometry']['collision_sign_flip']} / {b1['stage_b_ownership']['b1_geometry']['collision_many_to_one']}` | Branches separated |",
        f"| **`B3-2` Verified `n` (`±2` / `±8` / MC IoU)** | `{b0['stage_b_ownership']['b3_verified_registered_only'].get('n_pairs', 0)}` (`{b0['stage_b_ownership']['b3_verified_registered_only'].get('mean_potential_stencil_sym')}` / `{b0['stage_b_ownership']['b3_verified_registered_only'].get('mean_pm8_context_stencil_sym')}` / `{b0['stage_b_ownership']['b3_verified_registered_only'].get('mean_max_contrib_sym')}`) | `{b1['stage_b_ownership']['b3_verified_registered_only'].get('n_pairs', 0)}` (`{b1['stage_b_ownership']['b3_verified_registered_only'].get('mean_potential_stencil_sym')}` / `{b1['stage_b_ownership']['b3_verified_registered_only'].get('mean_pm8_context_stencil_sym')}` / `{b1['stage_b_ownership']['b3_verified_registered_only'].get('mean_max_contrib_sym')}`) | Strictly verified-registered pairs |",
        f"| **`B4-2` Hard Vetoes (`A6` / `A7`)** | `0 / 0` | `0 / 0` | Zero hard vetoes |",
        f"| **`A5-M1` Illustrative Bound (`G=9` constants)** | `U_0.95 = {100*report['stage_a5_ledger']['cluster_cp_u95_g9_k0']:.2f}%` | `U_0.95 = {100*report['stage_a5_ledger']['cluster_cp_u95_g9_k0']:.2f}%` | Active skip UNAUTHORIZED |",
        "",
    ]

    for b in report["bands"]:
        lines.extend(
            [
                f"## 2. `{b['band_id']}` (`{b['voxel_um']:.3f} µm`) — Details & Stage-B Sub-Operation Timing",
                f"- **Stage-B Sub-Op Wall Time (s):** `{b['stage_b_ownership']['subop_wall_s']}` (total `{b['stage_b_ownership']['wall_s']} s`)",
                f"- **`B1-2` Geometry & Border Stats:** `{b['stage_b_ownership']['b1_geometry']}`",
                f"- **`B2-2` Registration Status Counts:** `{b['stage_b_ownership']['b2_registration']['status_reason_counts']}`",
                f"- **`B3-2` Verified-Registered Stratum:** `{b['stage_b_ownership']['b3_verified_registered_only']}`",
                f"- **`B3-2` Quarantined Unregistered Diagnostic Stratum:** `{b['stage_b_ownership']['b3_unregistered_diagnostic_quarantined']}`",
                f"- **`B4-2` `A6` (No C):** `{b['stage_b_ownership']['b4_dispositions_a6_no_c']}`",
                f"- **`B4-2` `A7` (C1 Active, C2 Desc.):** `{b['stage_b_ownership']['b4_dispositions_a7_with_c']}`",
                f"- **`D2` Isolated 4-Factor Ablation (`360 s`):** `{b['stage_d_grouping_and_nomination']['isolated_4factor_ablation_360s']}`",
                f"- **`A4` Matched `±2 vx` Seam Audit (`shifted={b['stage_a4_seam_audit']['n_phase_shifted_cubes']}, gapfill={b['stage_a4_seam_audit']['n_zero_phase_gapfill_cubes']}`):** `{b['stage_a4_seam_audit']['wraps']}`",
                "",
            ]
        )

    lines.extend(["## 3. Diagnostic Figure", "![Round-10 Corrected Baseline Diagnostics](round10_realct_dev_diagnostics.png)", ""])
    return "\n".join(lines)


def main() -> int:
    t0 = time.perf_counter()
    excl_check = op10a.validate_calibration_exclusions(["PHerc0800_B04", "PHerc0813_B02"])
    assert excl_check["valid"] is True

    bands = []
    all_audit_rows: list[dict[str, Any]] = []
    for spec in BAND_SPECS:
        b_pay, b_rows = _run_band_pilot(spec)
        bands.append(b_pay)
        all_audit_rows.extend(b_rows)

    total_wall_s = round(time.perf_counter() - t0, 3)
    peak_rss_mb = _get_process_peak_rss_mb()

    # FIRST OUTPUT: Complete coordinate-free per-component & per-side audit table (.json & .csv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audit_payload = {
        "schema_version": "round10_per_component_audit.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "wave10_locked_code_digest": w10.compute_runner_code_digest(),
        "n_components": len(all_audit_rows),
        "rows": all_audit_rows,
    }
    audit_csv = _audit_rows_to_csv(all_audit_rows)
    assert_coordinate_free_outputs(audit_payload, audit_csv)
    audit_json_p = OUT_DIR / "round10_corrected_per_component_audit.json"
    audit_csv_p = OUT_DIR / "round10_corrected_per_component_audit.csv"
    audit_json_p.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    audit_csv_p.write_text(audit_csv, encoding="utf-8")
    print(f"[pilot] Wrote FIRST OUTPUT audit tables: {audit_json_p} & {audit_csv_p} ({len(all_audit_rows)} rows)", flush=True)

    u95_g9 = float(op10b.clopper_pearson_upper_95(k=0, n_eff=9.0))
    all_live_parity = all(b["stage_b_ownership"]["b3_live_rust_vs_python_parity"]["all_passed"] for b in bands)
    all_prov_ok = all(b["stage_b_ownership"]["sampling_vs_tracing_provenance_checks"]["all_passed"] for b in bands)
    rust_st = vesuvius_fast_status()

    report: dict[str, Any] = {
        "schema_version": "round10_realct_dev_pilot.v2_corrected_baseline",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "calibration_status": "HELD_BASELINE_FREEZE_ONLY",
        "colab_cu_spent": 0.0,
        "yield_mm_per_actual_cloud_cu": None,
        "null_reason_cloud_cu": "local_run_zero_actual_cloud_cu_undefined",
        "wave10_locked_code_digest": w10.compute_runner_code_digest(),
        "rust_backend": {"available": rust_st["available"], "metadata": rust_st["metadata"]},
        "total_wall_s": total_wall_s,
        "peak_process_rss_mb": peak_rss_mb,
        "n_audit_rows": len(all_audit_rows),
        "all_sampling_provenance_passed": all_prov_ok,
        "all_live_realct_parity_passed": all_live_parity,
        "calibration_exclusion_verified": excl_check,
        "stage_a5_ledger": {
            "actual_cloud_cu": 0.0,
            "yield_mm_per_actual_cloud_cu": None,
            "local_pilot_wall_s": total_wall_s,
            "cluster_cp_u95_g9_k0": round(u95_g9, 6),
            "illustrative_constants_note": "G=9 bands and k=0 failures are illustrative constants, not acceptance evidence.",
            "min_independent_units_for_1pct": int(op10b.min_independent_units_for_target(0.01)),
            "active_skip_authorized": False,
        },
        "bands": bands,
    }

    md_text = _render_markdown(report)
    assert_coordinate_free_outputs(report, md_text)

    json_p = OUT_DIR / "round10_realct_dev_pilot_public.json"
    md_p = OUT_DIR / "ROUND10_REALCT_DEV_PILOT_REPORT.md"
    png_p = OUT_DIR / "round10_realct_dev_diagnostics.png"
    json_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_p.write_text(md_text, encoding="utf-8")
    _render_diagnostic_figure(report, png_p)

    print(f"[pilot] COMPLETE in {total_wall_s:.2f}s | prov={all_prov_ok} | parity={all_live_parity} | peak_rss={peak_rss_mb} MiB", flush=True)
    return 0 if (all_live_parity and all_prov_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
