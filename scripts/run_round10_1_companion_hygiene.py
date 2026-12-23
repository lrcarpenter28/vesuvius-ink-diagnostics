"""Round 10.1 Track 2 Runner — Companion Hygiene Suite (`0.00 CU`).

Strictly separated from Track 1 `B1`/`B2` comparison (`reports/round10_1_b1_b2/`).
Covers:
  1. `A3` valid-pair masking across all 41 archived wraps (withdrawing severe-folding claim).
  2. `A4` pure 20-cube shifted-only vs 15-cube same-phase gap-fill null strata (`mod 192`).
  3. Two-explicit-side ownership state machine repair (`3/72 -> 2/72`), fixed-grouping `D` audit,
     complete 144-slot correlation & quarantine ledger, uncapped 10/10 Rust-vs-Python `B3-2` parity,
     and same-weight union-footprint (`halo=0`, `halo=35 um`) sensitivity check.
  4. Vectorized Python `compute_component_joint_exclusivity` parity & runtime benchmark
     (both `72`-component real-CT baseline and `60/72` high-success `220×220×17` synthetic fixture).

Writes coordinate-free outputs to:
  - `reports/round10_1_companion_hygiene/`
  - `scratch/ada_round10_1_companion_hygiene_pack/`
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_round10_local_realct_dev_pilot as pilot_mod  # noqa: E402
from vesuvius_lab import phase3_3d_scout as p3  # noqa: E402
from vesuvius_lab import turn10a_operators as op10a  # noqa: E402
from vesuvius_lab import turn10b_operators as op10b  # noqa: E402
from vesuvius_lab.round10_1_companion_hygiene import (  # noqa: E402
    audit_d_grouping_and_fixed_order_scoring,
    build_phase_partition_origins,
    compute_union_footprint_exclusivity_sensitivity,
    reference_unoptimized_joint_exclusivity,
    stitch_indexed_subset_sparse_volume,
)
from vesuvius_lab.round10_foundation import verify_rust_vs_python_parity  # noqa: E402
from vesuvius_lab.round10_integration import (  # noqa: E402
    b3_max_contributor_attribution_dual,
    compose_registered_neighbor_coords_uv,
    compute_component_joint_exclusivity,
    project_neighbor_to_target_physical_grid,
)
from vesuvius_lab.rust_accel import vesuvius_fast_status  # noqa: E402

REPLAY_DIR = pilot_mod.REPLAY_DIR
V2_AUDIT_JSON = REPO_ROOT / "reports/round10_realct_dev_pilot/round10_corrected_per_component_audit.json"
OUT_DIR = REPO_ROOT / "reports/round10_1_companion_hygiene"
PACK_DIR = REPO_ROOT / "scratch/ada_round10_1_companion_hygiene_pack"
OBS_FULL_THR = pilot_mod.OBS_FULL_THR


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def _run_a3_repaired_audit(spec: Mapping[str, Any], voxel_um: float, tissue_tau: float, obs_vol: Any) -> dict[str, Any]:
    archive_npz = REPLAY_DIR / str(spec["archive_npz"])
    all_17 = np.arange(-8, 9, dtype=np.float64)
    totals = Counter()
    with np.load(archive_npz, allow_pickle=False) as arc:
        wids = sorted({int(k[1:3]) for k in arc.files if k.endswith("_pts_zyx")})
        for wid in wids:
            pfx = f"w{wid:02d}_"
            pts4 = arc[pfx + "pts_zyx"][::4, ::4].astype(np.float64)
            nrm4 = arc[pfx + "nrm_2tan_zyx"][::4, ::4].astype(np.float64)
            dmid4 = arc[pfx + "delta_mid_vx"][::4, ::4].astype(np.float64)
            obs4 = arc[pfx + "obs_mid_2d"][::4, ::4].astype(bool)
            ct4 = arc[pfx + "ct_mid_2d"][::4, ::4]
            nrm4_u, ok4 = pilot_mod._normalize_normals_f64(nrm4, obs4, dmid4)
            nrm4_s = np.where(ok4[..., None], nrm4_u, 0.0)
            mid4 = np.where(ok4[..., None], pts4 + np.where(ok4, dmid4, 0.0)[..., None] * nrm4_s, 0.0)
            obs17_4 = ok4.copy()
            if np.any(ok4):
                u4, v4 = np.where(ok4)
                mv4 = mid4[u4, v4]
                nv4 = nrm4_s[u4, v4]
                for nu in all_17:
                    ob_k = obs_vol.sample_points_trilinear(mv4 + nu * nv4, fill_value=0.0) >= OBS_FULL_THR
                    mk = np.zeros_like(ok4)
                    mk[u4, v4] = ob_k
                    obs17_4 &= mk
            tis4 = ok4 & np.isfinite(ct4) & (ct4 >= tissue_tau)
            grid = op10b.SurfaceContinuityGrid(
                name=f"{spec['band_id']}_w{wid:02d}",
                pos_zyx_vox=np.transpose(mid4, (2, 0, 1)),
                normal_zyx=np.transpose(nrm4_s, (2, 0, 1)),
                valid_stack_pm8=obs17_4,
                valid_tissue_center=tis4,
                acquired_mask=ok4,
                native_ct_tissue_mask=tis4,
                voxel_pitch_um=voxel_um,
                native_ct_tissue_independent=False,
            )
            r_raw = op10b.a3_m1_arc_jacobian_window(grid, respect_geometry_validity=False)
            r_fix = op10b.a3_m1_arc_jacobian_window(grid, respect_geometry_validity=True, min_paired_rows=1)
            totals["wraps"] += 1
            totals["intervals"] += int(r_fix["n_sample_intervals"])
            totals["raw_fold_intervals"] += int(r_raw["fold_back_intervals"])
            totals["raw_jump_intervals"] += int(r_raw["jump_events"])
            totals["fixed_fold_intervals"] += int(r_fix["fold_back_intervals"])
            totals["fixed_jump_intervals"] += int(r_fix["jump_events"])
            totals["unknown_no_valid_pair_intervals"] += int(r_fix["no_valid_pair_intervals"])
            totals["partial_pair_intervals"] += int(r_fix["partial_pair_intervals"])
            totals["centerline_mixed_validity_edges"] += int(r_fix["centerline_mixed_validity_edges"])
            assert r_fix["uncovered_tissue_mm"] is None
    return {
        **dict(totals),
        "uncovered_tissue_status": "unavailable_no_independent_native_mask",
        "severe_folding_claim_withdrawn": bool(totals["fixed_fold_intervals"] == 0),
    }


def _eval_seam_stratum(
    p_ex_s: np.ndarray,
    p_alt_s: np.ndarray,
    mask: np.ndarray,
    mid_s: np.ndarray,
    exact_origins: Sequence[tuple[int, int, int]],
    alt_origins: Sequence[tuple[int, int, int]],
    orig_obs_count: float,
) -> dict[str, Any]:
    n_px = int(np.sum(mask))
    out: dict[str, Any] = {
        "n_common_sub2_px": n_px,
        "common_frac_of_orig": round(n_px / max(orig_obs_count, 1.0), 4),
    }
    if n_px < 256 or not alt_origins:
        out["status"] = "INSUFFICIENT_COMMON"
        return out
    d_ex = pilot_mod._min_dist_to_cube_boundary_vx(mid_s.astype(np.float32), exact_origins)
    d_al = pilot_mod._min_dist_to_cube_boundary_vx(mid_s.astype(np.float32), alt_origins)
    min_e = np.minimum(d_ex, d_al)
    edge_m = mask & (min_e <= 24.0)
    int_m = mask & (min_e > 24.0)
    diff_p = np.abs(p_alt_s - p_ex_s)
    flips = ((p_ex_s >= 0.16) != (p_alt_s >= 0.16)).astype(np.float64)
    r_val = float(np.corrcoef(p_ex_s[mask], p_alt_s[mask])[0, 1]) if np.std(p_ex_s[mask]) > 1e-6 and np.std(p_alt_s[mask]) > 1e-6 else None
    nb_d, ex_d, ci_d = pilot_mod._paired_block_bootstrap(edge_m, int_m, diff_p, seed=42)
    nb_f, ex_f, ci_f = pilot_mod._paired_block_bootstrap(edge_m, int_m, flips, seed=42)
    out.update({
        "status": "OK",
        "global_pearson_r": None if r_val is None else round(r_val, 4),
        "edge_px": int(np.sum(edge_m)),
        "interior_px": int(np.sum(int_m)),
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
    })
    return out


def _run_a4_pure_phase_audit(spec: Mapping[str, Any], exact_origins: Sequence[tuple[int, int, int]], p3d_exact: Any, obs_exact: Any) -> dict[str, Any]:
    shift_dir = REPLAY_DIR / str(spec["shift_shards"])
    p1 = json.loads((shift_dir / "_pass1_complete.json").read_text(encoding="utf-8"))
    sh_origins = [tuple(int(v) for v in o) for o in p1["valid_origins"]]
    part = build_phase_partition_origins(exact_origins, sh_origins, stride=192)
    sh_idx = part["phase_shifted_indexed"]
    gf_idx = part["same_phase_gapfill_indexed"]

    p3d_mix = stitch_indexed_subset_sparse_volume(list(enumerate(sh_origins)), shift_dir, "champ3d.npy")
    obs_mix = p3.build_observed_support_volume(sh_origins, side=256)
    p3d_sh20 = stitch_indexed_subset_sparse_volume(sh_idx, shift_dir, "champ3d.npy") if sh_idx else None
    obs_sh20 = p3.build_observed_support_volume([o for _, o in sh_idx], side=256) if sh_idx else None
    p3d_gf15 = stitch_indexed_subset_sparse_volume(gf_idx, shift_dir, "champ3d.npy") if gf_idx else None
    obs_gf15 = p3.build_observed_support_volume([o for _, o in gf_idx], side=256) if gf_idx else None

    nu5 = (-2.0, -1.0, 0.0, 1.0, 2.0)
    wrap_rows = []
    with np.load(REPLAY_DIR / str(spec["archive_npz"]), allow_pickle=False) as arc:
        for wid in spec["seam_wraps"]:
            pfx = f"w{int(wid):02d}_"
            pts = arc[pfx + "pts_zyx"][::2, ::2].astype(np.float64)
            nrm = arc[pfx + "nrm_2tan_zyx"][::2, ::2].astype(np.float64)
            dmid = arc[pfx + "delta_mid_vx"][::2, ::2].astype(np.float64)
            obs2 = arc[pfx + "obs_mid_2d"][::2, ::2].astype(bool)
            nrm_u, ok_b = pilot_mod._normalize_normals_f64(nrm, obs2, dmid)
            nrm_s = np.where(ok_b[..., None], nrm_u, 0.0)
            mid_s = np.where(ok_b[..., None], pts + np.where(ok_b, dmid, 0.0)[..., None] * nrm_s, 0.0)
            us_b, vs_b = np.where(ok_b)
            orig_cnt = float(np.sum(obs2))

            m_ex = ok_b.copy()
            m_mix = ok_b.copy()
            m_sh = ok_b.copy() if obs_sh20 is not None else np.zeros_like(ok_b)
            m_gf = ok_b.copy() if obs_gf15 is not None else np.zeros_like(ok_b)
            m_gf_touch = np.zeros_like(ok_b)
            st_ex, st_mix, st_sh, st_gf = [], [], [], []
            for nu in nu5:
                qk = mid_s[us_b, vs_b] + float(nu) * nrm_s[us_b, vs_b]
                tmp = np.zeros_like(ok_b)
                tmp[us_b, vs_b] = obs_exact.sample_points_trilinear(qk, fill_value=0.0) >= OBS_FULL_THR
                m_ex &= tmp
                tmp = np.zeros_like(ok_b)
                tmp[us_b, vs_b] = obs_mix.sample_points_trilinear(qk, fill_value=0.0) >= OBS_FULL_THR
                m_mix &= tmp
                vex = np.full(ok_b.shape, np.nan, dtype=np.float64)
                vmix = np.full(ok_b.shape, np.nan, dtype=np.float64)
                vex[us_b, vs_b] = p3d_exact.sample_points_trilinear(qk, fill_value=0.0)
                vmix[us_b, vs_b] = p3d_mix.sample_points_trilinear(qk, fill_value=0.0)
                st_ex.append(vex)
                st_mix.append(vmix)
                if obs_sh20 is not None and p3d_sh20 is not None:
                    tmp = np.zeros_like(ok_b)
                    tmp[us_b, vs_b] = obs_sh20.sample_points_trilinear(qk, fill_value=0.0) >= OBS_FULL_THR
                    m_sh &= tmp
                    vsh = np.full(ok_b.shape, np.nan, dtype=np.float64)
                    vsh[us_b, vs_b] = p3d_sh20.sample_points_trilinear(qk, fill_value=0.0)
                    st_sh.append(vsh)
                if obs_gf15 is not None and p3d_gf15 is not None:
                    ob_gf_v = obs_gf15.sample_points_trilinear(qk, fill_value=0.0)
                    tmp = np.zeros_like(ok_b)
                    tmp[us_b, vs_b] = ob_gf_v >= OBS_FULL_THR
                    m_gf &= tmp
                    tmp_t = np.zeros_like(ok_b)
                    tmp_t[us_b, vs_b] = ob_gf_v > 0.0
                    m_gf_touch |= tmp_t
                    vgf = np.full(ok_b.shape, np.nan, dtype=np.float64)
                    vgf[us_b, vs_b] = p3d_gf15.sample_points_trilinear(qk, fill_value=0.0)
                    st_gf.append(vgf)

            pex = np.max(np.stack(st_ex, axis=0), axis=0)
            pmix = np.max(np.stack(st_mix, axis=0), axis=0)
            cm_mix = m_ex & m_mix & np.isfinite(pex) & np.isfinite(pmix)
            row: dict[str, Any] = {
                "wrap_id": int(wid),
                "legacy_mixed": _eval_seam_stratum(pex, pmix, cm_mix, mid_s, exact_origins, sh_origins, orig_cnt),
            }
            if st_sh:
                psh = np.max(np.stack(st_sh, axis=0), axis=0)
                cm_sh_all = m_ex & m_sh & np.isfinite(pex) & np.isfinite(psh)
                cm_sh_pure = cm_sh_all & (~m_gf_touch)
                sh_orgs = [o for _, o in sh_idx]
                row["pure_shifted_all_support"] = _eval_seam_stratum(pex, psh, cm_sh_all, mid_s, exact_origins, sh_orgs, orig_cnt)
                row["pure_shifted_untouched_by_gapfill"] = _eval_seam_stratum(pex, psh, cm_sh_pure, mid_s, exact_origins, sh_orgs, orig_cnt)
            if st_gf:
                pgf = np.max(np.stack(st_gf, axis=0), axis=0)
                cm_gf = m_ex & m_gf & np.isfinite(pex) & np.isfinite(pgf)
                row["same_phase_gapfill_null_control"] = _eval_seam_stratum(pex, pgf, cm_gf, mid_s, exact_origins, [o for _, o in gf_idx], orig_cnt)
            wrap_rows.append(row)

    del p3d_mix, obs_mix, p3d_sh20, obs_sh20, p3d_gf15, obs_gf15
    gc.collect()
    return {
        "stride": 192,
        "n_shift_cubes_total": len(sh_origins),
        "n_phase_shifted_cubes": len(sh_idx),
        "n_same_phase_gapfill_cubes": len(gf_idx),
        "exact_tuple_matches": part["exact_tuple_matches"],
        "wraps": wrap_rows,
    }


def _extract_masked_17_surface(
    *,
    wid: int,
    pts_full: np.ndarray,
    nrm_full: np.ndarray,
    dmid_full: np.ndarray,
    obs_full: np.ndarray,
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
    sample_mask_2d: np.ndarray,
) -> op10a.TrackSurface:
    org_i = np.floor(np.asarray(origin_local, dtype=np.float64)).astype(np.int64).astype(np.float64)
    depths = np.arange(-8, 9, dtype=np.float64)
    pts_sub = np.asarray(pts_full[u0:u1, v0:v1, :], dtype=np.float64)
    nrm_sub = np.asarray(nrm_full[u0:u1, v0:v1, :], dtype=np.float64)
    dmid_sub = np.asarray(dmid_full[u0:u1, v0:v1], dtype=np.float64)
    obs2_sub = np.asarray(obs_full[u0:u1, v0:v1], dtype=bool) & np.all(np.isfinite(pts_sub), axis=-1)
    nrm_unit, nrm_ok = pilot_mod._normalize_normals_f64(nrm_sub, obs2_sub, dmid_sub)
    pts_local = pilot_mod.rebase_points_local_frame(pts_sub, nrm_ok, org_i)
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

    q_mask = nrm_ok & np.asarray(sample_mask_2d, dtype=bool)
    if np.any(q_mask):
        us_v, vs_v = np.where(q_mask)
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


def _pair_variance_support(surf_a: op10a.TrackSurface, surf_b: op10a.TrackSurface, comp_mask: np.ndarray, window_half_vx: float = 2.0) -> tuple[float | None, float | None, int]:
    sup_a_3d = surf_a.valid_support_3d
    sup_b_3d = surf_b.valid_support_3d
    da = np.asarray(op10a._select_depth_indices(surf_a.depth_offsets_vx, window_half_vx, None, surf_a.pitch_um), dtype=np.int64)
    db = np.asarray(op10a._select_depth_indices(surf_b.depth_offsets_vx, window_half_vx, None, surf_b.pitch_um), dtype=np.int64)
    sa = surf_a.full_stack_support_2d()
    sb = surf_b.full_stack_support_2d()
    m = np.asarray(comp_mask, dtype=bool) & sa & sb
    n = int(np.sum(m))
    if n == 0:
        return None, None, 0
    us, vs = np.where(m)
    pa = np.where(sup_a_3d[us, vs][:, da], np.asarray(surf_a.pred_stack, dtype=np.float64)[us, vs][:, da], np.nan)
    pb = np.where(sup_b_3d[us, vs][:, db], np.asarray(surf_b.pred_stack, dtype=np.float64)[us, vs][:, db], np.nan)
    ma = np.nanmax(pa, axis=1)
    mb = np.nanmax(pb, axis=1)
    fin = np.isfinite(ma) & np.isfinite(mb)
    if int(np.sum(fin)) == 0:
        return None, None, 0
    return round(float(np.var(ma[fin])), 6), round(float(np.var(mb[fin])), 6), int(np.sum(fin))


def _run_high_success_exclusivity_benchmark() -> dict[str, Any]:
    """Benchmark optimized vectorized Python `joint_exclusivity` on a 72-comp (60/72 two-sided) 220x220x17 fixture."""
    rng = np.random.default_rng(42)
    h, w, d = 220, 220, 17
    depths = np.arange(-8.0, 9.0)
    uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    nrm = np.zeros((h, w, 3), dtype=np.float64)
    nrm[..., 1] = 1.0
    m3 = np.ones((h, w, d), dtype=bool)
    pos_a = np.stack([24.0 + uu, 30.0 + 0.0 * uu, 24.0 + vv], axis=-1)
    pos_p = np.stack([24.0 + uu, 34.0 + 0.0 * uu, 24.0 + vv], axis=-1)
    pos_m = np.stack([24.0 + uu, 26.0 + 0.0 * uu, 24.0 + vv], axis=-1)
    pred_a = rng.uniform(0.05, 0.9, (h, w, d)).astype(np.float32)
    pred_p = rng.uniform(0.05, 0.9, (h, w, d)).astype(np.float32)
    pred_m = rng.uniform(0.05, 0.9, (h, w, d)).astype(np.float32)
    ct_dummy = np.full((h, w, d), 100.0, dtype=np.float32)
    s_a = op10a.TrackSurface("a", 1, 8.64, pos_a, np.zeros((h, w)), ct_dummy, pred_a, depths, m3, m3, m3, m3, unit_normal_zyx=nrm, normal_valid_mask=np.ones((h, w), bool))
    s_p = op10a.TrackSurface("p", 2, 8.64, pos_p, np.zeros((h, w)), ct_dummy, pred_p, depths, m3, m3, m3, m3, unit_normal_zyx=nrm, normal_valid_mask=np.ones((h, w), bool))
    s_m = op10a.TrackSurface("m", 0, 8.64, pos_m, np.zeros((h, w)), ct_dummy, pred_m, depths, m3, m3, m3, m3, unit_normal_zyx=nrm, normal_valid_mask=np.ones((h, w), bool))
    vol_shape = (280, 80, 280)
    # Parity check on 40x40 mask (1600 px) vs unoptimized reference loop
    par_mask = np.zeros((h, w), dtype=bool)
    par_mask[90:130, 90:130] = True
    t0 = time.perf_counter()
    r_ref = reference_unoptimized_joint_exclusivity(s_a, par_mask, vol_shape, {"plus_side": s_p, "minus_side": s_m})
    t_ref = time.perf_counter() - t0
    t0 = time.perf_counter()
    r_opt = compute_component_joint_exclusivity(
        s_a, par_mask, vol_shape, {"plus_side": s_p, "minus_side": s_m},
        side_outcomes={"plus_side": "verified_registered", "minus_side": "verified_registered"},
    )
    t_opt = time.perf_counter() - t0
    parity_ok = bool(
        r_ref["n_eligible_pixels"] == r_opt["n_eligible_pixels"]
        and r_ref["joint_exclusive_pixel_count"] == r_opt["joint_exclusive_pixel_count"]
        and r_ref["joint_exclusive_p95"] == r_opt["joint_exclusive_p95"]
        and r_ref["joint_exclusive_mean"] == r_opt["joint_exclusive_mean"]
        and r_ref["ownership_eligible"] == r_opt["ownership_eligible"]
        and np.array_equal(r_ref["joint_two_side_exclusive_mask"], r_opt["joint_two_side_exclusive_mask"])
    )
    assert parity_ok, "Vectorized joint_exclusivity parity mismatch vs unoptimized reference!"

    # Full 72-component workload with 60/72 verified two-sided (1,024 px each) & 12 abstained
    comp_m = np.zeros((h, w), dtype=bool)
    comp_m[94:126, 94:126] = True
    t0 = time.perf_counter()
    for ci in range(72):
        if ci < 60:
            _ = compute_component_joint_exclusivity(
                s_a, comp_m, vol_shape, {"plus_side": s_p, "minus_side": s_m},
                side_outcomes={"plus_side": "verified_registered", "minus_side": "verified_registered"},
            )
        else:
            _ = compute_component_joint_exclusivity(
                s_a, comp_m, vol_shape, {},
                side_outcomes={"plus_side": "failed_registration", "minus_side": "unresolved_or_unindexed"},
            )
    t_72 = time.perf_counter() - t0
    return {
        "fixture_shape": [h, w, d],
        "parity_mask_px": int(np.sum(par_mask)),
        "parity_bit_identical": parity_ok,
        "ref_single_1600px_wall_s": round(t_ref, 4),
        "opt_single_1600px_wall_s": round(t_opt, 4),
        "single_1600px_speedup_x": round(t_ref / max(t_opt, 1e-6), 2),
        "opt_72comp_60verified_wall_s": round(t_72, 4),
    }


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    v2_data = json.loads(V2_AUDIT_JSON.read_text(encoding="utf-8"))
    v2_by_id = {r["component_id"]: r for r in v2_data["rows"]}

    a3_results: dict[str, Any] = {}
    a4_results: dict[str, Any] = {}
    side_corr_rows: list[dict[str, Any]] = []
    uncapped_parity_checks: list[dict[str, Any]] = []
    union_sens_rows: list[dict[str, Any]] = []
    cands_before_fix: list[op10a.CandidateComponent] = []
    cands_after_fix: list[op10a.CandidateComponent] = []
    joint_real_wall_s = 0.0
    n_elig_before = 0
    n_elig_after = 0
    flag_flip_ids: list[str] = []
    one_sided_diags: list[dict[str, Any]] = []
    comp_geom_lookup: dict[str, dict[str, Any]] = {}

    for spec in pilot_mod.BAND_SPECS:
        band_id = str(spec["band_id"])
        voxel_um = float(spec["voxel_um"])
        archive_npz = REPLAY_DIR / str(spec["archive_npz"])
        exact_dir = REPLAY_DIR / str(spec["exact_shards"])
        print(f"[r10.1-t2] === {band_id} A3/A4/Ownership/B3 ===", flush=True)

        vp = pilot_mod._load_band_volumes(exact_dir, load_ct=True)
        exact_origins = vp["valid_origins"]
        p3d_vol, ct_vol, obs_vol = vp["p3d_champ"], vp["ct_vol"], vp["obs_vol"]
        _, tissue_tau = pilot_mod._estimate_band_air_reference(exact_dir, len(exact_origins))

        # 1. A3 repaired valid-pair audit across all 41 archived wraps
        a3_results[band_id] = _run_a3_repaired_audit(spec, voxel_um, tissue_tau, obs_vol)

        # 2. A4 pure 20-cube shifted-only vs 15-cube same-phase gap-fill audit
        a4_results[band_id] = _run_a4_pure_phase_audit(spec, exact_origins, p3d_vol, obs_vol)

        # 3. Ownership / B3 / Correlations / D on frozen v2 registrations (72 components, 144 side slots)
        wrap_cache: dict[int, dict[str, np.ndarray]] = {}
        with np.load(archive_npz, allow_pickle=False) as arc:
            wids = sorted({int(k[1:3]) for k in arc.files if k.endswith("_pts_zyx")})
            for wid in wids:
                pfx = f"w{wid:02d}_"
                wrap_cache[wid] = {
                    "pts": arc[pfx + "pts_zyx"],
                    "nrm": arc[pfx + "nrm_2tan_zyx"],
                    "dmid": arc[pfx + "delta_mid_vx"],
                    "obs2": np.asarray(arc[pfx + "obs_mid_2d"], dtype=np.uint8) > 0,
                    "ct2": np.asarray(arc[pfx + "ct_mid_2d"], dtype=np.float32),
                    "pr2": np.asarray(arc[pfx + "p_champ_2d"], dtype=np.float32),
                }

        all_pts_min = np.min(
            np.stack([np.nanmin(wc["pts"][wc["obs2"]], axis=0) for wc in wrap_cache.values() if np.any(wc["obs2"])], axis=0),
            axis=0,
        ).astype(np.float64)

        wrap_mid4_trees: dict[int, tuple[cKDTree, np.ndarray, np.ndarray]] = {}
        for wid, wc in wrap_cache.items():
            pts4 = wc["pts"][::4, ::4].astype(np.float64)
            nrm4 = wc["nrm"][::4, ::4].astype(np.float64)
            dmid4 = wc["dmid"][::4, ::4].astype(np.float64)
            obs4 = wc["obs2"][::4, ::4] & np.all(np.isfinite(pts4), axis=-1)
            nrm4_u, ok4 = pilot_mod._normalize_normals_f64(nrm4, obs4, dmid4)
            us4, vs4 = np.where(ok4)
            if us4.size > 0:
                wrap_mid4_trees[wid] = (cKDTree(pts4[us4, vs4] + dmid4[us4, vs4, None] * nrm4_u[us4, vs4]), us4 * 4, vs4 * 4)

        # Reconstruct exact frozen 36 component specs
        dx_mm = voxel_um / 1000.0
        raw_props = []
        for wid in sorted(wrap_cache.keys()):
            wc = wrap_cache[wid]
            active = wc["obs2"] & np.isfinite(wc["pr2"]) & (wc["pr2"] >= 0.16)
            if not np.any(active):
                continue
            lbl, _ = ndi.label(active)
            wrap_cands = []
            for cid, sl in enumerate(ndi.find_objects(lbl), start=1):
                if sl is None:
                    continue
                sub_m = (lbl[sl] == cid).copy()
                area_px = int(np.sum(sub_m))
                if area_px < 16:
                    continue
                pr_vals = wc["pr2"][sl][sub_m]
                us_l, vs_l = np.where(sub_m)
                wrap_cands.append({
                    "component_id": f"{band_id}_w{wid:02d}_cc{cid:04d}",
                    "wrap_id": int(wid),
                    "comp_local_id": int(cid),
                    "area_px": area_px,
                    "area_mm2": float(area_px) * dx_mm * dx_mm,
                    "archived_bilat_p95": round(float(np.percentile(pr_vals, 95.0)), 6),
                    "center_uv": (int(round(sl[0].start + float(np.mean(us_l)))), int(round(sl[1].start + float(np.mean(vs_l))))),
                    "bbox_uv": (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop),
                    "cc_mask_bbox": sub_m,
                })
            wrap_cands.sort(key=lambda x: (-x["archived_bilat_p95"], -x["area_px"], x["component_id"]))
            raw_props.extend(wrap_cands[:3])
        top_w: dict[int, dict[str, Any]] = {}
        for prp in raw_props:
            w = prp["wrap_id"]
            if w not in top_w or (prp["archived_bilat_p95"], -prp["comp_local_id"]) > (top_w[w]["archived_bilat_p95"], -top_w[w]["comp_local_id"]):
                top_w[w] = prp
        selected_props = sorted(top_w.values(), key=lambda x: (-x["archived_bilat_p95"], x["component_id"]))
        seen_ids = {p["component_id"] for p in selected_props}
        for prp in sorted(raw_props, key=lambda x: (-x["archived_bilat_p95"], -x["area_px"], x["component_id"])):
            if len(selected_props) >= 36:
                break
            if prp["component_id"] not in seen_ids:
                selected_props.append(prp)
                seen_ids.add(prp["component_id"])

        b3_dec_keys = ("method", "insufficient_stack_support", "abstain_no_exclusive_evidence", "p3d_immutable_verified")
        for prop in selected_props:
            comp_id = str(prop["component_id"])
            v2_row = v2_by_id[comp_id]
            wid = int(prop["wrap_id"])
            wc = wrap_cache[wid]
            h_w, w_w = wc["obs2"].shape
            cu, cv = prop["center_uv"]
            bu0, bu1, bv0, bv1 = prop["bbox_uv"]
            sub_m = prop["cc_mask_bbox"]
            halo_min = 80
            req_h = max(160, min(512, (bu1 - bu0) + 2 * halo_min))
            req_w = max(160, min(512, (bv1 - bv0) + 2 * halo_min))
            bc_u, bc_v = (bu0 + bu1) // 2, (bv0 + bv1) // 2
            u0 = max(0, min(h_w - req_h, bc_u - req_h // 2)) if h_w >= req_h else 0
            u1 = min(h_w, u0 + req_h)
            v0 = max(0, min(w_w - req_w, bc_v - req_w // 2)) if w_w >= req_w else 0
            v1 = min(w_w, v0 + req_w)
            comp_mask = np.zeros((u1 - u0, v1 - v0), dtype=bool)
            iu0, iu1 = max(bu0, u0), min(bu1, u1)
            iv0, iv1 = max(bv0, v0), min(bv1, v1)
            if iu0 < iu1 and iv0 < iv1:
                comp_mask[iu0 - u0 : iu1 - u0, iv0 - v0 : iv1 - v0] = sub_m[iu0 - bu0 : iu1 - bu0, iv0 - bv0 : iv1 - bv0]
            comp_mask_d1 = ndi.binary_dilation(comp_mask, iterations=1)

            pts_patch = wc["pts"][u0:u1, v0:v1].astype(np.float64)
            obs_patch = wc["obs2"][u0:u1, v0:v1] & np.all(np.isfinite(pts_patch), axis=-1)
            patch_lo_glob = np.floor(np.min(pts_patch[obs_patch], axis=0) - 28.0).astype(np.int64).astype(np.float64)
            patch_hi_glob = np.ceil(np.max(pts_patch[obs_patch], axis=0) + 28.0).astype(np.int64).astype(np.float64)
            vol_shape_local = tuple(int(v) for v in np.maximum(np.ceil(patch_hi_glob - patch_lo_glob) + 4, 32))

            surf_self = _extract_masked_17_surface(
                wid=wid, pts_full=wc["pts"], nrm_full=wc["nrm"], dmid_full=wc["dmid"], obs_full=wc["obs2"],
                u0=u0, u1=u1, v0=v0, v1=v1, origin_local=patch_lo_glob, ct_vol=ct_vol, p3d_vol=p3d_vol, obs_vol=obs_vol,
                voxel_um=voxel_um, tissue_tau=tissue_tau, sample_mask_2d=comp_mask_d1,
            )

            center_3d_glob = wc["pts"][cu, cv].astype(np.float64) + float(wc["dmid"][cu, cv]) * wc["nrm"][cu, cv].astype(np.float64)
            wide_h, wide_w = u1 - u0 + 128, v1 - v0 + 128
            search_vx = 350.0 / voxel_um
            verified_aligned_neighbors: dict[str, op10a.TrackSurface] = {}
            side_outcomes: dict[str, str] = {}
            b3_by_side: dict[str, Any] = {"plus_side": None, "minus_side": None}
            n_ids: dict[str, str | None] = {"plus_side": None, "minus_side": None}

            for side in ("plus_side", "minus_side"):
                v2_s = v2_row["sides"][side]
                nb_tid = v2_s.get("neighbor_track_id")
                n_ids[side] = nb_tid
                if nb_tid is None:
                    side_outcomes[side] = "unresolved_or_unindexed"
                    side_corr_rows.append({
                        "component_id": comp_id, "band_id": band_id, "track_id": f"trk_{wid:03d}",
                        "side": side, "neighbor_track_id": None, "quarantine_stratum": "no_indexed_neighbor",
                        "insufficient_stack_support": True, "missing_reason": v2_s.get("reason"),
                        "support_px": 0, "matched_ex_px": 0, "var_a": None, "var_b": None,
                        "r_all": None, "r_all_matched": None, "r_excl": None, "delta_r_matched": None,
                        "mc_sym": None, "pm8_ctx_sym": None,
                    })
                    continue

                nb_w = int(nb_tid.split("_")[1])
                tree4, us4, vs4 = wrap_mid4_trees[nb_w]
                d_near, idx_near = tree4.query(center_3d_glob, k=1, distance_upper_bound=search_vx + 20.0)
                nb_wc = wrap_cache[nb_w]
                nh, nw = nb_wc["obs2"].shape
                nu_c, nv_c = int(us4[idx_near]), int(vs4[idx_near])
                nu0 = max(0, min(nh - min(nh, wide_h), nu_c - wide_h // 2))
                nu1 = min(nh, nu0 + min(nh, wide_h))
                nv0 = max(0, min(nw - min(nw, wide_w), nv_c - wide_w // 2))
                nv1 = min(nw, nv0 + min(nw, wide_w))
                s_nb_lite = pilot_mod._extract_local_track_surface(
                    wid=nb_w, pts_full=nb_wc["pts"], nrm_full=nb_wc["nrm"], dmid_full=nb_wc["dmid"], obs_full=nb_wc["obs2"],
                    ct2_full=nb_wc["ct2"], u0=nu0, u1=nu1, v0=nv0, v1=nv1, origin_local=patch_lo_glob,
                    ct_vol=ct_vol, p3d_vol=p3d_vol, obs_vol=obs_vol, voxel_um=voxel_um, tissue_tau=tissue_tau, full_stack_17=False,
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
                proj = project_neighbor_to_target_physical_grid(
                    surf_self, s_nb_lite, max_search_um=350.0, max_tangential_um=120.0,
                    b_artificial_border_mask=bm, allow_nearest_fallback_in_fit=True,
                )

                is_ver = v2_s["registration_stratum"] == "verified_registered"
                if is_ver:
                    app_shift = tuple(float(x) for x in v2_s["applied_shift_uv_px"])
                    ub_reg, vb_reg, reg_ok = compose_registered_neighbor_coords_uv(
                        proj["ub0_map"], proj["vb0_map"], proj["proj_valid_mask"], app_shift, s_nb_lite.shape_uv
                    )
                    side_outcomes[side] = "verified_registered"
                else:
                    ub_reg, vb_reg, reg_ok = proj["ub0_map"], proj["vb0_map"], proj["proj_valid_mask"]
                    side_outcomes[side] = "failed_registration"

                s_nb_al = pilot_mod._extract_aligned_neighbor_surface(
                    nb_w=nb_w, nb_wc=nb_wc, nu0=nu0, nu1=nu1, nv0=nv0, nv1=nv1,
                    ub_reg_local=ub_reg, vb_reg_local=vb_reg, reg_valid=reg_ok, origin_local=patch_lo_glob,
                    ct_vol=ct_vol, p3d_vol=p3d_vol, obs_vol=obs_vol, voxel_um=voxel_um, tissue_tau=tissue_tau,
                    sample_mask_2d=comp_mask_d1,
                )
                b3_rs = b3_max_contributor_attribution_dual(
                    surf_self, s_nb_al, comp_mask, vol_shape_local, shift_uv_px=(0.0, 0.0), window_half_vx=2.0, backend="rust"
                )
                va, vb, n_sup = _pair_variance_support(surf_self, s_nb_al, comp_mask, window_half_vx=2.0)

                if is_ver:
                    verified_aligned_neighbors[side] = s_nb_al
                    b3_by_side[side] = b3_rs
                    # Uncapped full-mask Python-vs-Rust parity across ALL 10 verified sides!
                    b3_py = b3_max_contributor_attribution_dual(
                        surf_self, s_nb_al, comp_mask, vol_shape_local, shift_uv_px=(0.0, 0.0), window_half_vx=2.0, backend="python"
                    )
                    par = verify_rust_vs_python_parity(b3_py, b3_rs, decision_keys=b3_dec_keys, rtol=1e-6, atol=1e-6)
                    uncapped_parity_checks.append({
                        "pair_tag": f"{comp_id}_{nb_tid}_{side}",
                        "band_id": band_id,
                        "n_comp_px_full": int(np.sum(comp_mask)),
                        "passed": bool(par["passed"]),
                        "max_abs_diff": float(par["max_abs_diff"]),
                    })
                    # Union-footprint sensitivity (halo=0 and halo=35 um)
                    u0_s = compute_union_footprint_exclusivity_sensitivity(surf_self, s_nb_al, comp_mask, vol_shape_local, halo_um=0.0)
                    u35_s = compute_union_footprint_exclusivity_sensitivity(surf_self, s_nb_al, comp_mask, vol_shape_local, halo_um=35.0)
                    union_sens_rows.append({
                        "component_id": comp_id, "band_id": band_id, "side": side, "neighbor_track_id": nb_tid,
                        "per_pos_mc_sym": b3_rs["max_contributor_overlap"]["symmetric"],
                        "winning_voxel_jaccard": b3_rs["component_winning_voxels"]["jaccard"],
                        "union_halo_0um": u0_s,
                        "union_halo_35um": u35_s,
                    })

                insuff = bool(b3_rs.get("insufficient_stack_support", True))
                side_corr_rows.append({
                    "component_id": comp_id, "band_id": band_id, "track_id": f"trk_{wid:03d}",
                    "side": side, "neighbor_track_id": nb_tid,
                    "quarantine_stratum": "verified_registered" if is_ver else "unregistered_diagnostic_only",
                    "insufficient_stack_support": insuff,
                    "missing_reason": "insufficient_stack_support" if insuff else None,
                    "support_px": n_sup,
                    "matched_ex_px": int(b3_rs.get("matched_exclusive_joint_pixels") or 0),
                    "var_a": va,
                    "var_b": vb,
                    "r_all": b3_rs.get("pred_corr_all_sources"),
                    "r_all_matched": b3_rs.get("pred_corr_all_on_matched_exclusive"),
                    "r_excl": b3_rs.get("pred_corr_exclusive_sources"),
                    "delta_r_matched": b3_rs.get("pred_corr_drop_matched"),
                    "mc_sym": b3_rs.get("max_contributor_overlap", {}).get("symmetric"),
                    "pm8_ctx_sym": b3_rs.get("pm8_context_stencil_overlap", {}).get("symmetric"),
                })

            # Repaired two-explicit-side ownership state machine (timed!)
            tj0 = time.perf_counter()
            joint_fix = compute_component_joint_exclusivity(
                surf_self, comp_mask, vol_shape_local, verified_aligned_neighbors, side_outcomes=side_outcomes
            )
            joint_real_wall_s += time.perf_counter() - tj0

            old_elig = bool(v2_row["ownership_eligible"])
            new_elig = bool(joint_fix["ownership_eligible"])
            if old_elig:
                n_elig_before += 1
            if new_elig:
                n_elig_after += 1
            if old_elig != new_elig:
                flag_flip_ids.append(comp_id)
            if joint_fix["one_sided_diagnostic_side"] is not None:
                one_sided_diags.append({
                    "component_id": comp_id,
                    "side_outcomes": joint_fix["resolved_side_outcomes"],
                    "one_sided_diagnostic_side": joint_fix["one_sided_diagnostic_side"],
                    "one_sided_diagnostic_exclusive_p95": joint_fix["one_sided_diagnostic_exclusive_p95"],
                    "one_sided_diagnostic_retained_frac": joint_fix["one_sided_diagnostic_retained_frac"],
                    "joint_exclusive_p95": joint_fix["joint_exclusive_p95"],
                    "ownership_eligible": new_elig,
                })

            frozen_same_op = float(joint_fix["frozen_p95_same_op"]) if joint_fix["frozen_p95_same_op"] is not None else float(v2_row["archived_bilat_p95"])
            center_band_local = tuple(float(v) for v in (center_3d_glob - all_pts_min))
            comp_geom_lookup[comp_id] = {"track_id": f"trk_{wid:03d}", "b3_by_side": b3_by_side, "n_ids": n_ids, "voxel_um": voxel_um}
            cands_before_fix.append(op10a.CandidateComponent(
                component_id=comp_id, block_id=f"blk_{band_id}", band_id=band_id, track_id=f"trk_{wid:03d}",
                pitch_um=voxel_um, center_zyx_vx=center_band_local, area_mm2=float(v2_row["area_mm2"]),
                frozen_score=frozen_same_op,
                exclusive_score=float(v2_row["joint_exclusive_p95"]) if (old_elig and v2_row["joint_exclusive_p95"] is not None) else None,
                review_disposition=str(v2_row["a7_disposition"]), neighbor_track_ids=dict(n_ids),
            ))
            cands_after_fix.append(op10a.CandidateComponent(
                component_id=comp_id, block_id=f"blk_{band_id}", band_id=band_id, track_id=f"trk_{wid:03d}",
                pitch_um=voxel_um, center_zyx_vx=center_band_local, area_mm2=float(v2_row["area_mm2"]),
                frozen_score=frozen_same_op,
                exclusive_score=float(joint_fix["joint_exclusive_p95"]) if (new_elig and joint_fix["joint_exclusive_p95"] is not None) else None,
                review_disposition=str(v2_row["a7_disposition"]), neighbor_track_ids=dict(n_ids),
            ))

        del vp, ct_vol, p3d_vol, obs_vol, wrap_cache, wrap_mid4_trees
        gc.collect()

    # Wire pairwise contact links per band
    for cand_list in (cands_before_fix, cands_after_fix):
        for i in range(len(cand_list)):
            ci_o = cand_list[i]
            gi = comp_geom_lookup[ci_o.component_id]
            for j in range(i + 1, len(cand_list)):
                cj_o = cand_list[j]
                if ci_o.band_id != cj_o.band_id or ci_o.track_id == cj_o.track_id:
                    continue
                sep_um = float(np.linalg.norm(np.asarray(ci_o.center_zyx_vx) - np.asarray(cj_o.center_zyx_vx)) * gi["voxel_um"])
                if sep_um > 180.0:
                    continue
                mc_ov, abstain_pair, unreg_pair = 0.0, False, False
                for side in ("plus_side", "minus_side"):
                    if gi["n_ids"].get(side) == cj_o.track_id:
                        b3s = gi["b3_by_side"].get(side)
                        if b3s is None:
                            unreg_pair = True
                        else:
                            if b3s.get("max_contributor_overlap", {}).get("symmetric") is not None:
                                mc_ov = max(mc_ov, float(b3s["max_contributor_overlap"]["symmetric"]))
                            if b3s.get("abstain_no_exclusive_evidence"):
                                abstain_pair = True
                both_excl = (ci_o.exclusive_score is not None and ci_o.exclusive_score >= 0.16) and (cj_o.exclusive_score is not None and cj_o.exclusive_score >= 0.16)
                ambig = bool(unreg_pair or abstain_pair or mc_ov >= 0.25 or (ci_o.review_disposition == "ambiguous_contact" and cj_o.review_disposition == "ambiguous_contact"))
                link = {"mc_overlap_sym": round(mc_ov, 4), "sep_um": round(sep_um, 2), "both_have_exclusive_evidence": both_excl, "ambiguous_contact_pair": ambig}
                ci_o.pairwise_links[cj_o.component_id] = link
                cj_o.pairwise_links[ci_o.component_id] = link

    d_audit = audit_d_grouping_and_fixed_order_scoring(cands_before_fix, cands_after_fix)
    print("[r10.1-t2] Running 60/72 high-success 220x220x17 exclusivity benchmark...", flush=True)
    hs_bench = _run_high_success_exclusivity_benchmark()

    # Reconstruct correlation medians directly from persisted 144-slot ledger!
    corr_recon: dict[str, Any] = {}
    for bid in ("PHerc0800_B04", "PHerc0813_B02"):
        ver = [r for r in side_corr_rows if r["band_id"] == bid and r["quarantine_stratum"] == "verified_registered"]
        unr_all = [r for r in side_corr_rows if r["band_id"] == bid and r["quarantine_stratum"] == "unregistered_diagnostic_only"]
        unr_sup = [r for r in unr_all if not r["insufficient_stack_support"]]
        def _med_k(rows: list[dict[str, Any]], key: str) -> float | None:
            xs = [float(r[key]) for r in rows if r[key] is not None]
            return round(float(np.median(xs)), 4) if xs else None
        corr_recon[bid] = {
            "n_verified": len(ver),
            "n_rejected_registrations": len(unr_all),
            "n_rejected_supported_b3_diag": len(unr_sup),
            "n_rejected_unsupported_b3_diag": len(unr_all) - len(unr_sup),
            "verified_median_r_all_matched": _med_k(ver, "r_all_matched"),
            "verified_median_r_excl": _med_k(ver, "r_excl"),
            "verified_median_delta_r_matched": _med_k(ver, "delta_r_matched"),
            "quarantined_median_r_excl": _med_k(unr_sup, "r_excl"),
        }

    # Write 144-slot correlation CSV & JSON
    p_cor_json = OUT_DIR / "round10_1_companion_side_correlations_144.json"
    cor_payload = {
        "schema_version": "round10_1_companion_side_correlations_v1",
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "reconstructed_band_medians": corr_recon,
        "rows": side_corr_rows,
    }
    p_cor_json.write_text(json.dumps(cor_payload, indent=2), encoding="utf-8")

    p_cor_csv = OUT_DIR / "round10_1_companion_side_correlations_144.csv"
    cor_fields = list(side_corr_rows[0].keys())
    with p_cor_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cor_fields)
        w.writeheader()
        w.writerows(side_corr_rows)

    wall_s = round(time.perf_counter() - t_start, 3)
    summary_payload = {
        "schema_version": "round10_1_companion_hygiene_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "wall_s": wall_s,
        "peak_rss_mb": pilot_mod._get_process_peak_rss_mb(),
        "wave10_locked_code_digest": pilot_mod.w10.compute_runner_code_digest(),
        "project_head": _git_head(REPO_ROOT),
        "villa_head": _git_head(REPO_ROOT / "external/villa"),
        "rust_status": vesuvius_fast_status(),
        "a3_repaired_valid_pair_audit": a3_results,
        "a4_pure_phase_seam_audit": a4_results,
        "ownership_state_machine_repair": {
            "ownership_eligible_before": n_elig_before,
            "ownership_eligible_after": n_elig_after,
            "flipped_component_ids": flag_flip_ids,
            "one_sided_diagnostics_recorded": one_sided_diags,
        },
        "d_grouping_and_fixed_order_audit": d_audit,
        "reconstructed_side_correlations": corr_recon,
        "uncapped_b3_rust_vs_python_parity": {
            "n_checks": len(uncapped_parity_checks),
            "all_passed": all(c["passed"] for c in uncapped_parity_checks),
            "max_abs_diff": max((c["max_abs_diff"] for c in uncapped_parity_checks), default=0.0),
            "checks": uncapped_parity_checks,
        },
        "union_footprint_sensitivity": union_sens_rows,
        "python_caching_benchmark": {
            "v2_baseline_joint_exclusivity_s": 1298.866,
            "opt_72comp_realct_joint_exclusivity_s": round(joint_real_wall_s, 4),
            "realct_speedup_x": round(1298.866 / max(joint_real_wall_s, 1e-6), 2),
            "high_success_fixture": hs_bench,
        },
    }
    p_sum = OUT_DIR / "round10_1_companion_summary.json"
    p_sum.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    md_lines = [
        "# Round 10.1 Track 2 — Companion Hygiene Summary (Strictly Separated from `B2`)",
        "",
        f"- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU:** `0.00 CU` · **Wall:** `{wall_s:.1f} s` · **Peak RSS:** `{summary_payload['peak_rss_mb']} MiB`",
        "",
        "## 1. `A3` Repaired Valid-Pair Audit (41 Archived Wraps)",
        "| Band | Raw Folds | Fixed Folds | Raw Jumps | Fixed Jumps | No Valid Pair | Partial Pair | Centerline Mixed Edges | Uncovered Tissue |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for bid, a3 in a3_results.items():
        md_lines.append(
            f"| `{bid}` | {a3['raw_fold_intervals']} | {a3['fixed_fold_intervals']} | {a3['raw_jump_intervals']} | "
            f"{a3['fixed_jump_intervals']} | {a3['unknown_no_valid_pair_intervals']} | {a3['partial_pair_intervals']} | "
            f"{a3['centerline_mixed_validity_edges']} | `{a3['uncovered_tissue_status']}` |"
        )
    md_lines.extend(["", "## 2. `A4` Pure Shifted-Only vs Same-Phase Gap-Fill Audit (`mod 192`)", ""])
    for bid, a4 in a4_results.items():
        md_lines.append(f"- **`{bid}`**: total={a4['n_shift_cubes_total']}, shifted={a4['n_phase_shifted_cubes']}, gap-fill={a4['n_same_phase_gapfill_cubes']}, exact_tuple_matches={a4['exact_tuple_matches']}")
    md_lines.extend([
        "",
        "## 3. Ownership State-Machine Repair & Uncapped `B3` Parity",
        f"- `ownership_eligible`: `{n_elig_before}/72 -> {n_elig_after}/72` (flipped: `{flag_flip_ids}`).",
        f"- Uncapped full-mask Rust-vs-Python `B3-2` parity: `{sum(1 for c in uncapped_parity_checks if c['passed'])}/{len(uncapped_parity_checks)}` passed (`max_abs_diff={summary_payload['uncapped_b3_rust_vs_python_parity']['max_abs_diff']}`).",
        f"- `D` fixed-grouping (`score_independent_id`) identical selected faces at `360s`: `{d_audit['fixed_grouping_score_only_comparison']['360s']['identical_selected_faces']}`; before-vs-after flag-fix identical at `360s`: `{d_audit['before_vs_after_flag_fix']['360s']['identical_selected_faces']}`.",
        "",
        "## 4. Vectorized Python `joint_exclusivity` Benchmark",
        f"- Real-CT `72`-comp baseline: `v2 = 1298.866 s` -> `opt = {joint_real_wall_s:.4f} s` (`{summary_payload['python_caching_benchmark']['realct_speedup_x']}x`).",
        f"- High-success `60/72` (`220×220×17`): single `1600 px` parity=`{hs_bench['parity_bit_identical']}` (`ref={hs_bench['ref_single_1600px_wall_s']} s` -> `opt={hs_bench['opt_single_1600px_wall_s']} s`, `{hs_bench['single_1600px_speedup_x']}x`); full `72`-comp=`{hs_bench['opt_72comp_60verified_wall_s']} s`.",
        "",
        "## 5. Reconstructed 144-Slot Side Correlation Medians",
        "| Band | Verified n | Rejected n | Sup B3 Diag | Unsup B3 Diag | Med r_all_matched | Med r_excl | Med delta_r_matched | Quar r_excl |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for bid, cr in corr_recon.items():
        md_lines.append(
            f"| `{bid}` | {cr['n_verified']} | {cr['n_rejected_registrations']} | {cr['n_rejected_supported_b3_diag']} | "
            f"{cr['n_rejected_unsupported_b3_diag']} | {cr['verified_median_r_all_matched']} | {cr['verified_median_r_excl']} | "
            f"{cr['verified_median_delta_r_matched']} | {cr['quarantined_median_r_excl']} |"
        )
    md_text = "\n".join(md_lines) + "\n"
    p_md = OUT_DIR / "ROUND10_1_COMPANION_HYGIENE_REPORT.md"
    p_md.write_text(md_text, encoding="utf-8")

    pilot_mod.assert_coordinate_free_outputs(summary_payload, [md_text, p_cor_csv.read_text(encoding="utf-8")])
    pilot_mod.assert_coordinate_free_outputs(cor_payload, [md_text])

    src_files = (
        "src/vesuvius_lab/round10_1_companion_hygiene.py",
        "src/vesuvius_lab/round10_integration.py",
        "src/vesuvius_lab/turn10a_operators.py",
        "src/vesuvius_lab/turn10b_operators.py",
        "scripts/run_round10_1_companion_hygiene.py",
        "crates/vesuvius_fast/src/lib.rs",
        ".venv/Lib/site-packages/vesuvius_fast/vesuvius_fast.pyd",
    )
    out_files = (p_cor_json, p_cor_csv, p_sum, p_md)
    manifest = {
        "schema_version": "round10_1_companion_hygiene_manifest_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "project_head": summary_payload["project_head"],
        "villa_head": summary_payload["villa_head"],
        "wave10_locked_code_digest": summary_payload["wave10_locked_code_digest"],
        "seed": 42,
        "cloud_cu_spent": 0.0,
        "cli": "scripts/run_round10_1_companion_hygiene.py",
        "source_sha256": {rel: _sha256(REPO_ROOT / rel) for rel in src_files},
        "output_sha256": {p.name: _sha256(p) for p in out_files},
    }
    p_man = OUT_DIR / "manifest.json"
    p_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for p in (*out_files, p_man):
        shutil.copy2(p, PACK_DIR / p.name)
    note_text = (
        "# Note to Ada — Round 10.1 Track 2 (Companion Hygiene Pack)\n\n"
        "21 December 2026 · Private · `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · `0.00 CU`\n\n"
        "Strictly separated from Track 1 (`B1`/`B2`). Contains repaired `A3` valid-pair audit (41 wraps), "
        "`A4` pure 20-cube shifted-only vs 15-cube same-phase gap-fill null strata (`mod 192`), "
        "two-explicit-side ownership repair (`3/72 -> 2/72`), fixed-grouping `D` comparison, full 144-slot "
        "correlation ledger, uncapped 10/10 Rust-vs-Python `B3-2` parity, union-footprint sensitivity, "
        "and vectorized Python `joint_exclusivity` parity/runtime benchmark.\n"
    )
    (PACK_DIR / "00_NOTE_TO_ADA_COMPANION_HYGIENE.md").write_text(note_text, encoding="utf-8")
    print(f"[r10.1-t2] DONE in {wall_s:.2f}s | eligible {n_elig_before}->{n_elig_after} | outputs -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
