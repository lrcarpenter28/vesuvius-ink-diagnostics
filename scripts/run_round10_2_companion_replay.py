"""Round 10.2 Track 2 Runner — Full-Midplane Support Recovery, Explicit 35 µm Halo Supply,
Two-Sided Ownership Recheck, Per-Band `D` Budgets, `A3` Valid-Geometry Runs, `W22` Contrast & Timing (`0.00 CU`).

Strictly preserves every historical file and manifest SHA-256 lock. Writes strictly coordinate-free outputs to:
  - `reports/round10_2_companion/`
  - `scratch/ada_round10_2_companion_pack/`
"""

from __future__ import annotations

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
from typing import Any, Mapping

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_round10_1_b1_b2_isolated as t1_101  # noqa: E402
import run_round10_1_companion_hygiene as t2_101  # noqa: E402
import run_round10_local_realct_dev_pilot as pilot_mod  # noqa: E402
from vesuvius_lab import phase3_3d_scout as p3  # noqa: E402
from vesuvius_lab import turn10a_operators as op10a  # noqa: E402
from vesuvius_lab import turn10b_operators as op10b  # noqa: E402
from vesuvius_lab.round10_1_companion_hygiene import (  # noqa: E402
    build_phase_partition_origins,
    reference_unoptimized_joint_exclusivity,
    stitch_indexed_subset_sparse_volume,
)
from vesuvius_lab.round10_2_companion import (  # noqa: E402
    audit_d_per_band_and_pooled,
    build_physical_3d_sheet_halo,
    compute_comparable_block_seam_contrast,
    compute_union_footprint_explicit_region,
    wire_bidirectional_symmetric_links,
)
from vesuvius_lab.round10_integration import (  # noqa: E402
    b3_max_contributor_attribution_dual,
    compose_registered_neighbor_coords_uv,
    compute_component_joint_exclusivity,
    project_neighbor_to_target_physical_grid,
)
from vesuvius_lab.rust_accel import vesuvius_fast_status  # noqa: E402

REPLAY_DIR = pilot_mod.REPLAY_DIR
V2_AUDIT_JSON = REPO_ROOT / "reports/round10_realct_dev_pilot/round10_corrected_per_component_audit.json"
OUT_DIR = REPO_ROOT / "reports/round10_2_companion"
PACK_DIR = REPO_ROOT / "scratch/ada_round10_2_companion_pack"
OBS_FULL_THR = pilot_mod.OBS_FULL_THR


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def _run_a3_valid_geometry_runs(spec: Mapping[str, Any], voxel_um: float, tissue_tau: float, obs_vol: Any) -> dict[str, Any]:
    archive_npz = REPLAY_DIR / str(spec["archive_npz"])
    all_17 = np.arange(-8, 9, dtype=np.float64)
    per_wrap = []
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
                mv4, nv4 = mid4[u4, v4], nrm4_s[u4, v4]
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
            r1 = op10b.a3_m1_arc_jacobian_window(grid, respect_geometry_validity=True, min_paired_rows=1)
            r4 = op10b.a3_m1_arc_jacobian_window(grid, respect_geometry_validity=True, min_paired_rows=4)
            _, col_h_mm, _ = op10b._surface_arc_and_jacobian(grid, valid_geom=ok4)
            valid_h = col_h_mm[col_h_mm > 0.0]
            per_wrap.append({
                "wrap_id": int(wid),
                "total_surface_area_mm2": r1["total_surface_area_mm2"],
                "valid_tissue_area_mm2": r1["valid_tissue_area_mm2"],
                "median_valid_height_mm": round(float(np.median(valid_h)), 4) if valid_h.size > 0 else 0.0,
                "run_3mm_min1_pair_mm": r1["longest_stable_run_mm"],
                "run_3mm_min4_pair_mm": r4["longest_stable_run_mm"],
                "folds_min1": r1["fold_back_intervals"],
                "folds_min4": r4["fold_back_intervals"],
                "jumps_min1": r1["jump_events"],
                "jumps_min4": r4["jump_events"],
                "no_valid_pair_intervals": r1["no_valid_pair_intervals"],
                "unknown_intervals_min4": r4["unknown_intervals"],
                "uncovered_tissue_status": r1["uncovered_tissue_status"],
            })
    return {
        "n_wraps": len(per_wrap),
        "total_valid_tissue_area_mm2": round(sum(w["valid_tissue_area_mm2"] for w in per_wrap), 4),
        "total_folds_min1": sum(w["folds_min1"] for w in per_wrap),
        "total_folds_min4": sum(w["folds_min4"] for w in per_wrap),
        "total_jumps_min1": sum(w["jumps_min1"] for w in per_wrap),
        "total_jumps_min4": sum(w["jumps_min4"] for w in per_wrap),
        "median_run_3mm_min1_mm": round(float(np.median([w["run_3mm_min1_pair_mm"] for w in per_wrap])), 4),
        "median_run_3mm_min4_mm": round(float(np.median([w["run_3mm_min4_pair_mm"] for w in per_wrap])), 4),
        "uncovered_tissue_status": "unavailable_no_independent_native_mask",
        "wraps": per_wrap,
    }


def _run_a4_comparable_block_contrasts(spec: Mapping[str, Any], exact_origins: list[tuple[int, int, int]], p3d_exact: Any, obs_exact: Any) -> dict[str, Any]:
    shift_dir = REPLAY_DIR / str(spec["shift_shards"])
    p1 = json.loads((shift_dir / "_pass1_complete.json").read_text(encoding="utf-8"))
    sh_origins = [tuple(int(v) for v in o) for o in p1["valid_origins"]]
    part = build_phase_partition_origins(exact_origins, sh_origins, stride=192)
    sh_idx, gf_idx = part["phase_shifted_indexed"], part["same_phase_gapfill_indexed"]
    if not sh_idx or not gf_idx:
        return {"status": "no_mixed_gapfill_stratum", "n_shifted": len(sh_idx), "n_gapfill": len(gf_idx)}

    p3d_sh = stitch_indexed_subset_sparse_volume(sh_idx, shift_dir, "champ3d.npy")
    obs_sh = p3.build_observed_support_volume([o for _, o in sh_idx], side=256)
    p3d_gf = stitch_indexed_subset_sparse_volume(gf_idx, shift_dir, "champ3d.npy")
    obs_gf = p3.build_observed_support_volume([o for _, o in gf_idx], side=256)
    nu5 = (-2.0, -1.0, 0.0, 1.0, 2.0)
    sh_orgs = [o for _, o in sh_idx]
    gf_orgs = [o for _, o in gf_idx]
    rows = []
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
            m_ex, m_sh, m_gf = ok_b.copy(), ok_b.copy(), ok_b.copy()
            m_gft = np.zeros_like(ok_b)
            s_ex, s_sh, s_gf = [], [], []
            for nu in nu5:
                qk = mid_s[us_b, vs_b] + float(nu) * nrm_s[us_b, vs_b]
                for m_tar, vol_o in ((m_ex, obs_exact), (m_sh, obs_sh)):
                    tmp = np.zeros_like(ok_b); tmp[us_b, vs_b] = vol_o.sample_points_trilinear(qk, fill_value=0.0) >= OBS_FULL_THR; m_tar &= tmp
                gv = obs_gf.sample_points_trilinear(qk, fill_value=0.0)
                tmp = np.zeros_like(ok_b); tmp[us_b, vs_b] = gv >= OBS_FULL_THR; m_gf &= tmp
                tmp_t = np.zeros_like(ok_b); tmp_t[us_b, vs_b] = gv > 0.0; m_gft |= tmp_t
                for arr_l, vol_p in ((s_ex, p3d_exact), (s_sh, p3d_sh), (s_gf, p3d_gf)):
                    vp = np.full(ok_b.shape, np.nan, dtype=np.float64); vp[us_b, vs_b] = vol_p.sample_points_trilinear(qk, fill_value=0.0); arr_l.append(vp)
            pex = np.max(np.stack(s_ex, axis=0), axis=0)
            psh = np.max(np.stack(s_sh, axis=0), axis=0)
            pgf = np.max(np.stack(s_gf, axis=0), axis=0)
            cm_sh = m_ex & m_sh & np.isfinite(pex) & np.isfinite(psh)
            cm_gf = m_ex & m_gf & np.isfinite(pex) & np.isfinite(pgf)
            d_ex = pilot_mod._min_dist_to_cube_boundary_vx(mid_s.astype(np.float32), exact_origins)
            d_sh = pilot_mod._min_dist_to_cube_boundary_vx(mid_s.astype(np.float32), sh_orgs)
            d_gf = pilot_mod._min_dist_to_cube_boundary_vx(mid_s.astype(np.float32), gf_orgs)
            e_sh, i_sh = cm_sh & (np.minimum(d_ex, d_sh) <= 24.0), cm_sh & (np.minimum(d_ex, d_sh) > 24.0)
            e_gf, i_gf = cm_gf & (np.minimum(d_ex, d_gf) <= 24.0), cm_gf & (np.minimum(d_ex, d_gf) > 24.0)
            rows.append({
                "wrap_id": int(wid),
                "contrast_64x64": compute_comparable_block_seam_contrast(
                    e_sh, i_sh, np.abs(psh - pex), ((pex >= 0.16) != (psh >= 0.16)).astype(np.float64),
                    e_gf, i_gf, np.abs(pgf - pex), ((pex >= 0.16) != (pgf >= 0.16)).astype(np.float64),
                    block_size=64,
                ),
                "contrast_128x128": compute_comparable_block_seam_contrast(
                    e_sh, i_sh, np.abs(psh - pex), ((pex >= 0.16) != (psh >= 0.16)).astype(np.float64),
                    e_gf, i_gf, np.abs(pgf - pex), ((pex >= 0.16) != (pgf >= 0.16)).astype(np.float64),
                    block_size=128,
                ),
            })
    del p3d_sh, obs_sh, p3d_gf, obs_gf
    gc.collect()
    return {"status": "OK", "n_shifted": len(sh_idx), "n_gapfill": len(gf_idx), "wraps": rows}


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    v2_data = json.loads(V2_AUDIT_JSON.read_text(encoding="utf-8"))
    v2_by_id = {r["component_id"]: r for r in v2_data["rows"]}

    ten_side_replays: list[dict[str, Any]] = []
    halo_rows: list[dict[str, Any]] = []
    side_corr_144: list[dict[str, Any]] = []
    ownership_recheck: list[dict[str, Any]] = []
    cands_before: list[op10a.CandidateComponent] = []
    cands_after: list[op10a.CandidateComponent] = []
    comp_geom_lookup: dict[str, dict[str, Any]] = {}
    a3_valid_runs: dict[str, Any] = {}
    a4_contrasts: dict[str, Any] = {}
    timing_matched_ref_s = 0.0
    timing_matched_opt_s = 0.0
    timing_matched_n = 0
    timing_parity_ok = True

    for spec in pilot_mod.BAND_SPECS:
        band_id = str(spec["band_id"])
        voxel_um = float(spec["voxel_um"])
        archive_npz = REPLAY_DIR / str(spec["archive_npz"])
        exact_dir = REPLAY_DIR / str(spec["exact_shards"])
        print(f"[r10.2-t2] === {band_id} ===", flush=True)

        vp = pilot_mod._load_band_volumes(exact_dir, load_ct=True)
        exact_origins = vp["valid_origins"]
        p3d_vol, ct_vol, obs_vol = vp["p3d_champ"], vp["ct_vol"], vp["obs_vol"]
        _, tissue_tau = pilot_mod._estimate_band_air_reference(exact_dir, len(exact_origins))

        a3_valid_runs[band_id] = _run_a3_valid_geometry_runs(spec, voxel_um, tissue_tau, obs_vol)
        a4_contrasts[band_id] = _run_a4_comparable_block_contrasts(spec, exact_origins, p3d_vol, obs_vol)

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
        all_pts_min = np.min(np.stack([np.nanmin(wc["pts"][wc["obs2"]], axis=0) for wc in wrap_cache.values() if np.any(wc["obs2"])], axis=0), axis=0).astype(np.float64)
        selected_props = t1_101._select_frozen_36_props(wrap_cache, band_id, voxel_um, tissue_tau)
        assert len(selected_props) == 36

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

            # Full strict target midplane for projection & composition + sparse 17-depth stacks for B3!
            dense_mid = t1_101._extract_midplane_surface(
                wid=wid, pts_full=wc["pts"], nrm_full=wc["nrm"], dmid_full=wc["dmid"], obs_full=wc["obs2"], ct2_full=wc["ct2"],
                u0=u0, u1=u1, v0=v0, v1=v1, origin_local=patch_lo_glob, ct_vol=ct_vol, obs_vol=obs_vol,
                voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
            )
            sparse_self = t2_101._extract_masked_17_surface(
                wid=wid, pts_full=wc["pts"], nrm_full=wc["nrm"], dmid_full=wc["dmid"], obs_full=wc["obs2"],
                u0=u0, u1=u1, v0=v0, v1=v1, origin_local=patch_lo_glob, ct_vol=ct_vol, p3d_vol=p3d_vol, obs_vol=obs_vol,
                voxel_um=voxel_um, tissue_tau=tissue_tau, sample_mask_2d=comp_mask_d1,
            )

            center_3d_glob = wc["pts"][cu, cv].astype(np.float64) + float(wc["dmid"][cu, cv]) * wc["nrm"][cu, cv].astype(np.float64)
            wide_h, wide_w = u1 - u0 + 128, v1 - v0 + 128
            search_vx = 350.0 / voxel_um
            ver_nb_v2: dict[str, op10a.TrackSurface] = {}
            ver_nb_prod: dict[str, op10a.TrackSurface] = {}
            side_outcomes: dict[str, str] = {}
            b3_by_side: dict[str, Any] = {"plus_side": None, "minus_side": None}
            n_ids: dict[str, str | None] = {"plus_side": None, "minus_side": None}

            for side in ("plus_side", "minus_side"):
                v2_s = v2_row["sides"][side]
                nb_tid = v2_s.get("neighbor_track_id")
                n_ids[side] = nb_tid
                if nb_tid is None:
                    side_outcomes[side] = "unresolved_or_unindexed"
                    side_corr_144.append({
                        "component_id": comp_id, "band_id": band_id, "track_id": f"trk_{wid:03d}", "side": side,
                        "neighbor_track_id": None, "quarantine_stratum": "no_indexed_neighbor",
                        "matched_ex_px": 0, "r_all_matched": None, "r_excl": None, "delta_r_matched": None,
                        "mc_sym": None, "pm8_ctx_sym": None,
                    })
                    continue

                nb_w = int(nb_tid.split("_")[1])
                tree4, us4, vs4 = wrap_mid4_trees[nb_w]
                _, idx_near = tree4.query(center_3d_glob, k=1, distance_upper_bound=search_vx + 20.0)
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

                proj_v2 = project_neighbor_to_target_physical_grid(
                    dense_mid, s_nb_lite, max_search_um=350.0, max_tangential_um=120.0,
                    b_artificial_border_mask=bm, allow_nearest_fallback_in_fit=True,
                )
                proj_prod = project_neighbor_to_target_physical_grid(
                    dense_mid, s_nb_lite, max_search_um=350.0, max_tangential_um=120.0,
                    b_artificial_border_mask=bm, allow_nearest_fallback_in_fit=False,
                )
                is_ver = v2_s["registration_stratum"] == "verified_registered"
                if is_ver:
                    app_shift = tuple(float(x) for x in v2_s["applied_shift_uv_px"])
                    ub_v2, vb_v2, ok_v2 = compose_registered_neighbor_coords_uv(proj_v2["ub0_map"], proj_v2["vb0_map"], proj_v2["proj_valid_mask"], app_shift, s_nb_lite.shape_uv)
                    ub_pr, vb_pr, ok_pr = compose_registered_neighbor_coords_uv(proj_prod["ub0_map"], proj_prod["vb0_map"], proj_prod["proj_valid_mask"], app_shift, s_nb_lite.shape_uv)
                    side_outcomes[side] = "verified_registered"

                    # Supply full requested halo (diamond 4-step AND physical 3D sheet 35 um)
                    halo_d4 = ndi.binary_dilation(comp_mask, iterations=round(35.0 / voxel_um))
                    halo_p35 = build_physical_3d_sheet_halo(dense_mid, comp_mask, radius_um=35.0)
                    supply_mask = comp_mask_d1 | halo_d4 | halo_p35

                    nb_al_v2 = pilot_mod._extract_aligned_neighbor_surface(
                        nb_w=nb_w, nb_wc=nb_wc, nu0=nu0, nu1=nu1, nv0=nv0, nv1=nv1,
                        ub_reg_local=ub_v2, vb_reg_local=vb_v2, reg_valid=ok_v2, origin_local=patch_lo_glob,
                        ct_vol=ct_vol, p3d_vol=p3d_vol, obs_vol=obs_vol, voxel_um=voxel_um, tissue_tau=tissue_tau,
                        sample_mask_2d=supply_mask,
                    )
                    nb_al_pr = pilot_mod._extract_aligned_neighbor_surface(
                        nb_w=nb_w, nb_wc=nb_wc, nu0=nu0, nu1=nu1, nv0=nv0, nv1=nv1,
                        ub_reg_local=ub_pr, vb_reg_local=vb_pr, reg_valid=ok_pr, origin_local=patch_lo_glob,
                        ct_vol=ct_vol, p3d_vol=p3d_vol, obs_vol=obs_vol, voxel_um=voxel_um, tissue_tau=tissue_tau,
                        sample_mask_2d=supply_mask,
                    )
                    b3_v2 = b3_max_contributor_attribution_dual(sparse_self, nb_al_v2, comp_mask, vol_shape_local, shift_uv_px=(0.0, 0.0), window_half_vx=2.0, backend="rust")
                    b3_pr = b3_max_contributor_attribution_dual(sparse_self, nb_al_pr, comp_mask, vol_shape_local, shift_uv_px=(0.0, 0.0), window_half_vx=2.0, backend="rust")
                    ver_nb_v2[side] = nb_al_v2
                    ver_nb_prod[side] = nb_al_pr
                    b3_by_side[side] = b3_pr

                    exact_rec = bool(
                        b3_v2["matched_exclusive_joint_pixels"] == v2_s["b3_matched_ex_px"]
                        and b3_v2["max_contributor_overlap"]["symmetric"] == v2_s["b3_mc_sym"]
                        and b3_v2["pm8_context_stencil_overlap"]["symmetric"] == v2_s["b3_pm8_ctx_sym"]
                        and b3_v2["component_winning_voxels"]["jaccard"] == v2_s["b3_winning_voxels"]["jaccard"]
                    )
                    ten_side_replays.append({
                        "band_id": band_id, "component_id": comp_id, "side": side, "neighbor_track_id": nb_tid,
                        "v2_recovered_exact": exact_rec,
                        "v2_comparator": {
                            "matched_ex_px": b3_v2["matched_exclusive_joint_pixels"],
                            "mc_sym": b3_v2["max_contributor_overlap"]["symmetric"],
                            "pm8_ctx_sym": b3_v2["pm8_context_stencil_overlap"]["symmetric"],
                            "r_all_matched": b3_v2["pred_corr_all_on_matched_exclusive"],
                            "r_excl": b3_v2["pred_corr_exclusive_sources"],
                            "delta_r_matched": b3_v2["pred_corr_drop_matched"],
                            "winning_jaccard": b3_v2["component_winning_voxels"]["jaccard"],
                        },
                        "repaired_metric_prod": {
                            "matched_ex_px": b3_pr["matched_exclusive_joint_pixels"],
                            "mc_sym": b3_pr["max_contributor_overlap"]["symmetric"],
                            "pm8_ctx_sym": b3_pr["pm8_context_stencil_overlap"]["symmetric"],
                            "r_all_matched": b3_pr["pred_corr_all_on_matched_exclusive"],
                            "r_excl": b3_pr["pred_corr_exclusive_sources"],
                            "delta_r_matched": b3_pr["pred_corr_drop_matched"],
                            "winning_jaccard": b3_pr["component_winning_voxels"]["jaccard"],
                        },
                    })

                    halo_rows.append({
                        "band_id": band_id, "component_id": comp_id, "side": side,
                        "halo_0": compute_union_footprint_explicit_region(sparse_self, nb_al_v2, comp_mask, comp_mask, vol_shape_local, label="halo_0"),
                        "grid_diamond_4step_v2": compute_union_footprint_explicit_region(sparse_self, nb_al_v2, comp_mask, halo_d4, vol_shape_local, label="grid_diamond_4step"),
                        "physical_3d_sheet_35um_v2": compute_union_footprint_explicit_region(sparse_self, nb_al_v2, comp_mask, halo_p35, vol_shape_local, label="physical_3d_sheet_35um"),
                    })
                    side_corr_144.append({
                        "component_id": comp_id, "band_id": band_id, "track_id": f"trk_{wid:03d}", "side": side,
                        "neighbor_track_id": nb_tid, "quarantine_stratum": "verified_registered",
                        "matched_ex_px": b3_v2["matched_exclusive_joint_pixels"],
                        "r_all_matched": b3_v2["pred_corr_all_on_matched_exclusive"],
                        "r_excl": b3_v2["pred_corr_exclusive_sources"],
                        "delta_r_matched": b3_v2["pred_corr_drop_matched"],
                        "mc_sym": b3_v2["max_contributor_overlap"]["symmetric"],
                        "pm8_ctx_sym": b3_v2["pm8_context_stencil_overlap"]["symmetric"],
                    })
                else:
                    side_outcomes[side] = "failed_registration"
                    nb_al_u = pilot_mod._extract_aligned_neighbor_surface(
                        nb_w=nb_w, nb_wc=nb_wc, nu0=nu0, nu1=nu1, nv0=nv0, nv1=nv1,
                        ub_reg_local=proj_v2["ub0_map"], vb_reg_local=proj_v2["vb0_map"], reg_valid=proj_v2["proj_valid_mask"],
                        origin_local=patch_lo_glob, ct_vol=ct_vol, p3d_vol=p3d_vol, obs_vol=obs_vol,
                        voxel_um=voxel_um, tissue_tau=tissue_tau, sample_mask_2d=comp_mask_d1,
                    )
                    b3_u = b3_max_contributor_attribution_dual(sparse_self, nb_al_u, comp_mask, vol_shape_local, shift_uv_px=(0.0, 0.0), window_half_vx=2.0, backend="rust")
                    side_corr_144.append({
                        "component_id": comp_id, "band_id": band_id, "track_id": f"trk_{wid:03d}", "side": side,
                        "neighbor_track_id": nb_tid, "quarantine_stratum": "unregistered_diagnostic_only",
                        "matched_ex_px": int(b3_u.get("matched_exclusive_joint_pixels") or 0),
                        "r_all_matched": b3_u.get("pred_corr_all_on_matched_exclusive"),
                        "r_excl": b3_u.get("pred_corr_exclusive_sources"),
                        "delta_r_matched": b3_u.get("pred_corr_drop_matched"),
                        "mc_sym": b3_u.get("max_contributor_overlap", {}).get("symmetric"),
                        "pm8_ctx_sym": b3_u.get("pm8_context_stencil_overlap", {}).get("symmetric"),
                    })

            # Two-sided ownership recheck (v2 comparator + repaired strict metric production)
            jv2 = compute_component_joint_exclusivity(sparse_self, comp_mask, vol_shape_local, ver_nb_v2, side_outcomes=side_outcomes)
            jpr = compute_component_joint_exclusivity(sparse_self, comp_mask, vol_shape_local, ver_nb_prod, side_outcomes=side_outcomes)
            if len(ver_nb_prod) == 2:
                # Matched-workload apples-to-apples timing on real-CT two-sided verified components!
                t0 = time.perf_counter()
                r_ref = reference_unoptimized_joint_exclusivity(sparse_self, comp_mask, vol_shape_local, ver_nb_prod)
                timing_matched_ref_s += time.perf_counter() - t0
                t0 = time.perf_counter()
                r_opt = compute_component_joint_exclusivity(sparse_self, comp_mask, vol_shape_local, ver_nb_prod, side_outcomes=side_outcomes)
                timing_matched_opt_s += time.perf_counter() - t0
                timing_matched_n += 1
                ok_p = bool(
                    r_ref["n_eligible_pixels"] == r_opt["n_eligible_pixels"]
                    and r_ref["joint_exclusive_pixel_count"] == r_opt["joint_exclusive_pixel_count"]
                    and r_ref["joint_exclusive_p95"] == r_opt["joint_exclusive_p95"]
                    and r_ref["joint_exclusive_mean"] == r_opt["joint_exclusive_mean"]
                    and r_ref["ownership_eligible"] == r_opt["ownership_eligible"]
                    and np.array_equal(r_ref["joint_two_side_exclusive_mask"], r_opt["joint_two_side_exclusive_mask"])
                )
                timing_parity_ok &= ok_p
            if comp_id in ("PHerc0813_B02_w00_cc0060", "PHerc0813_B02_w01_cc0046", "PHerc0813_B02_w02_cc0054"):
                ownership_recheck.append({
                    "component_id": comp_id,
                    "side_outcomes": side_outcomes,
                    "v2_reported_eligible": bool(v2_row["ownership_eligible"]),
                    "v2_reported_joint_p95": v2_row["joint_exclusive_p95"],
                    "full_midplane_v2_comp_eligible": bool(jv2["ownership_eligible"]),
                    "full_midplane_v2_comp_joint_p95": jv2["joint_exclusive_p95"],
                    "full_midplane_v2_comp_joint_mean": jv2["joint_exclusive_mean"],
                    "full_midplane_v2_comp_retained_frac": jv2["retained_exclusive_pixel_frac"],
                    "full_midplane_prod_eligible": bool(jpr["ownership_eligible"]),
                    "full_midplane_prod_joint_p95": jpr["joint_exclusive_p95"],
                    "full_midplane_prod_joint_mean": jpr["joint_exclusive_mean"],
                    "full_midplane_prod_retained_frac": jpr["retained_exclusive_pixel_frac"],
                    "a7_disposition": v2_row["a7_disposition"],
                })

            frozen_same_op = float(jpr["frozen_p95_same_op"]) if jpr["frozen_p95_same_op"] is not None else float(v2_row["archived_bilat_p95"])
            center_band_local = tuple(float(v) for v in (center_3d_glob - all_pts_min))
            comp_geom_lookup[comp_id] = {"track_id": f"trk_{wid:03d}", "b3_by_side": b3_by_side, "n_ids": n_ids, "voxel_um": voxel_um}
            old_elig = bool(v2_row["ownership_eligible"])
            new_elig = bool(jpr["ownership_eligible"])
            cands_before.append(op10a.CandidateComponent(
                component_id=comp_id, block_id=f"blk_{band_id}", band_id=band_id, track_id=f"trk_{wid:03d}",
                pitch_um=voxel_um, center_zyx_vx=center_band_local, area_mm2=float(v2_row["area_mm2"]),
                frozen_score=frozen_same_op,
                exclusive_score=float(v2_row["joint_exclusive_p95"]) if (old_elig and v2_row["joint_exclusive_p95"] is not None) else None,
                review_disposition=str(v2_row["a7_disposition"]), neighbor_track_ids=dict(n_ids),
            ))
            cands_after.append(op10a.CandidateComponent(
                component_id=comp_id, block_id=f"blk_{band_id}", band_id=band_id, track_id=f"trk_{wid:03d}",
                pitch_um=voxel_um, center_zyx_vx=center_band_local, area_mm2=float(v2_row["area_mm2"]),
                frozen_score=frozen_same_op,
                exclusive_score=float(jpr["joint_exclusive_p95"]) if (new_elig and jpr["joint_exclusive_p95"] is not None) else None,
                review_disposition=str(v2_row["a7_disposition"]), neighbor_track_ids=dict(n_ids),
            ))

        del vp, ct_vol, p3d_vol, obs_vol, wrap_cache, wrap_mid4_trees
        gc.collect()

    # Wire symmetric bidirectional links & run per-band primary D audit + shuffle invariance
    wire_bidirectional_symmetric_links(cands_before, comp_geom_lookup)
    wire_bidirectional_symmetric_links(cands_after, comp_geom_lookup)
    d_audit = audit_d_per_band_and_pooled(cands_before, cands_after)

    # Hard assertions against Ada's check_support.py exact totals!
    b04_s = [r for r in ten_side_replays if r["band_id"] == "PHerc0800_B04"]
    b02_s = [r for r in ten_side_replays if r["band_id"] == "PHerc0813_B02"]
    b04_matched_sum = sum(r["v2_comparator"]["matched_ex_px"] for r in b04_s)
    b02_matched_sum = sum(r["v2_comparator"]["matched_ex_px"] for r in b02_s)
    b04_med_m = round(float(np.median([r["v2_comparator"]["r_all_matched"] for r in b04_s])), 4)
    b04_med_e = round(float(np.median([r["v2_comparator"]["r_excl"] for r in b04_s])), 4)
    b04_med_d = round(float(np.median([r["v2_comparator"]["delta_r_matched"] for r in b04_s])), 4)
    b02_med_m = round(float(np.median([r["v2_comparator"]["r_all_matched"] for r in b02_s])), 4)
    b02_med_e = round(float(np.median([r["v2_comparator"]["r_excl"] for r in b02_s])), 4)
    b02_med_d = round(float(np.median([r["v2_comparator"]["delta_r_matched"] for r in b02_s])), 4)
    b04_h4_ext = sum(h["grid_diamond_4step_v2"]["supported_exterior_px"] for h in halo_rows if h["band_id"] == "PHerc0800_B04")
    b02_h4_ext = sum(h["grid_diamond_4step_v2"]["supported_exterior_px"] for h in halo_rows if h["band_id"] == "PHerc0813_B02")
    b04_h4_ex = sum(h["grid_diamond_4step_v2"]["n_exclusive_px"] for h in halo_rows if h["band_id"] == "PHerc0800_B04")
    b02_h4_ex = sum(h["grid_diamond_4step_v2"]["n_exclusive_px"] for h in halo_rows if h["band_id"] == "PHerc0813_B02")

    assert all(r["v2_recovered_exact"] for r in ten_side_replays), "Failed 10/10 exact v2 side recovery!"
    assert b04_matched_sum == 8428 and b02_matched_sum == 1481
    assert b04_h4_ext == 5876 and b02_h4_ext == 2356
    assert b04_h4_ex == 7298 and b02_h4_ex == 1420
    assert d_audit["shuffle_invariance_10perms"]["invariant"] is True
    assert timing_parity_ok is True

    # Write 144-row correlation CSV & JSON
    p_cor_json = OUT_DIR / "round10_2_side_correlations_144.json"
    cor_payload = {"schema_version": "round10_2_companion_correlations_v1", "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY", "rows": side_corr_144}
    p_cor_json.write_text(json.dumps(cor_payload, indent=2), encoding="utf-8")
    p_cor_csv = OUT_DIR / "round10_2_side_correlations_144.csv"
    with p_cor_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(side_corr_144[0].keys()))
        w.writeheader()
        w.writerows(side_corr_144)

    wall_s = round(time.perf_counter() - t_start, 3)
    summary = {
        "schema_version": "round10_2_companion_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "wall_s": wall_s,
        "peak_rss_mb": pilot_mod._get_process_peak_rss_mb(),
        "wave10_locked_code_digest": pilot_mod.w10.compute_runner_code_digest(),
        "project_head": _git_head(REPO_ROOT),
        "villa_head": _git_head(REPO_ROOT / "external/villa"),
        "rust_status": vesuvius_fast_status(),
        "ten_side_v2_recovery": {
            "v2_recovered_count": sum(1 for r in ten_side_replays if r["v2_recovered_exact"]),
            "B04_matched_sum": b04_matched_sum,
            "B04_medians": {"r_all_matched": b04_med_m, "r_excl": b04_med_e, "delta_r_matched": b04_med_d},
            "B02_matched_sum": b02_matched_sum,
            "B02_medians": {"r_all_matched": b02_med_m, "r_excl": b02_med_e, "delta_r_matched": b02_med_d},
            "sides": ten_side_replays,
        },
        "explicit_halo_supply_totals": {
            "B04_4step_diamond_supported_ext_px": b04_h4_ext,
            "B04_4step_diamond_exclusive_px": b04_h4_ex,
            "B02_4step_diamond_supported_ext_px": b02_h4_ext,
            "B02_4step_diamond_exclusive_px": b02_h4_ex,
            "sides": halo_rows,
        },
        "ownership_two_remaining_recheck": ownership_recheck,
        "d_per_band_and_pooled_audit": d_audit,
        "matched_workload_python_timing": {
            "n_real_two_sided_components": timing_matched_n,
            "parity_bit_identical": timing_parity_ok,
            "ref_unoptimized_s": round(timing_matched_ref_s, 4),
            "opt_vectorized_s": round(timing_matched_opt_s, 4),
            "apples_to_apples_speedup_x": round(timing_matched_ref_s / max(timing_matched_opt_s, 1e-6), 2),
        },
        "a3_valid_geometry_runs": a3_valid_runs,
        "a4_comparable_block_contrasts": a4_contrasts,
    }
    p_sum = OUT_DIR / "round10_2_companion_summary.json"
    p_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Round 10.2 Track 2 — Companion Support Recovery, Explicit Halo, Ownership & Per-Band `D`",
        "",
        f"- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU:** `0.00 CU` · **Wall:** `{wall_s:.1f} s` · **Peak RSS:** `{summary['peak_rss_mb']} MiB`",
        f"- **`v2` 10-side exact recovery:** **`10/10`** (`B04` matched sum=`{b04_matched_sum}`, medians=`{b04_med_m}/{b04_med_e}/{b04_med_d}`; `B02` matched sum=`{b02_matched_sum}`, medians=`{b02_med_m}/{b02_med_e}/{b02_med_d}`).",
        f"- **4-step diamond halo supply:** `B04` ext=`{b04_h4_ext}`, excl=`{b04_h4_ex}`; `B02` ext=`{b02_h4_ext}`, excl=`{b02_h4_ex}` (exact match to Ada `check_support.py`).",
        f"- **`D` 10-permutation shuffle invariance:** `{d_audit['shuffle_invariance_10perms']['invariant']}`; canonical membership identical before vs after flag fix: `{d_audit['canonical_membership_identical_before_vs_after']}`.",
        f"- **Matched real-CT timing (`n={timing_matched_n}` two-sided comps):** `ref={timing_matched_ref_s:.4f} s` → `opt={timing_matched_opt_s:.4f} s` (`{summary['matched_workload_python_timing']['apples_to_apples_speedup_x']}×`, parity=`{timing_parity_ok}`).",
        "",
        "## Ownership Recheck (3 Key Targets)",
        "| Component | v2 Elig | v2 p95 | Full-Mid v2 Elig | Full-Mid v2 p95 | Full-Mid Prod Elig | Full-Mid Prod p95 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in ownership_recheck:
        md.append(f"| `{r['component_id']}` | {r['v2_reported_eligible']} | {r['v2_reported_joint_p95']} | {r['full_midplane_v2_comp_eligible']} | {r['full_midplane_v2_comp_joint_p95']} | {r['full_midplane_prod_eligible']} | {r['full_midplane_prod_joint_p95']} |")
    md_text = "\n".join(md) + "\n"
    p_md = OUT_DIR / "ROUND10_2_COMPANION_REPORT.md"
    p_md.write_text(md_text, encoding="utf-8")

    pilot_mod.assert_coordinate_free_outputs(summary, [md_text, p_cor_csv.read_text(encoding="utf-8")])
    pilot_mod.assert_coordinate_free_outputs(cor_payload, [md_text])

    src_files = (
        "src/vesuvius_lab/round10_2_companion.py",
        "src/vesuvius_lab/round10_1_companion_hygiene.py",
        "src/vesuvius_lab/round10_integration.py",
        "scripts/run_round10_2_companion_replay.py",
    )
    out_files = (p_cor_json, p_cor_csv, p_sum, p_md)
    manifest = {
        "schema_version": "round10_2_companion_manifest_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "project_head": summary["project_head"],
        "villa_head": summary["villa_head"],
        "wave10_locked_code_digest": summary["wave10_locked_code_digest"],
        "seed": 42,
        "cloud_cu_spent": 0.0,
        "source_sha256": {rel: _sha256(REPO_ROOT / rel) for rel in src_files},
        "output_sha256": {p.name: _sha256(p) for p in out_files},
    }
    p_man = OUT_DIR / "manifest.json"
    p_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for p in (*out_files, p_man):
        shutil.copy2(p, PACK_DIR / p.name)
    (PACK_DIR / "00_NOTE_TO_ADA_ROUND10_2_COMPANION.md").write_text(
        "# Note to Ada — Round 10.2 Track 2 (Companion Support, Halo, Ownership & Per-Band `D`)\n\n"
        "21 December 2026 · Private · `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · `0.00 CU`\n\n"
        "Full strict target midplane projection recovers `10/10` exact `v2` matched counts (`8,428` / `1,481`) "
        "and medians; full `35 µm` halo supply matches `5,876` / `2,356` 4-step diamond exterior pixels plus "
        "true 3D sheet-geometry `35 µm` halo; two remaining ownership scores rechecked; bidirectional symmetric "
        "`D` links pass 10-permutation shuffle invariance under primary per-band budgets; matched real-CT timing "
        "replaces historical ratio; `A3` valid-geometry runs & `W22` comparable-block contrasts included.\n",
        encoding="utf-8",
    )
    print(f"[r10.2-t2] DONE in {wall_s:.2f}s | 10/10 v2 recovered | outputs -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
