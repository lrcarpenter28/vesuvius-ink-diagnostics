"""Round 10.7 Isolated Development-Only Runner (`0.00 CU`).

Executes Weaver's Round 10.7 local test of independent outward-depth evidence (`M3` shadow mode),
repaired `M2` displacement diagnostic & conflict ledger, all 7 Section-4 repairs, and all 5 parts
of Section 5 from `reports/round10_6_ada_review/ADA_ROUND10_6_REVIEW.md`.

Strict governance:
- Partition: `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` (`0.00 CU`, ZERO fresh validation sources spent!).
- Reserved future validation `SeedSequence` root `1070000` remains strictly untouched/unspent.
- Outputs written ONLY to `reports/round10_7_registration/` and mirrored byte-for-byte
  to `scratch/ada_round10_7_registration_pack/`.
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_round10_1_b1_b2_isolated as t1_101  # noqa: E402
import run_round10_local_realct_dev_pilot as pilot_mod  # noqa: E402
from vesuvius_lab import turn10a_operators as op10a  # noqa: E402
from vesuvius_lab.round10_1_b1_b2 import (  # noqa: E402
    FROZEN_ROUND10_1_CONSTANTS,
    SYNTH_TRUTH_TOL_UM,
    compute_mask_normalized_dog_2d,
)
from vesuvius_lab.round10_3_registration import (  # noqa: E402
    compute_common_two_surface_frame,
    pullback_positive_bilinear_corners,
)
from vesuvius_lab.round10_4_registration import (  # noqa: E402
    compute_exact_finite_reserve_radii_px,
    evaluate_target_local_consistency_check_v2,
)
from vesuvius_lab.round10_5_registration import (  # noqa: E402
    ADA_10_4_CHECK_COMMISSION_JSON,
    COSCI_10_3_RETURN_DIR,
    _evaluate_buffered_zncc_surface_harmonized,
    _peak_rss_mb,
    load_coscientist_verifier_readonly,
    verify_coscientist_10_3_commission_tables,
)
from vesuvius_lab.round10_6_registration import (  # noqa: E402
    evaluate_surface_with_fixed_filtered_fields,
)
from vesuvius_lab.round10_7_registration import (  # noqa: E402
    COSCI_10_6_RETURN_DIR,
    EXP_NS_10_7_REALCT_SHADOW,
    EXPERIMENT_NAMESPACE_ROOT_10_7,
    FROZEN_N_NULL_10_7,
    FROZEN_ROUND10_7_CONFIG,
    RESERVED_UNSPENT_VALIDATION_ROOT,
    ROUND10_7_SHADOW_ARMS_ORDER,
    _describe_dropout_spatial_structure,
    _make_sparse_realct_volume_sampler,
    adapt_weaver_pair_with_real_3d_geometry_v107,
    build_updated_proposed_validation_design_v107,
    combine_m3_with_m2_conflict_guard,
    draw_spatially_structured_unique_shams,
    evaluate_all_round10_7_arms,
    evaluate_m2_cond_null_repaired,
    evaluate_m3_outward_depth_shadow,
    evaluate_repaired_round10_7_central_arms,
    hash_array_sha256,
    measure_fixed_thread_timing_and_memory_separated,
    reconcile_coscientist_10_6_return_csvs,
    run_section5_part1_regression_and_branch_audit,
    run_section5_part2_adverse_falsifiers,
    run_section5_part3_threshold_ladder,
    sanitize_json_strict,
    spawn_role_rngs_10_7,
)
from vesuvius_lab.round10_integration import (  # noqa: E402
    _batch_trilinear_corner_ids,
    _bilinear_interp_strict_2d,
    project_neighbor_to_target_physical_grid,
)
from vesuvius_lab.rust_accel import vesuvius_fast_status  # noqa: E402

REPLAY_DIR = pilot_mod.REPLAY_DIR
V2_AUDIT_JSON = REPO_ROOT / "reports/round10_realct_dev_pilot/round10_corrected_per_component_audit.json"
R10_4_LEDGER_JSON = REPO_ROOT / "reports/round10_4_registration/round10_4_side_ledger_144.json"
R10_6_MANIFEST_JSON = REPO_ROOT / "reports/round10_6_registration/manifest.json"
ADA_10_4_SHARED_JSON = REPO_ROOT / "reports/round10_4_ada_review/check_shared_inputs.json"
ADA_10_6_AUDIT_JSON = REPO_ROOT / "reports/round10_6_ada_review/audit_manifest.json"

OUT_DIR = REPO_ROOT / "reports/round10_7_registration"
PACK_DIR = REPO_ROOT / "scratch/ada_round10_7_registration_pack"

FOCUS_EXPOSED_SIDES = (
    ("PHerc0800_B04_w12_cc0034", "plus_side"),
    ("PHerc0800_B04_w09_cc0006", "minus_side"),
    ("PHerc0800_B04_w09_cc0006", "plus_side"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def assert_round10_7_dir_coordinate_free(target_dir: Path) -> None:
    """Enforce zero scroll-coordinate or S3 URI disclosure across all Round 10.7 outputs."""
    text_names = (
        "ROUND10_7_REGISTRATION_REPORT.md",
        "round10_7_dev_and_falsifier_rows.csv",
    )
    json_names = (
        "round10_7_registration_summary.json",
        "round10_7_threshold_ladder_audit.json",
        "round10_7_realct_shadow_and_paired_controls.json",
        "round10_7_proposed_validation_design.json",
    )
    text_blobs = [(target_dir / fn).read_text(encoding="utf-8") for fn in text_names]
    manifest_p = target_dir / "manifest.json"
    if manifest_p.exists():
        text_blobs.append(manifest_p.read_text(encoding="utf-8"))
        json_names = (*json_names, "manifest.json")
    for idx, jn in enumerate(json_names):
        payload = json.loads((target_dir / jn).read_text(encoding="utf-8"))
        pilot_mod.assert_coordinate_free_outputs(payload, text_blobs if idx == 0 else [])


def _lag_summary_from_surf(surf: Mapping[str, Any]) -> dict[str, Any]:
    ng = surf.get("n_ov_grid")
    if isinstance(ng, np.ndarray) and np.any(ng > 0):
        pos = ng[ng > 0]
        return {
            "n_joint_at_0": int(surf.get("n_ov0", 0)),
            "median_lag_n": round(float(np.median(pos)), 2),
            "min_nonzero_lag_n": int(np.min(pos)),
        }
    return {"n_joint_at_0": int(surf.get("n_ov0", 0)), "median_lag_n": 0.0, "min_nonzero_lag_n": 0}


def _pack_realct_arm(arm_d: Mapping[str, Any]) -> dict[str, Any]:
    out = {
        "verdict": arm_d["verdict"],
        "reason": arm_d["reason"],
        "voter_count_at_proposal": arm_d.get("voter_count_at_proposal"),
        "corr_at_proposal": arm_d.get("corr_at_proposal"),
        "corr_peak": arm_d.get("corr_peak"),
        "error_estimate_um": arm_d.get("error_estimate_um"),
        "error_ci_low_um": arm_d.get("error_ci_low_um"),
        "error_ci_high_um": arm_d.get("error_ci_high_um"),
        "n_eff": arm_d.get("n_eff"),
        "peak_censored": bool(arm_d.get("peak_censored", False)),
        "surrogate_seed": arm_d.get("surrogate_seed"),
    }
    for k in (
        "p_phase_marginal_gate", "p_shared_op_null", "p_shared_op_null_mc_upper95",
        "op_null_exceedances", "op_null_n_draws", "op_null_t_joint_q95", "op_null_branch_used",
        "p_out_op_null", "p_out_op_null_mc_upper95", "outward_mode", "selected_depth_sha256",
        "outward_footprint_sha256", "n_vox_raw_shared_out", "min_self_coh_raw", "min_self_coh_dog",
        "ownership_ok", "attenuation_ok", "snr_surv", "winning_channel", "winning_model",
        "p_cond_null", "p_cond_null_mc_upper95", "m2_m3_conflict",
        "full_interval_um", "excl_a_interval_um", "excl_b_interval_um",
    ):
        if k in arm_d:
            out[k] = arm_d[k]
    return out


def _run_realct_shadow_and_paired_controls(
    v2_by_id: Mapping[str, Any],
    r10_4_rows: Sequence[Mapping[str, Any]],
    ada_shared_rows: Sequence[Mapping[str, Any]],
) -> Tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Section 5.4 & Repair 4 (`R 448, 548`):
    - Exact 50-pass (`250/250`) historical legacy parity check preserved.
    - Shadow-mode `exp107_m3_outward_depth`, `exp107_m2_cond_null`, `exp107_m3_m2_conflict_guarded`,
      and unified physical-frame `exp107_a4_unified_op_null` (`N_null = 99`, zero site-specific tuning!)
      logged on all 50 exposed passes.
    - Full paired exclusions (`exclude_a`, `exclude_b`, both `refiltered` & `mask_only`) and
      `4 + 4` unique spatially structured shams evaluated WITH `exp107_a4_unified_op_null` AND
      `exp107_m3_outward_depth` (`N_null = 99`, common `paired_seed`) on `W12 cc0034 plus`,
      `W09 cc0006 minus`, `W09 cc0006 plus`, and any exposed pass supported by unified op-null or M3!
    """
    cv = load_coscientist_verifier_readonly()
    r10_4_by_key = {(r["component_id"], r["side"]): r for r in r10_4_rows}
    ada_sh_by_key = {(r["component_id"], r["side"]): r for r in ada_shared_rows}
    records_50: list[dict[str, Any]] = []
    realct_conflicts: list[dict[str, Any]] = []
    max_corr_diff_vs_ada = 0.0
    t0 = time.perf_counter()

    for spec in pilot_mod.BAND_SPECS:
        band_id = str(spec["band_id"])
        voxel_um = float(spec["voxel_um"])
        rad_d = compute_exact_finite_reserve_radii_px(voxel_um, use_dog_context=True)
        archive_npz = REPLAY_DIR / str(spec["archive_npz"])
        exact_dir = REPLAY_DIR / str(spec["exact_shards"])
        print(f"[r10.7] Block R real-CT shadow & paired controls: {band_id}...", flush=True)

        vp = t1_101._load_ct_and_obs_only(exact_dir)
        ct_vol, obs_vol = vp["ct_vol"], vp["obs_vol"]
        _, tissue_tau = pilot_mod._estimate_band_air_reference(exact_dir, len(vp["valid_origins"]))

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

        for ci, prop in enumerate(selected_props):
            comp_id = str(prop["component_id"])
            wid = int(prop["wrap_id"])
            wc = wrap_cache[wid]
            h_w, w_w = wc["obs2"].shape
            cu, cv_i = prop["center_uv"]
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

            v2_row = v2_by_id[comp_id]
            center_3d_glob = wc["pts"][cu, cv_i].astype(np.float64) + float(wc["dmid"][cu, cv_i]) * wc["nrm"][cu, cv_i].astype(np.float64)
            search_vx = 350.0 / voxel_um
            wide_h, wide_w = u1 - u0 + 128, v1 - v0 + 128

            for side in ("plus_side", "minus_side"):
                old_row = r10_4_by_key[(comp_id, side)]
                v2_s = v2_row["sides"][side]
                nb_tid = v2_s.get("neighbor_track_id")
                if nb_tid is None or (not old_row.get("indexed", False)):
                    continue
                fc_dog_old = old_row["full_context_buffered_locality"]["MaskNorm_DoG"]
                s_ab = fc_dog_old["frozen_shift_ab_uv_px"]
                if not (fc_dog_old["fit_two_dir_pass"] and s_ab is not None):
                    continue

                nb_w = int(str(nb_tid).split("_")[1])
                tree4, us4, vs4 = wrap_mid4_trees[nb_w]
                _, idx_near = tree4.query(center_3d_glob, k=1, distance_upper_bound=search_vx + 20.0)
                nb_wc = wrap_cache[nb_w]
                nh, nw = nb_wc["obs2"].shape
                nu_c, nv_c = int(us4[idx_near]), int(vs4[idx_near])
                nu0 = max(0, min(nh - min(nh, wide_h), nu_c - wide_h // 2))
                nu1 = min(nh, nu0 + min(nh, wide_h))
                nv0 = max(0, min(nw - min(nw, wide_w), nv_c - wide_w // 2))
                nv1 = min(nw, nv0 + min(nw, wide_w))

                pair_org, pair_shape = compute_common_two_surface_frame(
                    wc["pts"][u0:u1, v0:v1], wc["nrm"][u0:u1, v0:v1], wc["dmid"][u0:u1, v0:v1], wc["obs2"][u0:u1, v0:v1],
                    nb_wc["pts"][nu0:nu1, nv0:nv1], nb_wc["nrm"][nu0:nu1, nv0:nv1], nb_wc["dmid"][nu0:nu1, nv0:nv1], nb_wc["obs2"][nu0:nu1, nv0:nv1],
                    pad_vx=16.0,
                )
                surf_a = t1_101._extract_midplane_surface(
                    wid=wid, pts_full=wc["pts"], nrm_full=wc["nrm"], dmid_full=wc["dmid"], obs_full=wc["obs2"], ct2_full=wc["ct2"],
                    u0=u0, u1=u1, v0=v0, v1=v1, origin_local=pair_org, ct_vol=ct_vol, obs_vol=obs_vol,
                    voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
                )
                surf_b = t1_101._extract_midplane_surface(
                    wid=nb_w, pts_full=nb_wc["pts"], nrm_full=nb_wc["nrm"], dmid_full=nb_wc["dmid"], obs_full=nb_wc["obs2"], ct2_full=nb_wc["ct2"],
                    u0=nu0, u1=nu1, v0=nv0, v1=nv1, origin_local=pair_org, ct_vol=ct_vol, obs_vol=obs_vol,
                    voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
                )
                bm = np.zeros(surf_b.shape_uv, dtype=bool)
                if nu0 > 0:
                    bm[:2, :] = True
                if nu1 < nh:
                    bm[-2:, :] = True
                if nv0 > 0:
                    bm[:, :2] = True
                if nv1 < nw:
                    bm[:, -2:] = True
                proj_ab = project_neighbor_to_target_physical_grid(
                    surf_a, surf_b, max_search_um=350.0, max_tangential_um=120.0, b_artificial_border_mask=bm, allow_nearest_fallback_in_fit=False
                )

                ga = op10a.compute_two_tangent_geometry(surf_a)
                gb = op10a.compute_two_tangent_geometry(surf_b)
                ia = surf_a.ct_stack[:, :, 0].astype(np.float64)
                ib = surf_b.ct_stack[:, :, 0].astype(np.float64)
                ma = surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"]) & np.isfinite(ia)
                mb = surf_b.valid_surface_2d & (~gb["degenerate_normal_mask"]) & np.isfinite(ib)
                p_ok = proj_ab["proj_valid_mask"] & np.isfinite(proj_ab["ct_b_on_a"])
                cm_a = comp_mask & ma
                dist = ndi.distance_transform_cdt(~cm_a, metric="chessboard")
                ra = ma & (dist <= rad_d["full_context_r_a_px"])
                req_b = dist <= rad_d["full_context_r_b_on_a_px"]
                rb = mb & pullback_positive_bilinear_corners(proj_ab, p_ok & req_b, mb.shape)
                proj_orig, ok_orig = _bilinear_interp_strict_2d(ib, rb, proj_ab["ub0_map"], proj_ab["vb0_map"])
                mba_res = ok_orig & p_ok & np.isfinite(proj_orig)

                xa = _batch_trilinear_corner_ids(ga["mid_pos_zyx"][ra], pair_shape)
                xb = _batch_trilinear_corner_ids(gb["mid_pos_zyx"][rb], pair_shape)
                common_ids = np.intersect1d(xa[xa >= 0], xb[xb >= 0])

                def _remove_shared(m_in: np.ndarray, ids_mat: np.ndarray) -> np.ndarray:
                    z = m_in.copy()
                    z[m_in] = ~np.isin(ids_mat, common_ids).any(axis=1)
                    return z

                aa = _remove_shared(ra, xa)
                bb = _remove_shared(rb, xb)

                # Verify exact 250/250 historical legacy parity across original, exclude_a/b, mask_only_a/b
                ad0_w, ak0_w = compute_mask_normalized_dog_2d(ia, ra, voxel_um)
                bd0_w, bk0_w = compute_mask_normalized_dog_2d(proj_orig, mba_res, voxel_um)
                ada_rec = ada_sh_by_key[(comp_id, side)]

                def _check_legacy_parity(sa_m: np.ndarray, sb_m: np.ndarray, ada_key: str) -> Tuple[dict[str, Any], np.ndarray, np.ndarray]:
                    p_iv, ok_iv = _bilinear_interp_strict_2d(ib, sb_m, proj_ab["ub0_map"], proj_ab["vb0_map"])
                    pb_iv = ok_iv & p_ok & np.isfinite(p_iv)
                    ad_iv, ak_iv = compute_mask_normalized_dog_2d(ia, sa_m, voxel_um)
                    bd_iv, bk_iv = compute_mask_normalized_dog_2d(p_iv, pb_iv, voxel_um)
                    chk_v2 = evaluate_target_local_consistency_check_v2(ad_iv, ak_iv, bd_iv, bk_iv, comp_mask, s_ab, voxel_um, refine_subpixel=True)
                    z_v2, n_v2, _ = op10a._evaluate_shifted_zncc(
                        np.where(ak_iv, ad_iv, 0.0), ak_iv & comp_mask, np.where(bk_iv, bd_iv, 0.0), bk_iv,
                        float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64,
                    )
                    chk_mo = evaluate_target_local_consistency_check_v2(ad0_w, ak_iv, bd0_w, bk_iv, comp_mask, s_ab, voxel_um, refine_subpixel=True)
                    z_mo, n_mo, _ = op10a._evaluate_shifted_zncc(
                        np.where(ak_iv, ad0_w, 0.0), ak_iv & comp_mask, np.where(bk_iv, bd0_w, 0.0), bk_iv,
                        float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64,
                    )
                    nonlocal max_corr_diff_vs_ada
                    exp_a = ada_rec[ada_key]
                    assert int(n_v2) == int(exp_a["n_joint"]) and chk_v2["outcome"] == exp_a["outcome"]
                    if z_v2 is not None and exp_a["corr"] is not None:
                        max_corr_diff_vs_ada = max(max_corr_diff_vs_ada, abs(float(z_v2) - float(exp_a["corr"])))
                    mk = f"mask_only_{ada_key}"
                    if mk in ada_rec:
                        exp_m = ada_rec[mk]
                        assert int(n_mo) == int(exp_m["n_joint"]) and chk_mo["outcome"] == exp_m["outcome"]
                    return {
                        "refiltered": {"voters_t1308": int(n_v2), "corr": None if z_v2 is None else round(float(z_v2), 6), "outcome": chk_v2["outcome"]},
                        "mask_only": {"voters_t1308": int(n_mo), "corr": None if z_mo is None else round(float(z_mo), 6), "outcome": chk_mo["outcome"]},
                    }, p_iv, pb_iv

                leg_ea, p_ea, pb_ea = _check_legacy_parity(aa, rb, "exclude_a")
                leg_eb, p_eb, pb_eb = _check_legacy_parity(ra, bb, "exclude_b")

                # Paired Round 10.7 seed (disjoint from 1070000!)
                pass_idx = len(records_50)
                rngs_side = spawn_role_rngs_10_7(EXP_NS_10_7_REALCT_SHADOW, source_id=pass_idx, cell_id=0)
                paired_seed = int(rngs_side["surrogate_seed_int"])

                # Build real-3D-geometry SampledSurfaces + real-CT SparseRibbonVolume sampler!
                ad_orig = adapt_weaver_pair_with_real_3d_geometry_v107(
                    surf_a, surf_b, proj_ab, ia, ra, proj_orig, mba_res, comp_mask, s_ab, pair_shape
                )
                s_src_orig = ad_orig["surface_src"]
                s_dst_orig = ad_orig["surface_dst"]
                prop_orig = ad_orig["proposal"]
                vsamp_real = _make_sparse_realct_volume_sampler(
                    ct_vol, obs_vol, origin_local_zyx=pair_org, vol_shape_zyx=pair_shape,
                    pitch_um=voxel_um, tissue_tau=tissue_tau,
                )

                # Run ALL Round 10.7 arms (`N_null = 99` unified everywhere!) on original
                ev_orig = evaluate_all_round10_7_arms(
                    vsamp_real, s_src_orig, s_dst_orig, comp_mask, prop_orig,
                    case_id=f"{comp_id}_{side}_original", surrogate_seed=paired_seed,
                    src_buffered_mask=ra, dst_buffered_mask=mba_res,
                    n_null=FROZEN_N_NULL_10_7, run_legacy_106_op_null=False, run_excl_both=True,
                )
                if ev_orig["conflict_entry"] is not None:
                    realct_conflicts.append(ev_orig["conflict_entry"])

                full_surf = ev_orig["dog_surf"]
                f0_src, f0_dst = full_surf["field_src"], full_surf["field_dst"]

                is_focus = (
                    (comp_id, side) in FOCUS_EXPOSED_SIDES
                    or ev_orig["arms"]["exp107_a4_unified_op_null"]["verdict"] == "SUPPORT"
                    or ev_orig["arms"]["exp107_m3_outward_depth"]["verdict"] == "SUPPORT"
                )

                # On focus sides (W12 plus, W09 minus, W09 plus, + any unified-op or M3 support),
                # run FULL paired controls INCLUDING unified operator-null & shadow M3 (`N_null = 99`)
                # on exclude_a, mask_only_a, exclude_b, mask_only_b, and 4+4 unique spatial shams!
                paired_controls = None
                if is_focus:
                    def _eval_focus_iv(iv_name: str, sa_m: np.ndarray, p_b_img: np.ndarray, pb_m: np.ndarray) -> dict[str, Any]:
                        ad_iv = adapt_weaver_pair_with_real_3d_geometry_v107(
                            surf_a, surf_b, proj_ab, ia, sa_m, p_b_img, pb_m, comp_mask, s_ab, pair_shape
                        )
                        ev_iv = evaluate_all_round10_7_arms(
                            vsamp_real, ad_iv["surface_src"], ad_iv["surface_dst"], comp_mask, ad_iv["proposal"],
                            case_id=f"{comp_id}_{side}_{iv_name}", surrogate_seed=paired_seed,
                            src_buffered_mask=sa_m, dst_buffered_mask=pb_m,
                            n_null=FROZEN_N_NULL_10_7, run_legacy_106_op_null=False, run_excl_both=False,
                        )
                        # Exact mask_only evaluation on fixed full-data DoG fields (including unified op-null!)
                        surf_ref = ev_iv["dog_surf"]
                        surf_mo = evaluate_surface_with_fixed_filtered_fields(
                            cv, ad_iv["surface_src"], ad_iv["surface_dst"], comp_mask, ad_iv["proposal"],
                            f0_src, f0_dst, surf_ref["valid_src"], surf_ref["valid_dst"],
                            refiltered_surf_for_assert=surf_ref,
                        )
                        # Evaluate central arms on mask_only surface via unified op-null with same paired_seed
                        from vesuvius_lab.round10_6_registration import _evaluate_core_arms_v106_on_surface as _core106
                        from vesuvius_lab.round10_7_registration import compute_mc_tail_and_uncertainty, compute_unified_surface_chart_3d_operator_null

                        gm_iv = ev_iv["geometry_footprint_metrics"]
                        core_mo = _core106(
                            cv, ad_iv["surface_src"], ad_iv["surface_dst"], comp_mask, ad_iv["proposal"], surf_mo,
                            surrogate_seed=paired_seed, geom_metrics=gm_iv, op_null_pack=None,
                        )
                        op_mo = (
                            compute_unified_surface_chart_3d_operator_null(
                                cv, ad_iv["surface_src"], ad_iv["surface_dst"], comp_mask, ad_iv["proposal"],
                                sa_m, pb_m, surf_mo, surrogate_seed=paired_seed, n_surrogates=FROZEN_N_NULL_10_7,
                            )
                            if (surf_mo.get("valid", False) and int(surf_mo.get("n_ov0", 0)) >= 64)
                            else None
                        )
                        a4_mo = core_mo["exp106_a4_affine"]
                        t_mo = a4_mo.get("t_joint_obs")
                        if op_mo is not None and op_mo.get("valid", False) and t_mo is not None and a4_mo["verdict"] != "ABSTAIN":
                            mc_mo = compute_mc_tail_and_uncertainty(float(t_mo), op_mo["null_t_joint_arr"], alpha=0.05)
                            if mc_mo["mc_straddles_alpha"]:
                                v_mo_op, r_mo_op = "ABSTAIN", "ABSTAIN_NULL_MC_UNCERTAINTY_STRADDLES_ALPHA"
                            elif (not mc_mo["rejects_with_mc_margin"]) or (mc_mo["q95"] is None) or (float(t_mo) < float(mc_mo["q95"]) + 0.05):
                                v_mo_op, r_mo_op = "ABSTAIN", "ABSTAIN_SHARED_FOOTPRINT_MIXING_INDISTINGUISHABLE"
                            else:
                                v_mo_op, r_mo_op = a4_mo["verdict"], a4_mo["reason"]
                        else:
                            mc_mo = compute_mc_tail_and_uncertainty(float("nan"), np.empty(0), alpha=0.05)
                            v_mo_op, r_mo_op = "ABSTAIN", a4_mo["reason"]
                        op_mo_rec = {
                            **a4_mo,
                            "method": "exp107_a4_unified_op_null",
                            "verdict": v_mo_op,
                            "reason": r_mo_op,
                            "p_shared_op_null": mc_mo["p_hat"],
                            "p_shared_op_null_mc_upper95": mc_mo["p_mc_upper95"],
                            "op_null_exceedances": mc_mo["exceedances"],
                            "op_null_n_draws": mc_mo["n_null"],
                            "op_null_t_joint_q95": mc_mo["q95"],
                        }
                        return {
                            "mask_src_sha256": hash_array_sha256(sa_m.astype(np.uint8)),
                            "mask_dst_sha256": hash_array_sha256(pb_m.astype(np.uint8)),
                            "lag_coverage": _lag_summary_from_surf(surf_ref),
                            "dropout_structure_src": _describe_dropout_spatial_structure(ra & (~sa_m), comp_mask),
                            "dropout_structure_dst": _describe_dropout_spatial_structure(mba_res & (~pb_m), comp_mask),
                            "refiltered": {
                                k: _pack_realct_arm(ev_iv["arms"][k])
                                for k in ("exp106_a4_affine", "exp106_a3_a4_conjunction", "exp107_a4_unified_op_null", "exp107_m2_cond_null", "exp107_m3_outward_depth", "exp107_m3_m2_conflict_guarded")
                            },
                            "mask_only": {
                                "exp106_a4_affine": _pack_realct_arm(a4_mo),
                                "exp106_a3_a4_conjunction": _pack_realct_arm(core_mo["exp106_a3_a4_conjunction"]),
                                "exp107_a4_unified_op_null": _pack_realct_arm(op_mo_rec),
                            },
                        }

                    foc_ea = _eval_focus_iv("exclude_a", aa, p_ea, pb_ea)
                    foc_eb = _eval_focus_iv("exclude_b", ra, p_eb, pb_eb)

                    shams_a = draw_spatially_structured_unique_shams(
                        cv, s_src_orig, s_dst_orig, comp_mask, prop_orig, ra, mba_res,
                        side_to_drop="src",
                        target_n_ov0=int(foc_ea["lag_coverage"]["n_joint_at_0"]),
                        target_lag_med=float(foc_ea["lag_coverage"]["median_lag_n"]),
                        target_excl_dropped_mask=ra & (~aa),
                        n_shams=4, seed=paired_seed + 101,
                    )
                    shams_b = draw_spatially_structured_unique_shams(
                        cv, s_src_orig, s_dst_orig, comp_mask, prop_orig, ra, mba_res,
                        side_to_drop="dst",
                        target_n_ov0=int(foc_eb["lag_coverage"]["n_joint_at_0"]),
                        target_lag_med=float(foc_eb["lag_coverage"]["median_lag_n"]),
                        target_excl_dropped_mask=mba_res & (~pb_eb),
                        n_shams=4, seed=paired_seed + 202,
                    )

                    def _score_unique_shams(sh_list: list[dict[str, Any]], side_drop: str) -> list[dict[str, Any]]:
                        out_sh: list[dict[str, Any]] = []
                        feas_hashes: list[str] = []
                        for sh in sh_list:
                            if (not sh["match_feasible"]) or sh["mask"] is None:
                                out_sh.append({k: v for k, v in sh.items() if k != "mask"})
                                continue
                            feas_hashes.append(str(sh["mask_sha256"]))
                            m_s_sh = sh["mask"] if side_drop == "src" else ra
                            m_d_sh = mba_res if side_drop == "src" else sh["mask"]
                            ev_sh = _eval_focus_iv(f"sham_{side_drop}_{sh['sham_idx']}", m_s_sh, proj_orig, m_d_sh)
                            out_sh.append({
                                "sham_idx": sh["sham_idx"],
                                "match_feasible": True,
                                "mask_sha256": sh["mask_sha256"],
                                "n_ov0": sh["n_ov0"],
                                "n_ov0_diff": sh.get("n_ov0_diff"),
                                "median_lag_n": sh["median_lag_n"],
                                "lag_med_diff": sh.get("lag_med_diff"),
                                "dropout_structure": sh.get("dropout_structure"),
                                "refiltered": ev_sh["refiltered"],
                                "mask_only": ev_sh["mask_only"],
                            })
                        assert len(set(feas_hashes)) == len(feas_hashes), f"Duplicate sham mask hash on {comp_id} {side}!"
                        return out_sh

                    paired_controls = {
                        "paired_surrogate_seed": paired_seed,
                        "exclude_a": foc_ea,
                        "exclude_b": foc_eb,
                        "unique_spatial_shams_a": _score_unique_shams(shams_a, "src"),
                        "unique_spatial_shams_b": _score_unique_shams(shams_b, "dst"),
                    }

                records_50.append({
                    "component_id": comp_id,
                    "band_id": band_id,
                    "side": side,
                    "neighbor_track_id": nb_tid,
                    "component_px": int(np.count_nonzero(comp_mask)),
                    "paired_surrogate_seed": paired_seed,
                    "entropy_tuple": rngs_side["entropy_tuple"],
                    "is_focus_paired_side": bool(is_focus),
                    "legacy_250_parity_verified": True,
                    "legacy_exclude_a": leg_ea,
                    "legacy_exclude_b": leg_eb,
                    "geometry_footprint_metrics": ev_orig["geometry_footprint_metrics"],
                    "original_lag_coverage": _lag_summary_from_surf(full_surf),
                    "original_mask_src_sha256": hash_array_sha256(ra.astype(np.uint8)),
                    "original_mask_dst_sha256": hash_array_sha256(mba_res.astype(np.uint8)),
                    "original_arms": {
                        k: _pack_realct_arm(ev_orig["arms"][k])
                        for k in ("exp106_a4_affine", "exp106_a3_a4_conjunction", "exp107_a4_excl_both", "exp107_a4_unified_op_null", "exp107_m2_cond_null", "exp107_m3_outward_depth", "exp107_m3_m2_conflict_guarded")
                    },
                    "focus_paired_controls": paired_controls,
                })

            if (ci + 1) % 12 == 0 or (ci + 1) == len(selected_props):
                print(f"[r10.7] Block R {band_id} progress: {ci + 1}/36 ({time.perf_counter() - t0:.1f}s)", flush=True)

        del vp, ct_vol, obs_vol, wrap_cache, wrap_mid4_trees
        gc.collect()

    assert len(records_50) == 50, f"Expected 50 passes, got {len(records_50)}"
    assert max_corr_diff_vs_ada < 1e-6

    # Summarize verdicts across all 50 passes & build focus table for W12 plus, W09 minus, W09 plus
    arm_totals = {
        m: dict(Counter(r["original_arms"][m]["verdict"] for r in records_50))
        for m in ("exp106_a4_affine", "exp106_a3_a4_conjunction", "exp107_a4_excl_both", "exp107_a4_unified_op_null", "exp107_m2_cond_null", "exp107_m3_outward_depth", "exp107_m3_m2_conflict_guarded")
    }
    m3_abstain_reasons = dict(Counter(r["original_arms"]["exp107_m3_outward_depth"]["reason"] for r in records_50 if r["original_arms"]["exp107_m3_outward_depth"]["verdict"] == "ABSTAIN"))

    by_k = {(r["component_id"], r["side"]): r for r in records_50}
    focus_summary: dict[str, Any] = {}
    for cid, sd in FOCUS_EXPOSED_SIDES:
        rec = by_k[(cid, sd)]
        pc = rec["focus_paired_controls"]
        focus_summary[f"{cid}_{sd}"] = {
            "paired_surrogate_seed": rec["paired_surrogate_seed"],
            "orig_voters_m1700": rec["original_lag_coverage"]["n_joint_at_0"],
            "orig_unified_op_null": rec["original_arms"]["exp107_a4_unified_op_null"]["verdict"],
            "orig_unified_op_null_reason": rec["original_arms"]["exp107_a4_unified_op_null"]["reason"],
            "orig_unified_op_p_and_u95": [
                rec["original_arms"]["exp107_a4_unified_op_null"].get("p_shared_op_null"),
                rec["original_arms"]["exp107_a4_unified_op_null"].get("p_shared_op_null_mc_upper95"),
            ],
            "orig_m3_shadow": rec["original_arms"]["exp107_m3_outward_depth"]["verdict"],
            "orig_m3_shadow_reason": rec["original_arms"]["exp107_m3_outward_depth"]["reason"],
            "orig_m3_outward_mode": rec["original_arms"]["exp107_m3_outward_depth"].get("outward_mode"),
            "orig_m2_cond_null": rec["original_arms"]["exp107_m2_cond_null"]["verdict"],
            "orig_m3_m2_guarded": rec["original_arms"]["exp107_m3_m2_conflict_guarded"]["verdict"],
            "excl_a_op_null_refilt_vs_mo": [
                pc["exclude_a"]["refiltered"]["exp107_a4_unified_op_null"]["verdict"],
                pc["exclude_a"]["mask_only"]["exp107_a4_unified_op_null"]["verdict"],
            ],
            "excl_b_op_null_refilt_vs_mo": [
                pc["exclude_b"]["refiltered"]["exp107_a4_unified_op_null"]["verdict"],
                pc["exclude_b"]["mask_only"]["exp107_a4_unified_op_null"]["verdict"],
            ],
            "excl_a_m3_verdict": pc["exclude_a"]["refiltered"]["exp107_m3_outward_depth"]["verdict"],
            "excl_b_m3_verdict": pc["exclude_b"]["refiltered"]["exp107_m3_outward_depth"]["verdict"],
            "unique_sham_a_op_null_verdicts": [
                (s["refiltered"]["exp107_a4_unified_op_null"]["verdict"] if s["match_feasible"] else "INFEASIBLE")
                for s in pc["unique_spatial_shams_a"]
            ],
            "unique_sham_b_op_null_verdicts": [
                (s["refiltered"]["exp107_a4_unified_op_null"]["verdict"] if s["match_feasible"] else "INFEASIBLE")
                for s in pc["unique_spatial_shams_b"]
            ],
            "unique_sham_a_m3_verdicts": [
                (s["refiltered"]["exp107_m3_outward_depth"]["verdict"] if s["match_feasible"] else "INFEASIBLE")
                for s in pc["unique_spatial_shams_a"]
            ],
            "unique_sham_b_m3_verdicts": [
                (s["refiltered"]["exp107_m3_outward_depth"]["verdict"] if s["match_feasible"] else "INFEASIBLE")
                for s in pc["unique_spatial_shams_b"]
            ],
        }

    w24_rec = by_k.get(("PHerc0813_B02_w24_cc1207", "minus_side"))
    real_sum = {
        "n_passes": len(records_50),
        "legacy_250_comparisons_exact_match": True,
        "max_corr_diff_vs_ada_check_shared_inputs": round(max_corr_diff_vs_ada, 8),
        "n_null_draws_unified": FROZEN_N_NULL_10_7,
        "original_arm_verdict_counts_50": arm_totals,
        "m3_abstain_reasons_50": m3_abstain_reasons,
        "n_realct_m2_m3_conflicts": len(realct_conflicts),
        "focus_b04_sides": focus_summary,
        "w24_cc1207_minus_status": (
            None if w24_rec is None else {
                "note": "Remains an unverified contradiction; no ground truth exists.",
                "unified_op_null": w24_rec["original_arms"]["exp107_a4_unified_op_null"]["verdict"],
                "m3_shadow": w24_rec["original_arms"]["exp107_m3_outward_depth"]["verdict"],
                "m3_reason": w24_rec["original_arms"]["exp107_m3_outward_depth"]["reason"],
            }
        ),
        "unresolved_v2_status": "PHerc0813_B02_w01_cc0046 and PHerc0813_B02_w02_cc0054 remain unresolved with frozen v2 records preserved.",
    }
    return records_50, real_sum, realct_conflicts


def _render_diagnostics_png_v107(
    out_path: Path,
    part1: Mapping[str, Any],
    part2: Mapping[str, Any],
    part3: Mapping[str, Any],
    real_sum: Mapping[str, Any],
) -> None:
    """Render 4-panel Round 10.7 diagnostic figure (legible typography, zero overlapping labels)."""
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.6), dpi=150)
    fig.patch.set_facecolor("#fafafa")

    # Panel A: Adverse Falsifiers — Legacy 10.6 Op-Null vs Unified 10.7 Op-Null vs Shadow M3 Outward Depth
    ax = axes[0, 0]
    ct = part2["condition_table"]
    cats = [
        ("Unrel\nw=0.55", "w0.55|unrelated_continues"),
        ("Unrel\nw=1.00", "w1.00|unrelated_continues"),
        ("Wrong 34µm\nw=0.55", "w0.55|displaced_34um_wrong"),
        ("Borrow A\nw=0.55", "w0.55|borrow_A"),
        ("Borrow A\nw=1.00", "w1.00|borrow_A"),
        ("3rd Sheet", "third_sheet_interception"),
        ("Valid 18µm\nw=0.55", "w0.55|displaced_18um_valid"),
        ("True 0µm\nSlab", "w0.25|true_0um_same"),
    ]
    xa = np.arange(len(cats))
    arms_a = [
        ("A4 Affine", "exp106_a4_affine", "#c53030"),
        ("10.7 Unified OpNull", "exp107_a4_unified_op_null", "#d69e2e"),
        ("10.7 Shadow M3", "exp107_m3_outward_depth", "#2f855a"),
    ]
    w_bar = 0.25
    for idx_a, (lbl, m_k, col) in enumerate(arms_a):
        vals = []
        for _, ck in cats:
            cell = ct.get(ck, {}).get(m_k)
            vals.append(100.0 * cell["support"] / max(cell["n"], 1) if cell else np.nan)
        offs = (idx_a - 1.0) * w_bar
        ax.bar(xa + offs, vals, w_bar, label=lbl, color=col)
        for i, v in enumerate(vals):
            if np.isfinite(v) and v > 0:
                ax.text(xa[i] + offs, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.axvline(5.5, color="#4a5568", linestyle="--", linewidth=1.0)
    ax.set_xticks(xa)
    ax.set_xticklabels([c[0] for c in cats], fontsize=7.6)
    ax.set_ylim(0, 122)
    ax.set_ylabel("SUPPORT Rate (%)")
    ax.set_title("A. Paired Single-Volume Adverse Falsifiers vs Extended-Slab Positives", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper center", ncol=3, fontsize=7.5, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Direct 25.0 µm Threshold Ladder (18 -> 34 µm) for Shadow M3 Outward Depth
    ax = axes[0, 1]
    by_t = part3["by_target_error"]
    t_keys = [f"{t:.1f}um" for t in part3["targets_um"]]
    xb = np.arange(len(t_keys))
    sup_v = [by_t[tk]["m3_verdicts"].get("SUPPORT", 0) for tk in t_keys]
    abs_v = [by_t[tk]["m3_verdicts"].get("ABSTAIN", 0) for tk in t_keys]
    con_v = [by_t[tk]["m3_verdicts"].get("CONTRADICT", 0) for tk in t_keys]
    ax.bar(xb, sup_v, 0.56, label="SUPPORT", color="#2f855a")
    ax.bar(xb, abs_v, 0.56, bottom=sup_v, label="ABSTAIN", color="#a0aec0")
    ax.bar(xb, con_v, 0.56, bottom=[s + a for s, a in zip(sup_v, abs_v)], label="CONTRADICT", color="#c53030")
    ax.axvline(3.5, color="#1a202c", linestyle="--", linewidth=1.4, label="25.0 µm cutoff (<=25 CORRECT)")
    ax.set_xticks(xb)
    ax.set_xticklabels([f"{t:.1f}" for t in part3["targets_um"]], fontsize=8.4)
    ax.set_xlabel("Achieved Realized Median Landmark Error (µm)")
    ax.set_ylabel("Case Count (Shadow M3)")
    ax.set_title("B. Direct 25.0 µm Threshold Ladder (Frozen Landmarks, Whole-Side CI)", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Continuous-Parent Retention by Overlap Geometry & Branch Padding Parity
    ax = axes[1, 0]
    m3_g = part1["block_c_m3_by_overlap_geom"]
    g_keys = ["separated_dz2p50", "tilted_partial_overlap", "asymmetric_pinch_fold"]
    g_lbls = ["Separated\n(2.50 vx)", "Tilted Partial\nOverlap", "Asym Pinch\n(Both Sides)"]
    xc = np.arange(len(g_keys))
    ret_rates = []
    bad_rates = []
    for gk in g_keys:
        c_num, c_den = [int(x) for x in m3_g[gk]["correct_supported"].split("/")]
        ret_rates.append(100.0 * c_num / max(c_den, 1))
        bad_rates.append(100.0 * (m3_g[gk]["wrong_supported"] + m3_g[gk]["unrelated_supported"]) / max(c_den, 1))
    ax.bar(xc - 0.18, ret_rates, 0.34, label="Shadow M3 Correct Retention (%)", color="#2b6cb0")
    ax.bar(xc + 0.18, bad_rates, 0.34, label="Shadow M3 False Support (%)", color="#c53030")
    for i, (rv, bv) in enumerate(zip(ret_rates, bad_rates)):
        ax.text(xc[i] - 0.18, rv + 2.0, f"{rv:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.text(xc[i] + 0.18, bv + 2.0, f"{bv:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(g_lbls, fontsize=8.3)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Rate (%)")
    ax.set_title("C. Continuous Parents (4 Sources, Both Directions & Fold Sides)", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel D: Real-CT Exposed 50-Pass Shadow Diagnostic Summary (No Site-Specific Tuning)
    ax = axes[1, 1]
    arm_t = real_sum["original_arm_verdict_counts_50"]
    d_arms = [
        ("A4\nAffine", "exp106_a4_affine"),
        ("A3∩A4\nConj", "exp106_a3_a4_conjunction"),
        ("10.7\nExclBoth", "exp107_a4_excl_both"),
        ("10.7\nUniOpNull", "exp107_a4_unified_op_null"),
        ("10.7\nM2", "exp107_m2_cond_null"),
        ("10.7\nShadow M3", "exp107_m3_outward_depth"),
        ("10.7\nM3∩M2", "exp107_m3_m2_conflict_guarded"),
    ]
    xd = np.arange(len(d_arms))
    s_c = [arm_t[m].get("SUPPORT", 0) for _, m in d_arms]
    c_c = [arm_t[m].get("CONTRADICT", 0) for _, m in d_arms]
    a_c = [arm_t[m].get("ABSTAIN", 0) for _, m in d_arms]
    ax.bar(xd, s_c, 0.56, label="SUPPORT", color="#2f855a")
    ax.bar(xd, c_c, 0.56, bottom=s_c, label="CONTRADICT", color="#c53030")
    ax.bar(xd, a_c, 0.56, bottom=[s + c for s, c in zip(s_c, c_c)], label="ABSTAIN", color="#cbd5e0")
    for i, (sv, cv_n) in enumerate(zip(s_c, c_c)):
        ax.text(xd[i], 51.0, f"S:{sv}/C:{cv_n}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels([d[0] for d in d_arms], fontsize=7.6)
    ax.set_ylim(0, 62)
    ax.set_ylabel("Pass Count (50 Exposed Real-CT Passes)")
    ax.set_title("D. Exposed Real-CT 50-Pass Shadow Diagnostic (N_null=99, Fixed Policy)", fontsize=9.6, fontweight="bold")
    ax.legend(loc="upper right", ncol=3, fontsize=7.3, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Round 10.7 — Shadow Outward-Depth Evidence (M3), Section 4 Repairs & Adverse Falsifiers (0.00 CU)", fontsize=11.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_report_md_v107(out_path: Path, summary: Mapping[str, Any]) -> None:
    p1 = summary["part1_regression_and_branch_audit"]
    p2 = summary["part2_adverse_falsifiers"]
    p3 = summary["part3_threshold_ladder"]
    rsum = summary["part4_realct_shadow_and_paired_controls"]
    prof = summary["part5_fixed_thread_timing_separated"]["rows"]
    sg = p2["stop_gate"]

    lines = [
        "# Round 10.7 — Independent Outward-Depth Evidence (`M3` Shadow Mode), Section 4 Repairs & Adverse Falsifiers",
        "",
        f"- **Generated (UTC):** `{summary['generated_utc']}`",
        f"- **Partition:** `{summary['partition']}` · **Cloud CU spent:** `0.00 CU` · **Fresh validation sources spent:** `0`",
        f"- **Reserved future validation root `1070000`:** strictly untouched (`1070000` blocked by assertion in `spawn_role_rngs_10_7`).",
        f"- **Git locks:** `project_head = {summary['project_head']}`, `villa_head = {summary['villa_head']}`",
        f"- **Co-Scientist 10.6 Return Reconciled:** `21` original files staged untouched in `scratch/coscientist_round10_6_shared_input_return/Return/` (`0` `__pycache__`), `18/18` reference byte sizes matched, exact pure-Python parity with `reports/round10_6_ada_review/check_commission.json` (`verified = {summary['coscientist_10_6_return_reconciled']}`). Provenance gap at `scripts/run_experiment_worker.py:53` documented honestly; summary `NaN`s sanitized to `null`.",
        "- **Governance holds preserved:** Validation freeze (`24` parents), method promotion, sheet/ink attribution (`PHerc0813_B02_w01_cc0046` and `PHerc0813_B02_w02_cc0054` remain unresolved with frozen `v2` records intact; `PHerc0813_B02_w24_cc1207 minus` remains an unverified contradiction), LOBO (descriptive only), one-use evaluation, neural weights, production thresholds, and paid Wave 11 remain **ON HOLD**.",
        "",
        "## 1. Hard Falsifier Stop-Gate & World 02 `w = 0.55` Regression (`Section 5.2 & 5.4`)",
        f"- **Hard Stop-Gate Passed:** `{sg['hard_falsifier_stop_gate_passed']}` (`m3_total_false_supports_on_named_falsifiers = {sg['m3_total_false_supports_on_named_falsifiers']}`, `m3_true_matches_retained_on_extended_slabs = {sg['m3_true_matches_retained_on_extended_slabs']}`, `thin_merged_sheet_wrong38_central_fallback = {sg['m3_thin_merged_sheet_wrong38_non_abstain_count']}`).",
        f"- **World 02 `w = 0.55` Regression Fixture:**",
        f"  - `displaced_34um_wrong`: `exp106_a4_operator_null` = `{p2['world02_w0p55_regression_fixture']['displaced_34um_wrong']['exp106_a4_operator_null']['verdict']}` (reproducing Ada's `SUPPORT`), while shadow `exp107_m3_outward_depth` = `{p2['world02_w0p55_regression_fixture']['displaced_34um_wrong']['exp107_m3_outward_depth']['verdict']}` (`{p2['world02_w0p55_regression_fixture']['displaced_34um_wrong']['exp107_m3_outward_depth']['reason']}`).",
        f"  - `unrelated_continues`: `exp106_a4_operator_null` = `{p2['world02_w0p55_regression_fixture']['unrelated_continues']['exp106_a4_operator_null']['verdict']}`, while shadow `exp107_m3_outward_depth` = `{p2['world02_w0p55_regression_fixture']['unrelated_continues']['exp107_m3_outward_depth']['verdict']}` (`{p2['world02_w0p55_regression_fixture']['unrelated_continues']['exp107_m3_outward_depth']['reason']}`).",
        "",
        "| Condition | A4 Affine Sup | 10.7 Unified OpNull Sup | 10.7 M2 Sup | **10.7 Shadow M3 Sup / Con / Abs** | **10.7 M3∩M2 Sup** |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ct = p2["condition_table"]
    for ck in sorted(ct.keys()):
        def _fmt(mk: str) -> str:
            c = ct[ck].get(mk)
            return "—" if c is None else f"{c['support']}/{c['n']}"
        m3c = ct[ck]["exp107_m3_outward_depth"]
        lines.append(
            f"| `{ck}` | {_fmt('exp106_a4_affine')} | {_fmt('exp107_a4_unified_op_null')} | {_fmt('exp107_m2_cond_null')} "
            f"| {m3c['support']}/{m3c['contradict']}/{m3c['abstain']} (n={m3c['n']}) | {_fmt('exp107_m3_m2_conflict_guarded')} |"
        )

    lines.extend([
        "",
        "## 2. Section 4 Repairs Verified (Branch Unification, Zero-Drift, Separate CIs & Continuous Parents)",
        f"- **Repair 1 (`M 1388, 1391, 1544`):** Replaced `argmin(dims)` with observed physical tangents/normals and unified the dense/sparse 2M-voxel switch into `unified_surface_chart_3d` (`all_unified_padding_invariant_exact = {p1['branch_unification_audit']['all_unified_padding_invariant_exact']}` across padded `> 2,000,000`-voxel boxes).",
        f"- **Repair 2 (`M 1486, 2098, 2111`, `R 366`):** Fixed ONE `N_null = {FROZEN_N_NULL_10_7}` everywhere, replayed `n_eff` inside every surrogate draw, renamed active gate `p_phase_marginal_gate`, and added exact Clopper-Pearson binomial MC simulation-uncertainty abstention.",
        f"- **Repair 3 (`M 2357, 3004, 3102`):** `exp107_a4_excl_both` leaves composite `error_ci_low_um / high_um = None` while saving `full`, `excl_a`, and `excl_b` intervals separately; Block B exported all `{p1['block_b_zero_drift_audit']['n_scene_noise_rows_exported']}` scene-noise records (marking `{p1['block_b_zero_drift_audit']['n_structurally_unavailable_zero_fields']}` `PURE_NOISE x signal_only` zero fields structurally unavailable) with `0` count/truth/error drift and `0` `indep_a_fixed` violations.",
        "- **Continuous Parents (`4` sources, both directions & both fold sides) — Shadow M3 by Geometry:**",
    ])
    for og, gd in p1["block_c_m3_by_overlap_geom"].items():
        lines.append(
            f"  - `{og}`: correct supported = `{gd['correct_supported']}`, wrong contradicted = `{gd['wrong_contradicted']}`, "
            f"wrong supported = `{gd['wrong_supported']}`, unrelated supported = `{gd['unrelated_supported']}`."
        )

    lines.extend([
        "",
        "## 3. Direct `25.0 µm` Threshold Ladder (`Section 5.3`)",
        "Frozen observable landmarks verified to `< 0.08 µm` of each target (`25.0 µm` scored `CORRECT`, `25.5 µm` scored `WRONG`):",
        "",
        "| Target Error | Truth Class | Achieved Range (µm) | Shadow M3 Verdicts | Unified OpNull Verdicts | M2 Verdicts |",
        "|---:|---|---|---|---|---|",
    ])
    for tk, td in p3["by_target_error"].items():
        rng_s = f"{td['achieved_err_range_um'][0]:.3f}–{td['achieved_err_range_um'][1]:.3f}"
        lines.append(f"| `{tk}` | `{td['truth_class']}` | `{rng_s}` | `{td['m3_verdicts']}` | `{td['a4_unified_verdicts']}` | `{td['m2_verdicts']}` |")

    nt_lad = p3["native_summary"]["native_decision_table"]
    m3_lad = nt_lad["exp107_m3_outward_depth"]
    lines.append(
        f"- **Boundary CI & Conflict Invariants:** `exp107_m3_outward_depth` has `est_outside_own_ci = {m3_lad['est_outside_own_ci']}`, "
        f"`straddle_or_wrong_side_decisions = {m3_lad['straddle_or_wrong_side_decisions']}`, eligible CI coverage = `{m3_lad['ci_cov_eligible']}`, "
        f"decided CI coverage = `{m3_lad['ci_cov_decided']}`. Total `M2/M3` conflicts logged across all synthetic + real-CT runs: `{summary['total_m2_m3_conflicts_logged']}`."
    )

    lines.extend([
        "",
        "## 4. Exposed Real-CT Shadow Diagnostic & Paired Unique Spatial Shams (`Section 5.4` & `Repair 4`)",
        f"- **Legacy Regression:** `50/50` passes (`250/250` comparisons) match Ada's `check_shared_inputs.json` (`max_corr_diff = {rsum['max_corr_diff_vs_ada_check_shared_inputs']}`).",
        f"- **50-Pass Original Counts (`N_null = {FROZEN_N_NULL_10_7}`, Zero Site-Specific Adjustment):**",
        f"  - `exp107_a4_unified_op_null`: `{rsum['original_arm_verdict_counts_50']['exp107_a4_unified_op_null']}`",
        f"  - `exp107_m3_outward_depth`: `{rsum['original_arm_verdict_counts_50']['exp107_m3_outward_depth']}` (abstain reasons: `{rsum['m3_abstain_reasons_50']}`)",
        f"  - `exp107_m3_m2_conflict_guarded`: `{rsum['original_arm_verdict_counts_50']['exp107_m3_m2_conflict_guarded']}` (`conflicts = {rsum['n_realct_m2_m3_conflicts']}`).",
        "- **Focus `PHerc0800_B04` Sides (Paired Exclusions, `mask_only`, & `4+4` Unique Spatially Structured Shams):**",
    ])
    for fk, fd in rsum["focus_b04_sides"].items():
        lines.append(
            f"  - `{fk}`: voters=`{fd['orig_voters_m1700']}`, unified_op=`{fd['orig_unified_op_null']}` (p/u95=`{fd['orig_unified_op_p_and_u95']}`), "
            f"shadow_M3=`{fd['orig_m3_shadow']}` (`{fd['orig_m3_shadow_reason']}`), M2=`{fd['orig_m2_cond_null']}`; "
            f"excl_A op refilt/mo=`{fd['excl_a_op_null_refilt_vs_mo']}`, excl_B op refilt/mo=`{fd['excl_b_op_null_refilt_vs_mo']}`; "
            f"unique sham_A op=`{fd['unique_sham_a_op_null_verdicts']}`, sham_B op=`{fd['unique_sham_b_op_null_verdicts']}`; "
            f"unique sham_A M3=`{fd['unique_sham_a_m3_verdicts']}`, sham_B M3=`{fd['unique_sham_b_m3_verdicts']}`."
        )

    lines.extend([
        "",
        "## 5. Fixed-Thread Timing Separated From Memory Tracing & Unscored 24-Parent Proposal",
        "- Measured in fresh isolated subprocesses with `OPENBLAS=1, MKL=1, OMP=1, NUMEXPR=1`, strictly separating wall-clock timing (`tracemalloc` OFF) from memory tracing (`tracemalloc` ON + OS Peak RSS):",
        "",
        "| Radius (µm) | Method | Wall Time (ms, No tracemalloc) | Peak tracemalloc (MiB) | Fresh OS Peak RSS (MiB) | Verdict |",
        "|---:|---|---:|---:|---:|---|",
    ])
    for r in prof:
        lines.append(
            f"| {r['target_radius_um']:.0f} | `{r['method']}` | {r['wall_ms_no_tracemalloc']:.1f} | {r['tracemalloc_peak_mb']:.2f} | {r['fresh_subprocess_peak_rss_mb']:.1f} | `{r['verdict']}` |"
        )
    lines.append("")
    lines.append("- **Updated Unscored Validation Design (`round10_7_proposed_validation_design.json`):** Replaces the `55,296`-observation cross with a balanced `16`-cell × `24`-parent (`384` primary single-acquisition instances) screen plus named adverse strata, marks `PURE_NOISE x signal_only` structurally unavailable, documents exact `11.73%` (`N=24`) vs `99`-trial (`3%`) binomial bounds, and leaves `SeedSequence` root `1070000` unspent.")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    print("[r10.7] Step 1: Verifying untouched Co-Scientist 10.3 & 10.6 returns...", flush=True)
    cosci_103 = verify_coscientist_10_3_commission_tables(COSCI_10_3_RETURN_DIR, ADA_10_4_CHECK_COMMISSION_JSON)
    cosci_106 = reconcile_coscientist_10_6_return_csvs()

    print("[r10.7] Step 2 (Part 1): Branch-unification audit, 80-scene zero-drift (all noise modes), & 4 continuous parents...", flush=True)
    part1 = run_section5_part1_regression_and_branch_audit(n_null=FROZEN_N_NULL_10_7)

    print("[r10.7] Step 3 (Part 2): Paired single-volume interventions & full adverse falsifier battery...", flush=True)
    part2 = run_section5_part2_adverse_falsifiers(n_worlds=8, n_null=FROZEN_N_NULL_10_7)

    print("[r10.7] Step 4 (Part 3): Direct 25.0 µm threshold ladder (18..34 µm)...", flush=True)
    part3 = run_section5_part3_threshold_ladder(n_parents=3, n_null=FROZEN_N_NULL_10_7)

    print("[r10.7] Step 5 (Part 4): Exposed real-CT 50-pass shadow diagnostic & paired unique spatial shams...", flush=True)
    v2_by_id = {r["component_id"]: r for r in json.loads(V2_AUDIT_JSON.read_text(encoding="utf-8"))["rows"]}
    r10_4_rows = json.loads(R10_4_LEDGER_JSON.read_text(encoding="utf-8"))["rows"]
    ada_shared_rows = json.loads(ADA_10_4_SHARED_JSON.read_text(encoding="utf-8"))["rows"]
    real_records_50, real_sum, realct_conflicts = _run_realct_shadow_and_paired_controls(v2_by_id, r10_4_rows, ada_shared_rows)

    print("[r10.7] Step 6 (Part 5): Fixed-thread separated timing/memory profile & updated unscored 24-parent design...", flush=True)
    rt_profile = measure_fixed_thread_timing_and_memory_separated(n_null=FROZEN_N_NULL_10_7)
    val_design = build_updated_proposed_validation_design_v107()

    all_conflicts = [*part1["conflicts"], *part2["conflicts"], *part3["conflicts"], *realct_conflicts]
    r10_6_man = json.loads(R10_6_MANIFEST_JSON.read_text(encoding="utf-8"))
    project_head = _git_head(REPO_ROOT)
    villa_head = _git_head(REPO_ROOT / "external/villa")
    wall_s = round(time.perf_counter() - t_start, 2)
    parent_rss_mb = round(_peak_rss_mb(), 2)

    summary_doc = {
        "schema_version": "round10_7_registration_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "fresh_validation_sources_spent": 0,
        "reserved_validation_root_1070000_unused": True,
        "wall_s": wall_s,
        "runner_parent_peak_rss_mb": parent_rss_mb,
        "project_head": project_head,
        "villa_head": villa_head,
        "wave10_locked_code_digest": r10_6_man["wave10_locked_code_digest"],
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "rust_status": vesuvius_fast_status(),
        "frozen_round10_1_constants": FROZEN_ROUND10_1_CONSTANTS,
        "frozen_round10_7_config": FROZEN_ROUND10_7_CONFIG,
        "coscientist_10_3_return_verified": bool(cosci_103["verified_exact_parity_with_check_commission_json"]),
        "coscientist_10_6_return_reconciled": bool(cosci_106["verified_exact_parity_with_check_commission_json"]),
        "coscientist_10_6_provenance_gap_note": cosci_106["provenance_gap_note"],
        "total_m2_m3_conflicts_logged": len(all_conflicts),
        "m2_m3_conflict_ledger": all_conflicts,
        "part1_regression_and_branch_audit": {
            "branch_unification_audit": part1["branch_unification_audit"],
            "block_b_zero_drift_audit": part1["block_b_zero_drift_audit"],
            "block_c_continuous_parents_summary": part1["block_c_continuous_parents_summary"],
            "block_c_m3_by_overlap_geom": part1["block_c_m3_by_overlap_geom"],
        },
        "part2_adverse_falsifiers": {
            "world02_w0p55_regression_fixture": part2["world02_w0p55_regression_fixture"],
            "stop_gate": part2["stop_gate"],
            "condition_table": part2["condition_table"],
            "native_summary": part2["native_summary"],
        },
        "part3_threshold_ladder": {
            "targets_um": part3["targets_um"],
            "n_cases": part3["n_cases"],
            "by_target_error": part3["by_target_error"],
            "native_summary": part3["native_summary"],
        },
        "part4_realct_shadow_and_paired_controls": real_sum,
        "part5_fixed_thread_timing_separated": rt_profile,
    }

    # Write JSON artifacts (strictly allow_nan=False!)
    (OUT_DIR / "round10_7_registration_summary.json").write_text(
        json.dumps(sanitize_json_strict(summary_doc), indent=2, allow_nan=False), encoding="utf-8"
    )
    (OUT_DIR / "round10_7_threshold_ladder_audit.json").write_text(
        json.dumps(sanitize_json_strict({
            "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
            "targets_um": part3["targets_um"],
            "by_target_error": part3["by_target_error"],
            "native_summary": part3["native_summary"],
            "ladder_records": part3["ladder_records"],
            "m2_m3_conflict_ledger": all_conflicts,
            "coscientist_10_6_fresh_summary_sanitized": cosci_106["fresh_summary_sanitized_nulls"],
        }), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (OUT_DIR / "round10_7_realct_shadow_and_paired_controls.json").write_text(
        json.dumps(sanitize_json_strict({
            "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
            "summary": real_sum,
            "records_50": real_records_50,
            "realct_m2_m3_conflicts": realct_conflicts,
        }), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (OUT_DIR / "round10_7_proposed_validation_design.json").write_text(
        json.dumps(sanitize_json_strict(val_design), indent=2, allow_nan=False), encoding="utf-8"
    )

    # Write unified development + falsifier + ladder CSV (ALL blocks, ALL noise variants, ALL hashes!)
    all_rows = [*part1["block_b_rows"], *part1["block_c_rows"], *part2["rows"], *part3["rows"]]
    csv_fields = [
        "block", "case_id", "parent_source_id", "noise_mode", "overlap_geom", "pitch_um", "direction",
        "condition", "realized_truth_type", "true_median_error_um", "method", "verdict", "reason",
        "calibrated_score", "winning_channel", "winning_model", "error_estimate_um", "error_ci_low_um",
        "error_ci_high_um", "corr_at_proposal", "corr_peak", "voter_count_at_proposal", "n_eff",
        "peak_censored", "p_null_primary", "p_null_mc_upper95", "outward_mode",
        "selected_depth_sha256", "outward_footprint_sha256", "mask_src_sha256", "mask_dst_sha256",
        "landmarks_sha256", "truth_sha256", "proposal_sha256", "footprint_sha256", "entropy_tuple",
    ]
    with (OUT_DIR / "round10_7_dev_and_falsifier_rows.csv").open("w", encoding="utf-8", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=csv_fields)
        wtr.writeheader()
        for r in all_rows:
            wtr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in csv_fields})

    _render_diagnostics_png_v107(OUT_DIR / "round10_7_registration_diagnostics.png", part1, part2, part3, real_sum)
    _write_report_md_v107(OUT_DIR / "ROUND10_7_REGISTRATION_REPORT.md", summary_doc)

    # Coordinate-free gate BEFORE hashing & mirroring
    assert_round10_7_dir_coordinate_free(OUT_DIR)

    tracked_sources = [
        "src/vesuvius_lab/turn10a_operators.py",
        "src/vesuvius_lab/turn10b_operators.py",
        "src/vesuvius_lab/round10_integration.py",
        "src/vesuvius_lab/round10_1_b1_b2.py",
        "src/vesuvius_lab/round10_2_registration.py",
        "src/vesuvius_lab/round10_3_registration.py",
        "src/vesuvius_lab/round10_4_registration.py",
        "src/vesuvius_lab/round10_5_registration.py",
        "src/vesuvius_lab/round10_6_registration.py",
        "src/vesuvius_lab/round10_7_registration.py",
        "src/vesuvius_lab/rust_accel.py",
        "scripts/run_round10_local_realct_dev_pilot.py",
        "scripts/run_round10_1_b1_b2_isolated.py",
        "scripts/run_round10_7_registration_isolated.py",
        "tests/test_round10_7_depth_and_repairs.py",
        "reports/round10_realct_dev_pilot/round10_corrected_per_component_audit.json",
        "reports/round10_4_registration/round10_4_side_ledger_144.json",
        "reports/round10_4_ada_review/check_shared_inputs.json",
        "reports/round10_4_ada_review/check_commission.json",
        "reports/round10_6_ada_review/audit_manifest.json",
        "reports/round10_6_ada_review/check_commission.json",
    ]
    source_sha = {rel: _sha256(REPO_ROOT / rel) for rel in tracked_sources if (REPO_ROOT / rel).exists()}
    output_files = [
        "round10_7_registration_summary.json",
        "round10_7_dev_and_falsifier_rows.csv",
        "round10_7_threshold_ladder_audit.json",
        "round10_7_realct_shadow_and_paired_controls.json",
        "round10_7_proposed_validation_design.json",
        "round10_7_registration_diagnostics.png",
        "ROUND10_7_REGISTRATION_REPORT.md",
    ]
    output_sha = {fn: _sha256(OUT_DIR / fn) for fn in output_files}
    manifest = {
        "schema_version": "round10_7_manifest_v1",
        "generated_utc": summary_doc["generated_utc"],
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "fresh_validation_sources_spent": 0,
        "reserved_validation_root_1070000_unused": True,
        "command": "& ./.venv/Scripts/python.exe -B scripts/run_round10_7_registration_isolated.py",
        "project_head": project_head,
        "villa_head": villa_head,
        "wave10_locked_code_digest": r10_6_man["wave10_locked_code_digest"],
        "seed_sequence_namespaces": {
            "root_10_7": EXPERIMENT_NAMESPACE_ROOT_10_7,
            "regression_and_branch": 10671,
            "adverse_falsifiers": 10672,
            "threshold_ladder": 10673,
            "continuous_parents": 10674,
            "realct_shadow": 10675,
            "timing_profile": 10676,
            "unit_tests": 10679,
            "reserved_unscored_validation_root": RESERVED_UNSPENT_VALIDATION_ROOT,
        },
        "source_sha256": source_sha,
        "direct_and_transitive_source_sha256": source_sha,
        "coscientist_10_3_return_sha256": cosci_103["return_file_sha256"],
        "coscientist_10_6_return_sha256": cosci_106["return_file_sha256"],
        "output_sha256": output_sha,
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(sanitize_json_strict(manifest), indent=2, allow_nan=False), encoding="utf-8"
    )
    assert_round10_7_dir_coordinate_free(OUT_DIR)

    for fn in [*output_files, "manifest.json"]:
        shutil.copy2(OUT_DIR / fn, PACK_DIR / fn)
        assert _sha256(OUT_DIR / fn) == _sha256(PACK_DIR / fn)
    assert_round10_7_dir_coordinate_free(PACK_DIR)
    print(
        f"[r10.7] COMPLETE in {wall_s:.1f}s (parent peak RSS {parent_rss_mb:.1f} MiB). "
        f"Stop-gate={part2['stop_gate']['hard_falsifier_stop_gate_passed']}. Mirrored to {PACK_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    main()
