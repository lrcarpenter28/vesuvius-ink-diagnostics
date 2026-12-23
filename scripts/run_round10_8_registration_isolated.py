"""Round 10.8 Isolated Development-Only Runner (`0.00 CU`).

Executes all local measurement repairs, symmetric clipping triplets, full `DEPTH_PROFILE_FIXTURES`
+ extended adverse signal-model challenge, unconfounded 4-parent same-scene reversal panel,
paired independent-proposal near-boundary comparison, diagnostic-only truth ladder, exposed
real-CT 50-pass unified-ray zero-step (`0/N`) & `M3` `mask_only` audit, separated fixed-thread
timing/memory profiling, and the paper-only `384`-observation screen specification.

Strict governance:
- Partition: `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` (`0.00 CU`, `0` fresh validation sources spent!).
- Reserved future validation root `1070000` strictly untouched/unspent.
- Outputs written ONLY to `reports/round10_8_registration/` and mirrored byte-for-byte (`8/8`)
  to `scratch/ada_round10_8_registration_pack/`.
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
from vesuvius_lab.round10_1_b1_b2 import compute_mask_normalized_dog_2d  # noqa: E402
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
    _evaluate_core_arms_v106_on_surface,
    evaluate_surface_with_fixed_filtered_fields,
)
from vesuvius_lab.round10_7_registration import (  # noqa: E402
    COSCI_10_6_RETURN_DIR,
    _describe_dropout_spatial_structure,
    _make_sparse_realct_volume_sampler,
    adapt_weaver_pair_with_real_3d_geometry_v107,
    compute_mc_tail_and_uncertainty,
    draw_spatially_structured_unique_shams,
    evaluate_m3_outward_depth_shadow,
    hash_array_sha256,
    reconcile_coscientist_10_6_return_csvs,
    sanitize_json_strict,
)
from vesuvius_lab.round10_8_registration import (  # noqa: E402
    ADA_10_7_DEPTH_MANIFEST_JSON,
    DEPTH_COMMISSION_DIR,
    EXP_NS_10_8_REALCT_SHADOW,
    EXPERIMENT_NAMESPACE_ROOT_10_8,
    FROZEN_N_NULL_10_8,
    FROZEN_ROUND10_8_CONFIG,
    RESERVED_UNSPENT_VALIDATION_ROOT,
    ROUND10_8_ARMS_ORDER,
    adapt_weaver_pair_unified_ray_d0_v108,
    build_paper_only_validation_design_v108,
    compute_unified_surface_chart_3d_operator_null_v108,
    evaluate_all_round10_8_arms,
    evaluate_m3_profile_shadow_v108,
    freeze_original_observable_landmarks,
    make_unavailable_arm_record,
    make_unified_sparse_realct_ray_sampler,
    measure_fixed_thread_timing_and_memory_v108,
    run_part1_clipping_and_invariance_10_8,
    run_part2_full_signal_model_challenge_10_8,
    run_part3_unconfounded_continuous_parents_10_8,
    run_part4_near_boundary_indep_and_diag_ladder_10_8,
    spawn_role_rngs_10_8,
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
ADA_10_4_SHARED_JSON = REPO_ROOT / "reports/round10_4_ada_review/check_shared_inputs.json"

OUT_DIR = REPO_ROOT / "reports/round10_8_registration"
PACK_DIR = REPO_ROOT / "scratch/ada_round10_8_registration_pack"

FOCUS_EXPOSED_SIDES = (
    ("PHerc0800_B04_w12_cc0034", "plus_side"),
    ("PHerc0800_B04_w09_cc0006", "minus_side"),
    ("PHerc0800_B04_w09_cc0006", "plus_side"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def assert_round10_8_dir_coordinate_free(target_dir: Path) -> None:
    text_names = ("ROUND10_8_REGISTRATION_REPORT.md", "round10_8_dev_and_falsifier_rows.csv")
    json_names = (
        "round10_8_registration_summary.json",
        "round10_8_boundary_and_ladder_audit.json",
        "round10_8_realct_shadow_and_paired_controls.json",
        "round10_8_proposed_validation_design.json",
    )
    text_blobs = [(target_dir / fn).read_text(encoding="utf-8") for fn in text_names]
    mp = target_dir / "manifest.json"
    if mp.exists():
        text_blobs.append(mp.read_text(encoding="utf-8"))
        json_names = (*json_names, "manifest.json")
    for idx, jn in enumerate(json_names):
        payload = json.loads((target_dir / jn).read_text(encoding="utf-8"))
        pilot_mod.assert_coordinate_free_outputs(payload, text_blobs if idx == 0 else [])


def _lag_summary_from_surf(surf: Mapping[str, Any]) -> dict[str, Any]:
    ng = surf.get("n_ov_grid")
    if isinstance(ng, np.ndarray) and np.any(ng > 0):
        pos = ng[ng > 0]
        return {"n_joint_at_0": int(surf.get("n_ov0", 0)), "median_lag_n": round(float(np.median(pos)), 2), "min_nonzero_lag_n": int(np.min(pos))}
    return {"n_joint_at_0": int(surf.get("n_ov0", 0)), "median_lag_n": 0.0, "min_nonzero_lag_n": 0}


def _pack_realct_arm(arm_d: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "verdict", "reason", "arm_available", "failure_flags",
        "voter_count_at_proposal", "corr_at_proposal", "corr_peak",
        "error_estimate_um", "error_estimate_extrapolated_full_orig_um", "is_extrapolated_across_missing_landmarks",
        "error_ci_low_um", "error_ci_high_um", "point_naturally_inside_unclamped_ci",
        "n_eff", "peak_censored", "surrogate_seed",
        "n_target_raw", "n_original_eligible", "n_direct_sign_kept", "n_outer_sampled_kept",
        "n_ray_continuity_kept", "n_channel_eval_kept", "n_final_fitted", "lost_from_original_frac",
        "n_many_to_one_sign_conflicts_dst", "n_halo_only_src", "halo_dog_weight_fraction_on_voters",
        "p_phase_marginal_gate", "phase_gate_n_draws", "p_shared_op_null", "p_shared_op_null_mc_upper95",
        "p_out_op_null", "p_out_op_null_mc_upper95", "op_null_n_draws", "op_null_t_joint_q95",
        "outward_mode", "selected_depth_sha256", "outward_footprint_sha256", "n_vox_raw_shared_out",
        "winning_channel", "winning_model", "p_cond_null", "p_cond_null_mc_upper95", "m2_m3_conflict",
        "profile_summary", "is_mask_only",
    )
    return {k: arm_d[k] for k in keys if k in arm_d}


def _run_realct_audit_10_8(
    v2_by_id: Mapping[str, Any],
    r10_4_rows: Sequence[Mapping[str, Any]],
    ada_shared_rows: Sequence[Mapping[str, Any]],
) -> Tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Exposed real-CT 50-pass audit:
    - Exact `0.0` zero-step diff (`0` pixels > 1 CT unit) on BOTH `A` and `B` using unified `d=0` ray sampler!
    - Directly exports `legacy_original`, `legacy_exclude_a`, `legacy_exclude_b` (all `250/250` recountable!).
    - Runs `exp108_m3_profile_shadow`, `exp108_m2_cond_null`, `exp108_m3_with_m2_veto`,
      `exp108_a4_unified_op_null`, AND `exp107_m3_legacy_comparator` (`N_null = 99`) on all 50 passes.
    - Runs paired focus controls (`exclude_a`, `exclude_b`, `4+4` unique spatial shams) WITH BOTH
      `refiltered` AND `mask_only` tables INCLUDING `exp108_m3_profile_shadow`!
    """
    cv = load_coscientist_verifier_readonly()
    r10_4_by_key = {(r["component_id"], r["side"]): r for r in r10_4_rows}
    ada_sh_by_key = {(r["component_id"], r["side"]): r for r in ada_shared_rows}
    records_50: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    max_corr_diff = 0.0
    max_zero_step_a = 0.0
    max_zero_step_b = 0.0
    tot_gt1_a = 0
    tot_gt1_b = 0
    t0 = time.perf_counter()

    for spec in pilot_mod.BAND_SPECS:
        band_id = str(spec["band_id"])
        voxel_um = float(spec["voxel_um"])
        rad_d = compute_exact_finite_reserve_radii_px(voxel_um, use_dog_context=True)
        archive_npz = REPLAY_DIR / str(spec["archive_npz"])
        exact_dir = REPLAY_DIR / str(spec["exact_shards"])
        print(f"[r10.8] Block R real-CT unified-ray & M3 mask_only audit: {band_id}...", flush=True)

        vp = t1_101._load_ct_and_obs_only(exact_dir)
        ct_vol, obs_vol = vp["ct_vol"], vp["obs_vol"]
        _, tissue_tau = pilot_mod._estimate_band_air_reference(exact_dir, len(vp["valid_origins"]))

        wrap_cache: dict[int, dict[str, np.ndarray]] = {}
        with np.load(archive_npz, allow_pickle=False) as arc:
            wids = sorted({int(k[1:3]) for k in arc.files if k.endswith("_pts_zyx")})
            for wid in wids:
                pfx = f"w{wid:02d}_"
                wrap_cache[wid] = {
                    "pts": arc[pfx + "pts_zyx"], "nrm": arc[pfx + "nrm_2tan_zyx"], "dmid": arc[pfx + "delta_mid_vx"],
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
            req_h = max(160, min(512, (bu1 - bu0) + 160))
            req_w = max(160, min(512, (bv1 - bv0) + 160))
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
                dist = ndi.distance_transform_cdt(~(comp_mask & ma), metric="chessboard")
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

                # Verify & EXPORT all 250/250 legacy parity comparisons (including original!)
                ada_rec = ada_sh_by_key[(comp_id, side)]
                ad0_w, ak0_w = compute_mask_normalized_dog_2d(ia, ra, voxel_um)
                bd0_w, bk0_w = compute_mask_normalized_dog_2d(proj_orig, mba_res, voxel_um)
                chk_o = evaluate_target_local_consistency_check_v2(ad0_w, ak0_w, bd0_w, bk0_w, comp_mask, s_ab, voxel_um, refine_subpixel=True)
                z_o, n_o, _ = op10a._evaluate_shifted_zncc(np.where(ak0_w, ad0_w, 0.0), ak0_w & comp_mask, np.where(bk0_w, bd0_w, 0.0), bk0_w, float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64)
                exp_orig = ada_rec["original"]
                assert int(n_o) == int(exp_orig["n_joint"]) and chk_o["outcome"] == exp_orig["outcome"]
                if z_o is not None and exp_orig["corr"] is not None:
                    max_corr_diff = max(max_corr_diff, abs(float(z_o) - float(exp_orig["corr"])))
                leg_orig = {"voters_t1308": int(n_o), "corr": None if z_o is None else round(float(z_o), 6), "outcome": chk_o["outcome"]}

                def _check_leg(sa_m: np.ndarray, sb_m: np.ndarray, ada_key: str) -> Tuple[dict[str, Any], np.ndarray]:
                    p_iv, ok_iv = _bilinear_interp_strict_2d(ib, sb_m, proj_ab["ub0_map"], proj_ab["vb0_map"])
                    pb_iv = ok_iv & p_ok & np.isfinite(p_iv)
                    ad_iv, ak_iv = compute_mask_normalized_dog_2d(ia, sa_m, voxel_um)
                    bd_iv, bk_iv = compute_mask_normalized_dog_2d(p_iv, pb_iv, voxel_um)
                    chk_v2 = evaluate_target_local_consistency_check_v2(ad_iv, ak_iv, bd_iv, bk_iv, comp_mask, s_ab, voxel_um, refine_subpixel=True)
                    z_v2, n_v2, _ = op10a._evaluate_shifted_zncc(np.where(ak_iv, ad_iv, 0.0), ak_iv & comp_mask, np.where(bk_iv, bd_iv, 0.0), bk_iv, float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64)
                    chk_mo = evaluate_target_local_consistency_check_v2(ad0_w, ak_iv, bd0_w, bk_iv, comp_mask, s_ab, voxel_um, refine_subpixel=True)
                    z_mo, n_mo, _ = op10a._evaluate_shifted_zncc(np.where(ak_iv, ad0_w, 0.0), ak_iv & comp_mask, np.where(bk_iv, bd0_w, 0.0), bk_iv, float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64)
                    nonlocal max_corr_diff
                    ea = ada_rec[ada_key]
                    assert int(n_v2) == int(ea["n_joint"]) and chk_v2["outcome"] == ea["outcome"]
                    if z_v2 is not None and ea["corr"] is not None:
                        max_corr_diff = max(max_corr_diff, abs(float(z_v2) - float(ea["corr"])))
                    em = ada_rec[f"mask_only_{ada_key}"]
                    assert int(n_mo) == int(em["n_joint"]) and chk_mo["outcome"] == em["outcome"]
                    return {
                        "refiltered": {"voters_t1308": int(n_v2), "corr": None if z_v2 is None else round(float(z_v2), 6), "outcome": chk_v2["outcome"]},
                        "mask_only": {"voters_t1308": int(n_mo), "corr": None if z_mo is None else round(float(z_mo), 6), "outcome": chk_mo["outcome"]},
                    }, pb_iv

                leg_ea, pb_ea = _check_leg(aa, rb, "exclude_a")
                leg_eb, pb_eb = _check_leg(ra, bb, "exclude_b")

                pass_idx = len(records_50)
                rngs_side = spawn_role_rngs_10_8(EXP_NS_10_8_REALCT_SHADOW, source_id=pass_idx, cell_id=0)
                paired_seed = int(rngs_side["surrogate_seed_int"])

                # Repair C: UNIFIED full-stencil d=0 ray sampler on BOTH A and B!
                vsamp_108 = make_unified_sparse_realct_ray_sampler(
                    ct_vol, obs_vol, origin_local_zyx=pair_org, vol_shape_zyx=pair_shape, pitch_um=voxel_um, tissue_tau=tissue_tau
                )
                ad_108 = adapt_weaver_pair_unified_ray_d0_v108(
                    surf_a, surf_b, proj_ab, ra, mba_res, comp_mask, s_ab, vsamp_108
                )
                za = ad_108["zero_step_audit"]
                max_zero_step_a = max(max_zero_step_a, float(za["A_zero_step"]["max_abs_diff"]))
                max_zero_step_b = max(max_zero_step_b, float(za["B_zero_step"]["max_abs_diff"]))
                tot_gt1_a += int(za["A_zero_step"]["n_above_1"])
                tot_gt1_b += int(za["B_zero_step"]["n_above_1"])

                s_src_0, s_dst_0, prop_0 = ad_108["surface_src"], ad_108["surface_dst"], ad_108["proposal"]

                # Evaluate ALL Round 10.8 arms on original (including exp107_m3_legacy_comparator!)
                ev_orig = evaluate_all_round10_8_arms(
                    vsamp_108, s_src_0, s_dst_0, comp_mask, prop_0,
                    case_id=f"{comp_id}_{side}_original", surrogate_seed=paired_seed,
                    src_buffered_mask=ra, dst_buffered_mask=mba_res,
                    truth_post_eval_only=None, n_null=FROZEN_N_NULL_10_8,
                    run_legacy_106_op_null=False, run_legacy_107_m3=False, run_excl_both=True,
                )
                # Separate historical 10.7 comparator using legacy v107 bilinear-of-trilinear adapter!
                ad_leg = adapt_weaver_pair_with_real_3d_geometry_v107(surf_a, surf_b, proj_ab, ia, ra, proj_orig, mba_res, comp_mask, s_ab, pair_shape)
                vsamp_107 = _make_sparse_realct_volume_sampler(ct_vol, obs_vol, origin_local_zyx=pair_org, vol_shape_zyx=pair_shape, pitch_um=voxel_um, tissue_tau=tissue_tau)
                m3_leg = evaluate_m3_outward_depth_shadow(
                    vsamp_107, ad_leg["surface_src"], ad_leg["surface_dst"], comp_mask, ad_leg["proposal"],
                    surrogate_seed=paired_seed, src_buffered_mask=ra, dst_buffered_mask=mba_res, n_null=FROZEN_N_NULL_10_8,
                )
                if ev_orig["conflict_entry"] is not None:
                    conflicts.append(ev_orig["conflict_entry"])

                m3_orig_arm = ev_orig["arms"]["exp108_m3_profile_shadow"]
                mo_bundle = m3_orig_arm.get("_mask_only_bundle")
                is_focus = (comp_id, side) in FOCUS_EXPOSED_SIDES or ev_orig["arms"]["exp108_a4_unified_op_null"]["verdict"] == "SUPPORT" or m3_orig_arm["verdict"] == "SUPPORT"

                paired_controls = None
                if is_focus:
                    f0_src = ev_orig["dog_surf"]["field_src"]
                    f0_dst = ev_orig["dog_surf"]["field_dst"]
                    frozen_lm_0 = freeze_original_observable_landmarks(s_src_0, s_dst_0, comp_mask, prop_0)

                    def _eval_focus(iv_name: str, sa_m: np.ndarray, pb_m: np.ndarray) -> dict[str, Any]:
                        ad_iv = adapt_weaver_pair_unified_ray_d0_v108(surf_a, surf_b, proj_ab, sa_m, pb_m, comp_mask, s_ab, vsamp_108)
                        ev_iv = evaluate_all_round10_8_arms(
                            vsamp_108, ad_iv["surface_src"], ad_iv["surface_dst"], comp_mask, ad_iv["proposal"],
                            case_id=f"{comp_id}_{side}_{iv_name}", surrogate_seed=paired_seed,
                            src_buffered_mask=sa_m, dst_buffered_mask=pb_m,
                            n_null=FROZEN_N_NULL_10_8, run_legacy_106_op_null=False, run_legacy_107_m3=False, run_excl_both=False,
                        )
                        surf_ref = ev_iv["dog_surf"]
                        surf_mo = evaluate_surface_with_fixed_filtered_fields(
                            cv, ad_iv["surface_src"], ad_iv["surface_dst"], comp_mask, ad_iv["proposal"],
                            f0_src, f0_dst, surf_ref["valid_src"], surf_ref["valid_dst"],
                            refiltered_surf_for_assert=surf_ref,
                        )
                        core_mo = _evaluate_core_arms_v106_on_surface(
                            cv, ad_iv["surface_src"], ad_iv["surface_dst"], comp_mask, ad_iv["proposal"], surf_mo,
                            surrogate_seed=paired_seed, geom_metrics=ev_iv["geometry_footprint_metrics"],
                            op_null_pack=None, truth_err_map=None,
                        )
                        a4_mo = core_mo["exp106_a4_affine"]
                        op_mo = (
                            compute_unified_surface_chart_3d_operator_null_v108(
                                cv, ad_iv["surface_src"], ad_iv["surface_dst"], ad_iv["proposal"],
                                ra, mba_res, surf_mo,
                                uv_origin_phys=frozen_lm_0["uv_origin_phys"], uv_scale_phys=frozen_lm_0["uv_scale_phys"],
                                surrogate_seed=paired_seed, n_surrogates=FROZEN_N_NULL_10_8,
                                normal_psf_sigma_vx=float(FROZEN_ROUND10_8_CONFIG["op_null_axial_psf_sigma_vx"]),
                                run_dual_channel=False,
                            )
                            if (surf_mo.get("valid", False) and int(surf_mo.get("n_ov0", 0)) >= 64)
                            else None
                        )
                        t_mo = a4_mo.get("t_joint_obs")
                        if a4_mo["verdict"] == "ABSTAIN" and a4_mo["reason"] in (
                            "ABSTAIN_INSUFFICIENT_SUPPORT_LT64", "ABSTAIN_MISSING_SHIFT_GRID", "ABSTAIN_AFFINE_FIT_INVALID",
                            "ABSTAIN_LOW_EFFECTIVE_DOF", "ABSTAIN_EXCESSIVE_FIT_LANDMARK_LOSS", "ABSTAIN_CENSORED_BOUNDARY_PEAK",
                        ):
                            mc_mo = compute_mc_tail_and_uncertainty(float("nan"), np.empty(0), alpha=float(FROZEN_ROUND10_8_CONFIG["alpha_null"]))
                            v_mo_op, r_mo_op = "ABSTAIN", a4_mo["reason"]
                        elif op_mo is None or (not op_mo.get("valid", False)) or t_mo is None:
                            mc_mo = compute_mc_tail_and_uncertainty(float("nan"), np.empty(0), alpha=float(FROZEN_ROUND10_8_CONFIG["alpha_null"]))
                            v_mo_op, r_mo_op = "ABSTAIN", "ABSTAIN_UNIFIED_OP_NULL_INVALID"
                        else:
                            mc_mo = compute_mc_tail_and_uncertainty(float(t_mo), op_mo["null_t_joint_arr"], alpha=float(FROZEN_ROUND10_8_CONFIG["alpha_null"]))
                            if mc_mo["mc_straddles_alpha"]:
                                v_mo_op, r_mo_op = "ABSTAIN", "ABSTAIN_NULL_MC_UNCERTAINTY_STRADDLES_ALPHA"
                            elif (not mc_mo["rejects_with_mc_margin"]) or (mc_mo["q95"] is None) or (float(t_mo) < float(mc_mo["q95"]) + float(FROZEN_ROUND10_8_CONFIG["op_null_excess_margin"])):
                                v_mo_op, r_mo_op = "ABSTAIN", "ABSTAIN_SHARED_FOOTPRINT_MIXING_INDISTINGUISHABLE"
                            else:
                                v_mo_op, r_mo_op = a4_mo["verdict"], a4_mo["reason"]
                        op_mo_rec = {
                            **a4_mo,
                            "method": "exp108_a4_unified_op_null",
                            "arm_available": True,
                            "verdict": v_mo_op,
                            "reason": r_mo_op,
                            "p_shared_op_null": mc_mo["p_hat"],
                            "p_shared_op_null_mc_upper95": mc_mo["p_mc_upper95"],
                            "op_null_exceedances": mc_mo["exceedances"],
                            "op_null_n_draws": mc_mo["n_null"],
                            "op_null_t_joint_q95": mc_mo["q95"],
                            "is_mask_only": True,
                        }
                        if mo_bundle is not None:
                            m3_mo = evaluate_m3_profile_shadow_v108(
                                vsamp_108, ad_iv["surface_src"], ad_iv["surface_dst"], comp_mask, ad_iv["proposal"],
                                surrogate_seed=paired_seed, src_buffered_mask=sa_m, dst_buffered_mask=pb_m, n_null=FROZEN_N_NULL_10_8,
                                frozen_weights_for_mask_only=mo_bundle["frozen_weights"],
                                fixed_dog_fields_for_mask_only=mo_bundle["fixed_dog_fields"],
                                fixed_raw_fields_for_mask_only=mo_bundle["fixed_raw_fields"],
                            )
                            m3_mo_packed = _pack_realct_arm(m3_mo)
                        else:
                            m3_mo_packed = {
                                "verdict": "UNAVAILABLE",
                                "arm_available": False,
                                "reason": f"UNAVAILABLE_FULL_DATA_M3_EXITED_BEFORE_FIT ({m3_orig_arm['reason']})",
                            }
                        return {
                            "mask_src_sha256": hash_array_sha256(sa_m.astype(np.uint8)),
                            "mask_dst_sha256": hash_array_sha256(pb_m.astype(np.uint8)),
                            "lag_coverage": _lag_summary_from_surf(surf_ref),
                            "refiltered": {
                                k: _pack_realct_arm(ev_iv["arms"][k])
                                for k in ("exp108_a4_unified_op_null", "exp108_m2_cond_null", "exp108_m3_profile_shadow", "exp108_m3_with_m2_veto")
                            },
                            "mask_only": {
                                "exp106_a4_affine": _pack_realct_arm({**a4_mo, "arm_available": True, "is_mask_only": True}),
                                "exp108_a4_unified_op_null": _pack_realct_arm(op_mo_rec),
                                "exp108_m3_profile_shadow": m3_mo_packed,
                                "exp108_m2_cond_null": _pack_realct_arm(make_unavailable_arm_record("exp108_m2_cond_null", "UNAVAILABLE_M2_REQUIRES_REFILTERED_INTERIOR_RESIDUAL_FIT")),
                                "exp108_m3_with_m2_veto": _pack_realct_arm(make_unavailable_arm_record("exp108_m3_with_m2_veto", "UNAVAILABLE_M2_VETO_REQUIRES_REFILTERED_M2")),
                            },
                        }

                    foc_ea = _eval_focus("exclude_a", aa, pb_ea)
                    foc_eb = _eval_focus("exclude_b", ra, pb_eb)
                    shams_a = draw_spatially_structured_unique_shams(
                        cv, s_src_0, s_dst_0, comp_mask, prop_0, ra, mba_res,
                        side_to_drop="src", target_n_ov0=int(foc_ea["lag_coverage"]["n_joint_at_0"]),
                        target_lag_med=float(foc_ea["lag_coverage"]["median_lag_n"]),
                        target_excl_dropped_mask=ra & (~aa), n_shams=4, seed=paired_seed + 101,
                    )
                    shams_b = draw_spatially_structured_unique_shams(
                        cv, s_src_0, s_dst_0, comp_mask, prop_0, ra, mba_res,
                        side_to_drop="dst", target_n_ov0=int(foc_eb["lag_coverage"]["n_joint_at_0"]),
                        target_lag_med=float(foc_eb["lag_coverage"]["median_lag_n"]),
                        target_excl_dropped_mask=mba_res & (~pb_eb), n_shams=4, seed=paired_seed + 202,
                    )

                    def _score_shams(sh_l: list[dict[str, Any]], side_d: str) -> list[dict[str, Any]]:
                        out_s: list[dict[str, Any]] = []
                        hashes_seen: list[str] = []
                        for sh in sh_l:
                            if (not sh["match_feasible"]) or sh["mask"] is None:
                                out_s.append({k: v for k, v in sh.items() if k != "mask"})
                                continue
                            hashes_seen.append(str(sh["mask_sha256"]))
                            ev_sh = _eval_focus(f"sham_{side_d}_{sh['sham_idx']}", sh["mask"] if side_d == "src" else ra, mba_res if side_d == "src" else sh["mask"])
                            out_s.append({
                                "sham_idx": sh["sham_idx"], "match_feasible": True, "mask_sha256": sh["mask_sha256"],
                                "n_ov0": sh["n_ov0"], "median_lag_n": sh["median_lag_n"],
                                "dropout_structure": sh.get("dropout_structure"),
                                "refiltered": ev_sh["refiltered"], "mask_only": ev_sh["mask_only"],
                            })
                        assert len(set(hashes_seen)) == len(hashes_seen)
                        return out_s

                    paired_controls = {
                        "paired_surrogate_seed": paired_seed,
                        "exclude_a": foc_ea, "exclude_b": foc_eb,
                        "unique_spatial_shams_a": _score_shams(shams_a, "src"),
                        "unique_spatial_shams_b": _score_shams(shams_b, "dst"),
                    }

                records_50.append({
                    "component_id": comp_id, "band_id": band_id, "side": side, "neighbor_track_id": nb_tid,
                    "paired_surrogate_seed": paired_seed, "entropy_tuple": rngs_side["entropy_tuple"],
                    "is_focus_paired_side": bool(is_focus),
                    "zero_step_audit_unified_d0": za,
                    "legacy_original": leg_orig, "legacy_exclude_a": leg_ea, "legacy_exclude_b": leg_eb,
                    "original_arms": {
                        "exp106_a4_affine": _pack_realct_arm(ev_orig["arms"]["exp106_a4_affine"]),
                        "exp107_m3_legacy_comparator": _pack_realct_arm(m3_leg),
                        "exp108_a4_excl_both": _pack_realct_arm(ev_orig["arms"]["exp108_a4_excl_both"]),
                        "exp108_a4_unified_op_null": _pack_realct_arm(ev_orig["arms"]["exp108_a4_unified_op_null"]),
                        "exp108_m2_cond_null": _pack_realct_arm(ev_orig["arms"]["exp108_m2_cond_null"]),
                        "exp108_m3_profile_shadow": _pack_realct_arm(m3_orig_arm),
                        "exp108_m3_with_m2_veto": _pack_realct_arm(ev_orig["arms"]["exp108_m3_with_m2_veto"]),
                    },
                    "focus_paired_controls": paired_controls,
                })

            if (ci + 1) % 12 == 0 or (ci + 1) == len(selected_props):
                print(f"[r10.8] Block R {band_id} progress: {ci + 1}/36 ({time.perf_counter() - t0:.1f}s)", flush=True)

        del vp, ct_vol, obs_vol, wrap_cache, wrap_mid4_trees
        gc.collect()

    assert len(records_50) == 50 and max_corr_diff < 1e-6
    assert tot_gt1_a == 0 and tot_gt1_b == 0 and max_zero_step_a == 0.0 and max_zero_step_b == 0.0

    arm_totals = {
        m: dict(Counter(r["original_arms"][m]["verdict"] for r in records_50))
        for m in ("exp106_a4_affine", "exp107_m3_legacy_comparator", "exp108_a4_excl_both", "exp108_a4_unified_op_null", "exp108_m2_cond_null", "exp108_m3_profile_shadow", "exp108_m3_with_m2_veto")
    }
    by_k = {(r["component_id"], r["side"]): r for r in records_50}
    focus_sum = {}
    for cid, sd in FOCUS_EXPOSED_SIDES:
        rec = by_k[(cid, sd)]
        pc = rec["focus_paired_controls"]
        m3r = rec["original_arms"]["exp108_m3_profile_shadow"]
        focus_sum[f"{cid}_{sd}"] = {
            "n_original_eligible": m3r.get("n_original_eligible"),
            "n_direct_sign_kept": m3r.get("n_direct_sign_kept"),
            "n_final_fitted": m3r.get("n_final_fitted"),
            "lost_from_original_frac": m3r.get("lost_from_original_frac"),
            "m3_verdict": m3r["verdict"], "m3_reason": m3r["reason"],
            "m3_failure_flags": m3r.get("failure_flags", []),
            "unified_op_verdict": rec["original_arms"]["exp108_a4_unified_op_null"]["verdict"],
            "excl_a_m3_mask_only": pc["exclude_a"]["mask_only"]["exp108_m3_profile_shadow"]["verdict"],
            "excl_b_m3_mask_only": pc["exclude_b"]["mask_only"]["exp108_m3_profile_shadow"]["verdict"],
            "zero_step_a_gt1": rec["zero_step_audit_unified_d0"]["A_zero_step"]["n_above_1"],
            "zero_step_b_gt1": rec["zero_step_audit_unified_d0"]["B_zero_step"]["n_above_1"],
        }

    summary = {
        "n_passes": 50,
        "legacy_250_all_exported_and_verified": True,
        "max_corr_diff_vs_ada_check_shared_inputs": round(max_corr_diff, 12),
        "unified_d0_zero_step_max_abs_diff_A": max_zero_step_a,
        "unified_d0_zero_step_max_abs_diff_B": max_zero_step_b,
        "unified_d0_zero_step_gt1_count_A": tot_gt1_a,
        "unified_d0_zero_step_gt1_count_B": tot_gt1_b,
        "original_arm_verdict_counts_50": arm_totals,
        "m3_abstain_reasons_50": dict(Counter(r["original_arms"]["exp108_m3_profile_shadow"]["reason"] for r in records_50 if r["original_arms"]["exp108_m3_profile_shadow"]["verdict"] == "ABSTAIN")),
        "n_realct_m2_veto_conflicts": len(conflicts),
        "focus_b04_sides": focus_sum,
        "governance_notes": {
            "PHerc0800_B04_focus": "W12 cc0034 plus, W09 cc0006 minus, W09 cc0006 plus remain unresolved.",
            "PHerc0813_B02_contradictions": "W07 cc1618 plus and W24 cc1207 minus remain unverified contradictions.",
            "PHerc0813_B02_frozen_v2": "W01 cc0046 and W02 cc0054 keep frozen v2 records intact; registration cannot prove ink or winding identity.",
        },
    }
    return records_50, summary, conflicts


def _render_diagnostics_png(out_path: Path, part1: Mapping[str, Any], part2: Mapping[str, Any], part3: Mapping[str, Any], realct_sum: Mapping[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=160)
    fig.patch.set_facecolor("#F8F9FA")
    fig.suptitle("Round 10.8 — Local Measurement Repairs, Signal-Model Challenge & M3 with M2 veto (0.00 CU)", fontsize=13.5, fontweight="bold", y=0.98)

    # Panel A: Copied-mean / Copy-A / Copy-B & Smooth Broad Mixtures (10.7 vs 10.8)
    ax = axes[0, 0]
    labels_a = ["w0.55\ncopied_mean", "w1.00\ncopied_mean", "w0.55\ncopy_A", "w1.00\nunrel", "w3.00\nunrel", "w2.00\nwrong34", "w3.00\nwrong34", "w0.55\ntrue0", "w0.55\nvalid18", "w1.50\nvalid18"]
    keys_a = ["w0.55|copied_mean", "w1.00|copied_mean", "w0.55|copy_A", "w1.00|unrelated", "w3.00|unrelated", "w2.00|wrong34", "w3.00|wrong34", "w0.55|true0", "w0.55|valid18", "w1.50|valid18"]
    ct = part2["condition_table"]
    x = np.arange(len(keys_a))
    w_bar = 0.27
    v_a4 = [100.0 * ct[k]["exp106_a4_affine"]["support"] / max(ct[k]["exp106_a4_affine"]["n"], 1) for k in keys_a]
    v_m3_leg = [100.0 * ct[k]["exp107_m3_legacy_comparator"]["support"] / max(ct[k]["exp107_m3_legacy_comparator"]["n"], 1) if "exp107_m3_legacy_comparator" in ct[k] else np.nan for k in keys_a]
    v_m3_108 = [100.0 * ct[k]["exp108_m3_profile_shadow"]["support"] / max(ct[k]["exp108_m3_profile_shadow"]["n"], 1) for k in keys_a]
    ax.bar(x - w_bar, v_a4, w_bar, label="A4 Affine", color="#C0392B")
    leg_mask = np.isfinite(v_m3_leg)
    ax.bar(x[leg_mask], np.asarray(v_m3_leg)[leg_mask], w_bar, label="10.7 Legacy M3", color="#D4AC0D")
    ax.bar(x + w_bar, v_m3_108, w_bar, label="10.8 Shadow M3", color="#1E8449")
    ax.axvline(6.5, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_xticks(x); ax.set_xticklabels(labels_a, fontsize=7.0)
    ax.set_ylabel("SUPPORT Rate (%)"); ax.set_ylim(0, 120)
    ax.set_title("A. Common-Signal Challenge vs Positives (Negatives | Positives)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # Panel B: Symmetric Clipping Triplets (10.7 Legacy vs 10.8 Fixed Denominator)
    ax = axes[0, 1]
    clip_cats = ["A->B\nnone", "A->B\nclip_A", "A->B\nclip_B", "B->A\nnone", "B->A\nclip_A", "B->A\nclip_B"]
    xc = np.arange(len(clip_cats))
    leg_c = [
        100.0 * part1["m3_107_legacy_ab_outcomes"]["none"].get("SUPPORT", 0) / 8.0,
        100.0 * part1["m3_107_legacy_ab_outcomes"]["A"].get("SUPPORT", 0) / 8.0,
        100.0 * part1["m3_107_legacy_ab_outcomes"]["B"].get("SUPPORT", 0) / 8.0,
        0.0, 0.0, 0.0,
    ]
    new_c = [
        100.0 * part1["m3_108_outcomes_by_dir_and_clip"][k].get("SUPPORT", 0) / 8.0
        for k in ("A_to_B|none", "A_to_B|A", "A_to_B|B", "B_to_A|none", "B_to_A|A", "B_to_A|B")
    ]
    ax.bar(xc[:3] - 0.18, leg_c[:3], 0.35, label="10.7 Legacy M3 (A->B only)", color="#D4AC0D")
    ax.bar(xc + 0.18, new_c, 0.35, label="10.8 Frozen-Denom M3", color="#1E8449")
    for xi, val in zip(xc, new_c):
        ax.text(xi + 0.18, val + 2.5, f"{val:.0f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(xc); ax.set_xticklabels(clip_cats, fontsize=8.5)
    ax.set_ylabel("SUPPORT Rate (%)"); ax.set_ylim(0, 120)
    ax.set_title("B. Clipping Symmetry (clip_A & clip_B >50% Original Loss)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)

    # Panel C: Unconfounded Continuous Parents (Same-Scene Reversal)
    ax = axes[1, 0]
    g_names = ["separated_dz2p50", "tilted_partial_overlap", "asymmetric_pinch_fold"]
    g_lbls = ["Separated\n(2.50 vx)", "Tilted Partial\nOverlap", "Asym Pinch\n(+/- Fold Signs)"]
    xg = np.arange(len(g_names))
    ret_g, fsup_g = [], []
    for gn in g_names:
        gd = part3["m3_by_overlap_geom"][gn]
        num, den = map(int, gd["correct_supported"].split("/"))
        ret_g.append(100.0 * num / max(den, 1))
        fsup_g.append(float(gd["wrong_supported"] + gd["unrelated_supported"]))
    ax.bar(xg - 0.18, ret_g, 0.35, label="Shadow M3 Retention (%)", color="#2E86C1")
    ax.bar(xg + 0.18, fsup_g, 0.35, label="False Supports (count)", color="#C0392B")
    for xi, rv, fv in zip(xg, ret_g, fsup_g):
        ax.text(xi - 0.18, rv + 2.5, f"{rv:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(xi + 0.18, fv + 2.5, f"{int(fv)}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xg); ax.set_xticklabels(g_lbls, fontsize=9)
    ax.set_ylabel("Rate (%) / Count"); ax.set_ylim(0, 120)
    ax.set_title("C. Unconfounded 4 Parents (Same-Scene Reversal, corr(dir,pitch)=0)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)

    # Panel D: Real-CT 50-Pass Shadow Diagnostic (explicitly labeled M3 with M2 veto!)
    ax = axes[1, 1]
    arms_d = [
        ("exp106_a4_affine", "A4\nAffine"),
        ("exp107_m3_legacy_comparator", "10.7 Leg\nM3"),
        ("exp108_a4_excl_both", "10.8\nExclBoth"),
        ("exp108_a4_unified_op_null", "10.8\nUniOpNull"),
        ("exp108_m2_cond_null", "10.8\nM2"),
        ("exp108_m3_profile_shadow", "10.8\nShadow M3"),
        ("exp108_m3_with_m2_veto", "M3 with\nM2 veto"),
    ]
    xd = np.arange(len(arms_d))
    tot_r = realct_sum["original_arm_verdict_counts_50"]
    sup_d = np.array([tot_r[k].get("SUPPORT", 0) for k, _ in arms_d])
    con_d = np.array([tot_r[k].get("CONTRADICT", 0) for k, _ in arms_d])
    abs_d = np.array([tot_r[k].get("ABSTAIN", 0) for k, _ in arms_d])
    ax.bar(xd, sup_d, 0.58, label="SUPPORT", color="#1E8449")
    ax.bar(xd, con_d, 0.58, bottom=sup_d, label="CONTRADICT", color="#C0392B")
    ax.bar(xd, abs_d, 0.58, bottom=sup_d + con_d, label="ABSTAIN", color="#CBD5E1")
    for xi, sv, cv_n in zip(xd, sup_d, con_d):
        ax.text(xi, 51.3, f"S:{sv}/C:{cv_n}", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xd); ax.set_xticklabels([lbl for _, lbl in arms_d], fontsize=8)
    ax.set_ylabel("Pass Count (50 Exposed Real-CT Passes)"); ax.set_ylim(0, 62)
    ax.set_title("D. Exposed Real-CT 50-Pass Audit (Unified d=0 Ray, 0/N >1 unit)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, ncol=3, loc="upper right"); ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    print("[r10.8] Step 1: Verifying untouched Co-Scientist 10.3/10.6 & depth-commission files...", flush=True)
    c103 = verify_coscientist_10_3_commission_tables(COSCI_10_3_RETURN_DIR, ADA_10_4_CHECK_COMMISSION_JSON)
    c106 = reconcile_coscientist_10_6_return_csvs()
    depth_man = json.loads(ADA_10_7_DEPTH_MANIFEST_JSON.read_text(encoding="utf-8"))
    depth_hashes = {}
    for fn, exp_h in depth_man["handoff_sha256"].items():
        got_h = _sha256(DEPTH_COMMISSION_DIR / fn)
        assert got_h == exp_h, f"Depth commission hash mismatch for {fn}"
        depth_hashes[fn] = got_h

    print("[r10.8] Step 2 (Part 1): Symmetric clipping triplets (both dirs, full-stencil counts)...", flush=True)
    part1 = run_part1_clipping_and_invariance_10_8(n_null=FROZEN_N_NULL_10_8)

    print("[r10.8] Step 3 (Part 2): Full DEPTH_PROFILE_FIXTURES + extended adverse signal challenge...", flush=True)
    part2 = run_part2_full_signal_model_challenge_10_8(n_worlds=8, n_null=FROZEN_N_NULL_10_8)
    print(f"[r10.8]   Stop-gate={part2['stop_gate']['hard_falsifier_stop_gate_passed']} (false_sup={part2['stop_gate']['m3_total_false_supports_all_negatives']}, valid18={part2['stop_gate']['m3_valid18_shifted_retained']}, true0={part2['stop_gate']['m3_true0_retained']})", flush=True)

    print("[r10.8] Step 4 (Part 3): Unconfounded 4-parent panel with same-acquisition reversal...", flush=True)
    part3 = run_part3_unconfounded_continuous_parents_10_8(n_null=FROZEN_N_NULL_10_8)

    print("[r10.8] Step 5 (Part 4): Paired independent-proposal near-boundary & diagnostic truth ladder...", flush=True)
    part4 = run_part4_near_boundary_indep_and_diag_ladder_10_8(n_null=FROZEN_N_NULL_10_8)

    print("[r10.8] Step 6 (Part 5): Real-CT 50-pass unified-ray (d=0), 250/250 export, & M3 mask_only...", flush=True)
    v2_by_id = {r["component_id"]: r for r in json.loads(V2_AUDIT_JSON.read_text(encoding="utf-8"))["rows"]}
    r10_4_rows = json.loads(R10_4_LEDGER_JSON.read_text(encoding="utf-8"))["rows"]
    ada_shared_rows = json.loads(ADA_10_4_SHARED_JSON.read_text(encoding="utf-8"))["rows"]
    real_recs, real_sum, real_conflicts = _run_realct_audit_10_8(v2_by_id, r10_4_rows, ada_shared_rows)

    print("[r10.8] Step 7: Separated single-thread timing/memory & paper-only 384-observation screen...", flush=True)
    timing = measure_fixed_thread_timing_and_memory_v108(n_null=FROZEN_N_NULL_10_8)
    val_design = build_paper_only_validation_design_v108()

    all_rows_csv = [*part1["rows_csv"], *part2["rows"], *part3["rows"], *part4["rows_csv"]]
    all_conflicts = [*part2["conflicts"], *part3["conflicts"], *real_conflicts]
    n_unavail_as_abstain = sum(1 for r in all_rows_csv if str(r["reason"]).startswith("UNAVAILABLE_") and r["verdict"] == "ABSTAIN")
    assert n_unavail_as_abstain == 0, f"Found {n_unavail_as_abstain} UNAVAILABLE arms mistakenly exported as ABSTAIN!"

    # Write CSV
    csv_cols = list(all_rows_csv[0].keys())
    with (OUT_DIR / "round10_8_dev_and_falsifier_rows.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        w.writerows(all_rows_csv)

    # Write JSONs
    wall_s = round(time.perf_counter() - t_start, 2)
    proj_head = _git_head(REPO_ROOT)
    villa_head = _git_head(REPO_ROOT / "external/villa")
    summary_payload = sanitize_json_strict({
        "schema_version": "round10_8_registration_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "fresh_validation_sources_spent": 0,
        "reserved_validation_root_1070000_unused": True,
        "wall_s": wall_s,
        "runner_parent_peak_rss_mb": round(_peak_rss_mb(), 2),
        "project_head": proj_head, "villa_head": villa_head,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "rust_status": vesuvius_fast_status(),
        "frozen_round10_8_config": FROZEN_ROUND10_8_CONFIG,
        "coscientist_10_3_verified": True, "coscientist_10_6_reconciled": True,
        "depth_commission_files_verified": True,
        "n_unavailable_exported_as_abstain": n_unavail_as_abstain,
        "total_m2_veto_conflicts_logged": len(all_conflicts),
        "m2_veto_conflict_ledger": all_conflicts,
        "part1_clipping_symmetry": {k: v for k, v in part1.items() if k not in ("rows_csv",)},
        "part2_signal_model_challenge": {k: v for k, v in part2.items() if k not in ("rows", "conflicts")},
        "part3_unconfounded_continuous_parents": {k: v for k, v in part3.items() if k not in ("rows", "conflicts")},
        "realct_summary": real_sum,
        "fixed_thread_separated_profile": timing,
    })
    (OUT_DIR / "round10_8_registration_summary.json").write_text(json.dumps(summary_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    (OUT_DIR / "round10_8_boundary_and_ladder_audit.json").write_text(
        json.dumps(sanitize_json_strict({k: v for k, v in part4.items() if k != "rows_csv"}), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (OUT_DIR / "round10_8_realct_shadow_and_paired_controls.json").write_text(
        json.dumps(sanitize_json_strict({"partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY", "summary": real_sum, "records_50": real_recs}), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (OUT_DIR / "round10_8_proposed_validation_design.json").write_text(
        json.dumps(sanitize_json_strict(val_design), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    _render_diagnostics_png(OUT_DIR / "round10_8_registration_diagnostics.png", part1, part2, part3, real_sum)

    # Concise Markdown Report (explicitly labeled "M3 with M2 veto"!)
    sg = part2["stop_gate"]
    ct = part2["condition_table"]
    md_lines = [
        "# Round 10.8 — Local Measurement Repairs & Full-Profile Common-Signal Diagnostics (`0.00 CU`)",
        "",
        f"- **Generated (UTC):** `{summary_payload['generated_utc']}`",
        "- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU spent:** `0.00 CU` · **Fresh validation sources spent:** `0`",
        "- **Reserved validation root `1070000`:** strictly untouched/unspent (`EXPERIMENT_NAMESPACE_ROOT_10_8 = 1068000`).",
        f"- **Git locks:** `project_head = {proj_head}`, `villa_head = {villa_head}`",
        "- **Governance holds preserved:** Validation freeze (`24` parents), method promotion, sheet/ink attribution (`PHerc0800_B04` `W12 cc0034 plus`, `W09 cc0006 minus`, `W09 cc0006 plus` unresolved; `PHerc0813_B02` `W07 cc1618 plus` and `W24 cc1207 minus` unverified contradictions; `W01 cc0046` and `W02 cc0054` frozen `v2` intact), LOBO (descriptive only), one-use evaluation, neural weights, production thresholds, and paid Wave 11 remain **ON HOLD**.",
        "",
        "## 1. Hard Stop-Gate & Full Common-Signal Challenge (`Section 5.2`)",
        f"- **Hard Stop-Gate Passed:** `{sg['hard_falsifier_stop_gate_passed']}` (`false_supports_all_negatives = {sg['m3_total_false_supports_all_negatives']}`, `false_contradictions = {sg['m3_false_contradictions']}`, `over_50pct_loss_decisions = {sg['m3_decisions_with_over_50pct_original_loss']}`, `true0_retained = {sg['m3_true0_retained']}`, `valid18_shifted_retained = {sg['m3_valid18_shifted_retained']}`, `missing_expected_conditions = {sg['missing_expected_conditions']}`).",
        "",
        "| Condition | A4 Affine Sup | 10.7 Legacy M3 Sup | **10.8 Shadow M3 (S/C/A)** | **M3 with M2 veto Sup** |",
        "|---|---:|---:|---:|---:|",
    ]
    for ck in sorted(ct):
        c_d = ct[ck]
        a4s = f"{c_d['exp106_a4_affine']['support']}/{c_d['exp106_a4_affine']['n']}"
        l7s = f"{c_d['exp107_m3_legacy_comparator']['support']}/{c_d['exp107_m3_legacy_comparator']['n']}" if "exp107_m3_legacy_comparator" in c_d else "UNAVAILABLE"
        m3d = c_d["exp108_m3_profile_shadow"]
        mvd = c_d["exp108_m3_with_m2_veto"]
        md_lines.append(f"| `{ck}` | {a4s} | {l7s} | {m3d['support']}/{m3d['contradict']}/{m3d['abstain']} (n={m3d['n']}) | {mvd['support']}/{mvd['n']} |")

    md_lines.extend([
        "",
        "## 2. Clipping Symmetry & Frozen Original Denominator (`Repair A`)",
        f"- `10.7` legacy `M3` (`A_to_B` replay): `{part1['m3_107_legacy_ab_outcomes']}`",
        f"- `10.8` frozen-denominator `M3` (both directions, full-stencil `170/384` & `126/332`): `{part1['m3_108_outcomes_by_dir_and_clip']}`",
        f"- Symmetric `clip_A`/`clip_B` abstention in both directions: **`{part1['both_directions_clip_symmetric_abstain']}`** · Uncut identity retained: **`{part1['uncut_identity_retained_total']}/16`**",
        "",
        "## 3. Unconfounded Continuous Parents (`4` Sources, Same-Scene Reversal)",
        f"- `corr(direction, pitch) = {part3['corr_direction_pitch']}` · `same_acquisition_reversal = {part3['same_acquisition_reversal']}`",
    ])
    for og, gd in part3["m3_by_overlap_geom"].items():
        md_lines.append(f"- `{og}`: correct supported = `{gd['correct_supported']}`, wrong contradicted = `{gd['wrong_contradicted']}`, wrong supported = `{gd['wrong_supported']}`, unrelated supported = `{gd['unrelated_supported']}`.")

    md_lines.extend([
        "",
        "## 4. Exposed Real-CT 50-Pass Audit (Unified `d=0` Ray, Direct Sign, `250/250` Exported, & `M3` `mask_only`)",
        f"- Zero-step diff on ALL 50 passes: `A max_abs_diff = {real_sum['unified_d0_zero_step_max_abs_diff_A']}` (`{real_sum['unified_d0_zero_step_gt1_count_A']}` px > 1 unit), `B max_abs_diff = {real_sum['unified_d0_zero_step_max_abs_diff_B']}` (`{real_sum['unified_d0_zero_step_gt1_count_B']}` px > 1 unit).",
        f"- All `250/250` historical legacy comparisons exported (`max_corr_diff = {real_sum['max_corr_diff_vs_ada_check_shared_inputs']}`).",
        f"- `exp108_m3_profile_shadow`: `{real_sum['original_arm_verdict_counts_50']['exp108_m3_profile_shadow']}` · `M3 with M2 veto`: `{real_sum['original_arm_verdict_counts_50']['exp108_m3_with_m2_veto']}`",
        f"- `exp108_m3_profile_shadow` abstention reasons: `{real_sum['m3_abstain_reasons_50']}`",
        "",
        "## 5. Fixed-Thread Separated Timing & Paper-Only `384`-Observation Screen",
        "| Radius (µm) | Method | Wall Time (ms, No tracemalloc) | Peak tracemalloc (MiB) | Fresh OS Peak RSS (MiB) | Verdict |",
        "|---:|---|---:|---:|---:|---|",
    ])
    for tr in timing["rows"]:
        md_lines.append(f"| {tr['target_radius_um']:.0f} | `{tr['method']}` | {tr['wall_ms_no_tracemalloc']:.1f} | {tr['tracemalloc_peak_mb']:.2f} | {tr['fresh_subprocess_peak_rss_mb']:.1f} | `{tr['verdict']}` |")
    md_lines.extend([
        "",
        "- Paper-only `384`-observation screen (`24` parents × `8` physical cells × `2` directions on the same volume) saved to `round10_8_proposed_validation_design.json` with root `1070000` unspent.",
        f"- Total `M3 with M2 veto` conflicts logged: `{len(all_conflicts)}` · `UNAVAILABLE` exported as `ABSTAIN`: `{n_unavail_as_abstain}`.",
    ])
    (OUT_DIR / "ROUND10_8_REGISTRATION_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Manifest with complete per-case seed provenance summary & all digests
    src_files = [
        "src/vesuvius_lab/round10_8_registration.py",
        "src/vesuvius_lab/round10_7_registration.py",
        "src/vesuvius_lab/round10_6_registration.py",
        "src/vesuvius_lab/round10_5_registration.py",
        "src/vesuvius_lab/round10_4_registration.py",
        "src/vesuvius_lab/round10_3_registration.py",
        "src/vesuvius_lab/round10_1_b1_b2.py",
        "src/vesuvius_lab/round10_integration.py",
        "src/vesuvius_lab/turn10a_operators.py",
        "scripts/run_round10_8_registration_isolated.py",
        "tests/test_round10_8_depth_and_measurement_repairs.py",
    ]
    out_names = (
        "ROUND10_8_REGISTRATION_REPORT.md",
        "round10_8_registration_summary.json",
        "round10_8_dev_and_falsifier_rows.csv",
        "round10_8_boundary_and_ladder_audit.json",
        "round10_8_realct_shadow_and_paired_controls.json",
        "round10_8_proposed_validation_design.json",
        "round10_8_registration_diagnostics.png",
    )
    seed_roots_by_block = {
        bl: dict(Counter(json.loads(r["entropy_tuple"])[0] for r in all_rows_csv if r["block"] == bl))
        for bl in sorted({r["block"] for r in all_rows_csv})
    }
    manifest = sanitize_json_strict({
        "schema_version": "round10_8_manifest_v1",
        "generated_utc": summary_payload["generated_utc"],
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "fresh_validation_sources_spent": 0,
        "reserved_validation_root_1070000_unused": True,
        "experiment_namespace_root_10_8": EXPERIMENT_NAMESPACE_ROOT_10_8,
        "case_seed_provenance_summary": seed_roots_by_block,
        "project_head": proj_head, "villa_head": villa_head,
        "command": "$env:HF_HUB_OFFLINE='1'; $env:PYTHONIOENCODING='utf-8'; .venv\\Scripts\\python.exe -B -W error::RuntimeWarning scripts/run_round10_8_registration_isolated.py",
        "source_sha256": {rel: _sha256(REPO_ROOT / rel) for rel in src_files},
        "coscientist_10_3_return_sha256": c103["return_file_sha256"],
        "coscientist_10_6_return_sha256": c106["return_file_sha256"],
        "depth_commission_sha256": depth_hashes,
        "output_sha256": {fn: _sha256(OUT_DIR / fn) for fn in out_names},
    })
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Mirror 8/8 byte-for-byte to scratch/ada_round10_8_registration_pack/
    for fn in (*out_names, "manifest.json"):
        shutil.copy2(OUT_DIR / fn, PACK_DIR / fn)
        assert _sha256(OUT_DIR / fn) == _sha256(PACK_DIR / fn)

    assert_round10_8_dir_coordinate_free(OUT_DIR)
    assert_round10_8_dir_coordinate_free(PACK_DIR)
    print(f"[r10.8] COMPLETE in {wall_s:.1f}s (parent peak RSS {_peak_rss_mb():.1f} MiB). Stop-gate={sg['hard_falsifier_stop_gate_passed']}. Mirrored to {PACK_DIR}", flush=True)


if __name__ == "__main__":
    main()
