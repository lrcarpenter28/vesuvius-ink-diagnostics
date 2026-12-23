"""Round 10.6 Isolated Development-Only Runner (`0.00 CU`).

Executes Weaver's Round 10.6 repair work order & development-only diagnostic matrix
from `reports/round10_5_ada_review/ADA_ROUND10_5_REVIEW.md` while Co-Scientist runs
in parallel on `ADA_SHARED_INPUT_PROMPT.txt`.

Strict governance:
- Partition: `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` (ZERO fresh validation sources spent!).
- Outputs written ONLY to `reports/round10_6_registration/` and mirrored byte-for-byte
  to `scratch/ada_round10_6_registration_pack/`.
- Emits the UNSCORED proposed continuous-parent source-level validation design
  (`round10_6_proposed_validation_design.json`) for Ada to freeze before scoring new sources.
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
from typing import Any, Mapping, Sequence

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
    adapt_weaver_pair_to_verifier_inputs,
    load_coscientist_verifier_readonly,
    verify_coscientist_10_3_commission_tables,
)
from vesuvius_lab.round10_6_registration import (  # noqa: E402
    EXP_NS_REALCT_SENSITIVITY,
    FROZEN_ROUND10_6_CONFIG,
    ROUND10_6_ARMS_ORDER,
    _drop_shared_reserve_voxels,
    _evaluate_core_arms_v106_on_surface,
    build_proposed_source_level_validation_design,
    draw_matched_joint_support_shams,
    evaluate_all_round10_6_arms,
    evaluate_surface_with_fixed_filtered_fields,
    measure_end_to_end_full_operator_and_fresh_rss,
    run_continuous_parent_dev_controls_v106,
    run_flat_counterexample_matrix_v106,
    run_immutable_scene_causal_factorial_v106,
    spawn_role_rngs,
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
R10_5_MANIFEST_JSON = REPO_ROOT / "reports/round10_5_registration/manifest.json"
ADA_10_4_SHARED_JSON = REPO_ROOT / "reports/round10_4_ada_review/check_shared_inputs.json"
ADA_10_5_AUDIT_JSON = REPO_ROOT / "reports/round10_5_ada_review/audit_manifest.json"

OUT_DIR = REPO_ROOT / "reports/round10_6_registration"
PACK_DIR = REPO_ROOT / "scratch/ada_round10_6_registration_pack"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mask_sha256(mask: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(mask, dtype=np.uint8))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def _sanitize_for_strict_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    return obj


def assert_round10_6_dir_coordinate_free(target_dir: Path) -> None:
    """Enforce zero scroll-coordinate or S3 URI disclosure across all Round 10.6 outputs."""
    text_names = (
        "ROUND10_6_REGISTRATION_REPORT.md",
        "round10_6_dev_matrix_rows.csv",
    )
    json_names = (
        "round10_6_registration_summary.json",
        "round10_6_realct_50_paired_audit.json",
        "round10_6_proposed_validation_design.json",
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


def _pack_arm_telemetry(arm_d: Mapping[str, Any]) -> dict[str, Any]:
    out = {
        "verdict": arm_d["verdict"],
        "reason": arm_d["reason"],
        "voter_count_at_proposal": arm_d.get("voter_count_at_proposal"),
        "corr_at_proposal": arm_d.get("corr_at_proposal"),
        "corr_peak": arm_d.get("corr_peak"),
        "error_estimate_um": arm_d.get("error_estimate_um"),
        "error_ci_low_um": arm_d.get("error_ci_low_um"),
        "error_ci_high_um": arm_d.get("error_ci_high_um"),
        "peak_censored": bool(arm_d.get("peak_censored", False)),
        "p_phase_marginal_diag": arm_d.get("p_phase_marginal_diag"),
        "p_shared_op_null": arm_d.get("p_shared_op_null"),
        "op_null_t_joint_q95": arm_d.get("op_null_t_joint_q95"),
        "surrogate_seed": arm_d.get("surrogate_seed"),
    }
    if "a3_interval_um" in arm_d:
        out["a3_interval_um"] = arm_d["a3_interval_um"]
        out["a4_interval_um"] = arm_d["a4_interval_um"]
    if "excl_a_voters" in arm_d:
        out["excl_a_voters"] = arm_d["excl_a_voters"]
        out["excl_b_voters"] = arm_d["excl_b_voters"]
        out["excl_a_verdict"] = arm_d["excl_a_verdict"]
        out["excl_b_verdict"] = arm_d["excl_b_verdict"]
    return out


def _run_realct_50_pass_paired_audit(
    v2_by_id: Mapping[str, Any],
    r10_4_rows: Sequence[Mapping[str, Any]],
    ada_shared_rows: Sequence[Mapping[str, Any]],
) -> Tuple[list[dict[str, Any]], dict[str, Any]]:
    """Block D: Real-CT 50-pass paired audit fixing R 441/476/503/509/513, T 1308 vs M 1700, & matched-support shams."""
    cv = load_coscientist_verifier_readonly()
    r10_4_by_key = {(r["component_id"], r["side"]): r for r in r10_4_rows}
    ada_sh_by_key = {(r["component_id"], r["side"]): r for r in ada_shared_rows}
    records_50: list[dict[str, Any]] = []
    max_corr_diff_vs_ada = 0.0
    t0 = time.perf_counter()

    for spec in pilot_mod.BAND_SPECS:
        band_id = str(spec["band_id"])
        voxel_um = float(spec["voxel_um"])
        rad_d = compute_exact_finite_reserve_radii_px(voxel_um, use_dog_context=True)
        archive_npz = REPLAY_DIR / str(spec["archive_npz"])
        exact_dir = REPLAY_DIR / str(spec["exact_shards"])
        print(f"[r10.6] Block D real-CT paired audit: {band_id}...", flush=True)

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

                # ONE paired surrogate seed per (component_id, side) shared across ALL interventions!
                pass_idx = len(records_50)
                rngs_side = spawn_role_rngs(EXP_NS_REALCT_SENSITIVITY, source_id=pass_idx, cell_id=0)
                paired_seed = int(rngs_side["surrogate_seed_int"])

                # Adapt original full pair
                ad_orig = adapt_weaver_pair_to_verifier_inputs(
                    surf_a, surf_b, proj_ab, ia, ra, proj_orig, mba_res, comp_mask, s_ab, pair_shape
                )
                s_src_orig = ad_orig["surface_src"]
                s_dst_orig = ad_orig["surface_dst"]
                prop_orig = ad_orig["proposal"]

                # Run full Round 10.6 arms on original (only run expensive 3D op_null on <=2.5M voxel boxes or 29 surrogates)
                ev_orig = evaluate_all_round10_6_arms(
                    s_src_orig, s_dst_orig, comp_mask, prop_orig,
                    surrogate_seed=paired_seed, src_buffered_mask=ra, dst_buffered_mask=mba_res,
                    run_excl_both=True, run_operator_null=True, run_legacy_control=False,
                    op_null_n_surrogates=29,
                )
                full_surf = ev_orig["dog_surf"]
                f0_src, f0_dst = full_surf["field_src"], full_surf["field_dst"]

                # Helper evaluating ONE intervention (both legacy T1308 and strict M1700 exp106 + exact mask_only!)
                ad0_w, ak0_w = compute_mask_normalized_dog_2d(ia, ra, voxel_um)
                bd0_w, bk0_w = compute_mask_normalized_dog_2d(proj_orig, mba_res, voxel_um)
                ada_rec = ada_sh_by_key[(comp_id, side)]

                def _eval_iv(iv_name: str, sa_m: np.ndarray, sb_m: np.ndarray, *, check_ada_key: Optional[str] = None) -> dict[str, Any]:
                    p_iv, ok_iv = _bilinear_interp_strict_2d(ib, sb_m, proj_ab["ub0_map"], proj_ab["vb0_map"])
                    pb_iv = ok_iv & p_ok & np.isfinite(p_iv)
                    ad_iv, ak_iv = compute_mask_normalized_dog_2d(ia, sa_m, voxel_um)
                    bd_iv, bk_iv = compute_mask_normalized_dog_2d(p_iv, pb_iv, voxel_um)

                    # Legacy T 1308 (`mb_warp >= 0.99`)
                    chk_v2 = evaluate_target_local_consistency_check_v2(ad_iv, ak_iv, bd_iv, bk_iv, comp_mask, s_ab, voxel_um, refine_subpixel=True)
                    z_v2, n_v2, _ = op10a._evaluate_shifted_zncc(
                        np.where(ak_iv, ad_iv, 0.0), ak_iv & comp_mask, np.where(bk_iv, bd_iv, 0.0), bk_iv,
                        float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64,
                    )
                    chk_v2_mo = evaluate_target_local_consistency_check_v2(ad0_w, ak_iv, bd0_w, bk_iv, comp_mask, s_ab, voxel_um, refine_subpixel=True)
                    z_v2_mo, n_v2_mo, _ = op10a._evaluate_shifted_zncc(
                        np.where(ak_iv, ad0_w, 0.0), ak_iv & comp_mask, np.where(bk_iv, bd0_w, 0.0), bk_iv,
                        float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64,
                    )
                    nonlocal max_corr_diff_vs_ada
                    if check_ada_key is not None:
                        exp_a = ada_rec[check_ada_key]
                        assert int(n_v2) == int(exp_a["n_joint"]) and chk_v2["outcome"] == exp_a["outcome"]
                        if z_v2 is not None and exp_a["corr"] is not None:
                            max_corr_diff_vs_ada = max(max_corr_diff_vs_ada, abs(float(z_v2) - float(exp_a["corr"])))
                        mk_ada = f"mask_only_{check_ada_key}"
                        if mk_ada in ada_rec:
                            exp_m = ada_rec[mk_ada]
                            assert int(n_v2_mo) == int(exp_m["n_joint"]) and chk_v2_mo["outcome"] == exp_m["outcome"]

                    # Strict M 1700 (`w > 1e-12`) refiltered AND exact mask_only (paired surrogate seed!)
                    ad_sub = adapt_weaver_pair_to_verifier_inputs(
                        surf_a, surf_b, proj_ab, ia, sa_m, p_iv, pb_iv, comp_mask, s_ab, pair_shape
                    )
                    surf_refilt = _evaluate_buffered_zncc_surface_harmonized(
                        cv, ad_sub["surface_src"], ad_sub["surface_dst"], comp_mask, ad_sub["proposal"],
                        use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
                        src_filter_mask=sa_m, dst_filter_mask=pb_iv,
                    )
                    gm_iv = {
                        "n_shared_reserve_voxels": 0 if iv_name in ("exclude_a", "exclude_b") else int(common_ids.size),
                        "white_noise_operator_second_moment_ratio": None,
                    }
                    core_refilt = _evaluate_core_arms_v106_on_surface(
                        cv, ad_sub["surface_src"], ad_sub["surface_dst"], comp_mask, ad_sub["proposal"], surf_refilt,
                        surrogate_seed=paired_seed, geom_metrics=gm_iv, op_null_pack=None,
                    )
                    # Exact mask-only experimental evaluation (asserting identical lag voter grid!)
                    surf_mo = evaluate_surface_with_fixed_filtered_fields(
                        cv, ad_sub["surface_src"], ad_sub["surface_dst"], comp_mask, ad_sub["proposal"],
                        f0_src, f0_dst, surf_refilt["valid_src"], surf_refilt["valid_dst"],
                        refiltered_surf_for_assert=surf_refilt,
                    )
                    core_mo = _evaluate_core_arms_v106_on_surface(
                        cv, ad_sub["surface_src"], ad_sub["surface_dst"], comp_mask, ad_sub["proposal"], surf_mo,
                        surrogate_seed=paired_seed, geom_metrics=gm_iv, op_null_pack=None,
                    )

                    return {
                        "mask_src_px": int(np.count_nonzero(sa_m)),
                        "mask_dst_proj_px": int(np.count_nonzero(pb_iv)),
                        "mask_src_sha16": _mask_sha256(sa_m),
                        "mask_dst_sha16": _mask_sha256(pb_iv),
                        "legacy_t1308_refiltered": {
                            "voters_t1308": int(n_v2),
                            "corr": None if z_v2 is None else round(float(z_v2), 6),
                            "outcome": chk_v2["outcome"],
                        },
                        "legacy_t1308_mask_only": {
                            "voters_t1308": int(n_v2_mo),
                            "corr": None if z_v2_mo is None else round(float(z_v2_mo), 6),
                            "outcome": chk_v2_mo["outcome"],
                        },
                        "strict_m1700_lag_coverage": _lag_summary_from_surf(surf_refilt),
                        "strict_m1700_refiltered": {k: _pack_arm_telemetry(core_refilt[k]) for k in ("exp106_c3b_buffered_quad", "exp106_a3_rigid", "exp106_a4_affine", "exp106_a3_a4_conjunction")},
                        "strict_m1700_mask_only": {k: _pack_arm_telemetry(core_mo[k]) for k in ("exp106_c3b_buffered_quad", "exp106_a3_rigid", "exp106_a4_affine", "exp106_a3_a4_conjunction")},
                        "_surf_refilt": surf_refilt,
                        "_pb_iv": pb_iv,
                    }

                iv_orig = {
                    "mask_src_px": int(np.count_nonzero(ra)),
                    "mask_dst_proj_px": int(np.count_nonzero(mba_res)),
                    "mask_src_sha16": _mask_sha256(ra),
                    "mask_dst_sha16": _mask_sha256(mba_res),
                    "legacy_t1308_refiltered": {
                        "voters_t1308": int(ada_rec["original"]["n_joint"]),
                        "corr": None if ada_rec["original"]["corr"] is None else round(float(ada_rec["original"]["corr"]), 6),
                        "outcome": ada_rec["original"]["outcome"],
                    },
                    "strict_m1700_lag_coverage": _lag_summary_from_surf(full_surf),
                    "strict_m1700_refiltered": {
                        k: _pack_arm_telemetry(ev_orig["arms"][k])
                        for k in ("exp106_c3b_buffered_quad", "exp106_a3_rigid", "exp106_a4_affine", "exp106_a3_a4_conjunction", "exp106_a4_excl_both", "exp106_a4_operator_null")
                    },
                }
                iv_ea = _eval_iv("exclude_a", aa, rb, check_ada_key="exclude_a")
                iv_eb = _eval_iv("exclude_b", ra, bb, check_ada_key="exclude_b")

                # Draw postfilter-joint-support & lag-matched shams (K=4 on original agreements & key B04 focus sides; K=2 otherwise)
                is_focus = (
                    ada_rec["original"]["outcome"] == "agreement"
                    or ev_orig["arms"]["exp106_a4_affine"]["verdict"] == "SUPPORT"
                    or comp_id in ("PHerc0800_B04_w09_cc0006", "PHerc0800_B04_w12_cc0034")
                )
                n_sh_draw = int(FROZEN_ROUND10_6_CONFIG["realct_matched_shams_per_exclusion"]) if is_focus else 1
                shams_a_raw = draw_matched_joint_support_shams(
                    cv, s_src_orig, s_dst_orig, comp_mask, prop_orig, ra, mba_res,
                    side_to_drop="src",
                    target_n_ov0=int(iv_ea["strict_m1700_lag_coverage"]["n_joint_at_0"]),
                    target_lag_med=float(iv_ea["strict_m1700_lag_coverage"]["median_lag_n"]),
                    target_excl_dropped_mask=ra & (~aa),
                    n_shams=n_sh_draw, seed=paired_seed + 101,
                )
                shams_b_raw = draw_matched_joint_support_shams(
                    cv, s_src_orig, s_dst_orig, comp_mask, prop_orig, ra, mba_res,
                    side_to_drop="dst",
                    target_n_ov0=int(iv_eb["strict_m1700_lag_coverage"]["n_joint_at_0"]),
                    target_lag_med=float(iv_eb["strict_m1700_lag_coverage"]["median_lag_n"]),
                    target_excl_dropped_mask=mba_res & (~iv_eb["_pb_iv"]),
                    n_shams=n_sh_draw, seed=paired_seed + 202,
                )

                def _score_shams(sham_list: list[dict[str, Any]], side_dropped: str) -> list[dict[str, Any]]:
                    scored: list[dict[str, Any]] = []
                    for sh in sham_list:
                        if (not sh["match_feasible"]) or sh["mask"] is None:
                            scored.append({
                                "sham_idx": sh["sham_idx"],
                                "match_feasible": False,
                                "infeasibility_reason": sh["infeasibility_reason"],
                                "n_ov0": sh["n_ov0"],
                                "median_lag_n": sh["median_lag_n"],
                            })
                            continue
                        m_sh = sh["mask"]
                        s_a_use = m_sh if side_dropped == "src" else ra
                        p_b_use = mba_res if side_dropped == "src" else m_sh
                        # Evaluate legacy T1308 + strict M1700 refiltered & mask_only using the EXACT paired_seed!
                        ad_s, ak_s = compute_mask_normalized_dog_2d(ia, s_a_use, voxel_um)
                        bd_s, bk_s = compute_mask_normalized_dog_2d(proj_orig, p_b_use, voxel_um)
                        chk_s = evaluate_target_local_consistency_check_v2(ad_s, ak_s, bd_s, bk_s, comp_mask, s_ab, voxel_um, refine_subpixel=True)
                        z_s, n_s, _ = op10a._evaluate_shifted_zncc(
                            np.where(ak_s, ad_s, 0.0), ak_s & comp_mask, np.where(bk_s, bd_s, 0.0), bk_s,
                            float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64,
                        )
                        surf_sh = _evaluate_buffered_zncc_surface_harmonized(
                            cv, s_src_orig, s_dst_orig, comp_mask, prop_orig,
                            use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
                            src_filter_mask=s_a_use, dst_filter_mask=p_b_use,
                        )
                        core_sh = _evaluate_core_arms_v106_on_surface(
                            cv, s_src_orig, s_dst_orig, comp_mask, prop_orig, surf_sh,
                            surrogate_seed=paired_seed, geom_metrics=ev_orig["geometry_footprint_metrics"], op_null_pack=None,
                        )
                        surf_sh_mo = evaluate_surface_with_fixed_filtered_fields(
                            cv, s_src_orig, s_dst_orig, comp_mask, prop_orig,
                            f0_src, f0_dst, surf_sh["valid_src"], surf_sh["valid_dst"], refiltered_surf_for_assert=surf_sh,
                        )
                        core_sh_mo = _evaluate_core_arms_v106_on_surface(
                            cv, s_src_orig, s_dst_orig, comp_mask, prop_orig, surf_sh_mo,
                            surrogate_seed=paired_seed, geom_metrics=ev_orig["geometry_footprint_metrics"], op_null_pack=None,
                        )
                        scored.append({
                            "sham_idx": sh["sham_idx"],
                            "match_feasible": True,
                            "infeasibility_reason": None,
                            "n_ov0": int(surf_sh.get("n_ov0", 0)),
                            "n_ov0_diff": sh.get("n_ov0_diff"),
                            "median_lag_n": _lag_summary_from_surf(surf_sh)["median_lag_n"],
                            "lag_med_diff": sh.get("lag_med_diff"),
                            "legacy_t1308_outcome": chk_s["outcome"],
                            "legacy_t1308_voters": int(n_s),
                            "legacy_t1308_corr": None if z_s is None else round(float(z_s), 6),
                            "strict_m1700_refiltered": {k: _pack_arm_telemetry(core_sh[k]) for k in ("exp106_a3_rigid", "exp106_a4_affine", "exp106_a3_a4_conjunction")},
                            "strict_m1700_mask_only": {k: _pack_arm_telemetry(core_sh_mo[k]) for k in ("exp106_a3_rigid", "exp106_a4_affine", "exp106_a3_a4_conjunction")},
                        })
                    return scored

                iv_ea.pop("_surf_refilt", None)
                iv_ea.pop("_pb_iv", None)
                iv_eb.pop("_surf_refilt", None)
                iv_eb.pop("_pb_iv", None)

                records_50.append({
                    "component_id": comp_id,
                    "band_id": band_id,
                    "side": side,
                    "neighbor_track_id": nb_tid,
                    "component_px": int(np.count_nonzero(comp_mask)),
                    "paired_surrogate_seed": paired_seed,
                    "entropy_tuple": rngs_side["entropy_tuple"],
                    "geometry_footprint_metrics": ev_orig["geometry_footprint_metrics"],
                    "original": iv_orig,
                    "exclude_a": iv_ea,
                    "exclude_b": iv_eb,
                    "matched_joint_support_shams_a": _score_shams(shams_a_raw, "src"),
                    "matched_joint_support_shams_b": _score_shams(shams_b_raw, "dst"),
                })

            if (ci + 1) % 12 == 0 or (ci + 1) == len(selected_props):
                print(f"[r10.6] Block D {band_id} progress: {ci + 1}/36 ({time.perf_counter() - t0:.1f}s)", flush=True)

        del vp, ct_vol, obs_vol, wrap_cache, wrap_mid4_trees
        gc.collect()

    assert len(records_50) == 50, f"Expected 50 passes, got {len(records_50)}"
    assert max_corr_diff_vs_ada < 1e-6

    # Aggregate summary by band
    summary_bands: dict[str, Any] = {}
    for bid in ("PHerc0800_B04", "PHerc0813_B02"):
        sub = [r for r in records_50 if r["band_id"] == bid]
        orig_agr = [r for r in sub if r["original"]["legacy_t1308_refiltered"]["outcome"] == "agreement"]
        # Fraction of strict M1700 voters retained under excl_b vs matched sham_b on original agreements
        excl_b_fracs = [
            r["exclude_b"]["strict_m1700_lag_coverage"]["n_joint_at_0"] / max(1, r["original"]["strict_m1700_lag_coverage"]["n_joint_at_0"])
            for r in orig_agr
        ]
        sham_b_feas_fracs = [
            sh["n_ov0"] / max(1, r["original"]["strict_m1700_lag_coverage"]["n_joint_at_0"])
            for r in orig_agr
            for sh in r["matched_joint_support_shams_b"]
            if sh["match_feasible"] and sh["n_ov0"] is not None
        ]
        # Count legacy agreement retention on matched shams (per-side majority/mean across feasible shams)
        def _sham_agr_stats(key_sh: str) -> dict[str, Any]:
            n_sides_with_feas = 0
            n_shams_feas = 0
            n_shams_infeas = 0
            legacy_keep_frac_sum = 0.0
            conj_sup_sides = 0
            for r in orig_agr:
                shs = r[key_sh]
                feas = [s for s in shs if s["match_feasible"]]
                n_shams_feas += len(feas)
                n_shams_infeas += len(shs) - len(feas)
                if feas:
                    n_sides_with_feas += 1
                    legacy_keep_frac_sum += sum(1 for s in feas if s["legacy_t1308_outcome"] == "agreement") / len(feas)
                    if any(s["strict_m1700_refiltered"]["exp106_a3_a4_conjunction"]["verdict"] == "SUPPORT" for s in feas):
                        conj_sup_sides += 1
            return {
                "orig_agree_sides_with_feasible_sham": n_sides_with_feas,
                "total_feasible_shams": n_shams_feas,
                "total_infeasible_shams": n_shams_infeas,
                "expected_legacy_kept_among_feasible": round(legacy_keep_frac_sum, 2),
                "orig_agree_sides_with_any_conj_support_under_sham": conj_sup_sides,
            }

        summary_bands[bid] = {
            "n_passes": len(sub),
            "orig_legacy_agreements": len(orig_agr),
            "excl_a_legacy_kept": sum(1 for r in orig_agr if r["exclude_a"]["legacy_t1308_refiltered"]["outcome"] == "agreement"),
            "mask_only_a_legacy_kept": sum(1 for r in orig_agr if r["exclude_a"]["legacy_t1308_mask_only"]["outcome"] == "agreement"),
            "excl_b_legacy_kept": sum(1 for r in orig_agr if r["exclude_b"]["legacy_t1308_refiltered"]["outcome"] == "agreement"),
            "mask_only_b_legacy_kept": sum(1 for r in orig_agr if r["exclude_b"]["legacy_t1308_mask_only"]["outcome"] == "agreement"),
            "median_m1700_voter_frac_excl_b_on_orig_agree": round(float(np.median(excl_b_fracs)), 4) if excl_b_fracs else None,
            "median_m1700_voter_frac_matched_sham_b_on_orig_agree": round(float(np.median(sham_b_feas_fracs)), 4) if sham_b_feas_fracs else None,
            "matched_shams_a_stats": _sham_agr_stats("matched_joint_support_shams_a"),
            "matched_shams_b_stats": _sham_agr_stats("matched_joint_support_shams_b"),
            "orig_arm_support_counts": {
                m: sum(1 for r in sub if r["original"]["strict_m1700_refiltered"][m]["verdict"] == "SUPPORT")
                for m in ("exp106_c3b_buffered_quad", "exp106_a3_rigid", "exp106_a4_affine", "exp106_a3_a4_conjunction", "exp106_a4_excl_both", "exp106_a4_operator_null")
            },
            "excl_a_conj_support_refilt_vs_mask_only": [
                sum(1 for r in sub if r["exclude_a"]["strict_m1700_refiltered"]["exp106_a3_a4_conjunction"]["verdict"] == "SUPPORT"),
                sum(1 for r in sub if r["exclude_a"]["strict_m1700_mask_only"]["exp106_a3_a4_conjunction"]["verdict"] == "SUPPORT"),
            ],
            "excl_b_conj_support_refilt_vs_mask_only": [
                sum(1 for r in sub if r["exclude_b"]["strict_m1700_refiltered"]["exp106_a3_a4_conjunction"]["verdict"] == "SUPPORT"),
                sum(1 for r in sub if r["exclude_b"]["strict_m1700_mask_only"]["exp106_a3_a4_conjunction"]["verdict"] == "SUPPORT"),
            ],
        }

    by_k = {(r["component_id"], r["side"]): r for r in records_50}
    focus_table = {}
    for cid, sd in (
        ("PHerc0800_B04_w12_cc0034", "plus_side"),
        ("PHerc0800_B04_w09_cc0006", "minus_side"),
        ("PHerc0800_B04_w09_cc0006", "plus_side"),
    ):
        if (cid, sd) in by_k:
            rec = by_k[(cid, sd)]
            focus_table[f"{cid}_{sd}"] = {
                "paired_surrogate_seed": rec["paired_surrogate_seed"],
                "orig_legacy_t1308_voters": rec["original"]["legacy_t1308_refiltered"]["voters_t1308"],
                "orig_strict_m1700_voters": rec["original"]["strict_m1700_lag_coverage"]["n_joint_at_0"],
                "excl_b_legacy_t1308_voters": rec["exclude_b"]["legacy_t1308_refiltered"]["voters_t1308"],
                "excl_b_strict_m1700_voters": rec["exclude_b"]["strict_m1700_lag_coverage"]["n_joint_at_0"],
                "orig_conj": rec["original"]["strict_m1700_refiltered"]["exp106_a3_a4_conjunction"]["verdict"],
                "orig_op_null": rec["original"]["strict_m1700_refiltered"]["exp106_a4_operator_null"]["verdict"],
                "orig_op_null_reason": rec["original"]["strict_m1700_refiltered"]["exp106_a4_operator_null"]["reason"],
                "orig_excl_both": rec["original"]["strict_m1700_refiltered"]["exp106_a4_excl_both"]["verdict"],
                "excl_a_conj_refilt_vs_mo": [
                    rec["exclude_a"]["strict_m1700_refiltered"]["exp106_a3_a4_conjunction"]["verdict"],
                    rec["exclude_a"]["strict_m1700_mask_only"]["exp106_a3_a4_conjunction"]["verdict"],
                ],
                "excl_b_conj_refilt_vs_mo": [
                    rec["exclude_b"]["strict_m1700_refiltered"]["exp106_a3_a4_conjunction"]["verdict"],
                    rec["exclude_b"]["strict_m1700_mask_only"]["exp106_a3_a4_conjunction"]["verdict"],
                ],
                "matched_sham_a_conj_verdicts": [
                    (s["strict_m1700_refiltered"]["exp106_a3_a4_conjunction"]["verdict"] if s["match_feasible"] else "INFEASIBLE")
                    for s in rec["matched_joint_support_shams_a"]
                ],
                "matched_sham_b_conj_verdicts": [
                    (s["strict_m1700_refiltered"]["exp106_a3_a4_conjunction"]["verdict"] if s["match_feasible"] else "INFEASIBLE")
                    for s in rec["matched_joint_support_shams_b"]
                ],
            }

    real_sum = {
        "n_passes": len(records_50),
        "max_corr_diff_vs_ada_check_shared_inputs": round(max_corr_diff_vs_ada, 8),
        "bands": summary_bands,
        "focus_b04_sides": focus_table,
        "unresolved_v2_status": "PHerc0813_B02_w01_cc0046 and PHerc0813_B02_w02_cc0054 remain unresolved with frozen v2 records preserved.",
    }
    return records_50, real_sum


def _render_diagnostics_png_v106(
    out_path: Path,
    toy_res: Mapping[str, Any],
    causal_res: Mapping[str, Any],
    parent_res: Mapping[str, Any],
    real_sum: Mapping[str, Any],
) -> None:
    """Render 4-panel Round 10.6 diagnostic figure fixing R 655/658 (gaps, never 0), R 716 (blank CIs), R 719."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.4), dpi=150)
    fig.patch.set_facecolor("#fafafa")

    # Panel A: Flat Counterexample (dz=0.25, 0.85, 2.50): Mixed Unrelated Quiet vs True Match across 4 Key Arms
    ax = axes[0, 0]
    sg_t = toy_res["summary_grid"]
    a_arms = [
        ("A4 Affine", "exp106_a4_affine", "#2b6cb0"),
        ("A3∩A4 Conj", "exp106_a3_a4_conjunction", "#805ad5"),
        ("Excl Both", "exp106_a4_excl_both", "#d69e2e"),
        ("Op-Null A4", "exp106_a4_operator_null", "#2f855a"),
    ]
    cats = [
        ("Mixed Unrel\n0.25 vx", "null_latents_mixed_quiet", "dz_0.25"),
        ("Noise Com\n0.25 vx", "null_noise_common", "dz_0.25"),
        ("True Match\n0.85 vx", "positive_same_independent", "dz_0.85"),
        ("True Match\n2.50 vx", "positive_same_independent", "dz_2.50"),
        ("Disp 18µm\n2.50 vx", "positive_displaced_18um_indep", "dz_2.50"),
    ]
    xa = np.arange(len(cats))
    w_bar = 0.19
    for idx_a, (lbl, m_k, col) in enumerate(a_arms):
        ys = [sg_t[c_k][dz_k][m_k]["support"] for _, c_k, dz_k in cats]
        offs = (idx_a - 1.5) * w_bar
        ax.bar(xa + offs, ys, w_bar, label=lbl, color=col)
        for i, v in enumerate(ys):
            if v > 0:
                ax.text(xa[i] + offs, v + 0.18, str(v), ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels([c[0] for c in cats], fontsize=8.0)
    ax.set_ylim(0, 11.2)
    ax.set_ylabel("Supported Count (out of 8 worlds)")
    ax.set_title("A. Flat Counterexample & True-Match Retention (8 Worlds)", fontsize=10, fontweight="bold")
    ax.legend(loc="upper center", ncol=4, fontsize=7.3, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Decoupled Immutable-Scene Causal Factorial (plot unavailable `<64 px` strictly as GAPS, never 0.0!)
    ax = axes[0, 1]
    ogs = ("flat_subvoxel_dz0p25", "tilted_partial_overlap", "asymmetric_pinch_fold", "separated_dz2p50")
    og_lbls = ["Flat\n0.25 vx", "Tilted\nPartial", "Asym\nPinch", "Sep\n2.50 vx"]
    xb = np.arange(len(ogs))
    sg_c = causal_res["summary_grid"]["mixed_unrelated_tissue"]
    for vmode, fld, lbl, col, mk, ls in (
        ("common_noise_volume", "full_data", "Unrel: Common noise (full)", "#c53030", "o", "-"),
        ("independent_second_noise", "full_data", "Unrel: Indep noise (full)", "#2b6cb0", "s", "--"),
        ("shared_signal_only", "full_data", "Unrel: Signal only (no noise)", "#2f855a", "^", ":"),
        ("common_noise_volume", "exclude_b", "Unrel: Common noise (excl B)", "#d69e2e", "D", "-."),
    ):
        ys_raw = [sg_c[og][vmode][fld]["mean_r0"] for og in ogs]
        ys_plot = [np.nan if v is None else float(v) for v in ys_raw]
        ax.plot(xb, ys_plot, marker=mk, color=col, linestyle=ls, linewidth=2.0, markersize=6.5, label=lbl)
        if fld == "exclude_b":
            for i, v in enumerate(ys_raw):
                if v is None:
                    ax.annotate("unavail\n(<64 px)", xy=(xb[i], 0.02), xytext=(xb[i] + 0.04, -0.14),
                                fontsize=7.0, color="#975a16", fontweight="bold", ha="center",
                                arrowprops=dict(arrowstyle="->", color="#975a16", lw=0.9))
    ax.axhline(0.15, color="#4a5568", linestyle=":", linewidth=1.0, label="r = 0.15 floor")
    ax.set_xticks(xb)
    ax.set_xticklabels(og_lbls, fontsize=8.2)
    ax.set_ylim(-0.26, 1.25)
    ax.set_ylabel("Mean Target Buffered DoG r(0)")
    ax.set_title("B. Decoupled Immutable-Scene Factorial (Unrelated; Gaps = Unavailable)", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.1, frameon=True)
    ax.grid(True, alpha=0.3)

    # Panel C: Real-CT 50-Pass Paired Sensitivity (Exclusion vs Mask-Only vs Matched Joint-Support Shams)
    ax = axes[1, 0]
    b04 = real_sum["bands"]["PHerc0800_B04"]
    b02 = real_sum["bands"]["PHerc0813_B02"]
    c_cats = ["Orig", "Excl A", "MaskOnly\nA", "Matched\nSham A*", "Excl B", "MaskOnly\nB", "Matched\nSham B*"]
    b04_v = [
        b04["orig_legacy_agreements"], b04["excl_a_legacy_kept"], b04["mask_only_a_legacy_kept"],
        b04["matched_shams_a_stats"]["expected_legacy_kept_among_feasible"],
        b04["excl_b_legacy_kept"], b04["mask_only_b_legacy_kept"],
        b04["matched_shams_b_stats"]["expected_legacy_kept_among_feasible"],
    ]
    b02_v = [
        b02["orig_legacy_agreements"], b02["excl_a_legacy_kept"], b02["mask_only_a_legacy_kept"],
        b02["matched_shams_a_stats"]["expected_legacy_kept_among_feasible"],
        b02["excl_b_legacy_kept"], b02["mask_only_b_legacy_kept"],
        b02["matched_shams_b_stats"]["expected_legacy_kept_among_feasible"],
    ]
    xc = np.arange(len(c_cats))
    ax.bar(xc, b04_v, 0.56, label="PHerc0800 B04 (orig=13)", color="#2b6cb0")
    ax.bar(xc, b02_v, 0.56, bottom=b04_v, label="PHerc0813 B02 (orig=6)", color="#2f855a")
    for i, (a, b) in enumerate(zip(b04_v, b02_v)):
        tot = a + b
        lbl_t = f"{tot:.1f}" if "*" in c_cats[i] else f"{int(round(tot))}/19"
        ax.text(i, tot + 0.4, lbl_t, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_cats, fontsize=7.8)
    ax.set_ylim(0, 27.0)
    ax.set_ylabel("Retained Original Agreements (*feasible shams)")
    ax.set_title("C. Real-CT Paired Sensitivity: Exclusion vs Mask-Only vs Matched Shams", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel D: Continuous-Parent Dev Controls — Nominal 95% CI Coverage (Blank When Missing!) & Bad Among Top-k Native Supports
    ax = axes[1, 1]
    ep_c = parent_res["endpoints_and_bootstrap"]["separated_endpoints"]
    rk_c = parent_res["endpoints_and_bootstrap"]["native_support_only_ranking"]
    d_arms = [
        ("C3b", "exp106_c3b_buffered_quad"),
        ("A3", "exp106_a3_rigid"),
        ("A4", "exp106_a4_affine"),
        ("A3∩A4", "exp106_a3_a4_conjunction"),
        ("ExclBoth", "exp106_a4_excl_both"),
        ("OpNull", "exp106_a4_operator_null"),
    ]
    xd = np.arange(len(d_arms))
    # Fix R 716: leave missing CI coverage strictly BLANK (only plot bars where ci_nominal_coverage is not None!)
    ci_xs, ci_ys = [], []
    bad_xs, bad_ys, infeas_xs = [], [], []
    for i, (_, m_k) in enumerate(d_arms):
        cvg = ep_c[m_k]["ci_nominal_coverage"]
        if cvg is not None:
            ci_xs.append(xd[i] - 0.18)
            ci_ys.append(100.0 * float(cvg))
        q12 = rk_c[m_k]["quotas"]["k12"]
        if q12["feasible"]:
            bad_xs.append(xd[i] + 0.18)
            bad_ys.append(100.0 * float(q12["bad_rate_among_top_k"]))
        else:
            infeas_xs.append((xd[i] + 0.18, rk_c[m_k]["n_native_supports"]))
    if ci_xs:
        ax.bar(ci_xs, ci_ys, 0.34, label="Nominal 95% CI coverage (%)", color="#2b6cb0")
        for xx, yy in zip(ci_xs, ci_ys):
            ax.text(xx, yy + 1.8, f"{yy:.0f}%", ha="center", va="bottom", fontsize=7.2)
    if bad_xs:
        ax.bar(bad_xs, bad_ys, 0.34, label="Bad among top 12 native supports (%)", color="#805ad5")
        for xx, yy in zip(bad_xs, bad_ys):
            ax.text(xx, yy + 1.8, f"{yy:.1f}%", ha="center", va="bottom", fontsize=7.2)
    for xx, n_sup in infeas_xs:
        ax.text(xx, 4.0, f"Infeas\n(n={n_sup})", ha="center", va="bottom", fontsize=6.6, color="#9b2c2c", fontweight="bold")
    ax.axhline(95.0, color="#2b6cb0", linestyle="--", linewidth=1.0, alpha=0.7, label="Nominal 95% CI")
    ax.set_xticks(xd)
    ax.set_xticklabels([d[0] for d in d_arms], fontsize=8.0)
    ax.set_ylim(0, 132)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("D. Continuous-Parent Dev: Nominal CI (Blank=N/A) & Top-12 Native Risk", fontsize=9.6, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Round 10.6 — Decoupled Repairs, Shared-Input Controls & Development Matrix (0.00 CU)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_report_md_v106(out_path: Path, summary: Mapping[str, Any]) -> None:
    toy_sg = summary["block_a_flat_counterexample"]["summary_grid"]
    drift = summary["block_b_immutable_causal_factorial"]["invariance_drift_audit"]
    ep_c = summary["block_c_continuous_parent_dev"]["endpoints_and_bootstrap"]["separated_endpoints"]
    rk_c = summary["block_c_continuous_parent_dev"]["endpoints_and_bootstrap"]["native_support_only_ranking"]
    rsum = summary["block_d_realct_50_paired_audit"]
    prof = summary["block_e_full_operator_subprocess_profile"]["rows"]

    lines = [
        "# Round 10.6 — Local Repairs, Shared-Input Development Matrix & Proposed Validation Design",
        "",
        f"- **Generated (UTC):** `{summary['generated_utc']}`",
        f"- **Partition:** `{summary['partition']}` · **Cloud CU spent:** `0.00 CU` · **Fresh validation sources spent:** `0`",
        f"- **Git locks:** `project_head = {summary['project_head']}`, `villa_head = {summary['villa_head']}`",
        f"- **Runner parent high-water RSS (reported once):** `{summary['runner_parent_peak_rss_mb']:.2f} MiB` (per-method isolated subprocess RSS reported separately in Section 5).",
        "- **Governance holds preserved:** Method promotion, sheet/ink attribution (`PHerc0813_B02_w01_cc0046` and `PHerc0813_B02_w02_cc0054` remain unresolved with frozen `v2` records intact), LOBO (descriptive only), one-use evaluation, neural weights, production thresholds, and paid Wave 11 remain **ON HOLD**.",
        "",
        "## 1. Flat Counterexample & Displaced Controls (`8` Worlds, `dz ∈ {0.25, 0.85, 2.50}`)",
        "Tests whether repaired arms & shared-input guards reject Ada's mixed-unrelated & common-noise counterexamples while retaining true matches (and honestly abstaining where single-scan `0.25`-voxel trilinear mixing is indistinguishable).",
        "",
        "| Condition | dz (vx) | Legacy Zero-Orig | Exp C3b | Exp A3 | Exp A4 | Sym A3∩A4 | Excl Both | **Op-Null A4** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cond in (
        "null_noise_common",
        "null_noise_independent",
        "null_latents_mixed_common",
        "null_latents_mixed_independent",
        "null_latents_mixed_quiet",
        "null_latents_separate_independent",
        "positive_same_independent",
        "positive_displaced_18um_indep",
        "negative_displaced_34um_indep",
    ):
        for dz in ("dz_0.25", "dz_0.85", "dz_2.50"):
            row_s = [f"`{cond}`", dz.replace("dz_", "")]
            for m in ROUND10_6_ARMS_ORDER:
                cell = toy_sg[cond][dz][m]
                row_s.append(f"{cell['support']}/{cell['n']}")
            lines.append("| " + " | ".join(row_s) + " |")

    lines.extend([
        "",
        "## 2. Decoupled Immutable-Scene Causal Factorial (Fixes `M 3307 / 3369 / 3384 / 3764 / 3768 / 3783`)",
        f"- **Strict Noise-Mode Invariance Verified Across All `{drift['n_scenes']}` Scenes:** `joint_count_changes = {drift['joint_count_changes_across_noise']}`, `truth_class_changes = {drift['truth_class_changes_across_noise']}`, `true_err_changes = {drift['true_err_changes_across_noise']}`.",
        "- Pure-noise scenes carry `PURE_NOISE_NULL` with undefined (`None`) displacement; `pitch × direction` crossed independently; `tilted_partial_overlap` and `asymmetric_pinch_fold` preserve `>= 64` residual joint centers after one-sided exclusion while `flat_subvoxel_dz0p25` logs `None` (plotted as labeled gaps, never `0.0`).",
        "",
        "## 3. Continuous-Parent Dev Controls (Dual Rotation × Shear Signs, Partial Overlap & Repaired Endpoints)",
        f"- **Physical Sources:** `{summary['block_c_continuous_parent_dev']['n_parents']}` continuous `2.0 µm` master parents (`{summary['block_c_continuous_parent_dev']['n_cases_unique']}` crossed cells), `min_loewner_eigenvalue_diff = {summary['block_c_continuous_parent_dev']['min_loewner_eigenvalue_diff']}` (guaranteed PSD dominance `>= 0`), `mc_batch_threshold_unstable_cases = {summary['block_c_continuous_parent_dev']['mc_batch_threshold_unstable_cases']}`.",
        "",
        "| Method Arm | Correct Ret. | Wrong Sup. | Unrel. Sup. | Err/Accept | Cens/Strad Contra | Nominal 95% CI | Top-12 Native Bad |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m in ROUND10_6_ARMS_ORDER:
        e = ep_c[m]
        q12 = rk_c[m]["quotas"]["k12"]
        epa = "—" if e["errors_per_acceptance"] is None else f"{e['errors_per_acceptance']*100:.1f}%"
        ci_s = "—" if e["ci_nominal_coverage"] is None else f"{e['ci_covered']}/{e['ci_n_intervals']} ({e['ci_nominal_coverage']*100:.1f}%)"
        q12_s = f"{q12['bad_among_top_k']}/12 ({q12['bad_rate_among_top_k']*100:.1f}%)" if q12["feasible"] else f"Infeasible (n={rk_c[m]['n_native_supports']})"
        lines.append(
            f"| `{m}` | {e['n_correct_supported']}/{e['n_correct_attempts']} | {e['n_wrong_supported']}/{e['n_wrong_attempts']} "
            f"| {e['n_unrelated_supported']}/{e['n_unrelated_attempts']} | {epa} "
            f"| {e['n_censored_contradict']}/{e['n_straddle_contradict']} | {ci_s} | {q12_s} |"
        )

    lines.extend([
        "",
        "## 4. Exposed Real-CT 50-Pass Paired Audit (`PHerc0800_B04` & `PHerc0813_B02`)",
        f"- **Exact Parity with Ada (`check_shared_inputs.json`):** `50/50` passes (`max_corr_diff = {rsum['max_corr_diff_vs_ada_check_shared_inputs']}`).",
        "- Separate `T 1308` legacy voters vs `M 1700` strict voters, paired per-side surrogate seeds, experimental `mask_only` runs (exact lag-grid parity asserted), and target-anchored shams matched on postfilter `n_ov0` + median lag coverage (marking infeasible matches explicitly):",
    ])
    for fk, fd in rsum["focus_b04_sides"].items():
        lines.append(
            f"  - `{fk}`: voters orig `T1308={fd['orig_legacy_t1308_voters']}` / `M1700={fd['orig_strict_m1700_voters']}` -> excl_B `T1308={fd['excl_b_legacy_t1308_voters']}` / `M1700={fd['excl_b_strict_m1700_voters']}`; "
            f"orig conj=`{fd['orig_conj']}`, op_null=`{fd['orig_op_null']}` (`{fd['orig_op_null_reason']}`), excl_both=`{fd['orig_excl_both']}`; "
            f"excl_A refilt/mo=`{fd['excl_a_conj_refilt_vs_mo']}`, excl_B refilt/mo=`{fd['excl_b_conj_refilt_vs_mo']}`; "
            f"matched sham_A=`{fd['matched_sham_a_conj_verdicts']}`, sham_B=`{fd['matched_sham_b_conj_verdicts']}`."
        )

    lines.extend([
        "",
        "## 5. Full-Operator Subprocess Profile (`M 4419`) & Unscored Proposed Validation Design",
        f"- Measured end-to-end full-operator latency and isolated fresh-subprocess OS peak RSS across `{len(prof)}` `(radius, method)` combinations (range `{min(r['fresh_subprocess_peak_rss_mb'] for r in prof):.1f}`–`{max(r['fresh_subprocess_peak_rss_mb'] for r in prof):.1f} MiB`).",
        "- **Proposed Continuous-Parent Validation Design (`round10_6_proposed_validation_design.json`):** Unscored specification reserving `SeedSequence` root `1070000` for `24` continuous physical parents (`8.640`/`9.362 µm` × `A_to_B`/`B_to_A` × 4 overlap geometries × dual rot/shear signs × decoupled radii) ready to freeze alongside the returning Co-Scientist commission before scoring any new validation sources.",
    ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    print("[r10.6] Step 1: Verifying untouched Co-Scientist 10.3 return parity...", flush=True)
    cosci_ver = verify_coscientist_10_3_commission_tables(COSCI_10_3_RETURN_DIR, ADA_10_4_CHECK_COMMISSION_JSON)

    print("[r10.6] Step 2 (Block A): Flat counterexample + displaced 8-world matrix (7 arms)...", flush=True)
    toy_res = run_flat_counterexample_matrix_v106(n_worlds=8)

    print("[r10.6] Step 3 (Block B): Decoupled immutable-scene causal factorial (4 overlap geoms)...", flush=True)
    causal_res = run_immutable_scene_causal_factorial_v106()

    print("[r10.6] Step 4 (Block C): Continuous-parent dev controls (4 parents, dual rot/shear signs)...", flush=True)
    parent_res = run_continuous_parent_dev_controls_v106(n_parents=4)

    print("[r10.6] Step 5 (Block D): Real-CT exposed 50-pass paired audit + matched-support shams...", flush=True)
    v2_by_id = {r["component_id"]: r for r in json.loads(V2_AUDIT_JSON.read_text(encoding="utf-8"))["rows"]}
    r10_4_rows = json.loads(R10_4_LEDGER_JSON.read_text(encoding="utf-8"))["rows"]
    ada_shared_rows = json.loads(ADA_10_4_SHARED_JSON.read_text(encoding="utf-8"))["rows"]
    real_records_50, real_sum = _run_realct_50_pass_paired_audit(v2_by_id, r10_4_rows, ada_shared_rows)

    print("[r10.6] Step 6 (Block E): End-to-end full-operator timing & fresh-subprocess RSS profile...", flush=True)
    rt_profile = measure_end_to_end_full_operator_and_fresh_rss()
    proposed_val_design = build_proposed_source_level_validation_design()

    r10_5_man = json.loads(R10_5_MANIFEST_JSON.read_text(encoding="utf-8"))
    project_head = _git_head(REPO_ROOT)
    villa_head = _git_head(REPO_ROOT / "external/villa")
    wall_s = round(time.perf_counter() - t_start, 2)
    parent_rss_mb = round(_peak_rss_mb(), 2)

    summary_doc = {
        "schema_version": "round10_6_registration_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "fresh_validation_sources_spent": 0,
        "wall_s": wall_s,
        "runner_parent_peak_rss_mb": parent_rss_mb,
        "project_head": project_head,
        "villa_head": villa_head,
        "wave10_locked_code_digest": r10_5_man["wave10_locked_code_digest"],
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "rust_status": vesuvius_fast_status(),
        "frozen_round10_1_constants": FROZEN_ROUND10_1_CONSTANTS,
        "frozen_round10_6_config": FROZEN_ROUND10_6_CONFIG,
        "coscientist_10_3_return_verified": bool(cosci_ver["verified_exact_parity_with_check_commission_json"]),
        "block_a_flat_counterexample": {
            "n_worlds": toy_res["n_worlds"],
            "n_rows": toy_res["n_rows"],
            "summary_grid": toy_res["summary_grid"],
        },
        "block_b_immutable_causal_factorial": {
            "invariance_drift_audit": causal_res["invariance_drift_audit"],
            "n_records": causal_res["n_records"],
            "summary_grid": causal_res["summary_grid"],
        },
        "block_c_continuous_parent_dev": {
            "n_parents": parent_res["n_parents"],
            "n_cases_unique": parent_res["n_cases_unique"],
            "n_rows": parent_res["n_rows"],
            "intended_vs_realized_counts": parent_res["intended_vs_realized_counts"],
            "min_loewner_eigenvalue_diff": parent_res["min_loewner_eigenvalue_diff"],
            "mc_batch_threshold_unstable_cases": parent_res["mc_batch_threshold_unstable_cases"],
            "endpoints_and_bootstrap": parent_res["endpoints_and_bootstrap"],
            "landmark_audits": parent_res["landmark_audits"],
        },
        "block_d_realct_50_paired_audit": real_sum,
        "block_e_full_operator_subprocess_profile": rt_profile,
    }

    # Write all output files
    (OUT_DIR / "round10_6_registration_summary.json").write_text(
        json.dumps(_sanitize_for_strict_json(summary_doc), indent=2, allow_nan=False), encoding="utf-8"
    )
    (OUT_DIR / "round10_6_realct_50_paired_audit.json").write_text(
        json.dumps(
            _sanitize_for_strict_json({
                "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
                "summary": real_sum,
                "records_50": real_records_50,
                "causal_factorial_records": causal_res["records"],
            }),
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    (OUT_DIR / "round10_6_proposed_validation_design.json").write_text(
        json.dumps(_sanitize_for_strict_json(proposed_val_design), indent=2, allow_nan=False), encoding="utf-8"
    )

    # Write unified development matrix CSV (Blocks A + B + C)
    all_dev_rows = [*toy_res["rows"], *causal_res["dev_rows"], *parent_res["rows"]]
    csv_fields = [
        "block", "case_id", "parent_source_id", "pitch_um", "direction", "condition",
        "realized_truth_type", "true_median_error_um", "method", "verdict", "reason",
        "calibrated_score", "corr_at_proposal", "error_ci_low_um", "error_ci_high_um",
        "voter_count_at_proposal", "peak_censored", "p_phase_marginal_diag",
        "p_shared_op_null", "op_null_t_joint_q95", "white_noise_op_ratio",
        "n_shared_operator_voxels", "entropy_tuple",
    ]
    with (OUT_DIR / "round10_6_dev_matrix_rows.csv").open("w", encoding="utf-8", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=csv_fields)
        wtr.writeheader()
        for r in all_dev_rows:
            wtr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in csv_fields})

    _render_diagnostics_png_v106(OUT_DIR / "round10_6_registration_diagnostics.png", toy_res, causal_res, parent_res, real_sum)
    _write_report_md_v106(OUT_DIR / "ROUND10_6_REGISTRATION_REPORT.md", summary_doc)

    # Coordinate-free gate BEFORE hashing & mirroring
    assert_round10_6_dir_coordinate_free(OUT_DIR)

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
        "src/vesuvius_lab/rust_accel.py",
        "scripts/run_round10_local_realct_dev_pilot.py",
        "scripts/run_round10_1_b1_b2_isolated.py",
        "scripts/run_round10_6_registration_isolated.py",
        "tests/test_round10_6_registration_repairs.py",
        "reports/round10_realct_dev_pilot/round10_corrected_per_component_audit.json",
        "reports/round10_4_registration/round10_4_side_ledger_144.json",
        "reports/round10_4_ada_review/check_shared_inputs.json",
        "reports/round10_4_ada_review/check_commission.json",
        "reports/round10_5_ada_review/audit_manifest.json",
    ]
    source_sha = {rel: _sha256(REPO_ROOT / rel) for rel in tracked_sources if (REPO_ROOT / rel).exists()}
    output_files = [
        "round10_6_registration_summary.json",
        "round10_6_dev_matrix_rows.csv",
        "round10_6_realct_50_paired_audit.json",
        "round10_6_proposed_validation_design.json",
        "round10_6_registration_diagnostics.png",
        "ROUND10_6_REGISTRATION_REPORT.md",
    ]
    output_sha = {fn: _sha256(OUT_DIR / fn) for fn in output_files}
    manifest = {
        "schema_version": "round10_6_manifest_v1",
        "generated_utc": summary_doc["generated_utc"],
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "fresh_validation_sources_spent": 0,
        "command": "& ./.venv/Scripts/python.exe -B scripts/run_round10_6_registration_isolated.py",
        "project_head": project_head,
        "villa_head": villa_head,
        "wave10_locked_code_digest": r10_5_man["wave10_locked_code_digest"],
        "seed_sequence_namespaces": {
            "root": 1060000,
            "block_a_toy": 10601,
            "block_b_causal": 10602,
            "block_c_continuous_parent_dev": 10603,
            "block_d_realct": 10604,
            "block_e_profile": 10605,
            "reserved_unscored_validation_root": 1070000,
        },
        "source_sha256": source_sha,
        "direct_and_transitive_source_sha256": source_sha,
        "coscientist_10_3_return_sha256": cosci_ver["return_file_sha256"],
        "output_sha256": output_sha,
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(_sanitize_for_strict_json(manifest), indent=2, allow_nan=False), encoding="utf-8"
    )
    assert_round10_6_dir_coordinate_free(OUT_DIR)

    for fn in [*output_files, "manifest.json"]:
        shutil.copy2(OUT_DIR / fn, PACK_DIR / fn)
        assert _sha256(OUT_DIR / fn) == _sha256(PACK_DIR / fn)
    assert_round10_6_dir_coordinate_free(PACK_DIR)
    print(f"[r10.6] COMPLETE in {wall_s:.1f}s (parent peak RSS {parent_rss_mb:.1f} MiB). Mirrored to {PACK_DIR}", flush=True)


if __name__ == "__main__":
    main()
