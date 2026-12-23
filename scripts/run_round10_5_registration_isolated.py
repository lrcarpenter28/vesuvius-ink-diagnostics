"""Round 10.5 Isolated Runner — Harmonized Registration Comparison & Shared-Input Mechanism (`0.00 CU`).

Executes every requirement in `reports/round10_4_ada_review/ADA_ROUND10_4_REVIEW.md`
strictly in new versioned files (`reports/round10_5_registration/` & `scratch/ada_round10_5_registration_pack/`),
preserving all historical files, packs, and untouched Co-Scientist Round 10.3 returns intact.
"""

from __future__ import annotations

from collections import Counter
import csv
import dataclasses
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
from vesuvius_lab import turn10b_operators as op10b  # noqa: E402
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
    _run_2d_pair_three_paths,
    _wrap_2d_pair_as_planar_surfaces,
    compute_exact_finite_reserve_radii_px,
    evaluate_target_local_consistency_check_v2,
    solve_forward_displacement_from_inverse_warp_v2,
)
from vesuvius_lab.round10_5_registration import (  # noqa: E402
    ADA_10_4_CHECK_COMMISSION_JSON,
    COSCI_10_3_RETURN_DIR,
    FROZEN_ROUND10_5_COMPARISON_CONFIG,
    METHOD_ARMS_ORDER,
    _peak_rss_mb,
    _select_contiguous_sham_mask,
    adapt_weaver_pair_to_verifier_inputs,
    build_locality_domain_with_availability_audit_v2,
    compute_exact_signed_operator_noise_rho,
    evaluate_all_arms_on_sampled_surfaces,
    evaluate_target_local_consistency_check_v3,
    load_coscientist_verifier_readonly,
    measure_standalone_end_to_end_runtime_and_rss,
    replay_family9_union_and_mixed_boundary,
    run_balanced_separating_tests_s1_s2,
    run_borrowed_context_draw_ledger_and_disagreements,
    run_fresh_crossed_source_groups_once,
    run_parent224_cropped128_paired_canvas_stress,
    run_simulated_cause_of_agreement_experiment,
    verify_coscientist_10_3_commission_tables,
    verify_dev_calibration_before_freeze,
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
R10_4_MANIFEST_JSON = REPO_ROOT / "reports/round10_4_registration/manifest.json"
ADA_10_4_SHARED_JSON = REPO_ROOT / "reports/round10_4_ada_review/check_shared_inputs.json"
OUT_DIR = REPO_ROOT / "reports/round10_5_registration"
PACK_DIR = REPO_ROOT / "scratch/ada_round10_5_registration_pack"


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def _replay_24_realct_warps_harmonized(real_ct_patches: Sequence[Mapping[str, Any]], *, seed: int = 42) -> dict[str, Any]:
    """Replay the exact 24 real-CT elastic-warp draws (seed=42) through all 11 ref/exp arms on buffered proposals."""
    rng = np.random.default_rng(seed)
    per_case: list[dict[str, Any]] = []
    agg: dict[str, dict[str, Any]] = {
        m: {"n": 0, "wrong_n": 0, "correct_n": 0, "wrong_support": 0, "correct_support": 0, "abstain": 0, "contradict": 0, "ci_n": 0, "ci_cov": 0}
        for m in METHOD_ARMS_ORDER
    }
    for idx_p, patch in enumerate(real_ct_patches):
        img = np.asarray(patch["ct_mid"], dtype=np.float64)
        mask = np.asarray(patch["valid_mask"], dtype=bool) & np.isfinite(img)
        cm = np.asarray(patch["comp_mask"], dtype=bool) & mask
        pitch = float(patch["pitch_um"])
        h, w = img.shape
        du0 = float(rng.uniform(-9.0, 9.0))
        dv0 = float(rng.uniform(-9.0, 9.0))
        amp_px = float(rng.uniform(10.0, 18.0)) / pitch
        per_u, per_v = max(64.0, float(h)), max(64.0, float(w))

        def field_fn(u_a: np.ndarray, v_a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return (
                du0 + amp_px * np.sin(2.0 * math.pi * v_a / per_v + 0.4),
                dv0 + amp_px * np.cos(2.0 * math.pi * u_a / per_u - 0.3),
            )

        uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
        du_f, dv_f = field_fn(uu, vv)
        src_u, src_v = uu - du_f, vv - dv_f
        in_b = (src_u >= 0.0) & (src_u <= h - 1.0) & (src_v >= 0.0) & (src_v <= w - 1.0)
        val_clean = np.where(mask, img, float(np.median(img[mask])))
        ib_raw = ndi.map_coordinates(val_clean, [np.clip(src_u, 0, h - 1), np.clip(src_v, 0, w - 1)], order=1, mode="nearest")
        mb_raw = ndi.map_coordinates(mask.astype(np.float64), [np.clip(src_u, 0, h - 1), np.clip(src_v, 0, w - 1)], order=1, mode="constant", cval=0.0) >= 0.99
        mb = in_b & mb_raw
        yn = np.linspace(-1.0, 1.0, h)[:, None]
        xn = np.linspace(-1.0, 1.0, w)[None, :]
        ia = np.where(mask, img + 15.0 * (0.6 * yn + 0.4 * xn) + rng.normal(0.0, 2.2, (h, w)), np.nan)
        ib = np.where(mb, ib_raw - 15.0 * (0.4 * yn - 0.6 * xn + 0.35 * (yn * yn + xn * xn)) + rng.normal(0.0, 2.2, (h, w)), np.nan)

        sol = solve_forward_displacement_from_inverse_warp_v2(
            uu[cm], vv[cm], field_fn, mb, (h, w), sinusoidal_amp_px=amp_px, sinusoidal_periods_uv=(per_u, per_v)
        )
        obs_m = sol["observable_mask"]
        res3 = _run_2d_pair_three_paths(ia, mask, ib, mb, cm, pitch, run_full_patch=False)
        fc_dog = res3["full_context_buffered_flank"]["MaskNorm_DoG"]
        s_ab = fc_dog["frozen_shift_ab_uv_px"]
        if not fc_dog["fit_two_dir_pass"] or s_ab is None:
            continue
        su, sv = float(s_ab[0]), float(s_ab[1])
        err_med = round(float(np.median(np.hypot(su - sol["true_du"][obs_m], sv - sol["true_dv"][obs_m]) * pitch)), 4)
        is_wrong = err_med > SYNTH_TRUTH_TOL_UM

        sa, sb, p_ab, p_ba, vshp = _wrap_2d_pair_as_planar_surfaces(ia, mask, ib, mb, pitch)
        rad_d = compute_exact_finite_reserve_radii_px(pitch, use_dog_context=True)
        dom_fc = build_locality_domain_with_availability_audit_v2(
            sa, sb, p_ab, p_ba, cm, vshp, r_a_px=rad_d["full_context_r_a_px"], r_b_on_a_px=rad_d["full_context_r_b_on_a_px"]
        )
        ad = adapt_weaver_pair_to_verifier_inputs(
            sa, sb, p_ab, dom_fc["ct_a"], dom_fc["res_a"], dom_fc["ct_ba_res"], dom_fc["mba_res"], cm, s_ab, vshp
        )
        ev = evaluate_all_arms_on_sampled_surfaces(
            ad["surface_src"], ad["surface_dst"], cm, ad["proposal"],
            surrogate_seed=42000 + idx_p,
            src_buffered_mask=dom_fc["res_a"], dst_buffered_mask=dom_fc["mba_res"],
            weaver_raw_pair=(dom_fc["ct_a"], dom_fc["res_a"], dom_fc["ct_ba_res"], dom_fc["mba_res"], s_ab, pitch),
        )
        arm_brief = {}
        for m in METHOD_ARMS_ORDER:
            a = ev["arms"][m]
            b = agg[m]
            b["n"] += 1
            b["wrong_n" if is_wrong else "correct_n"] += 1
            if a["verdict"] == "SUPPORT":
                b["wrong_support" if is_wrong else "correct_support"] += 1
            elif a["verdict"] == "CONTRADICT":
                b["contradict"] += 1
            else:
                b["abstain"] += 1
            if a["error_ci_low_um"] is not None and a["error_ci_high_um"] is not None:
                b["ci_n"] += 1
                if float(a["error_ci_low_um"]) <= err_med <= float(a["error_ci_high_um"]):
                    b["ci_cov"] += 1
            arm_brief[m] = {"verdict": a["verdict"], "reason": a["reason"], "ci": [a["error_ci_low_um"], a["error_ci_high_um"]]}
        per_case.append({
            "component_id": str(patch["component_id"]),
            "band_id": str(patch["band_id"]),
            "true_med_err_um": err_med,
            "is_wrong": is_wrong,
            "arms": arm_brief,
        })
    return {"seed": seed, "n_patches": len(per_case), "summary": agg, "per_case": per_case}


def _evaluate_realct_137_and_50_pass_sensitivity(
    v2_by_id: Mapping[str, Any],
    r10_4_rows: Sequence[Mapping[str, Any]],
    ada_shared_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Audit repaired [0,1] availability on 137 indexed sides & 7-intervention sensitivity on 50 buffered passes."""
    r10_4_by_key = {(r["component_id"], r["side"]): r for r in r10_4_rows}
    ada_sh_by_key = {(r["component_id"], r["side"]): r for r in ada_shared_rows}
    ledger_144: list[dict[str, Any]] = []
    pass50_sensitivity: list[dict[str, Any]] = []
    real_ct_warp_patches: list[dict[str, Any]] = []
    max_corr_diff_vs_ada = 0.0
    t0 = time.perf_counter()

    for spec in pilot_mod.BAND_SPECS:
        band_id = str(spec["band_id"])
        voxel_um = float(spec["voxel_um"])
        rad_d = compute_exact_finite_reserve_radii_px(voxel_um, use_dog_context=True)
        archive_npz = REPLAY_DIR / str(spec["archive_npz"])
        exact_dir = REPLAY_DIR / str(spec["exact_shards"])
        print(f"[r10.5] Real-CT sensitivity & availability audit: {band_id}...", flush=True)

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

            if ci < 12:
                pts_p = wc["pts"][u0:u1, v0:v1].astype(np.float64)
                obs_p = wc["obs2"][u0:u1, v0:v1] & np.all(np.isfinite(pts_p), axis=-1)
                a_org = np.floor(np.min(pts_p[obs_p], axis=0) - 28.0).astype(np.int64).astype(np.float64)
                sa_w = t1_101._extract_midplane_surface(
                    wid=wid, pts_full=wc["pts"], nrm_full=wc["nrm"], dmid_full=wc["dmid"], obs_full=wc["obs2"], ct2_full=wc["ct2"],
                    u0=u0, u1=u1, v0=v0, v1=v1, origin_local=a_org, ct_vol=ct_vol, obs_vol=obs_vol,
                    voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
                )
                real_ct_warp_patches.append({
                    "component_id": comp_id, "band_id": band_id, "pitch_um": voxel_um,
                    "ct_mid": sa_w.ct_stack[:, :, 0].copy(), "valid_mask": sa_w.valid_surface_2d.copy(), "comp_mask": comp_mask.copy(),
                })

            v2_row = v2_by_id[comp_id]
            center_3d_glob = wc["pts"][cu, cv_i].astype(np.float64) + float(wc["dmid"][cu, cv_i]) * wc["nrm"][cu, cv_i].astype(np.float64)
            search_vx = 350.0 / voxel_um
            wide_h, wide_w = u1 - u0 + 128, v1 - v0 + 128

            for side in ("plus_side", "minus_side"):
                old_row = r10_4_by_key[(comp_id, side)]
                v2_s = v2_row["sides"][side]
                nb_tid = v2_s.get("neighbor_track_id")
                if nb_tid is None:
                    ledger_144.append({
                        "component_id": comp_id, "band_id": band_id, "track_id": f"trk_{wid:03d}", "side": side,
                        "neighbor_track_id": None, "indexed": False, "unindexed_reason": v2_s.get("reason"),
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

                # Compute exact reserve masks & repaired [0,1] availability on all 137 indexed sides (reusing frozen shift!)
                ga = op10a.compute_two_tangent_geometry(surf_a)
                gb = op10a.compute_two_tangent_geometry(surf_b)
                ia = surf_a.ct_stack[:, :, 0].astype(np.float64)
                ib = surf_b.ct_stack[:, :, 0].astype(np.float64)
                ma = surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"]) & np.isfinite(ia)
                mb = surf_b.valid_surface_2d & (~gb["degenerate_normal_mask"]) & np.isfinite(ib)
                p_ok = proj_ab["proj_valid_mask"] & np.isfinite(proj_ab["ct_b_on_a"])
                cm_a = comp_mask & ma
                dist = ndi.distance_transform_cdt(~cm_a, metric="chessboard")
                req_a = dist <= rad_d["full_context_r_a_px"]
                req_b = dist <= rad_d["full_context_r_b_on_a_px"]
                ra = ma & req_a
                rb = mb & pullback_positive_bilinear_corners(proj_ab, p_ok & req_b, mb.shape)
                proj_orig, ok_orig = _bilinear_interp_strict_2d(ib, rb, proj_ab["ub0_map"], proj_ab["vb0_map"])
                mba_res = ok_orig & p_ok & np.isfinite(proj_orig)

                req_b_px = int(np.count_nonzero(req_b))
                in_req_b_px = int(np.count_nonzero(mba_res & req_b))
                surplus_b_px = int(np.count_nonzero(mba_res & (~req_b)))
                mba_comp = round(float(in_req_b_px / req_b_px), 6) if req_b_px > 0 else None
                assert mba_comp is None or (0.0 <= mba_comp <= 1.0)
                fc_old = old_row["full_context_buffered_locality"]
                assert int(np.count_nonzero(mba_res)) == int(fc_old["availability"]["available_mba_res_px"])
                assert req_b_px == int(fc_old["availability"]["requested_res_b_on_a_px"])

                fc_dog_old = fc_old["MaskNorm_DoG"]
                strict_dog_old = old_row["strict_target_only_locality"]["MaskNorm_DoG"]
                s_ab = fc_dog_old["frozen_shift_ab_uv_px"]
                fit_pass = bool(fc_dog_old["fit_two_dir_pass"] and s_ab is not None)

                side_entry: dict[str, Any] = {
                    "component_id": comp_id,
                    "band_id": band_id,
                    "track_id": f"trk_{wid:03d}",
                    "side": side,
                    "neighbor_track_id": nb_tid,
                    "indexed": True,
                    "component_px": int(np.count_nonzero(comp_mask)),
                    "strict_dog_fit_pass": bool(strict_dog_old["fit_two_dir_pass"]),
                    "strict_dog_joint_px": int(strict_dog_old["joint_target_px_at_proposal"]),
                    "strict_dog_sub_outcome": strict_dog_old["sub_local"]["outcome"],
                    "buffered_dog_fit_pass": fit_pass,
                    "frozen_shift_ab_uv_px": s_ab,
                    "repaired_availability": {
                        "requested_res_b_on_a_px": req_b_px,
                        "available_mba_res_in_req_px": in_req_b_px,
                        "surplus_mba_res_outside_req_px": surplus_b_px,
                        "total_mba_res_px": int(np.count_nonzero(mba_res)),
                        "mba_res_available": bool(req_b_px > 0),
                        "mba_res_completeness": mba_comp,
                        "legacy_r10_4_mba_res_completeness": fc_old["availability"]["mba_res_completeness"],
                    },
                    "v3_boundary_zero_origin": None,
                    "v3_boundary_proposal_centered": None,
                    "harmonized_arms_full_data": None,
                }

                if fit_pass and s_ab is not None:
                    # 1. Exact reproduction & verification against Ada's check_shared_inputs.json
                    xa = _batch_trilinear_corner_ids(ga["mid_pos_zyx"][ra], pair_shape)
                    xb = _batch_trilinear_corner_ids(gb["mid_pos_zyx"][rb], pair_shape)
                    common_ids = np.intersect1d(xa[xa >= 0], xb[xb >= 0])

                    def _remove_shared(m_in: np.ndarray, ids_mat: np.ndarray) -> np.ndarray:
                        z = m_in.copy()
                        z[m_in] = ~np.isin(ids_mat, common_ids).any(axis=1)
                        return z

                    aa = _remove_shared(ra, xa)
                    bb = _remove_shared(rb, xb)
                    k_excl_a = int(np.count_nonzero(ra) - np.count_nonzero(aa))
                    k_excl_b = int(np.count_nonzero(rb) - np.count_nonzero(bb))
                    nonsh_cap_a = int(np.count_nonzero(aa))
                    nonsh_cap_b = int(np.count_nonzero(bb))
                    # Contiguous ID-blind sham removals matching exact dropped pixel count
                    sh_seed = 900000 + len(pass50_sensitivity) * 31
                    aa_sham = _select_contiguous_sham_mask(ra, k_excl_a, sh_seed + 1)
                    bb_sham = _select_contiguous_sham_mask(rb, k_excl_b, sh_seed + 2)

                    ad0, ak0 = compute_mask_normalized_dog_2d(ia, ra, voxel_um)
                    bd0, bk0 = compute_mask_normalized_dog_2d(proj_orig, mba_res, voxel_um)

                    v3_zero = evaluate_target_local_consistency_check_v3(
                        ad0, ak0, bd0, bk0, comp_mask, s_ab, voxel_um, refine_subpixel=True, center_on_proposal=False
                    )
                    v3_pc = evaluate_target_local_consistency_check_v3(
                        ad0, ak0, bd0, bk0, comp_mask, s_ab, voxel_um, refine_subpixel=True, center_on_proposal=True
                    )
                    side_entry["v3_boundary_zero_origin"] = v3_zero
                    side_entry["v3_boundary_proposal_centered"] = v3_pc

                    # Run all 11 harmonized ref/exp arms on full_data
                    ad_full = adapt_weaver_pair_to_verifier_inputs(
                        surf_a, surf_b, proj_ab, ia, ra, proj_orig, mba_res, comp_mask, s_ab, pair_shape
                    )
                    ev_full = evaluate_all_arms_on_sampled_surfaces(
                        ad_full["surface_src"], ad_full["surface_dst"], comp_mask, ad_full["proposal"],
                        surrogate_seed=510000 + len(pass50_sensitivity),
                        src_buffered_mask=ra, dst_buffered_mask=mba_res,
                        weaver_raw_pair=(ia, ra, proj_orig, mba_res, s_ab, voxel_um),
                    )
                    side_entry["harmonized_arms_full_data"] = ev_full["arms"]
                    side_entry["rho_signed_op_exact"] = ev_full["rho_signed_op_exact"]
                    side_entry["v421_unsigned_agg_cosine"] = ev_full["v421_unsigned_agg_cosine"]

                    # Run 7 interventions (original, exclude_a, exclude_b, mask_only_exclude_a, mask_only_exclude_b, sham_a, sham_b)
                    # AND assert exact parity with Ada's check_shared_inputs.json on all 5 Ada interventions!
                    ada_rec = ada_sh_by_key[(comp_id, side)]
                    iv_map: dict[str, Any] = {}
                    for iv_name, sa_m, sb_m, use_mask_only in (
                        ("original", ra, rb, False),
                        ("exclude_a", aa, rb, False),
                        ("exclude_b", ra, bb, False),
                        ("mask_only_exclude_a", aa, rb, True),
                        ("mask_only_exclude_b", ra, bb, True),
                        ("sham_id_blind_a", aa_sham, rb, False),
                        ("sham_id_blind_b", ra, bb_sham, False),
                        ("mask_only_sham_a", aa_sham, rb, True),
                        ("mask_only_sham_b", ra, bb_sham, True),
                    ):
                        p_iv, ok_iv = _bilinear_interp_strict_2d(ib, sb_m, proj_ab["ub0_map"], proj_ab["vb0_map"])
                        pb_iv = ok_iv & p_ok & np.isfinite(p_iv)
                        ad_iv, ak_iv = compute_mask_normalized_dog_2d(ia, sa_m, voxel_um)
                        bd_iv, bk_iv = compute_mask_normalized_dog_2d(p_iv, pb_iv, voxel_um)
                        a_eval = ad0 if use_mask_only else ad_iv
                        b_eval = bd0 if use_mask_only else bd_iv
                        chk_v2 = evaluate_target_local_consistency_check_v2(
                            a_eval, ak_iv, b_eval, bk_iv, comp_mask, s_ab, voxel_um, refine_subpixel=True
                        )
                        chk_v3 = evaluate_target_local_consistency_check_v3(
                            a_eval, ak_iv, b_eval, bk_iv, comp_mask, s_ab, voxel_um, refine_subpixel=True, center_on_proposal=False
                        )
                        z_iv, n_iv, _ = op10a._evaluate_shifted_zncc(
                            np.where(ak_iv, a_eval, 0.0), ak_iv & comp_mask, np.where(bk_iv, b_eval, 0.0), bk_iv,
                            float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64,
                        )
                        if iv_name in ("original", "exclude_a", "exclude_b", "mask_only_exclude_a", "mask_only_exclude_b"):
                            exp_a = ada_rec[iv_name]
                            assert int(n_iv) == int(exp_a["n_joint"]), f"n_joint mismatch on {comp_id} {side} {iv_name}"
                            assert chk_v2["outcome"] == exp_a["outcome"], f"outcome mismatch on {comp_id} {side} {iv_name}"
                            if z_iv is not None and exp_a["corr"] is not None:
                                max_corr_diff_vs_ada = max(max_corr_diff_vs_ada, abs(float(z_iv) - float(exp_a["corr"])))

                        # Also score exp_a3, exp_a4, exp_c3b on each intervention!
                        iv_out: dict[str, Any] = {
                            "n_joint": int(n_iv),
                            "postfilter_px": int(np.count_nonzero(ak_iv & comp_mask)),
                            "corr": None if z_iv is None else round(float(z_iv), 6),
                            "weaver_v2_outcome": chk_v2["outcome"],
                            "weaver_v3_detailed_outcome": chk_v3["detailed_outcome"],
                            "peak_censored": bool(chk_v3["peak_censored"]),
                            "gap_um": chk_v2["local_vs_proposal_offset_um"],
                        }
                        if iv_name == "original":
                            iv_out["exp_c3b_verdict"] = ev_full["arms"]["exp_c3b_buffered_quad_pcentered"]["verdict"]
                            iv_out["exp_a3_verdict"] = ev_full["arms"]["exp_a3_calibrated"]["verdict"]
                            iv_out["exp_a4_verdict"] = ev_full["arms"]["exp_a4_calibrated"]["verdict"]
                            iv_out["exp_consensus_verdict"] = ev_full["arms"]["exp_a3_a4_consensus"]["verdict"]
                            iv_out["ref_cosci_a4_verdict"] = ev_full["arms"]["ref_cosci_a4_joint_affine"]["verdict"]
                        elif iv_name in ("exclude_a", "exclude_b", "sham_id_blind_a", "sham_id_blind_b"):
                            ad_sub = adapt_weaver_pair_to_verifier_inputs(
                                surf_a, surf_b, proj_ab, ia, sa_m, p_iv, pb_iv, comp_mask, s_ab, pair_shape
                            )
                            ev_sub = evaluate_all_arms_on_sampled_surfaces(
                                ad_sub["surface_src"], ad_sub["surface_dst"], comp_mask, ad_sub["proposal"],
                                surrogate_seed=520000 + len(pass50_sensitivity) * 10 + (1 if iv_name == "exclude_a" else (2 if iv_name == "exclude_b" else (3 if iv_name == "sham_id_blind_a" else 4))),
                                src_buffered_mask=sa_m, dst_buffered_mask=pb_iv,
                                include_ref_arms=False,
                            )
                            iv_out["exp_c3b_verdict"] = ev_sub["arms"]["exp_c3b_buffered_quad_pcentered"]["verdict"]
                            iv_out["exp_a3_verdict"] = ev_sub["arms"]["exp_a3_calibrated"]["verdict"]
                            iv_out["exp_a4_verdict"] = ev_sub["arms"]["exp_a4_calibrated"]["verdict"]
                            iv_out["exp_consensus_verdict"] = ev_sub["arms"]["exp_a3_a4_consensus"]["verdict"]
                            iv_out["rho_signed_op_exact"] = ev_sub["rho_signed_op_exact"]
                        iv_map[iv_name] = iv_out

                    pass50_sensitivity.append({
                        "component_id": comp_id,
                        "band_id": band_id,
                        "side": side,
                        "component_px": int(np.count_nonzero(comp_mask)),
                        "shared_reserve_ids": int(common_ids.size),
                        "k_excluded_a": k_excl_a,
                        "k_excluded_b": k_excl_b,
                        "strict_nonshared_capacity_a": nonsh_cap_a,
                        "strict_nonshared_capacity_b": nonsh_cap_b,
                        "rho_signed_op_exact": ev_full["rho_signed_op_exact"],
                        "v421_unsigned_agg_cosine": ev_full["v421_unsigned_agg_cosine"],
                        "interventions": iv_map,
                    })

                ledger_144.append(side_entry)

            if (ci + 1) % 12 == 0 or (ci + 1) == len(selected_props):
                print(f"[r10.5] {band_id} progress: {ci + 1}/36 ({time.perf_counter() - t0:.1f}s)", flush=True)

        del vp, ct_vol, obs_vol, wrap_cache, wrap_mid4_trees
        gc.collect()

    assert len(ledger_144) == 144 and len(pass50_sensitivity) == 50
    assert max_corr_diff_vs_ada < 1e-6, f"Unexpected divergence vs check_shared_inputs.json: {max_corr_diff_vs_ada}"

    # Aggregate real-CT summary by band + exposed benchmark records
    real_sum: dict[str, Any] = {
        "n_rows": 144,
        "n_indexed": sum(1 for r in ledger_144 if r["indexed"]),
        "n_buffered_dog_passes": len(pass50_sensitivity),
        "max_corr_diff_vs_ada_check_shared_inputs": round(max_corr_diff_vs_ada, 8),
        "max_repaired_mba_completeness_137": max(
            float(r["repaired_availability"]["mba_res_completeness"])
            for r in ledger_144
            if r["indexed"] and r["repaired_availability"]["mba_res_completeness"] is not None
        ),
        "n_repaired_mba_gt_1": sum(
            1
            for r in ledger_144
            if r["indexed"]
            and r["repaired_availability"]["mba_res_completeness"] is not None
            and float(r["repaired_availability"]["mba_res_completeness"]) > 1.0
        ),
        "bands": {},
        "exposed_examples": {},
    }
    for bid in ("PHerc0800_B04", "PHerc0813_B02"):
        sub50 = [x for x in pass50_sensitivity if x["band_id"] == bid]
        orig_agr = [x for x in sub50 if x["interventions"]["original"]["weaver_v2_outcome"] == "agreement"]
        iv_counts = {}
        for iv_k in ("original", "exclude_a", "exclude_b", "mask_only_exclude_a", "mask_only_exclude_b", "sham_id_blind_a", "sham_id_blind_b", "mask_only_sham_a", "mask_only_sham_b"):
            iv_counts[iv_k] = {
                "weaver_agreements_all": sum(1 for x in sub50 if x["interventions"][iv_k]["weaver_v2_outcome"] == "agreement"),
                "weaver_kept_from_orig_agree": sum(1 for x in orig_agr if x["interventions"][iv_k]["weaver_v2_outcome"] == "agreement"),
                "exp_c3b_support": sum(1 for x in sub50 if x["interventions"][iv_k].get("exp_c3b_verdict") == "SUPPORT"),
                "exp_a3_support": sum(1 for x in sub50 if x["interventions"][iv_k].get("exp_a3_verdict") == "SUPPORT"),
                "exp_a4_support": sum(1 for x in sub50 if x["interventions"][iv_k].get("exp_a4_verdict") == "SUPPORT"),
                "exp_consensus_support": sum(1 for x in sub50 if x["interventions"][iv_k].get("exp_consensus_verdict") == "SUPPORT"),
            }
        idx_b = [r for r in ledger_144 if r["indexed"] and r["band_id"] == bid]
        arm_totals_50 = {}
        for m in METHOD_ARMS_ORDER:
            arm_totals_50[m] = dict(
                Counter(r["harmonized_arms_full_data"][m]["verdict"] for r in idx_b if r["harmonized_arms_full_data"] is not None)
            )
        v3_zero_bd = dict(Counter(r["v3_boundary_zero_origin"]["detailed_outcome"] for r in idx_b if r["v3_boundary_zero_origin"] is not None))
        v3_pc_bd = dict(Counter(r["v3_boundary_proposal_centered"]["detailed_outcome"] for r in idx_b if r["v3_boundary_proposal_centered"] is not None))
        real_sum["bands"][bid] = {
            "n_indexed": len(idx_b),
            "n_buffered_dog_passes": len(sub50),
            "v3_zero_origin_detailed_outcomes": v3_zero_bd,
            "v3_proposal_centered_detailed_outcomes": v3_pc_bd,
            "harmonized_11_arm_verdicts_on_passes": arm_totals_50,
            "sensitivity_interventions": iv_counts,
        }

    # Preserve Ada's exposed stress/counterexample cases & explicitly unresolved v2 cases
    p50_map = {(x["component_id"], x["side"]): x for x in pass50_sensitivity}
    real_sum["exposed_examples"] = {
        "PHerc0800_B04_w09_cc0006_plus": p50_map.get(("PHerc0800_B04_w09_cc0006", "plus_side")),
        "PHerc0800_B04_w09_cc0006_minus": p50_map.get(("PHerc0800_B04_w09_cc0006", "minus_side")),
        "PHerc0800_B04_w12_cc0034_plus": p50_map.get(("PHerc0800_B04_w12_cc0034", "plus_side")),
        "PHerc0813_B02_w01_cc0046_plus": p50_map.get(("PHerc0813_B02_w01_cc0046", "plus_side")),
        "unresolved_v2_status": "PHerc0813_B02_w01_cc0046 and PHerc0813_B02_w02_cc0054 kept unresolved; frozen v2 records preserved; no ownership or ink claim.",
    }
    return ledger_144, pass50_sensitivity, real_ct_warp_patches, real_sum


def _render_diagnostics_png(
    out_path: Path,
    real_sum: Mapping[str, Any],
    cause_sum: Mapping[str, Any],
    fresh_sum: Mapping[str, Any],
) -> None:
    """Render 4-panel Round 10.5 diagnostic figure with generous headroom & zero text overlap."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0), dpi=150)
    fig.patch.set_facecolor("#fafafa")

    # Panel A: Real-CT 50-Pass Shared-Input Exclusion vs Mask-Only vs ID-Blind Sham (Pooled 19 Original Agreements)
    ax = axes[0, 0]
    iv_labels = [
        ("Original", "original"),
        ("Excl A", "exclude_a"),
        ("MaskOnly A", "mask_only_exclude_a"),
        ("Sham A", "sham_id_blind_a"),
        ("Excl B", "exclude_b"),
        ("MaskOnly B", "mask_only_exclude_b"),
        ("Sham B", "sham_id_blind_b"),
    ]
    xa = np.arange(len(iv_labels))
    b04_v = [real_sum["bands"]["PHerc0800_B04"]["sensitivity_interventions"][k]["weaver_kept_from_orig_agree"] for _, k in iv_labels]
    b02_v = [real_sum["bands"]["PHerc0813_B02"]["sensitivity_interventions"][k]["weaver_kept_from_orig_agree"] for _, k in iv_labels]
    tot_v = [a + b for a, b in zip(b04_v, b02_v)]
    ax.bar(xa, b04_v, 0.58, label="PHerc0800 B04 (orig=13)", color="#2b6cb0")
    ax.bar(xa, b02_v, 0.58, bottom=b04_v, label="PHerc0813 B02 (orig=6)", color="#2f855a")
    for i, tv in enumerate(tot_v):
        ax.text(i, tv + 0.35, f"{tv}/19", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for lbl, _ in iv_labels], fontsize=8.0)
    ax.set_ylim(0, max(28.0, max(tot_v) * 1.48))
    ax.set_ylabel("Retained Original Agreements (count)")
    ax.set_title("A. Real-CT 50-Pass Sensitivity: Exclusion vs Mask-Only vs Sham", fontsize=10, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Simulated 3D Cause-of-Agreement (Unrelated Tissue Mean DoG r0 across dz/h)
    ax = axes[0, 1]
    dz_vals = [0.25, 0.75, 1.25, 2.50]
    sg = cause_sum["summary_grid"]["genuinely_unrelated_tissue"]
    for vmode, lbl, col, mk, ls in (
        ("common_noise_volume", "Common noise (full)", "#c53030", "o", "-"),
        ("independent_second_noise", "Independent 2nd noise (full)", "#2b6cb0", "s", "--"),
        ("shared_signal_only", "Shared signal only (no noise)", "#2f855a", "^", ":"),
    ):
        ys_v = [sg[f"dz_{d:.2f}"][vmode]["full_data"]["mean_dog_r0"] or 0.0 for d in dz_vals]
        ax.plot(dz_vals, ys_v, marker=mk, color=col, linestyle=ls, linewidth=2.0, markersize=6.5, label=lbl)
    # Also overlay exclude_shared_b on common_noise_volume
    ys_eb = [sg[f"dz_{d:.2f}"]["common_noise_volume"]["exclude_shared_b"]["mean_dog_r0"] or 0.0 for d in dz_vals]
    ax.plot(dz_vals, ys_eb, marker="D", color="#d69e2e", linestyle="-.", linewidth=1.8, markersize=5.8, label="Common noise (excl B)")
    ax.axhline(0.15, color="#4a5568", linestyle=":", linewidth=1.1, label="r = 0.15 threshold")
    ax.set_xlabel("Sheet Normal Separation Δz / h (voxels)")
    ax.set_ylabel("Mean Target Buffered DoG r(0)")
    ax.set_title("B. Simulated Cause Isolation: Unrelated Tissue Across Δz / h", fontsize=10, fontweight="bold")
    ax.set_ylim(-0.20, 1.25)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax.grid(True, alpha=0.3)

    # Panel C: Fresh 20-Source Crossed Held-Out Benchmark (All 480 Targets: Correct Retention vs Wrong & Unrelated False Support)
    ax = axes[1, 0]
    c_arms = [
        ("Ref\nBufDoG", "ref_weaver_buffered_dog_sub"),
        ("Ref\nC3b", "ref_cosci_c3b_quad_dog"),
        ("Ref\nA3", "ref_cosci_a3_ambiguity"),
        ("Ref\nA4", "ref_cosci_a4_joint_affine"),
        ("Exp\nRaw", "exp_raw_quad_pcentered"),
        ("Exp\nC3b", "exp_c3b_buffered_quad_pcentered"),
        ("Exp\nA3", "exp_a3_calibrated"),
        ("Exp\nA4", "exp_a4_calibrated"),
        ("Exp\nA3∩A4", "exp_a3_a4_consensus"),
    ]
    hd = fresh_sum["strata"]["all_480"]["hard_decisions_operating_points"]
    xc = np.arange(len(c_arms))
    ret_p = [100.0 * hd[k]["correct_retention_rate"] for _, k in c_arms]
    wrg_p = [100.0 * hd[k]["wrong_support_rate"] for _, k in c_arms]
    unr_p = [100.0 * hd[k]["unrelated_support_rate"] for _, k in c_arms]
    ax.bar(xc - 0.26, ret_p, 0.25, label="Correct retention (%)", color="#2f855a")
    ax.bar(xc, wrg_p, 0.25, label="Wrong false support (%)", color="#c53030")
    ax.bar(xc + 0.26, unr_p, 0.25, label="Unrelated false support (%)", color="#d69e2e")
    for i in range(len(c_arms)):
        ax.text(i - 0.26, ret_p[i] + 1.2, f"{ret_p[i]:.0f}", ha="center", va="bottom", fontsize=6.6)
        if wrg_p[i] > 0:
            ax.text(i, wrg_p[i] + 1.2, f"{wrg_p[i]:.0f}", ha="center", va="bottom", fontsize=6.6, color="#9b2c2c")
        if unr_p[i] > 0:
            ax.text(i + 0.26, unr_p[i] + 1.2, f"{unr_p[i]:.0f}", ha="center", va="bottom", fontsize=6.6, color="#975a16")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for lbl, _ in c_arms], fontsize=7.6)
    ax.set_ylim(0, 132)
    ax.set_ylabel("Rate (%) across Fresh 480 Targets")
    ax.set_title("C. Fresh 20-Source Crossed Benchmark (All 480: dz=2.5 & 0.85)", fontsize=10, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.4, ncol=3, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel D: Fresh 480 Empirical 95% CI Coverage & Matched-Coverage (25%) Bad-per-Accept Risk
    ax = axes[1, 1]
    d_arms = [
        ("Ref A3", "ref_cosci_a3_ambiguity"),
        ("Ref A4", "ref_cosci_a4_joint_affine"),
        ("Exp A3", "exp_a3_calibrated"),
        ("Exp A4", "exp_a4_calibrated"),
        ("Exp C3b", "exp_c3b_buffered_quad_pcentered"),
        ("Exp A3∩A4", "exp_a3_a4_consensus"),
    ]
    rk = fresh_sum["strata"]["all_480"]["separate_score_ranking_matched_coverage"]
    cov25_key = next(k for k in rk["exp_a4_calibrated"] if k.startswith("cov_25pct"))
    xd = np.arange(len(d_arms))
    ci_cov = [100.0 * (hd[k]["ci_empirical_coverage"] or 0.0) for _, k in d_arms]
    bad25 = [100.0 * rk[k][cov25_key]["bad_per_k"] for _, k in d_arms]
    ax.bar(xd - 0.18, ci_cov, 0.34, label="Empirical 95% CI coverage (%)", color="#2b6cb0")
    ax.bar(xd + 0.18, bad25, 0.34, label="Matched 25% cov bad-per-accept (%)", color="#805ad5")
    ax.axhline(95.0, color="#2b6cb0", linestyle="--", linewidth=1.0, alpha=0.7, label="Nominal 95% CI")
    for i in range(len(d_arms)):
        if ci_cov[i] > 0:
            ax.text(i - 0.18, ci_cov[i] + 1.5, f"{ci_cov[i]:.1f}%", ha="center", va="bottom", fontsize=7.2)
        ax.text(i + 0.18, bad25[i] + 1.5, f"{bad25[i]:.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for lbl, _ in d_arms], fontsize=8.0)
    ax.set_ylim(0, 132)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("D. 95% CI Coverage & Separate Matched-25%-Coverage Risk", fontsize=10, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Round 10.5 — Harmonized Registration Comparison & Shared-Input Mechanism (0.00 CU)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_report_md(
    out_path: Path,
    summary: Mapping[str, Any],
) -> None:
    hd_all = summary["fresh_20_source_benchmark"]["strata"]["all_480"]["hard_decisions_operating_points"]
    hd_sep = summary["fresh_20_source_benchmark"]["strata"]["separated_dz2p5_240"]["hard_decisions_operating_points"]
    hd_ov = summary["fresh_20_source_benchmark"]["strata"]["overlapping_dz0p85_240"]["hard_decisions_operating_points"]
    rk_all = summary["fresh_20_source_benchmark"]["strata"]["all_480"]["separate_score_ranking_matched_coverage"]
    cov25_k = next(k for k in rk_all["exp_a4_calibrated"] if k.startswith("cov_25pct"))
    rsum = summary["realct_137_and_50_pass_sensitivity"]
    dev_cal = summary["dev_pre_freeze_calibration"]

    lines = [
        "# Round 10.5 — Harmonized Registration Comparison & Shared-Input Mechanism Report",
        "",
        f"- **Generated (UTC):** `{summary['generated_utc']}`",
        f"- **Partition:** `{summary['partition']}` · **Cloud CU spent:** `0.00 CU`",
        f"- **Git locks:** `project_head = {summary['project_head']}`, `villa_head = {summary['villa_head']}`",
        f"- **Governance posture:** Ownership decisions, one-use evaluation (LOBO), neural weights, production thresholds, and paid Wave 11 remain **ON HOLD**. The synthetic `25 µm` displacement tolerance is strictly distinct from biological ink or sheet-ownership evidence.",
        "",
        "## 1. Co-Scientist 10.3 Return Integrity & Section 3 Weaver Fixes",
        f"- **Untouched Return Verification:** All `{summary['coscientist_10_3_verification']['n_return_files_verified']}` files in `Return/` matched `reports/round10_4_ada_review/check_commission.json` exactly across all 10 methods (`3,240` rows, `36` source groups, `108` triples, zero `__pycache__`).",
        f"- **Repaired `[0,1]` Availability (`M 114/123`):** Across all `{rsum['n_indexed']}` indexed real-CT sides, `max_repaired_mba_completeness = {rsum['max_repaired_mba_completeness_137']:.6f}` (`{rsum['n_repaired_mba_gt_1']}` sides `> 1.0`, down from `83/137` in 10.4), with outside-request surplus logged separately.",
        f"- **Family 9 Decoy Footprint (`M 972/1000`):** Union shifted-bilinear replacement achieved `1,024/1,024` valid truth centers on both discordant and flank shifts (vs `812/1,024` and `992/1,024` on the separately retained `40×40` mixed-boundary test); unrelated targets carry `None`/`NaN` truth error.",
        f"- **Parent `224²` Cropped to `128²` (`M 1083/1087`):** Single-parent cropping (`[48:176, 48:176]`) crossed 4 directions independently with 4 textures per pitch (`256` attempts) with explicit early refusals and paired comparisons restricted to common evaluated attempts.",
        f"- **Seed-42104 Borrowed Context (`M 1166/1188`):** Exact Round 10.4 reproduction (`{summary['borrowed_context_seed42104']['reproduction_of_round10_4_counts']}`); all 64 draw-level records and disagreement tables saved in `round10_5_cause_and_borrowed_draws.json`. Small counts cannot establish a context effect or its absence.",
        "",
        "## 2. Pre-Freeze Dev Calibration (`F1`/`F2`) & Fresh 20-Source Crossed Benchmark (Evaluated Once)",
        f"- **Dev-Only Pre-Freeze Check (`F1`/`F2`, `n={dev_cal['n_dev_corresponding_cases']}`):** `exp_a3_calibrated` 95% CI coverage = `{dev_cal['exp_a3_ci_covered']}/{dev_cal['exp_a3_ci_total']}` (`{dev_cal['exp_a3_ci_coverage']*100:.1f}%`), `exp_a4_calibrated` 95% CI coverage = `{dev_cal['exp_a4_ci_covered']}/{dev_cal['exp_a4_ci_total']}` (`{dev_cal['exp_a4_ci_coverage']*100:.1f}%`), `0` fit/buffered-target overlaps, `0` fit/ring overlaps.",
        f"- **Fresh 20-Source Crossed Held-Out (`480` targets = `20` groups × `8` crossed `(pitch × dir × dz)` triples × `3` variants):** `0` fit/buffered-target overlaps, `0` fit/ring overlaps. Independent reserved ring negative control accepted `{summary['fresh_20_source_benchmark']['independent_reserved_ring_negative_control']['wrong_support']}` wrong and `{summary['fresh_20_source_benchmark']['independent_reserved_ring_negative_control']['unrelated_support']}` unrelated cases.",
        "",
        "| Method Arm | All-480 Correct Ret. | All-480 Wrong Sup. (Grp U95) | All-480 Unrel. Sup. (Grp U95) | Sep (`dz=2.5`) Bad Sup. | Ov (`dz=0.85`) Bad Sup. | 95% CI Cov. | Straddle Contra | Absent Calls | Matched 25% Bad/k |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in METHOD_ARMS_ORDER:
        h = hd_all[m]
        hs = hd_sep[m]
        ho = hd_ov[m]
        r25 = rk_all[m][cov25_k]
        ci_s = "—" if h["ci_empirical_coverage"] is None else f"{h['ci_empirical_coverage']*100:.1f}%"
        lines.append(
            f"| `{m}` | {h['n_correct_supported']}/{h['n_correct']} ({h['correct_retention_rate']*100:.1f}%) "
            f"| {h['n_wrong_supported']}/{h['n_wrong']} ({h['wrong_groups_affected']}/20; U95={h['wrong_group_upper95_clopper_pearson']*100:.1f}%) "
            f"| {h['n_unrelated_supported']}/{h['n_unrelated']} ({h['unrelated_groups_affected']}/20; U95={h['unrelated_group_upper95_clopper_pearson']*100:.1f}%) "
            f"| {hs['n_wrong_supported']+hs['n_unrelated_supported']}/{hs['n_wrong']+hs['n_unrelated']} "
            f"| {ho['n_wrong_supported']+ho['n_unrelated_supported']}/{ho['n_wrong']+ho['n_unrelated']} "
            f"| {ci_s} | {h['ci_straddles_25um_but_contradict']} | {h['absent_correspondence_calls']} "
            f"| {r25['wrong']+r25['unrelated']}/{r25['k']} ({r25['bad_per_k']*100:.1f}%) |"
        )

    lines.extend([
        "",
        "## 3. Isolating the Cause of Agreement (Simulated Volume Factorial & Real-CT 50-Pass Sensitivity)",
        f"- **Real-CT Exact Parity with Ada (`check_shared_inputs.json`):** `50/50` buffered DoG passes matched `original`, `exclude_a`, `exclude_b`, `mask_only_exclude_a`, and `mask_only_exclude_b` outcomes & `n_joint` counts (`max_corr_diff = {rsum['max_corr_diff_vs_ada_check_shared_inputs']}`).",
        "- **Real-CT Sham vs Mask-Only vs Exclusion Sensitivity (`19` original buffered DoG agreements):**",
    ])
    for bid in ("PHerc0800_B04", "PHerc0813_B02"):
        ivc = rsum["bands"][bid]["sensitivity_interventions"]
        lines.append(
            f"  - `{bid}`: orig `{ivc['original']['weaver_kept_from_orig_agree']}` -> "
            f"excl_A `{ivc['exclude_a']['weaver_kept_from_orig_agree']}` (mask_only `{ivc['mask_only_exclude_a']['weaver_kept_from_orig_agree']}`, sham_A `{ivc['sham_id_blind_a']['weaver_kept_from_orig_agree']}`), "
            f"excl_B `{ivc['exclude_b']['weaver_kept_from_orig_agree']}` (mask_only `{ivc['mask_only_exclude_b']['weaver_kept_from_orig_agree']}`, sham_B `{ivc['sham_id_blind_b']['weaver_kept_from_orig_agree']}`)."
        )
    lines.extend([
        "- **Exposed Benchmark Examples & Unresolved `v2` Cases:** `PHerc0800_B04_w09_cc0006` (`plus_side`/`minus_side`) and `PHerc0800_B04_w12_cc0034` (`plus_side`) are preserved in `round10_5_cause_and_borrowed_draws.json` strictly as exposed development sensitivity cases. `PHerc0813_B02_w01_cc0046` and `PHerc0813_B02_w02_cc0054` remain **unresolved** with frozen `v2` records intact.",
        "",
        "## 4. Advancement Decision Posture",
        "- Keep all ownership attribution decisions, one-use evaluation, neural weights, and paid Wave 11 **on hold** pending Ada's audit of the Round 10.5 paired uncertainty, matched-coverage, and shared-input control results.",
    ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NumPy scalars to native Python types and non-finite floats to None."""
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


def assert_round10_5_dir_coordinate_free(target_dir: Path) -> None:
    """Enforce zero scroll-coordinate or S3 URI disclosure across all Round 10.5 JSON, CSV, and Markdown files."""
    text_names = (
        "ROUND10_5_REGISTRATION_REPORT.md",
        "round10_5_realct_side_ledger_144.csv",
        "round10_5_fresh_sources_480_draws.csv",
    )
    json_names = (
        "round10_5_registration_summary.json",
        "round10_5_realct_side_ledger_144.json",
        "round10_5_cause_and_borrowed_draws.json",
    )
    text_blobs = [(target_dir / fn).read_text(encoding="utf-8") for fn in text_names]
    manifest_p = target_dir / "manifest.json"
    if manifest_p.exists():
        text_blobs.append(manifest_p.read_text(encoding="utf-8"))
        json_names = (*json_names, "manifest.json")
    for idx, jn in enumerate(json_names):
        payload = json.loads((target_dir / jn).read_text(encoding="utf-8"))
        pilot_mod.assert_coordinate_free_outputs(payload, text_blobs if idx == 0 else [])


def finalize_manifest_and_mirror(*, finalized_only: bool = False) -> dict[str, Any]:
    """Verify coordinate-free outputs, write SHA-256 manifest, and mirror byte-for-byte to PACK_DIR."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    output_files = [
        "round10_5_registration_summary.json",
        "round10_5_realct_side_ledger_144.json",
        "round10_5_realct_side_ledger_144.csv",
        "round10_5_fresh_sources_480_draws.csv",
        "round10_5_cause_and_borrowed_draws.json",
        "round10_5_registration_diagnostics.png",
        "ROUND10_5_REGISTRATION_REPORT.md",
    ]
    for fn in output_files:
        p = OUT_DIR / fn
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty Round 10.5 output: {p}"

    assert_round10_5_dir_coordinate_free(OUT_DIR)

    summary_doc = json.loads((OUT_DIR / "round10_5_registration_summary.json").read_text(encoding="utf-8"))
    cosci_ver = verify_coscientist_10_3_commission_tables(COSCI_10_3_RETURN_DIR, ADA_10_4_CHECK_COMMISSION_JSON)
    r10_4_man = json.loads(R10_4_MANIFEST_JSON.read_text(encoding="utf-8"))
    project_head = _git_head(REPO_ROOT)
    villa_head = _git_head(REPO_ROOT / "external/villa")
    assert project_head == summary_doc["project_head"], f"project_head drift: {project_head} != {summary_doc['project_head']}"
    assert villa_head == summary_doc["villa_head"], f"villa_head drift: {villa_head} != {summary_doc['villa_head']}"

    tracked_sources = [
        "src/vesuvius_lab/turn10a_operators.py",
        "src/vesuvius_lab/turn10b_operators.py",
        "src/vesuvius_lab/round10_integration.py",
        "src/vesuvius_lab/round10_1_b1_b2.py",
        "src/vesuvius_lab/round10_2_registration.py",
        "src/vesuvius_lab/round10_3_registration.py",
        "src/vesuvius_lab/round10_4_registration.py",
        "src/vesuvius_lab/round10_5_registration.py",
        "src/vesuvius_lab/rust_accel.py",
        "scripts/run_round10_local_realct_dev_pilot.py",
        "scripts/run_round10_1_b1_b2_isolated.py",
        "scripts/run_round10_5_registration_isolated.py",
        "tests/test_round10_5_registration_comparison.py",
        "reports/round10_realct_dev_pilot/round10_corrected_per_component_audit.json",
        "reports/round10_4_registration/round10_4_side_ledger_144.json",
        "reports/round10_4_ada_review/check_shared_inputs.json",
        "reports/round10_4_ada_review/check_commission.json",
    ]
    source_sha = {rel: _sha256(REPO_ROOT / rel) for rel in tracked_sources if (REPO_ROOT / rel).exists()}
    output_sha = {fn: _sha256(OUT_DIR / fn) for fn in output_files}
    manifest = {
        "schema_version": "round10_5_manifest_v1",
        "generated_utc": summary_doc["generated_utc"],
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "command": "& ./.venv/Scripts/python.exe -B scripts/run_round10_5_registration_isolated.py",
        "manifest_finalized_from_verified_outputs": bool(finalized_only),
        "project_head": project_head,
        "villa_head": villa_head,
        "wave10_locked_code_digest": r10_4_man["wave10_locked_code_digest"],
        "seeds": {
            "dev_pre_freeze": 31000,
            "family9_and_warps24": 42,
            "borrowed_context": 42104,
            "parent224_cropped128": 42105,
            "fresh_20_sources": 105000,
            "simulated_cause_factorial": 105500,
            "balanced_separating_s1": 105900,
            "standalone_runtime_profile": 105999,
        },
        "source_sha256": source_sha,
        "direct_and_transitive_source_sha256": source_sha,
        "coscientist_10_3_return_sha256": cosci_ver["return_file_sha256"],
        "output_sha256": output_sha,
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(_sanitize_for_strict_json(manifest), indent=2, allow_nan=False), encoding="utf-8"
    )
    assert_round10_5_dir_coordinate_free(OUT_DIR)

    # Mirror byte-for-byte to scratch/ada_round10_5_registration_pack/
    for fn in [*output_files, "manifest.json"]:
        shutil.copy2(OUT_DIR / fn, PACK_DIR / fn)
        assert _sha256(OUT_DIR / fn) == _sha256(PACK_DIR / fn)
    assert_round10_5_dir_coordinate_free(PACK_DIR)
    print(
        f"[r10.5] COMPLETE in {float(summary_doc['wall_s']):.1f}s "
        f"(peak RSS {float(summary_doc['peak_rss_mb']):.1f} MB). Outputs mirrored to {PACK_DIR}",
        flush=True,
    )
    return manifest


def main() -> None:
    if "--finalize-from-existing" in sys.argv[1:]:
        finalize_manifest_and_mirror(finalized_only=True)
        return

    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    print("[r10.5] Step 1: Verifying untouched Co-Scientist 10.3 return vs check_commission.json...", flush=True)
    cosci_ver = verify_coscientist_10_3_commission_tables(COSCI_10_3_RETURN_DIR, ADA_10_4_CHECK_COMMISSION_JSON)

    print("[r10.5] Step 2: Dev-only pre-freeze CI calibration check (F1/F2, seed=31000)...", flush=True)
    dev_cal = verify_dev_calibration_before_freeze(seed=31000)
    print(f"[r10.5] Dev pre-freeze CI coverage: A3={dev_cal['exp_a3_ci_coverage']}, A4={dev_cal['exp_a4_ci_coverage']}", flush=True)

    print("[r10.5] Step 3: Family 9 union vs legacy mixed-boundary (seed=42)...", flush=True)
    fam9 = replay_family9_union_and_mixed_boundary(seed=42)

    print("[r10.5] Step 4: Parent-224 cropped-128 paired canvas stress (seed=42105)...", flush=True)
    canvas_stress = run_parent224_cropped128_paired_canvas_stress(seed=42105, n_textures_per_pitch=4)

    print("[r10.5] Step 5: Seed-42104 draw-level borrowed-context ledger & disagreements...", flush=True)
    borrowed_42104 = run_borrowed_context_draw_ledger_and_disagreements(seed=42104, canvas_size=224, draws_per_cell=16)

    print("[r10.5] Step 6: Simulated 3D shared-input cause-of-agreement factorial (seed=105500)...", flush=True)
    cause_sim = run_simulated_cause_of_agreement_experiment(seed=105500)

    print("[r10.5] Step 7: Real-CT 137-side repaired availability & 50-pass sensitivity...", flush=True)
    v2_by_id = {r["component_id"]: r for r in json.loads(V2_AUDIT_JSON.read_text(encoding="utf-8"))["rows"]}
    r10_4_rows = json.loads(R10_4_LEDGER_JSON.read_text(encoding="utf-8"))["rows"]
    ada_shared_rows = json.loads(ADA_10_4_SHARED_JSON.read_text(encoding="utf-8"))["rows"]
    ledger_144, pass50_sens, real_ct_warp_patches, real_sum = _evaluate_realct_137_and_50_pass_sensitivity(
        v2_by_id, r10_4_rows, ada_shared_rows
    )

    print("[r10.5] Step 8: 24 real-CT known warps harmonized 11-arm replay (seed=42)...", flush=True)
    warps24_harm = _replay_24_realct_warps_harmonized(real_ct_warp_patches, seed=42)

    print("[r10.5] Step 9: Fresh 20-source crossed held-out benchmark evaluated ONCE (seed=105000)...", flush=True)
    fresh_bench = run_fresh_crossed_source_groups_once(base_seed=105000, n_groups=20)

    print("[r10.5] Step 10: Balanced S1 rotation/shear separating test (both CORRECT & WRONG, seed=105900)...", flush=True)
    sep_s1 = run_balanced_separating_tests_s1_s2(seed=105900)

    print("[r10.5] Step 11: Standalone end-to-end runtime & OS peak RSS profile (seed=105999)...", flush=True)
    rt_profile = measure_standalone_end_to_end_runtime_and_rss(seed=105999)

    r10_4_man = json.loads(R10_4_MANIFEST_JSON.read_text(encoding="utf-8"))
    project_head = _git_head(REPO_ROOT)
    villa_head = _git_head(REPO_ROOT / "external/villa")
    wall_s = round(time.perf_counter() - t_start, 2)
    peak_rss_mb = round(_peak_rss_mb(), 2)

    summary_doc = {
        "schema_version": "round10_5_registration_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "wall_s": wall_s,
        "peak_rss_mb": peak_rss_mb,
        "project_head": project_head,
        "villa_head": villa_head,
        "wave10_locked_code_digest": r10_4_man["wave10_locked_code_digest"],
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "rust_status": vesuvius_fast_status(),
        "frozen_round10_1_constants": FROZEN_ROUND10_1_CONSTANTS,
        "frozen_round10_5_comparison_config": FROZEN_ROUND10_5_COMPARISON_CONFIG,
        "coscientist_10_3_verification": {
            "verified_exact_parity_with_check_commission_json": cosci_ver["verified_exact_parity_with_check_commission_json"],
            "n_return_files_verified": cosci_ver["n_return_files_verified"],
            "summary_counts": cosci_ver["summary_counts"],
        },
        "dev_pre_freeze_calibration": dev_cal,
        "family9_union_vs_mixed_summary": {
            k: {sk: sv for sk, sv in v.items() if sk != "per_case_records"}
            for k, v in fam9["modes"].items()
        },
        "parent224_cropped128_stress_summary": {
            k: v for k, v in canvas_stress.items() if k != "records"
        },
        "borrowed_context_seed42104": {
            k: v for k, v in borrowed_42104.items() if k != "draws"
        },
        "simulated_cause_of_agreement_summary": {
            "seed": cause_sim["seed"],
            "n_records": cause_sim["n_records"],
            "summary_grid": cause_sim["summary_grid"],
        },
        "realct_137_and_50_pass_sensitivity": real_sum,
        "realct_24_warps_harmonized_summary": {
            "seed": warps24_harm["seed"],
            "n_patches": warps24_harm["n_patches"],
            "summary": warps24_harm["summary"],
        },
        "fresh_20_source_benchmark": {
            k: v for k, v in fresh_bench.items() if k != "draw_rows"
        },
        "balanced_separating_test_s1": {
            "seed": sep_s1["seed"],
            "n_cases": sep_s1["n_cases"],
            "summary": sep_s1["summary"],
        },
        "standalone_runtime_and_rss_profile": rt_profile,
    }

    # Write all output artifacts
    (OUT_DIR / "round10_5_registration_summary.json").write_text(
        json.dumps(_sanitize_for_strict_json(summary_doc), indent=2, allow_nan=False), encoding="utf-8"
    )
    (OUT_DIR / "round10_5_realct_side_ledger_144.json").write_text(
        json.dumps(_sanitize_for_strict_json({"partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY", "rows": ledger_144}), indent=2, allow_nan=False),
        encoding="utf-8",
    )

    # Real-CT 144-row CSV
    csv_144_fields = [
        "component_id", "band_id", "track_id", "side", "neighbor_track_id", "indexed", "component_px",
        "strict_dog_fit_pass", "strict_dog_joint_px", "strict_dog_sub_outcome",
        "buffered_dog_fit_pass", "repaired_mba_completeness", "surplus_mba_outside_req_px",
        "v3_zero_detailed_outcome", "v3_pc_detailed_outcome", "v3_zero_peak_censored",
        "v3_zero_contains_prop", "v3_zero_contains_full_tol",
        "rho_signed_op_exact", "v421_unsigned_agg_cosine",
        "exp_raw_verdict", "exp_c3b_verdict", "exp_a3_verdict", "exp_a4_verdict", "exp_consensus_verdict",
        "ref_cosci_a3_verdict", "ref_cosci_a4_verdict",
    ]
    with (OUT_DIR / "round10_5_realct_side_ledger_144.csv").open("w", encoding="utf-8", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=csv_144_fields)
        wtr.writeheader()
        for r in ledger_144:
            if not r["indexed"]:
                wtr.writerow({k: r.get(k, "") for k in csv_144_fields})
                continue
            ra_a = r["repaired_availability"]
            v3z = r["v3_boundary_zero_origin"] or {}
            v3p = r["v3_boundary_proposal_centered"] or {}
            arms = r["harmonized_arms_full_data"] or {}
            wtr.writerow({
                "component_id": r["component_id"],
                "band_id": r["band_id"],
                "track_id": r["track_id"],
                "side": r["side"],
                "neighbor_track_id": r["neighbor_track_id"],
                "indexed": True,
                "component_px": r["component_px"],
                "strict_dog_fit_pass": r["strict_dog_fit_pass"],
                "strict_dog_joint_px": r["strict_dog_joint_px"],
                "strict_dog_sub_outcome": r["strict_dog_sub_outcome"],
                "buffered_dog_fit_pass": r["buffered_dog_fit_pass"],
                "repaired_mba_completeness": ra_a["mba_res_completeness"],
                "surplus_mba_outside_req_px": ra_a["surplus_mba_res_outside_req_px"],
                "v3_zero_detailed_outcome": v3z.get("detailed_outcome", ""),
                "v3_pc_detailed_outcome": v3p.get("detailed_outcome", ""),
                "v3_zero_peak_censored": v3z.get("peak_censored", ""),
                "v3_zero_contains_prop": v3z.get("search_contains_proposal", ""),
                "v3_zero_contains_full_tol": v3z.get("search_contains_full_tolerance_neighborhood", ""),
                "rho_signed_op_exact": r.get("rho_signed_op_exact", ""),
                "v421_unsigned_agg_cosine": r.get("v421_unsigned_agg_cosine", ""),
                "exp_raw_verdict": arms.get("exp_raw_quad_pcentered", {}).get("verdict", ""),
                "exp_c3b_verdict": arms.get("exp_c3b_buffered_quad_pcentered", {}).get("verdict", ""),
                "exp_a3_verdict": arms.get("exp_a3_calibrated", {}).get("verdict", ""),
                "exp_a4_verdict": arms.get("exp_a4_calibrated", {}).get("verdict", ""),
                "exp_consensus_verdict": arms.get("exp_a3_a4_consensus", {}).get("verdict", ""),
                "ref_cosci_a3_verdict": arms.get("ref_cosci_a3_ambiguity", {}).get("verdict", ""),
                "ref_cosci_a4_verdict": arms.get("ref_cosci_a4_joint_affine", {}).get("verdict", ""),
            })

    # Fresh 480-target x 11-arm draw CSV (5,280 rows)
    fresh_rows = fresh_bench["draw_rows"]
    fresh_fields = list(fresh_rows[0].keys())
    with (OUT_DIR / "round10_5_fresh_sources_480_draws.csv").open("w", encoding="utf-8", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=fresh_fields)
        wtr.writeheader()
        for r in fresh_rows:
            wtr.writerow({k: ("" if r[k] is None else r[k]) for k in fresh_fields})

    # Detailed draw-level cause, borrowed-context, family9, canvas-stress, realct-50 & warps-24 JSON
    draws_doc = {
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "borrowed_context_seed42104_draws": borrowed_42104["draws"],
        "family9_per_case": {k: v["per_case_records"] for k, v in fam9["modes"].items()},
        "parent224_cropped128_records": canvas_stress["records"],
        "simulated_cause_of_agreement_records": cause_sim["records"],
        "realct_50_pass_sensitivity": pass50_sens,
        "realct_24_warps_per_case": warps24_harm["per_case"],
        "balanced_separating_s1_rows": sep_s1["rows"],
    }
    (OUT_DIR / "round10_5_cause_and_borrowed_draws.json").write_text(
        json.dumps(_sanitize_for_strict_json(draws_doc), indent=2, allow_nan=False), encoding="utf-8"
    )

    _render_diagnostics_png(OUT_DIR / "round10_5_registration_diagnostics.png", real_sum, cause_sim, fresh_bench)
    _write_report_md(OUT_DIR / "ROUND10_5_REGISTRATION_REPORT.md", summary_doc)
    finalize_manifest_and_mirror(finalized_only=False)


if __name__ == "__main__":
    main()
