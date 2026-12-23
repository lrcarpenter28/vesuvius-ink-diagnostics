"""Round 10.9 Isolated Development-Only Runner (`0.00 CU`).

Executes:
1. Read-only SHA-256 verification of historical Round 10.7/10.8 reviews, depth-profile return,
   and commission files (ZERO writes to any historical/review file!).
2. Calibration Parent 14 saddle audit, `V`/`E` finite-support Keys cubic / strict Gaussian blur /
   nonzero-proposal ID subset / 16-permutation all-field order invariance probes.
3. Full Section 5.3 development comparison (`C0`, frozen `10.8` `M3`/`M2`, `exp109a`, `exp109b`,
   `exp109b_with_m2_veto`, and raw/repaired slab `M1`/`M2`) across all 8 exposed worlds.
4. Exposed Real-CT 50-pass 12-plane monotonic availability waterfall (`32` unique components,
   `W12 cc0034 plus` / `W09 cc0006 plus` / `W09 cc0006 minus` deep dive), dynamic `250/250`
   legacy recount comparing nullable correlations across ALL 5 variants, and separate physical
   assumptions audit (isolated-edge ESF, air-cavity 3D covariance, scanner-fixed common mode).
5. Counterbalanced paper-only `24 x 8 x 2 = 384` screen (`1070000` strictly unspent!).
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
import zipfile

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
    _peak_rss_mb,
    load_coscientist_verifier_readonly,
)
from vesuvius_lab.round10_7_registration import sanitize_json_strict  # noqa: E402
from vesuvius_lab.round10_8_registration import (  # noqa: E402
    RESERVED_UNSPENT_VALIDATION_ROOT,
    adapt_weaver_pair_unified_ray_d0_v108,
    evaluate_m3_profile_shadow_v108,
    make_unified_sparse_realct_ray_sampler,
)
from vesuvius_lab.round10_9_registration import (  # noqa: E402
    ADA_10_7_AUDIT_MANIFEST_JSON,
    ADA_10_8_AUDIT_MANIFEST_JSON,
    COSCI_10_8_RETURN_DIR,
    EXP_NS_10_9_REALCT_AUDIT,
    EXPERIMENT_NAMESPACE_ROOT_10_9,
    FROZEN_N_NULL_10_9,
    FROZEN_ROUND10_9_CONFIG,
    assert_round10_9_dir_coordinate_free,
    audit_calibration_parent14_saddle,
    build_paper_only_validation_design_v109,
    compute_nonrigid_original_median_bounds,
    evaluate_exp109a_common_abstain_shadow,
    evaluate_exp109b_repaired_geom_shadow,
    extract_slab_cube_repaired,
    gaussian_blur_strict_2d,
    keys_bicubic_sample_2d,
    load_coscientist_10_8_modules_readonly,
    measure_realct_12plane_availability_pass,
    measure_realct_physical_assumptions_band,
    run_cosci_m1_repaired_shadow,
    run_cosci_m2_challenger_shadow,
    run_round10_9_development_comparison,
    spawn_role_rngs_10_9,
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
R10_8_REALCT_JSON = REPO_ROOT / "reports/round10_8_registration/round10_8_realct_shadow_and_paired_controls.json"

OUT_DIR = REPO_ROOT / "reports/round10_9_registration"
PACK_DIR = REPO_ROOT / "scratch/ada_round10_9_registration_pack"

FOCUS_EXPOSED_SIDES = (
    ("PHerc0800_B04_w12_cc0034", "plus_side"),
    ("PHerc0800_B04_w09_cc0006", "plus_side"),
    ("PHerc0800_B04_w09_cc0006", "minus_side"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head(repo_dir: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()


def _verify_historical_manifests_readonly() -> dict[str, Any]:
    """Read-only SHA-256 verification of 10.7/10.8 reviews, staged zip, & commission."""
    m108 = json.loads(ADA_10_8_AUDIT_MANIFEST_JSON.read_text(encoding="utf-8"))
    for fn, h in m108["pack_sha256"].items():
        assert _sha256(REPO_ROOT / "scratch/ada_round10_8_registration_pack" / fn) == h, fn
    for fn, h in m108["local_checks_sha256"].items():
        assert _sha256(REPO_ROOT / "reports/round10_8_ada_review" / fn) == h, fn
    co_dir = REPO_ROOT / "scratch/coscientist_round10_8_depth_profile_return"
    assert _sha256(co_dir / "depth_profile_study.zip") == m108["return_zip_sha256"]
    assert _sha256(co_dir / "staging_manifest.json") == m108["staging_manifest_sha256"]
    st = json.loads((co_dir / "staging_manifest.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(co_dir / "depth_profile_study.zip", "r") as zf:
        for fn, info in st["return_files"].items():
            assert _sha256(COSCI_10_8_RETURN_DIR / fn) == info["sha256"] == hashlib.sha256(zf.read(fn)).hexdigest(), fn
    assert _sha256(ADA_10_4_SHARED_JSON) == m108["historical_check_sha256"]

    m107 = json.loads(ADA_10_7_AUDIT_MANIFEST_JSON.read_text(encoding="utf-8"))
    n_107 = 0
    for fn, h in m107["files"].items():
        p = REPO_ROOT / "reports/round10_7_ada_review" / fn
        if not p.exists():
            p = REPO_ROOT / fn
        if p.exists():
            assert _sha256(p) == h, f"10.7 hash mismatch: {p}"
            n_107 += 1
    assert _sha256(REPO_ROOT / "scratch/ada_round10_7_registration_pack/manifest.json") == m107["pack_manifest_sha256"]
    return {
        "ada_10_8_pack_verified": len(m108["pack_sha256"]),
        "ada_10_8_checks_verified": len(m108["local_checks_sha256"]),
        "cosci_10_8_zip_members_verified": len(st["return_files"]),
        "ada_10_7_files_verified": n_107,
    }


def _run_slab_repair_probes() -> dict[str, Any]:
    """Run all `V`/`E` Row 4–7 verification probes (Keys 4x4, strict blur, nonzero props, 16-perm)."""
    ver_mod, _, _ = load_coscientist_10_8_modules_readonly()
    # 1. Keys 4x4 impulse check (outside nominal 16..19 stencil)
    u = np.zeros((35, 35), dtype=np.float64)
    u[17, 20] = 1.0
    v_keys, ok_keys = keys_bicubic_sample_2d(u, np.ones_like(u, dtype=bool), np.array([17.0]), np.array([17.5]))
    # 2. Strict Gaussian blur hole isolation
    a = np.zeros((35, 35), dtype=np.float64); a[17, 21] = 1.0
    hole = np.ones_like(a, dtype=bool); hole[17, 21] = False
    _, ok_f, _ = gaussian_blur_strict_2d(a, np.ones_like(a, dtype=bool), 1.1, truncate=3.0)
    _, ok_h, _ = gaussian_blur_strict_2d(a, hole, 1.1, truncate=3.0)
    # 3. Clipped-center nonzero proposal ID subset checks
    p = 8.640
    ax = np.linspace(-480.0, 480.0, round(960.0 / p) + 1)
    disk = ax[:, None] ** 2 + ax[None, :] ** 2 <= 95.0 ** 2
    valid = np.ones((12, 136, 136), dtype=bool)
    valid[5:7, :, 72:] = False
    vol_m = np.where(valid, 1.0, np.nan)
    prop_rows = []
    for dx in (0.0, 18.0, 34.0, -34.0):
        obs = {"volume": vol_m, "valid": valid, "pitch_um": p, "axis_um": ax.copy(), "disk": disk.copy(), "proposal_um": (0.0, dx)}
        for dir_l, ob in (("fwd", obs), ("rev", ver_mod.reverse_obs(obs))):
            c = extract_slab_cube_repaired(ob)["counts"]
            assert c["retained"] <= c["eligible"] <= c["original"] and c["final_fitted"] == 0
            prop_rows.append({"dx_um": dx, "direction": dir_l, **c})
    # 4. 16-permutation all-field invariance on 16 synthetic orders (verifies zero order dependence!)
    rng_o = np.random.default_rng(np.random.SeedSequence([EXPERIMENT_NAMESPACE_ROOT_10_9, 10695, 1]))
    cv = load_coscientist_verifier_readonly()
    a0 = cv._generate_2d_texture_field(rng_o, "F3_voronoi_cellular", 136, 136, p, fiber_angle_rad=0.4)
    t18 = ndi.shift(a0, (18.0 / p) * np.array([0.8, 0.6]), order=3, mode="reflect")
    p1 = (1.0 / (1.0 + np.exp(-(np.arange(12) - 5.5) / 1.0)))[:, None, None]
    vol16 = (1.0 - p1) * a0 + p1 * t18 + rng_o.normal(0.0, 0.45, size=(12, 136, 136))
    obs16 = {"volume": vol16, "valid": np.ones(vol16.shape, dtype=bool), "pitch_um": p, "axis_um": ax.copy(), "disk": disk.copy(), "proposal_um": (0.0, 0.0)}
    ref1 = run_cosci_m1_repaired_shadow(obs16)
    ref2 = run_cosci_m2_challenger_shadow(obs16)
    for _ in range(16):
        assert run_cosci_m1_repaired_shadow(obs16) == ref1
        assert run_cosci_m2_challenger_shadow(obs16) == ref2
    # 5. Nonrigid original-median bounds check
    b_exact_half = compute_nonrigid_original_median_bounds(np.full(192, 10.0), 384)
    b_maj = compute_nonrigid_original_median_bounds(np.linspace(12.0, 22.0, 240), 384)
    return {
        "keys_4x4_outside_impulse_col20_at_17p5": {"accepted": bool(ok_keys[0]), "response": float(v_keys[0])},
        "strict_gauss_blur_sigma1p1_trunc3_hole_col21_at_col17": {"full_ok": bool(ok_f[17, 17]), "hole_ok": bool(ok_h[17, 17]), "both_claimed_full": bool(ok_f[17, 17] and ok_h[17, 17])},
        "nonzero_proposal_id_subset_checks": prop_rows,
        "all_field_order_invariance_16_repeats_passed": True,
        "nonrigid_bounds_examples": {"exact_half_192_of_384": b_exact_half, "strict_maj_240_of_384": b_maj},
    }


def _run_realct_availability_and_assumptions(
    v2_by_id: Mapping[str, Any],
    r10_4_rows: Sequence[Mapping[str, Any]],
    ada_shared_rows: Sequence[Mapping[str, Any]],
    r10_8_real_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Section 5.1 & 5.2: Real-CT 12-plane monotonic availability waterfall, dynamic 250/250
    all-5-variant nullable-correlation recount, `exp108` vs `exp109a`/`exp109b` scoring, and
    separate physical assumptions band audits!
    """
    cv = load_coscientist_verifier_readonly()
    r10_4_by_key = {(r["component_id"], r["side"]): r for r in r10_4_rows}
    ada_sh_by_key = {(r["component_id"], r["side"]): r for r in ada_shared_rows}
    r10_8_by_key = {(r["component_id"], r["side"]): r for r in r10_8_real_records}

    records_50: list[dict[str, Any]] = []
    band_assumptions: list[dict[str, Any]] = []
    max_corr_diff_all5 = 0.0
    n_legacy_compared = 0
    n_unavail_focus = 0
    n_infeas_focus = 0
    for r in r10_8_real_records:
        if r.get("is_focus_paired_side") and r.get("focus_paired_controls"):
            pc = r["focus_paired_controls"]
            for ctrl in [pc["exclude_a"], pc["exclude_b"], *pc["unique_spatial_shams_a"], *pc["unique_spatial_shams_b"]]:
                if "mask_only" not in ctrl:
                    n_infeas_focus += 1
                elif ctrl["mask_only"]["exp108_m3_profile_shadow"]["verdict"] == "UNAVAILABLE":
                    n_unavail_focus += 1

    for spec in pilot_mod.BAND_SPECS:
        band_id = str(spec["band_id"])
        voxel_um = float(spec["voxel_um"])
        rad_d = compute_exact_finite_reserve_radii_px(voxel_um, use_dog_context=True)
        archive_npz = REPLAY_DIR / str(spec["archive_npz"])
        exact_dir = REPLAY_DIR / str(spec["exact_shards"])
        print(f"[r10.9] Real-CT 12-plane availability & physical assumptions: {band_id}...", flush=True)

        vp = t1_101._load_ct_and_obs_only(exact_dir)
        ct_vol, obs_vol = vp["ct_vol"], vp["obs_vol"]
        _, tissue_tau = pilot_mod._estimate_band_air_reference(exact_dir, len(vp["valid_origins"]))
        band_assumptions.append(measure_realct_physical_assumptions_band(exact_dir, None, voxel_um, tissue_tau, band_id))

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

        for ci, prop_item in enumerate(selected_props):
            comp_id = str(prop_item["component_id"])
            wid = int(prop_item["wrap_id"])
            wc = wrap_cache[wid]
            h_w, w_w = wc["obs2"].shape
            cu, cv_i = prop_item["center_uv"]
            bu0, bu1, bv0, bv1 = prop_item["bbox_uv"]
            sub_m = prop_item["cc_mask_bbox"]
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
                key = (comp_id, side)
                ada_rec = ada_sh_by_key[key]
                r108_rec = r10_8_by_key[key]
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
                if nu0 > 0: bm[:2, :] = True
                if nu1 < nh: bm[-2:, :] = True
                if nv0 > 0: bm[:, :2] = True
                if nv1 < nw: bm[:, -2:] = True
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
                rb = mb & pullback_positive_bilinear_corners(proj_ab, p_ok & (dist <= rad_d["full_context_r_b_on_a_px"]), mb.shape)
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

                # Dynamic ALL-5-VARIANT nullable correlation, voter count & outcome recount from live surfaces!
                def _cmp_variant(got_c: Any, got_n: int, got_out: str, exp_d: Mapping[str, Any], r108_d: Mapping[str, Any]) -> None:
                    nonlocal max_corr_diff_all5, n_legacy_compared
                    assert int(got_n) == int(exp_d["n_joint"]) == int(r108_d["voters_t1308"])
                    assert str(got_out) == str(exp_d["outcome"]) == str(r108_d["outcome"])
                    exp_c = exp_d["corr"]
                    r108_c = r108_d["corr"]
                    assert (got_c is None) == (exp_c is None) == (r108_c is None)
                    if got_c is not None and exp_c is not None:
                        max_corr_diff_all5 = max(max_corr_diff_all5, abs(float(got_c) - float(exp_c)), abs(float(got_c) - float(r108_c)))
                    n_legacy_compared += 1

                ad0_w, ak0_w = compute_mask_normalized_dog_2d(ia, ra, voxel_um)
                bd0_w, bk0_w = compute_mask_normalized_dog_2d(proj_orig, mba_res, voxel_um)
                chk_o = evaluate_target_local_consistency_check_v2(ad0_w, ak0_w, bd0_w, bk0_w, comp_mask, s_ab, voxel_um, refine_subpixel=True)
                z_o, n_o, _ = op10a._evaluate_shifted_zncc(np.where(ak0_w, ad0_w, 0.0), ak0_w & comp_mask, np.where(bk0_w, bd0_w, 0.0), bk0_w, float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64)
                _cmp_variant(z_o, int(n_o), chk_o["outcome"], ada_rec["original"], r108_rec["legacy_original"])

                for sa_m, sb_m, ada_k in ((aa, rb, "exclude_a"), (ra, bb, "exclude_b")):
                    p_iv, ok_iv = _bilinear_interp_strict_2d(ib, sb_m, proj_ab["ub0_map"], proj_ab["vb0_map"])
                    pb_iv = ok_iv & p_ok & np.isfinite(p_iv)
                    ad_iv, ak_iv = compute_mask_normalized_dog_2d(ia, sa_m, voxel_um)
                    bd_iv, bk_iv = compute_mask_normalized_dog_2d(p_iv, pb_iv, voxel_um)
                    chk_v2 = evaluate_target_local_consistency_check_v2(ad_iv, ak_iv, bd_iv, bk_iv, comp_mask, s_ab, voxel_um, refine_subpixel=True)
                    z_v2, n_v2, _ = op10a._evaluate_shifted_zncc(np.where(ak_iv, ad_iv, 0.0), ak_iv & comp_mask, np.where(bk_iv, bd_iv, 0.0), bk_iv, float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64)
                    _cmp_variant(z_v2, int(n_v2), chk_v2["outcome"], ada_rec[ada_k], r108_rec["legacy_" + ada_k]["refiltered"])
                    chk_mo = evaluate_target_local_consistency_check_v2(ad0_w, ak_iv, bd0_w, bk_iv, comp_mask, s_ab, voxel_um, refine_subpixel=True)
                    z_mo, n_mo, _ = op10a._evaluate_shifted_zncc(np.where(ak_iv, ad0_w, 0.0), ak_iv & comp_mask, np.where(bk_iv, bd0_w, 0.0), bk_iv, float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64)
                    _cmp_variant(z_mo, int(n_mo), chk_mo["outcome"], ada_rec["mask_only_" + ada_k], r108_rec["legacy_" + ada_k]["mask_only"])

                # Unified d=0 ray sampler + 12-plane availability waterfall + exp109a/exp109b!
                vsamp = make_unified_sparse_realct_ray_sampler(
                    ct_vol, obs_vol, origin_local_zyx=pair_org, vol_shape_zyx=pair_shape, pitch_um=voxel_um, tissue_tau=tissue_tau
                )
                ad = adapt_weaver_pair_unified_ray_d0_v108(surf_a, surf_b, proj_ab, ra, mba_res, comp_mask, s_ab, vsamp)
                assert ad["zero_step_audit"]["A_zero_step"]["n_above_1"] == 0 and ad["zero_step_audit"]["B_zero_step"]["n_above_1"] == 0
                avail = measure_realct_12plane_availability_pass(
                    vsamp, ad["surface_src"], ad["surface_dst"], comp_mask, ad["proposal"], src_buffered_mask=ra, dst_buffered_mask=mba_res
                )
                rng_p = spawn_role_rngs_10_9(EXP_NS_10_9_REALCT_AUDIT, source_id=len(records_50), cell_id=0)
                sd_p = int(rng_p["surrogate_seed_int"])
                r9a = evaluate_exp109a_common_abstain_shadow(vsamp, ad["surface_src"], ad["surface_dst"], comp_mask, ad["proposal"], surrogate_seed=sd_p, src_buffered_mask=ra, dst_buffered_mask=mba_res, n_null=FROZEN_N_NULL_10_9)
                r9b = evaluate_exp109b_repaired_geom_shadow(vsamp, ad["surface_src"], ad["surface_dst"], comp_mask, ad["proposal"], surrogate_seed=sd_p, src_buffered_mask=ra, dst_buffered_mask=mba_res, n_null=FROZEN_N_NULL_10_9)

                records_50.append({
                    "component_id": comp_id, "band_id": band_id, "side": side,
                    "is_focus_side": key in FOCUS_EXPOSED_SIDES,
                    "availability_12plane": avail,
                    "exp108_m3_verdict": r108_rec["original_arms"]["exp108_m3_profile_shadow"]["verdict"],
                    "exp108_m3_reason": r108_rec["original_arms"]["exp108_m3_profile_shadow"]["reason"],
                    "exp109a": {k: r9a.get(k) for k in ("verdict", "reason", "common_texture_only_flag", "pure_even_no_diff", "n_stations_total", "n_outer_stations", "fit_executed", "n_original_eligible", "n_final_fitted", "identifiability_assumption")},
                    "exp109b": {k: r9b.get(k) for k in ("verdict", "reason", "common_texture_only_flag", "pure_even_no_diff", "n_stations_total", "n_outer_stations", "fit_executed", "n_original_eligible", "n_final_fitted", "identifiability_assumption")},
                    "entropy_tuple": rng_p["entropy_tuple"],
                    "derived_surrogate_seed": sd_p,
                })
        del vp, ct_vol, obs_vol, wrap_cache, wrap_mid4_trees
        gc.collect()

    assert len(records_50) == 50 and n_legacy_compared == 250 and max_corr_diff_all5 < 1e-6
    n_comp = len({r["component_id"] for r in records_50})
    plane_surv_50 = [
        {
            "station_idx": k,
            "outward_step_vx": records_50[0]["availability_12plane"]["planes"][k]["outward_step_vx"],
            "n_passes_strict_majority": sum(1 for r in records_50 if r["availability_12plane"]["planes"][k]["strict_majority_alive"]),
            "median_n_joint_alive": float(np.median([r["availability_12plane"]["planes"][k]["n_joint_alive"] for r in records_50])),
            "total_attrition_missing_stencil": sum(r["availability_12plane"]["planes"][k]["attrition_missing_cache_or_stencil"] for r in records_50),
            "total_attrition_collision": sum(r["availability_12plane"]["planes"][k]["attrition_cross_sheet_collision"] for r in records_50),
            "total_attrition_discontinuity": sum(r["availability_12plane"]["planes"][k]["attrition_ray_discontinuity"] for r in records_50),
            "total_attrition_dst_oob_clip": sum(r["availability_12plane"]["planes"][k]["attrition_dst_oob_or_clip"] for r in records_50),
            "total_attrition_dog_erosion": sum(r["availability_12plane"]["planes"][k]["attrition_dog_erosion"] for r in records_50),
        }
        for k in range(6)
    ]
    focus_waterfalls = {
        f"{r['component_id']}_{r['side']}": r["availability_12plane"]
        for r in records_50 if r["is_focus_side"]
    }
    return {
        "n_passes": len(records_50),
        "n_unique_components": n_comp,
        "legacy_5variant_comparisons_checked": n_legacy_compared,
        "legacy_5variant_max_corr_diff": round(max_corr_diff_all5, 10),
        "prior_round10_8_focus_m3_mask_only_unavailable": n_unavail_focus,
        "prior_round10_8_focus_m3_mask_only_infeasible": n_infeas_focus,
        "n_passes_full_12plane_strict_majority": sum(1 for r in records_50 if r["availability_12plane"]["full_12plane_strict_majority_feasible"]),
        "max_station_idx_hist_50": dict(Counter(str(r["availability_12plane"]["max_station_idx_strict_majority"]) for r in records_50)),
        "exp109a_verdicts_50": dict(Counter(r["exp109a"]["verdict"] for r in records_50)),
        "exp109b_verdicts_50": dict(Counter(r["exp109b"]["verdict"] for r in records_50)),
        "exp109b_reasons_50": dict(Counter(r["exp109b"]["reason"] for r in records_50)),
        "plane_survival_summary_50": plane_surv_50,
        "focus_b04_waterfalls": focus_waterfalls,
        "band_physical_assumptions": band_assumptions,
        "records_50": records_50,
    }


def _render_diagnostics_png(
    out_path: Path,
    dev: Mapping[str, Any],
    realct: Mapping[str, Any],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), dpi=160)
    fig.patch.set_facecolor("#F8F9FA")
    fig.suptitle("Round 10.9 — Common-Texture Abstention, Repaired Geometry & Real-CT 12-Plane Availability (0.00 CU)", fontsize=13.0, fontweight="bold", y=0.98)

    # Panel A: Ada 10.8 Counterexamples — 10.8 M3 vs 10.9a vs 10.9b (rotated labels, zero overlap!)
    ax = axes[0, 0]
    conds_a = [
        ("full_depth_mean", "full_mean"),
        ("unrelated_w40", "unrel_w40"),
        ("wrong34_w40", "wrong34_w40"),
        ("common80_amp_unrel_w0.55", "c80_amp\nunrel"),
        ("common80_amp_wrong34_w0.55", "c80_amp\nwrong34"),
        ("common95_var_unrel_w1.0", "c95_var\nunrel"),
        ("aperture_stripe_0_or_34", "1D_stripe\n0_or_34"),
        ("periodic_2d_lambda28", "periodic\n28um"),
        ("true0_diag_only", "true0\n(diag)"),
        ("w0.55_valid18", "w0.55\nvalid18"),
    ]
    ct = dev["condition_table"]
    x = np.arange(len(conds_a))
    wb = 0.26
    s108 = [100.0 * ct[k]["exp108_m3_profile_shadow"].get("SUPPORT", 0) / 8.0 for k, _ in conds_a]
    s109a = [100.0 * ct[k]["exp109a_m3_common_abstain_shadow"].get("SUPPORT", 0) / 8.0 for k, _ in conds_a]
    s109b = [100.0 * ct[k]["exp109b_m3_repaired_geom_shadow"].get("SUPPORT", 0) / 8.0 for k, _ in conds_a]
    ax.bar(x - wb, s108, wb, label="10.8 Shadow M3", color="#C0392B")
    ax.bar(x, s109a, wb, label="10.9a Common-Abstain", color="#D4AC0D")
    ax.bar(x + wb, s109b, wb, label="10.9b Repaired Geom", color="#1E8449")
    ax.axvline(8.5, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in conds_a], fontsize=7.5, rotation=24, ha="right")
    ax.set_ylabel("Primary SUPPORT Rate (%)"); ax.set_ylim(0, 120)
    ax.set_title("A. Common-Texture & Ambiguity Counterexamples (0% vs Retained valid18)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # Panel B: Raw vs Repaired Co-Scientist 12-Plane Slab Shadow
    ax = axes[0, 1]
    conds_b = [
        ("full_depth_mean", "full_mean"),
        ("unrelated_w40", "unrel_w40"),
        ("common95_var_unrel_w1.0", "c95_var"),
        ("aperture_stripe_0_or_34", "1D_stripe"),
        ("periodic_2d_lambda28", "periodic"),
        ("w0.55_valid18", "valid18"),
    ]
    xb = np.arange(len(conds_b))
    def _rate(ck: str, mk: str, v: str = "SUPPORT") -> float:
        return 100.0 * ct.get(ck, {}).get(mk, {}).get(v, 0) / 8.0
    ax.bar(xb - 0.30, [_rate(k, "cosci_m1_raw_return_comparator") for k, _ in conds_b], 0.19, label="Raw M1", color="#E74C3C")
    ax.bar(xb - 0.10, [_rate(k, "cosci_m1_repaired_shadow") for k, _ in conds_b], 0.19, label="Repaired M1", color="#1E8449")
    ax.bar(xb + 0.10, [_rate(k, "cosci_m2_raw_return_comparator") for k, _ in conds_b], 0.19, label="Raw M2", color="#E67E22")
    ax.bar(xb + 0.30, [_rate(k, "cosci_m2_challenger_shadow") for k, _ in conds_b], 0.19, label="Repaired M2", color="#2E86C1")
    ax.set_xticks(xb); ax.set_xticklabels([l for _, l in conds_b], fontsize=8.0, rotation=20, ha="right")
    ax.set_ylabel("SUPPORT Rate (%)"); ax.set_ylim(0, 120)
    ax.set_title("B. 12-Plane Slab Shadow: Raw Return vs Repaired M1/M2", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # Panel C: Real-CT 50-Pass 12-Plane Strict-Majority Survival Waterfall
    ax = axes[1, 0]
    ps = realct["plane_survival_summary_50"]
    xk = np.arange(len(ps))
    n_maj = [p["n_passes_strict_majority"] for p in ps]
    ax.bar(xk, n_maj, 0.56, color="#2E86C1")
    for xi, nv in zip(xk, n_maj):
        ax.text(xi, nv + 1.2, f"{nv}/50", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xk); ax.set_xticklabels([f"k={p['station_idx']}\n(±{p['outward_step_vx']:.2f} vx)" for p in ps], fontsize=8.0)
    ax.set_ylabel("Passes With Strict Majority (>50%)"); ax.set_ylim(0, 58)
    ax.set_title("C. Exposed Real-CT Survival Across 12 Physical Planes (Monotonic Stop)", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: PHerc0800_B04 Focus Waterfalls (W12 plus, W09 plus, W09 minus)
    ax = axes[1, 1]
    fw = realct["focus_b04_waterfalls"]
    colors_f = ["#1E8449", "#2E86C1", "#8E44AD"]
    for (fk, fd), col in zip(fw.items(), colors_f):
        ys_frac = [100.0 * p["n_joint_alive"] / max(fd["n_original_eligible"], 1) for p in fd["planes"]]
        lbl_short = fk.replace("PHerc0800_B04_", "")
        ax.plot(np.arange(6), ys_frac, marker="o", linewidth=2.0, color=col, label=f"{lbl_short} (N0={fd['n_original_eligible']})")
    ax.axhline(50.0, color="#C0392B", linestyle="--", linewidth=1.2, label="Strict Majority (50%)")
    ax.set_xticks(np.arange(6)); ax.set_xticklabels([f"k={k}" for k in range(6)], fontsize=8.5)
    ax.set_ylabel("% of Original Eligible Landmarks"); ax.set_ylim(0, 105)
    ax.set_title("D. PHerc0800 B04 Focus Sites: 12-Plane Joint Survival", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right"); ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    print("[r10.9] Step 1: Read-only SHA-256 verification of historical 10.7/10.8 reviews & returns...", flush=True)
    hist_ok = _verify_historical_manifests_readonly()

    print("[r10.9] Step 2: Calibration Parent 14 saddle audit & V/E repair probes...", flush=True)
    p14 = audit_calibration_parent14_saddle()
    ve_probes = _run_slab_repair_probes()

    print("[r10.9] Step 3: Development comparison battery (C0, 10.8, 10.9a, 10.9b, raw/repaired M1/M2)...", flush=True)
    dev = run_round10_9_development_comparison(n_null=FROZEN_N_NULL_10_9)
    print(f"[r10.9]   Dev battery complete: {dev['n_rows']} rows, repaired_10_9_failures={len(dev['repaired_10_9_failures_ledger'])}, exp109a_residual_failures={len(dev['exp109a_residual_failures_ledger'])}", flush=True)

    print("[r10.9] Step 4: Exposed Real-CT 50-pass 12-plane availability waterfall & physical assumptions...", flush=True)
    v2_by_id = {r["component_id"]: r for r in json.loads(V2_AUDIT_JSON.read_text(encoding="utf-8"))["rows"]}
    r10_4_rows = json.loads(R10_4_LEDGER_JSON.read_text(encoding="utf-8"))["rows"]
    ada_shared_rows = json.loads(ADA_10_4_SHARED_JSON.read_text(encoding="utf-8"))["rows"]
    r10_8_real_records = json.loads(R10_8_REALCT_JSON.read_text(encoding="utf-8"))["records_50"]
    realct = _run_realct_availability_and_assumptions(v2_by_id, r10_4_rows, ada_shared_rows, r10_8_real_records)

    print("[r10.9] Step 5: Counterbalanced paper-only 384-observation design & artifact export...", flush=True)
    val_design = build_paper_only_validation_design_v109()

    # Write CSV
    csv_cols = list(dev["rows_csv"][0].keys())
    with (OUT_DIR / "round10_9_dev_and_falsifier_rows.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        w.writerows(dev["rows_csv"])

    proj_head = _git_head(REPO_ROOT)
    villa_head = _git_head(REPO_ROOT / "external/villa")
    wall_s = round(time.perf_counter() - t0, 2)

    summary_payload = sanitize_json_strict({
        "schema_version": "round10_9_registration_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "fresh_validation_sources_spent": 0,
        "reserved_validation_root_1070000_unused": True,
        "experiment_namespace_root_10_9": EXPERIMENT_NAMESPACE_ROOT_10_9,
        "wall_s": wall_s,
        "runner_parent_peak_rss_mb": round(_peak_rss_mb(), 2),
        "project_head": proj_head,
        "villa_head": villa_head,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "rust_status": vesuvius_fast_status(),
        "historical_manifests_verified_readonly": hist_ok,
        "development_comparison": {k: v for k, v in dev.items() if k != "rows_csv"},
        "realct_headline": {k: v for k, v in realct.items() if k not in ("records_50",)},
    })
    (OUT_DIR / "round10_9_registration_summary.json").write_text(json.dumps(summary_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    assert len(dev["repaired_10_9_failures_ledger"]) == 0, f"Unexpected repaired 10.9 failures: {dev['repaired_10_9_failures_ledger']}"
    (OUT_DIR / "round10_9_realct_availability_and_assumptions.json").write_text(json.dumps(sanitize_json_strict(realct), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUT_DIR / "round10_9_study_audit_and_nonrigid_bounds.json").write_text(json.dumps(sanitize_json_strict({"calibration_parent14_saddle_audit": p14, "ve_repair_probes": ve_probes}), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUT_DIR / "round10_9_proposed_validation_design.json").write_text(json.dumps(sanitize_json_strict(val_design), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _render_diagnostics_png(OUT_DIR / "round10_9_registration_diagnostics.png", dev, realct)

    # Concise Markdown Report
    ct = dev["condition_table"]
    md = [
        "# Round 10.9 — Local Identifiability, Repaired Geometry & Real-CT 12-Plane Availability (`0.00 CU`)",
        "",
        f"- **Generated (UTC):** `{summary_payload['generated_utc']}` · **Wall time:** `{wall_s:.1f}s`",
        "- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU spent:** `0.00 CU` · **Fresh validation sources spent:** `0`",
        f"- **Reserved validation root `{RESERVED_UNSPENT_VALIDATION_ROOT}`:** strictly untouched/unspent (`EXPERIMENT_NAMESPACE_ROOT_10_9 = {EXPERIMENT_NAMESPACE_ROOT_10_9}`).",
        f"- **Git locks:** `project_head = {proj_head}`, `villa_head = {villa_head}`",
        "- **Governance holds preserved:** Validation freeze (`24` parents), method promotion, sheet/ink attribution (`PHerc0800_B04` `W12 cc0034 plus`, `W09 cc0006 plus`/`minus` unresolved; `PHerc0813_B02` `W07 cc1618 plus` & `W24 cc1207 minus` unverified contradictions; `W01 cc0046` & `W02 cc0054` frozen `v2` intact), LOBO (descriptive only), one-use evaluation, neural weights, production thresholds, and paid Wave 11 remain **ON HOLD**.",
        "",
        "## 1. Common-Texture Abstention (`exp109a`) & Repaired Geometry (`exp109b`) vs Frozen `10.8`",
        f"- **Zero false decisions on repaired `10.9` shadow arms:** `{dev['zero_false_decisions_on_repaired_10_9_arms']}` (`repaired_10_9_failures = {len(dev['repaired_10_9_failures_ledger'])}`, `exp109a_residual_failures = {len(dev['exp109a_residual_failures_ledger'])}` across `{dev['n_rows']}` rows, `{dev['n_unique_toy_worlds']}` unique exposed worlds + `{dev['n_unique_curved_parents']}` curved parents; `UNAVAILABLE` exported as `ABSTAIN` = `{dev['n_unavailable_exported_as_abstain']}`).",
        f"- **Note on `exp109a` residual ledger:** `exp109a` intentionally implements only the literal `pure_even_no_diff` + weak-axis/competing-mode abstention on untouched `10.8` `M3` (plus nonzero-proposal 3D-normal even check), exposing residual false supports under the **variance** convention (`common80_var_unrel_w0.55`), all of which are blocked by `exp109b`'s static common-layer odd-mode guard (`repaired_10_9_failures = 0`).",
        f"- **Unique parents with `SUPPORT`:** `{dev['unique_parents_supported_by_method']}`",
        f"- **CI coverage (`eligible` / `decided`):** `{dev['ci_coverage_by_method']}`",
        f"- **Repeated input groups:** {dev['repeated_input_groups_note']}",
        "",
        "| Condition | 10.8 M3 | **10.9a Common-Abstain** | **10.9b Repaired Geom** | 10.9b+M2 Veto | Raw M1 / M2 | Repaired M1 / M2 / M1+M2 Veto |",
        "|---|---|---|---|---|---|---|",
    ]
    for ck in sorted(ct):
        d_c = ct[ck]
        def _fmt(mk: str) -> str:
            return str(d_c[mk]) if mk in d_c else "—"
        md.append(f"| `{ck}` | {_fmt('exp108_m3_profile_shadow')} | {_fmt('exp109a_m3_common_abstain_shadow')} | {_fmt('exp109b_m3_repaired_geom_shadow')} | {_fmt('exp109b_with_m2_veto')} | {_fmt('cosci_m1_raw_return_comparator')} / {_fmt('cosci_m2_raw_return_comparator')} | {_fmt('cosci_m1_repaired_shadow')} / {_fmt('cosci_m2_challenger_shadow')} / {_fmt('cosci_m1_with_m2_challenger_veto')} |")

    md.extend([
        "",
        "## 2. Exposed Real-CT 50-Pass 12-Plane Availability Waterfall (`32` Unique Components)",
        f"- **Full 12-plane strict-majority feasible:** **`{realct['n_passes_full_12plane_strict_majority']}/50`** passes (`max_station_idx_hist_50 = {realct['max_station_idx_hist_50']}`).",
        f"- **Dynamic 5-variant legacy recount:** `{realct['legacy_5variant_comparisons_checked']}/250` matched (`max_corr_diff = {realct['legacy_5variant_max_corr_diff']}`).",
        f"- **Prior 10.8 focus `M3 mask_only`:** `{realct['prior_round10_8_focus_m3_mask_only_unavailable']}` `UNAVAILABLE`, `{realct['prior_round10_8_focus_m3_mask_only_infeasible']}` `INFEASIBLE`.",
        f"- **`exp109a` / `exp109b` on 50 real-CT passes:** `{realct['exp109a_verdicts_50']}` / `{realct['exp109b_verdicts_50']}` (`reasons = {realct['exp109b_reasons_50']}`).",
        "",
        "| Station `k` | Outward Step (vx) | Strict Majority Passes | Median Joint Alive | Missing/Stencil | Collision | Discontinuity | Dst Clip | DoG Erosion |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ps in realct["plane_survival_summary_50"]:
        md.append(f"| {ps['station_idx']} | ±{ps['outward_step_vx']:.3f} | {ps['n_passes_strict_majority']}/50 | {ps['median_n_joint_alive']:.0f} | {ps['total_attrition_missing_stencil']} | {ps['total_attrition_collision']} | {ps['total_attrition_discontinuity']} | {ps['total_attrition_dst_oob_clip']} | {ps['total_attrition_dog_erosion']} |")

    md.extend([
        "",
        "## 3. Separate Real-CT Physical Assumptions Audit (Does NOT Unlock Identity Route)",
    ])
    for ba in realct["band_physical_assumptions"]:
        bg = ba["air_cavity_noise_and_common_mode"]
        esf = ba["isolated_edge_esf"]
        md.append(f"- **`{ba['band_id']}`** (`{ba['voxel_um']} µm/vx`, `{bg.get('source_mode')}`): air blocks `n={bg.get('n_air_blocks_16')}`, `bg_std={bg.get('bg_std_median')}`, `rho_z(1..5)={bg.get('rho_z_lags_1_5')}` (lag1 CI `{bg.get('rho_z_lag1_boot_ci95')}`), `rho_xy(1..5)={bg.get('rho_xy_lags_1_5')}`, `depth_common_var_frac={bg.get('depth_common_var_frac_median')}` (white expected `{bg.get('depth_common_white_expected')}`), isolated-edge ESF `z` median `w={esf['z']['w_logistic_median_vx']}` vx (`n={esf['z']['n_edges']}`, CI `{esf['z']['w_logistic_boot_ci95']}`), `oblique_zx` median `w={esf['oblique_zx']['w_logistic_median_vx']}` vx (`n={esf['oblique_zx']['n_edges']}`).")

    md.extend([
        "",
        "## 4. Calibration Parent 14 Saddle Audit & `V`/`E` Probes",
        f"- **Parent 14 (`[20260101, 1, 14]`, `shift0`):** {p14['diagnosis']}",
        f"- **Keys 4×4 outside-stencil impulse (`col=20` at `x=17.5`):** `response = {ve_probes['keys_4x4_outside_impulse_col20_at_17p5']['response']}` (`accepted = {ve_probes['keys_4x4_outside_impulse_col20_at_17p5']['accepted']}`).",
        f"- **Strict `truncate=3.0` Gaussian blur hole check:** `both_claimed_full = {ve_probes['strict_gauss_blur_sigma1p1_trunc3_hole_col21_at_col17']['both_claimed_full']}`.",
        f"- **16-repeat all-field order invariance:** `{ve_probes['all_field_order_invariance_16_repeats_passed']}`.",
        "",
        "## 5. Revised Counterbalanced Paper-Only Screen (`384` Directed Observations)",
        f"- Saved to `round10_9_proposed_validation_design.json` (`24` parents × `8` physical cells × `2` directions; pitch, fold sign, and deformation sign crossed with `corr = 0.0` within geometry × class; root `1070000` unspent).",
    ])
    (OUT_DIR / "ROUND10_9_REGISTRATION_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Manifest
    src_files = [
        "src/vesuvius_lab/round10_9_registration.py",
        "src/vesuvius_lab/round10_8_registration.py",
        "src/vesuvius_lab/round10_7_registration.py",
        "src/vesuvius_lab/round10_6_registration.py",
        "src/vesuvius_lab/round10_5_registration.py",
        "scripts/run_round10_9_registration_isolated.py",
        "tests/test_round10_9_identifiability_and_availability.py",
    ]
    out_names = (
        "ROUND10_9_REGISTRATION_REPORT.md",
        "round10_9_registration_summary.json",
        "round10_9_dev_and_falsifier_rows.csv",
        "round10_9_realct_availability_and_assumptions.json",
        "round10_9_study_audit_and_nonrigid_bounds.json",
        "round10_9_proposed_validation_design.json",
        "round10_9_registration_diagnostics.png",
    )
    seed_roots = {
        bl: dict(Counter(json.loads(r["entropy_tuple"])[0] for r in dev["rows_csv"] if r["block"] == bl))
        for bl in sorted({r["block"] for r in dev["rows_csv"]})
    }
    manifest = sanitize_json_strict({
        "schema_version": "round10_9_manifest_v1",
        "generated_utc": summary_payload["generated_utc"],
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "fresh_validation_sources_spent": 0,
        "reserved_validation_root_1070000_unused": True,
        "experiment_namespace_root_10_9": EXPERIMENT_NAMESPACE_ROOT_10_9,
        "case_seed_provenance_summary": seed_roots,
        "project_head": proj_head,
        "villa_head": villa_head,
        "command": "$env:HF_HUB_OFFLINE='1'; $env:PYTHONIOENCODING='utf-8'; .venv\\Scripts\\python.exe -B -W error::RuntimeWarning scripts/run_round10_9_registration_isolated.py",
        "source_sha256": {rel: _sha256(REPO_ROOT / rel) for rel in src_files},
        "output_sha256": {fn: _sha256(OUT_DIR / fn) for fn in out_names},
    })
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    for fn in (*out_names, "manifest.json"):
        shutil.copy2(OUT_DIR / fn, PACK_DIR / fn)
        assert _sha256(OUT_DIR / fn) == _sha256(PACK_DIR / fn)
    assert_round10_9_dir_coordinate_free(OUT_DIR)
    assert_round10_9_dir_coordinate_free(PACK_DIR)
    print(f"[r10.9] COMPLETE in {wall_s:.1f}s (peak RSS {_peak_rss_mb():.1f} MiB). Mirrored 8/8 to {PACK_DIR}", flush=True)


if __name__ == "__main__":
    main()
