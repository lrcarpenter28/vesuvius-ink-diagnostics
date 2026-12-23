"""Focused regression tests for Round 10.3 registration corrections & companion hygiene addendum.

Every test reproduces a Round 10.2 failure mode (counterexample) and verifies the Round 10.3 repair
without modifying any historical source file or manifest hash.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_round10_1_b1_b2_isolated as t1_101  # noqa: E402
import run_round10_local_realct_dev_pilot as pilot_mod  # noqa: E402
from vesuvius_lab import turn10a_operators as op10a  # noqa: E402
from vesuvius_lab.round10_3_registration import (  # noqa: E402
    _build_verified_disjoint_two_sheet_domains,
    _evaluate_fit_only_then_frozen_reserve,
    _make_curved_sheet_surface,
    assert_all_used_points_in_frame,
    compute_common_two_surface_frame,
    compute_halo_nominal_and_jacobian_physical_areas,
    evaluate_repaired_strip_and_target_locality_splits,
    evaluate_target_local_consistency_check,
    pullback_positive_bilinear_corners,
    run_b1_orientation_convention_controls,
    solve_forward_displacement_from_inverse_warp,
    verify_d_full_nomination_shuffle_invariance,
)
from vesuvius_lab.round10_integration import project_neighbor_to_target_physical_grid  # noqa: E402


def _make_flat_surface(
    tid: str,
    idx: int,
    h: int,
    w: int,
    *,
    z_off: float = 0.0,
    u_off: float = 0.0,
    v_off: float = 0.0,
    ct_img: np.ndarray | None = None,
    pitch_um: float = 8.640,
) -> op10a.TrackSurface:
    uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    pos = np.stack([np.full_like(uu, z_off), uu + u_off, vv + v_off], axis=-1)
    ct = np.full((h, w, 1), 100.0, dtype=np.float32) if ct_img is None else ct_img[:, :, None].astype(np.float32)
    ones = np.ones((h, w, 1), dtype=bool)
    return op10a.TrackSurface(
        track_id=tid,
        track_order_index=idx,
        pitch_um=pitch_um,
        pos_zyx=pos,
        mid_correction_vx=np.zeros((h, w), dtype=np.float64),
        ct_stack=ct,
        pred_stack=np.full((h, w, 1), 0.5, dtype=np.float32),
        depth_offsets_vx=np.array([0.0], dtype=np.float64),
        mask_acquired=ones.copy(),
        mask_valid_sheet=ones.copy(),
        mask_valid_interp=ones.copy(),
        mask_tissue=ones.copy(),
    )


def test_inverse_warp_truth_solver_and_nonunique_detection() -> None:
    h, w = 96, 96
    valid_b = np.ones((h, w), dtype=bool)
    valid_b[:, -6:] = False  # unsupported right strip

    def smooth_field(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return 3.5 + 2.0 * np.sin(2.0 * math.pi * v / w), -1.5 + 1.8 * np.cos(2.0 * math.pi * u / h)

    tu, tv = np.meshgrid(np.arange(20.0, 76.0, 4.0), np.arange(20.0, 93.0, 4.0), indexing="ij")
    sol = solve_forward_displacement_from_inverse_warp(tu, tv, smooth_field, valid_b, (h, w))
    assert sol["is_globally_invertible"] is True
    assert sol["n_nonconverged"] == 0
    assert sol["n_nonunique"] == 0
    assert sol["max_inverse_residual_px"] < 1e-11
    assert sol["n_unsupported_dest"] > 0
    # Verify exact y - d(y) = x diverges meaningfully from forward-evaluated d(x)
    du_x, dv_x = smooth_field(tu.ravel(), tv.ravel())
    max_diff = float(np.max(np.hypot(sol["true_du"] - du_x, sol["true_dv"] - dv_x)))
    assert max_diff > 0.2

    # Folded (non-invertible) warp: amplitude exceeds period / (2*pi) -> det(I - Dd) < 0!
    def folded_field(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return 20.0 * np.sin(2.0 * math.pi * v / 64.0), 20.0 * np.cos(2.0 * math.pi * u / 64.0)

    sol_f = solve_forward_displacement_from_inverse_warp(tu, tv, folded_field, np.ones((h, w), dtype=bool), (h, w))
    assert sol_f["is_globally_invertible"] is False
    assert sol_f["n_nonunique"] > 0


def test_local_guard_missing_maximum_and_early_refusal_counterexamples() -> None:
    rng = np.random.default_rng(7)
    h, w = 80, 80
    img = rng.normal(100.0, 10.0, (h, w))
    ones = np.ones((h, w), dtype=bool)
    tar = np.zeros((h, w), dtype=bool)
    tar[30:40, 30:40] = True  # 100 px

    # Early patch refusal must NOT be counted as a local check catch!
    early = evaluate_target_local_consistency_check(img, ones, img, ones, tar, None, 8.640)
    assert early["early_patch_refusal"] is True
    assert early["flagged_by_local_check"] is False
    assert early["verdict"] == "early_patch_refusal"

    # Trigger missing local maximum: zero-variance flat image inside target or sparse joint mask with exact shift OK
    # Craft mask_b so target overlaps >= 64 px ONLY at non-integer / exact shift (0, 0) isn't met at integer lags
    # OR constant image (zero std -> NaN ZNCC everywhere in grid while shift_zncc returns None -> insufficient_evidence).
    # Better: make `img_a` constant inside target except 1 pixel? No, shift=0 hits tz>=0.15 only if valid at (0,0) with >=64 px.
    # Let's construct a mask where `tz` at non-integer `(0.5, 0.5)` is `>= 0.15` (wait: exact 64 px at `(0.5, 0.5)`),
    # while every integer lag in `[-14, 14]` fails `min_joint_pixels=64` by putting `tar` on a checkerboard!
    img_ok = rng.normal(100.0, 10.0, (h, w))
    tar_small = np.zeros((h, w), dtype=bool)
    tar_small[20:28, 20:28] = True  # 64 px
    mask_b_exact = tar_small.copy()
    # Now use a shift of `(0.0, 0.0)` with `min_joint_pixels=64`: integer lag (0,0) DOES match.
    # Instead, put target with valid pixels inside `tar` = 64 px and make `search_lag_px=0` excluding nonzero lags?
    # Better: shift `s_patch = (15.0, 15.0)` while `search_lag_px = 14` and `mask_b` only covers `[35:43, 35:43]`:
    # tz at (15, 15) is ~1.0 (>= 0.15), yet every lag in [-14, 14] has 0 joint overlap -> `zf_t` is ALL NaN!
    mb_far = np.zeros((h, w), dtype=bool)
    mb_far[35:43, 35:43] = True
    ib_far = np.zeros((h, w), dtype=np.float64)
    ib_far[35:43, 35:43] = img_ok[20:28, 20:28]
    res_miss = evaluate_target_local_consistency_check(
        img_ok, ones, ib_far, mb_far, tar_small, (15.0, 15.0), 8.640, search_lag_px=14, min_joint_pixels=64
    )
    assert res_miss["target_zncc_at_proposal"] is not None and res_miss["target_zncc_at_proposal"] >= 0.99
    assert res_miss["verdict"] == "insufficient_evidence"
    assert res_miss["reason"] == "missing_local_maximum"
    assert res_miss["flagged_by_local_check"] is True


def test_common_two_surface_frame_counterexample_and_real_b04_out_of_frame_cases() -> None:
    # Synthetic: wide B shifted by +40 voxels beyond A's frame fails under A-only bounds, passes common frame
    sa = _make_flat_surface("a", 0, 20, 20, z_off=10.0)
    sb = _make_flat_surface("b", 1, 20, 20, z_off=60.0)
    with pytest.raises(ValueError, match="outside common frame"):
        assert_all_used_points_in_frame(sb.pos_zyx, np.ones((20, 20), dtype=bool), (30, 40, 40), label="b_in_a_frame")
    org, shp = compute_common_two_surface_frame(
        sa.pos_zyx, np.array([1.0, 0.0, 0.0]) * np.ones_like(sa.pos_zyx), np.zeros((20, 20)), np.ones((20, 20), dtype=bool),
        sb.pos_zyx, np.array([1.0, 0.0, 0.0]) * np.ones_like(sb.pos_zyx), np.zeros((20, 20)), np.ones((20, 20), dtype=bool),
    )
    assert_all_used_points_in_frame(sa.pos_zyx - org, np.ones((20, 20), dtype=bool), shp, label="sa")
    assert_all_used_points_in_frame(sb.pos_zyx - org, np.ones((20, 20), dtype=bool), shp, label="sb")

    # Real-CT regression on the 2 Ada-flagged B04 out-of-frame sides: 0 out-of-frame points & 0 shared voxels
    spec = pilot_mod.BAND_SPECS[0]
    exact_dir = pilot_mod.REPLAY_DIR / str(spec["exact_shards"])
    vp = t1_101._load_ct_and_obs_only(exact_dir)
    _, tissue_tau = pilot_mod._estimate_band_air_reference(exact_dir, len(vp["valid_origins"]))
    v2 = {r["component_id"]: r for r in json.loads((REPO_ROOT / "reports/round10_realct_dev_pilot/round10_corrected_per_component_audit.json").read_text())["rows"]}
    targets = [("PHerc0800_B04_w00_cc0428", "minus_side"), ("PHerc0800_B04_w03_cc0378", "minus_side")]
    with np.load(pilot_mod.REPLAY_DIR / str(spec["archive_npz"]), allow_pickle=False) as arc:
        for cid, side in targets:
            row = v2[cid]
            wid = int(row["track_id"].split("_")[1])
            nb_w = int(row["sides"][side]["neighbor_track_id"].split("_")[1])
            pa, na, da, oa, ca = (arc[f"w{wid:02d}_{k}"] for k in ("pts_zyx", "nrm_2tan_zyx", "delta_mid_vx", "obs_mid_2d", "ct_mid_2d"))
            pb, nb, db, ob, cb = (arc[f"w{nb_w:02d}_{k}"] for k in ("pts_zyx", "nrm_2tan_zyx", "delta_mid_vx", "obs_mid_2d", "ct_mid_2d"))
            pr_a = arc[f"w{wid:02d}_p_champ_2d"]
            lbl = ndi.label((oa > 0) & np.isfinite(pr_a) & (pr_a >= 0.16))[0]
            sel = lbl == int(cid.split("_cc")[-1])
            pos = np.argwhere(sel); lo, hi = pos.min(0), pos.max(0) + 1
            ha, wa = sel.shape
            rh, rw = max(160, min(512, hi[0] - lo[0] + 160)), max(160, min(512, hi[1] - lo[1] + 160))
            u0 = max(0, min(ha - min(ha, rh), (lo[0] + hi[0]) // 2 - rh // 2)); u1 = min(ha, u0 + min(ha, rh))
            v0 = max(0, min(wa - min(wa, rw), (lo[1] + hi[1]) // 2 - rw // 2)); v1 = min(wa, v0 + min(wa, rw))
            cm = sel[u0:u1, v0:v1]
            c_ij = tuple(np.rint(pos.mean(0)).astype(int))
            ctr = pa[c_ij].astype(float) + float(da[c_ij]) * na[c_ij].astype(float)
            nb_obs4 = (ob[::4, ::4] > 0) & np.all(np.isfinite(pb[::4, ::4]), axis=-1)
            n4u, ok4 = pilot_mod._normalize_normals_f64(nb[::4, ::4].astype(float), nb_obs4, db[::4, ::4].astype(float))
            us4, vs4 = np.where(ok4)
            tree = cKDTree(pb[::4, ::4][us4, vs4].astype(float) + db[::4, ::4][us4, vs4, None].astype(float) * n4u[us4, vs4])
            _, ix = tree.query(ctr, k=1)
            nu_c, nv_c = int(us4[ix]) * 4, int(vs4[ix]) * 4
            nh, nw = ob.shape
            wh, ww = (u1 - u0) + 128, (v1 - v0) + 128
            nu0 = max(0, min(nh - min(nh, wh), nu_c - wh // 2)); nu1 = min(nh, nu0 + min(nh, wh))
            nv0 = max(0, min(nw - min(nw, ww), nv_c - ww // 2)); nv1 = min(nw, nv0 + min(nw, ww))
            org, shp = compute_common_two_surface_frame(
                pa[u0:u1, v0:v1], na[u0:u1, v0:v1], da[u0:u1, v0:v1], oa[u0:u1, v0:v1] > 0,
                pb[nu0:nu1, nv0:nv1], nb[nu0:nu1, nv0:nv1], db[nu0:nu1, nv0:nv1], ob[nu0:nu1, nv0:nv1] > 0,
            )
            sa_r = t1_101._extract_midplane_surface(wid=wid, pts_full=pa, nrm_full=na, dmid_full=da, obs_full=oa > 0, ct2_full=ca, u0=u0, u1=u1, v0=v0, v1=v1, origin_local=org, ct_vol=vp["ct_vol"], obs_vol=vp["obs_vol"], voxel_um=8.640, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True)
            sb_r = t1_101._extract_midplane_surface(wid=nb_w, pts_full=pb, nrm_full=nb, dmid_full=db, obs_full=ob > 0, ct2_full=cb, u0=nu0, u1=nu1, v0=nv0, v1=nv1, origin_local=org, ct_vol=vp["ct_vol"], obs_vol=vp["obs_vol"], voxel_um=8.640, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True)
            p_ab = project_neighbor_to_target_physical_grid(sa_r, sb_r, max_search_um=350.0, max_tangential_um=120.0, allow_nearest_fallback_in_fit=False)
            p_ba = project_neighbor_to_target_physical_grid(sb_r, sa_r, max_search_um=350.0, max_tangential_um=120.0, allow_nearest_fallback_in_fit=False)
            out = evaluate_repaired_strip_and_target_locality_splits(sa_r, sb_r, p_ab, p_ba, cm, shp)
            assert out["repaired_strip_split"]["audit"]["shared_input_voxels"] == 0
            assert out["repaired_strip_split"]["audit"]["outside_frame_points_b"] == 0


def test_strict_reprojection_and_cross_sheet_trim_counterexample_and_real_b04_overlaps() -> None:
    # Synthetic M 338 cross-boundary bilinear leak caught & eliminated
    sa = _make_flat_surface("a", 0, 40, 40, z_off=5.0)
    sb = _make_flat_surface("b", 1, 40, 40, z_off=5.2, u_off=0.5, v_off=0.0)  # fractional shift crosses boundary!
    uu, vv = np.meshgrid(np.arange(40, dtype=np.float64), np.arange(40, dtype=np.float64), indexing="ij")
    p_ab = {"ub0_map": np.clip(uu - 0.5, 0, 39), "vb0_map": vv.copy(), "proj_valid_mask": np.ones((40, 40), dtype=bool)}
    p_ba = {"ub0_map": np.clip(uu + 0.5, 0, 39), "vb0_map": vv.copy(), "proj_valid_mask": np.ones((40, 40), dtype=bool)}
    fit_a = uu < 20
    res_a = uu >= 20
    fit_b = uu < 20
    res_b = uu >= 20
    # Demonstrate raw pullback DOES cross boundary without strict reprojection
    pb_unrepaired = pullback_positive_bilinear_corners(p_ab, res_a, (40, 40))
    assert int(np.sum(pb_unrepaired & fit_b)) > 0
    dom = _build_verified_disjoint_two_sheet_domains(sa, sb, p_ab, p_ba, fit_a, res_a, fit_b, res_b, (20, 48, 48))
    assert dom["audit"]["shared_input_voxels"] == 0
    assert dom["audit"]["shared_native_projection_b_pixels"] == 0
    assert dom["audit"]["shared_native_projection_a_pixels"] == 0

    # Real-CT regression on all 5 Ada-flagged PHerc0800_B04 overlap sides
    spec = pilot_mod.BAND_SPECS[0]
    exact_dir = pilot_mod.REPLAY_DIR / str(spec["exact_shards"])
    vp = t1_101._load_ct_and_obs_only(exact_dir)
    _, tissue_tau = pilot_mod._estimate_band_air_reference(exact_dir, len(vp["valid_origins"]))
    v2 = {r["component_id"]: r for r in json.loads((REPO_ROOT / "reports/round10_realct_dev_pilot/round10_corrected_per_component_audit.json").read_text())["rows"]}
    five = [
        ("PHerc0800_B04_w05_cc0009", "plus_side"),
        ("PHerc0800_B04_w04_cc0003", "minus_side"),
        ("PHerc0800_B04_w02_cc0299", "plus_side"),
        ("PHerc0800_B04_w03_cc0010", "minus_side"),
        ("PHerc0800_B04_w05_cc0870", "plus_side"),
    ]
    with np.load(pilot_mod.REPLAY_DIR / str(spec["archive_npz"]), allow_pickle=False) as arc:
        for cid, side in five:
            row = v2[cid]
            wid = int(row["track_id"].split("_")[1])
            nb_w = int(row["sides"][side]["neighbor_track_id"].split("_")[1])
            pa, na, da, oa, ca = (arc[f"w{wid:02d}_{k}"] for k in ("pts_zyx", "nrm_2tan_zyx", "delta_mid_vx", "obs_mid_2d", "ct_mid_2d"))
            pb, nb, db, ob, cb = (arc[f"w{nb_w:02d}_{k}"] for k in ("pts_zyx", "nrm_2tan_zyx", "delta_mid_vx", "obs_mid_2d", "ct_mid_2d"))
            pr_a = arc[f"w{wid:02d}_p_champ_2d"]
            lbl = ndi.label((oa > 0) & np.isfinite(pr_a) & (pr_a >= 0.16))[0]
            sel = lbl == int(cid.split("_cc")[-1])
            pos = np.argwhere(sel); lo, hi = pos.min(0), pos.max(0) + 1
            ha, wa = sel.shape
            rh, rw = max(160, min(512, hi[0] - lo[0] + 160)), max(160, min(512, hi[1] - lo[1] + 160))
            u0 = max(0, min(ha - min(ha, rh), (lo[0] + hi[0]) // 2 - rh // 2)); u1 = min(ha, u0 + min(ha, rh))
            v0 = max(0, min(wa - min(wa, rw), (lo[1] + hi[1]) // 2 - rw // 2)); v1 = min(wa, v0 + min(wa, rw))
            cm = sel[u0:u1, v0:v1]
            c_ij = tuple(np.rint(pos.mean(0)).astype(int))
            ctr = pa[c_ij].astype(float) + float(da[c_ij]) * na[c_ij].astype(float)
            nb_obs4 = (ob[::4, ::4] > 0) & np.all(np.isfinite(pb[::4, ::4]), axis=-1)
            n4u, ok4 = pilot_mod._normalize_normals_f64(nb[::4, ::4].astype(float), nb_obs4, db[::4, ::4].astype(float))
            us4, vs4 = np.where(ok4)
            tree = cKDTree(pb[::4, ::4][us4, vs4].astype(float) + db[::4, ::4][us4, vs4, None].astype(float) * n4u[us4, vs4])
            _, ix = tree.query(ctr, k=1)
            nu_c, nv_c = int(us4[ix]) * 4, int(vs4[ix]) * 4
            nh, nw = ob.shape
            wh, ww = (u1 - u0) + 128, (v1 - v0) + 128
            nu0 = max(0, min(nh - min(nh, wh), nu_c - wh // 2)); nu1 = min(nh, nu0 + min(nh, wh))
            nv0 = max(0, min(nw - min(nw, ww), nv_c - ww // 2)); nv1 = min(nw, nv0 + min(nw, ww))
            org, shp = compute_common_two_surface_frame(
                pa[u0:u1, v0:v1], na[u0:u1, v0:v1], da[u0:u1, v0:v1], oa[u0:u1, v0:v1] > 0,
                pb[nu0:nu1, nv0:nv1], nb[nu0:nu1, nv0:nv1], db[nu0:nu1, nv0:nv1], ob[nu0:nu1, nv0:nv1] > 0,
            )
            sa_r = t1_101._extract_midplane_surface(wid=wid, pts_full=pa, nrm_full=na, dmid_full=da, obs_full=oa > 0, ct2_full=ca, u0=u0, u1=u1, v0=v0, v1=v1, origin_local=org, ct_vol=vp["ct_vol"], obs_vol=vp["obs_vol"], voxel_um=8.640, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True)
            sb_r = t1_101._extract_midplane_surface(wid=nb_w, pts_full=pb, nrm_full=nb, dmid_full=db, obs_full=ob > 0, ct2_full=cb, u0=nu0, u1=nu1, v0=nv0, v1=nv1, origin_local=org, ct_vol=vp["ct_vol"], obs_vol=vp["obs_vol"], voxel_um=8.640, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True)
            p_ab = project_neighbor_to_target_physical_grid(sa_r, sb_r, max_search_um=350.0, max_tangential_um=120.0, allow_nearest_fallback_in_fit=False)
            p_ba = project_neighbor_to_target_physical_grid(sb_r, sa_r, max_search_um=350.0, max_tangential_um=120.0, allow_nearest_fallback_in_fit=False)
            out = evaluate_repaired_strip_and_target_locality_splits(sa_r, sb_r, p_ab, p_ba, cm, shp)
            assert out["repaired_strip_split"]["audit"]["shared_input_voxels"] == 0
            assert out["repaired_strip_split"]["audit"]["shared_native_projection_b_pixels"] == 0
            assert out["target_locality_split"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["audit"]["shared_input_voxels"] == 0


def test_fit_only_decision_freezes_transform_and_quarantines_rejected_peaks() -> None:
    rng = np.random.default_rng(19)
    h, w = 80, 80
    img_a = rng.normal(100.0, 8.0, (h, w))
    # Unrelated noise on B so fit side MUST reject!
    img_b = rng.normal(100.0, 8.0, (h, w))
    # Inject identical patch in the reserve half only: fit-only decision must STILL reject!
    img_b[52:, :] = img_a[52:, :]
    sa = _make_flat_surface("a", 0, h, w, z_off=5.0, ct_img=img_a)
    sb = _make_flat_surface("b", 1, h, w, z_off=15.0, ct_img=img_b)
    uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    p_ab = {"ub0_map": uu, "vb0_map": vv, "proj_valid_mask": np.ones((h, w), dtype=bool), "ct_b_on_a": img_b}
    p_ba = {"ub0_map": uu, "vb0_map": vv, "proj_valid_mask": np.ones((h, w), dtype=bool), "ct_b_on_a": img_a}
    dom = _build_verified_disjoint_two_sheet_domains(sa, sb, p_ab, p_ba, uu < 40, uu >= 52, uu < 40, uu >= 52, (30, h + 8, w + 8))
    cm = np.zeros((h, w), dtype=bool)
    cm[55:75, 20:50] = True
    res = _evaluate_fit_only_then_frozen_reserve(sa, sb, p_ab, p_ba, dom, cm, use_dog=False)
    assert res["fit_two_dir_pass"] is False
    assert res["frozen_shift_ab_uv_px"] is None
    assert res["reserved_full_zncc"] is None
    assert res["reserved_target_zncc_min16"] is None
    assert res["diagnostic_rejected_unconstrained_peak"] is not None


def test_b1_handedness_normalization_identity_conventions_and_known_inversion() -> None:
    ctrl = run_b1_orientation_convention_controls()
    # Unnormalized `orig` falsely flags 100% negative on axis-0 flipped consistent-normal identity!
    ax0 = ctrl["identity_axis0_flipped_consistent_normal"]
    assert ax0["original_negative"] == ax0["n_valid"] > 0
    assert ax0["normed_negative"] == 0
    assert ax0["normed_positive"] == ax0["n_valid"]
    # All 4 identity conventions yield 0 negative cells after normalization
    for k in ("identity_standard", "identity_normals_reversed", "identity_uv_swapped_and_reversed", "identity_axis0_flipped_consistent_normal"):
        assert ctrl[k]["normed_negative"] == 0
        assert ctrl[k]["normed_positive"] == ctrl[k]["n_valid"] > 0
    # Mirror-inverted map yields 100% negative under both standard and reversed conventions
    for k in ("mirror_inverted_standard", "mirror_inverted_normals_reversed"):
        assert ctrl[k]["normed_negative"] == ctrl[k]["n_valid"] > 0
        assert ctrl[k]["normed_positive"] == 0
    # Degenerate rank-1 tangent frame quarantined
    assert ctrl["degenerate_rank1_quarantine"]["n_valid"] == 0


def test_companion_d_full_nomination_shuffle_invariance_and_jacobian_halo_area() -> None:
    s_curv = _make_curved_sheet_surface(24, 24, pitch_um=8.640)
    cm = np.zeros((24, 24), dtype=bool)
    cm[10:14, 10:14] = True
    reg = ndi.binary_dilation(cm, iterations=2)
    halo = compute_halo_nominal_and_jacobian_physical_areas(s_curv, s_curv, cm, reg, required_stack_half_vx=0)
    assert halo["label"] == "3d_euclidean_midpoint_radius_35um"
    assert halo["requested_exterior_jacobian_area_mm2"] > halo["requested_exterior_nominal_area_mm2"]

    cands = [
        op10a.CandidateComponent(component_id=f"c{i:02d}", block_id="b0", band_id="PHerc0800_B04", track_id=f"trk_{i % 3:03d}", pitch_um=8.640, center_zyx_vx=(0.0, float(i * 10), 0.0), area_mm2=0.1, frozen_score=0.95 - 0.03 * i, exclusive_score=0.90 - 0.03 * i if i % 2 == 0 else None, review_disposition="ambiguous_contact")
        for i in range(8)
    ]
    cands[0].pairwise_links["c01"] = {"mc_overlap_sym": 0.4, "sep_um": 80.0, "both_have_exclusive_evidence": False, "ambiguous_contact_pair": True}
    cands[1].pairwise_links["c00"] = cands[0].pairwise_links["c01"]
    inv = verify_d_full_nomination_shuffle_invariance(cands, n_perms=10, base_seed=42)
    assert inv["invariant"] is True
    assert inv["mismatches"] == 0
