"""Focused unit & regression tests for Round 10.8 local measurement & depth-profile repairs."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from vesuvius_lab import round10_8_registration as r8  # noqa: E402
from vesuvius_lab.round10_5_registration import (  # noqa: E402
    load_coscientist_verifier_readonly,
    trace_buffered_target_evaluation_voxels,
)
from vesuvius_lab.round10_6_registration import (  # noqa: E402
    EXP_NS_TOY_COUNTEREXAMPLE,
    materialize_continuous_parent_source,
    materialize_immutable_3d_scene,
    observe_immutable_scene,
    realize_scene_from_continuous_parent,
    spawn_role_rngs as spawn_role_rngs_10_6,
)
from vesuvius_lab.round10_7_registration import (  # noqa: E402
    _make_dense_volume_sampler,
    evaluate_m3_outward_depth_shadow,
)


def _make_toy_world(j: int = 0):
    cv = load_coscientist_verifier_readonly()
    nz, n_xy, mid, dz = 12, 136, 5.5, 0.85
    pitch = (8.640, 9.362)[j % 2]
    rng = spawn_role_rngs_10_6(EXP_NS_TOY_COUNTEREXAMPLE, source_id=j, cell_id=0)
    ta = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    tb = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    e1 = rng["noise_1"].normal(0.0, 0.45, size=(nz, n_xy, n_xy))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)])
    t18 = ndi.shift(ta, (18.0 / pitch) * dv, order=3, mode="reflect")
    t34 = ndi.shift(ta, (34.0 / pitch) * dv, order=3, mode="reflect")
    sa_r = cv._build_surface_grid("A", e1, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
    sb_r = cv._build_surface_grid("B", e1, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
    target = cv._make_target_mask(sa_r.uv_coords_um, "disk", 95.0)
    prop_ab = cv.ProposalFit("A_to_B", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    prop_ba = cv.ProposalFit("B_to_A", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    _, ma, mb = trace_buffered_target_evaluation_voxels(sa_r, sb_r, target, prop_ab)
    return cv, rng, pitch, nz, n_xy, mid, dz, ta, tb, t18, t34, e1, target, prop_ab, prop_ba, ma, mb


def test_01_reserved_root_1070000_blocked_and_seed_provenance_complete():
    with pytest.raises(AssertionError, match="1070000"):
        r8.spawn_role_rngs_10_8(r8.EXP_NS_10_8_UNIT_TESTS, 0, root_ns=1070000)
    with pytest.raises(AssertionError, match="1070000"):
        r8.spawn_role_rngs_10_8(1070000, 0)
    rngs = r8.spawn_role_rngs_10_8(r8.EXP_NS_10_8_UNIT_TESTS, 3, 2)
    assert rngs["entropy_tuple"] == [1068000, 10689, 3, 2]
    assert isinstance(rngs["surrogate_seed_int"], int) and rngs["surrogate_seed_int"] >= 0


def test_02_inference_signatures_exclude_truth_err_map():
    for fn in (r8.evaluate_m3_profile_shadow_v108, r8.evaluate_m2_cond_null_v108, r8.evaluate_repaired_central_arms_v108):
        sig = inspect.signature(fn)
        assert "truth_err_map" not in sig.parameters and "truth" not in sig.parameters


def test_03_symmetric_clipping_both_directions_and_full_stencil_counts():
    for j in (0, 1):
        cv, rng, pitch, nz, n_xy, mid, dz, ta, _, _, _, e1, target, prop_ab, prop_ba, ma, mb = _make_toy_world(j)
        vol_y = np.broadcast_to(ta, (nz, n_xy, n_xy)) + e1
        sa_r = cv._build_surface_grid("A", vol_y, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
        sb_r = cv._build_surface_grid("B", vol_y, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
        n_exp = (384, 332)[j]
        n_clip = (170, 126)[j]
        for direction, sr, dr, prop, ms, md in (
            ("A_to_B", sa_r, sb_r, prop_ab, ma, mb),
            ("B_to_A", sb_r, sa_r, prop_ba, mb, ma),
        ):
            for tag, planes in (("none", []), ("A", [3, 4]), ("B", [7, 8])):
                ob = np.ones_like(vol_y)
                if planes:
                    ob[planes, :, :69] = 0.0
                vs = r8.make_unified_dense_ray_sampler(vol_y, vol_y, obs_vol=ob, pitch_um=pitch)
                s0, d0, z_aud = r8.reobserve_surfaces_with_unified_ray_d0(vs, sr, dr)
                assert z_aud["A_zero_step"]["max_abs_diff"] == 0.0 and z_aud["B_zero_step"]["max_abs_diff"] == 0.0
                res = r8.evaluate_m3_profile_shadow_v108(
                    vs, s0, d0, target, prop, surrogate_seed=int(rng["surrogate_seed_int"]),
                    src_buffered_mask=ms, dst_buffered_mask=md, n_null=99,
                )
                assert res["n_original_eligible"] == n_exp
                if tag == "none":
                    assert res["verdict"] == "SUPPORT" and res["lost_from_original_frac"] <= 0.05
                else:
                    assert res["verdict"] == "ABSTAIN" and res["lost_from_original_frac"] > 0.50
                    if (direction == "A_to_B" and tag == "A") or (direction == "B_to_A" and tag == "B"):
                        assert res["n_outer_sampled_kept"] == n_clip


def test_04_empty_target_no_m2107_fallback_and_extrapolated_flag():
    cv, rng, pitch, nz, n_xy, mid, dz, ta, _, _, _, e1, target, prop_ab, _, ma, mb = _make_toy_world(0)
    vol_y = np.broadcast_to(ta, (nz, n_xy, n_xy)) + e1
    vs = r8.make_unified_dense_ray_sampler(vol_y, vol_y, pitch_um=pitch)
    sa_r = cv._build_surface_grid("A", vol_y, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
    sb_r = cv._build_surface_grid("B", vol_y, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
    s0, d0, _ = r8.reobserve_surfaces_with_unified_ray_d0(vs, sa_r, sb_r)
    empty_t = np.zeros_like(target, dtype=bool)
    res = r8.evaluate_m3_profile_shadow_v108(vs, s0, d0, empty_t, prop_ab, surrogate_seed=42, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=19)
    assert res["verdict"] == "ABSTAIN" and res["n_original_eligible"] == 0 and "ORIGINAL_ELIGIBLE_LT64" in res["failure_flags"]


def test_05_direct_sign_zero_fill_voters_many_to_one_conflict_and_disconnected_halo():
    cv = load_coscientist_verifier_readonly()
    h, w, pitch = 32, 32, 8.640
    U, V = np.meshgrid(np.arange(w) * pitch, np.arange(h) * pitch, indexing="xy")
    uv = np.stack([U, V], axis=-1)
    # Two disconnected horizontal slabs separated by a gap at row 15..16
    fmask_s = np.ones((h, w), dtype=bool)
    fmask_s[15:17, :] = False
    fmask_d = fmask_s.copy()
    # Direct partner overlap only in top slab rows 2..12; bottom slab rows 18..30 completely disconnected!
    fmask_d[17:, :] = False
    pos_s = np.stack([U, V, np.full((h, w), 5.0 * pitch)], axis=-1)
    pos_d = np.stack([U, V, np.full((h, w), 6.0 * pitch)], axis=-1)
    fp_d = cv.TrilinearFootprint(voxel_ids=np.zeros((h, w, 1), dtype=np.int64), weights=np.zeros((h, w, 1)), volume_shape=(12, h, w))
    n_z = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (h, w, 3)).copy()
    tu = np.broadcast_to(np.array([1.0, 0.0, 0.0]), (h, w, 3)).copy()
    tv = np.broadcast_to(np.array([0.0, 1.0, 0.0]), (h, w, 3)).copy()
    s_src = cv.SampledSurface("s", pitch, pitch, (0.0, 0.0), pos_s, tu, tv, n_z, fmask_s, fp_d, np.zeros((h, w)), uv)
    s_dst = cv.SampledSurface("d", pitch, pitch, (0.0, 0.0), pos_d, tu, tv, n_z, fmask_d, fp_d, np.zeros((h, w)), uv)
    prop = cv.ProposalFit("A_to_B", np.eye(2), np.zeros(2), 0.5, 0.0, 8, np.empty(0, dtype=np.int64))
    sg = r8.compute_direct_and_halo_outward_signs(s_src, s_dst, fmask_s, fmask_d, prop, pitch_um=pitch)
    assert sg["n_direct_src"] > 0
    # Bottom disconnected slab MUST receive ZERO direct or halo sign!
    assert not np.any(sg["direct_sign_src"][17:, :])
    assert not np.any(sg["halo_only_src"][17:, :])

    # Many-to-one conflict: two SEPARATE smooth slabs (rows 0..12 at z=4, rows 18..31 at z=8)
    # folded onto the SAME dst row 4 via an affine collapse with zero fold kink inside either slab!
    pos_s_c = pos_s.copy()
    pos_s_c[:13, :, 2] = 4.0 * pitch
    pos_s_c[18:, :, 2] = 8.0 * pitch
    fmask_s_c = np.zeros((h, w), dtype=bool)
    fmask_s_c[2:11, 2:10] = True
    fmask_s_c[20:29, 2:10] = True
    fmask_d_c = np.zeros((h, w), dtype=bool)
    fmask_d_c[2:11, 2:10] = True
    # Map BOTH y=4 and y=22 -> dst y=4 using scale_y = 0, trans_y = 4*pitch
    prop_col = cv.ProposalFit("A_to_B", np.array([[1.0, 0.0], [0.0, 0.0]]), np.array([0.0, 4.0 * pitch]), 0.5, 0.0, 8, np.empty(0, dtype=np.int64))
    s_src_c = cv.SampledSurface("sc", pitch, pitch, (0.0, 0.0), pos_s_c, tu, tv, n_z, fmask_s_c, fp_d, np.zeros((h, w)), uv)
    s_dst_c = cv.SampledSurface("dc", pitch, pitch, (0.0, 0.0), pos_d, tu, tv, n_z, fmask_d_c, fp_d, np.zeros((h, w)), uv)
    sg_c = r8.compute_direct_and_halo_outward_signs(s_src_c, s_dst_c, fmask_s_c, fmask_d_c, prop_col, pitch_um=pitch)
    assert sg_c["n_many_to_one_conflicts_dst"] >= 1
    assert not sg_c["direct_sign_dst"][4, 4]


def test_06_fast_effective_dof_matches_coscientist_reference():
    cv = load_coscientist_verifier_readonly()
    rng = np.random.default_rng(12345)
    a = ndi.gaussian_filter(rng.standard_normal((64, 64)), 1.4)
    b = ndi.gaussian_filter(rng.standard_normal((64, 64)), 1.4)
    yy, xx = np.indices((64, 64))
    m = ((yy - 32) ** 2 + (xx - 32) ** 2) <= 22 ** 2
    ref = float(cv.estimate_effective_dof(a, b, m))
    cache = r8.prepare_effective_dof_mask_cache(m)
    got = r8.fast_estimate_effective_dof_precomputed(a, b, cache)
    assert abs(got - ref) < 1e-12


def test_07_copied_mean_copy_a_copy_b_and_smooth_broad_mixtures_blocked():
    cv, rng, pitch, nz, n_xy, mid, dz, ta, tb, t18, t34, e1, target, prop_ab, _, ma, mb = _make_toy_world(0)
    # 1) Copied mean at w=0.55 and w=1.00 (legacy 10.7 falsely supports; 10.8 MUST ABSTAIN!)
    for w in (0.55, 1.00):
        mix = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / w)))[:, None, None]
        base = (1.0 - mix) * ta + mix * tb + e1
        ym = base.copy()
        ym[[3, 4, 7, 8]] = 0.5 * (ta + tb) + e1[[3, 4, 7, 8]]
        sa_r = cv._build_surface_grid("A", ym, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
        sb_r = cv._build_surface_grid("B", ym, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
        # Confirm 10.7 legacy flaw reproduced on w=0.55 copied_mean (at n_null=99)!
        if w == 0.55:
            vs107 = _make_dense_volume_sampler(ym, ym, pitch_um=pitch)
            leg = evaluate_m3_outward_depth_shadow(vs107, sa_r, sb_r, target, prop_ab, surrogate_seed=int(rng["surrogate_seed_int"]), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=99)
            assert leg["verdict"] == "SUPPORT"
        vs = r8.make_unified_dense_ray_sampler(ym, ym, pitch_um=pitch)
        s0, d0, _ = r8.reobserve_surfaces_with_unified_ray_d0(vs, sa_r, sb_r)
        res = r8.evaluate_m3_profile_shadow_v108(vs, s0, d0, target, prop_ab, surrogate_seed=int(rng["surrogate_seed_int"]), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=99)
        assert res["verdict"] == "ABSTAIN" and any(
            fl in res["failure_flags"]
            for fl in ("PROFILE_NONMONOTONE_ODD_COLLAPSE", "EXCESSIVE_ORIGINAL_LANDMARK_LOSS", "OUTWARD_CONTINUITY_FAILED")
        ), f"Unexpected copied_mean flags at w={w}: {res['failure_flags']}"

        # copy_A & copy_B also blocked
        ya = base.copy(); ya[[3, 4, 7, 8]] = ta + e1[[3, 4, 7, 8]]
        vsa = r8.make_unified_dense_ray_sampler(ya, ya, pitch_um=pitch)
        sa0, da0, _ = r8.reobserve_surfaces_with_unified_ray_d0(vsa, sa_r, sb_r)
        ra = r8.evaluate_m3_profile_shadow_v108(vsa, sa0, da0, target, prop_ab, surrogate_seed=int(rng["surrogate_seed_int"]), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=99)
        assert ra["verdict"] == "ABSTAIN"

    # 2) Smooth w=3.0 unrelated & wrong34 blocked on world 0; shifted valid18 retained on world 2 (w=0.55)!
    for w, tex_b in ((3.0, tb), (3.0, t34)):
        mix = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / w)))[:, None, None]
        vy = (1.0 - mix) * ta + mix * tex_b + e1
        sa_r = cv._build_surface_grid("A", vy, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
        sb_r = cv._build_surface_grid("B", vy, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
        vs = r8.make_unified_dense_ray_sampler(vy, vy, pitch_um=pitch)
        s0, d0, _ = r8.reobserve_surfaces_with_unified_ray_d0(vs, sa_r, sb_r)
        res = r8.evaluate_m3_profile_shadow_v108(vs, s0, d0, target, prop_ab, surrogate_seed=int(rng["surrogate_seed_int"]), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=99)
        assert res["verdict"] != "SUPPORT", f"False SUPPORT on w={w}: {res['reason']}"

    cv2, rng2, p2, nz2, nxy2, mid2, dz2, ta2, _, t18_2, _, e1_2, tgt2, prop2, _, ma2, mb2 = _make_toy_world(2)
    mix2 = (1.0 / (1.0 + np.exp(-(np.arange(nz2) - mid2) / 0.55)))[:, None, None]
    vy2 = (1.0 - mix2) * ta2 + mix2 * t18_2 + e1_2
    sa2 = cv2._build_surface_grid("A", vy2, p2, p2, 480.0, p2 * (mid2 - 0.5 * dz2))
    sb2 = cv2._build_surface_grid("B", vy2, p2, p2, 480.0, p2 * (mid2 + 0.5 * dz2))
    vs2 = r8.make_unified_dense_ray_sampler(vy2, vy2, pitch_um=p2)
    s20, d20, _ = r8.reobserve_surfaces_with_unified_ray_d0(vs2, sa2, sb2)
    res2 = r8.evaluate_m3_profile_shadow_v108(vs2, s20, d20, tgt2, prop2, surrogate_seed=int(rng2["surrogate_seed_int"]), src_buffered_mask=ma2, dst_buffered_mask=mb2, n_null=99)
    assert res2["verdict"] == "SUPPORT", f"Lost shifted valid18 positive on world 2 at w=0.55: {res2['reason']} flags={res2['failure_flags']}"


def test_08_third_sheet_interception_cumulative_stop_blocks_reentry():
    cv, rng, pitch, _, n_xy, _, _, ta, tb, _, _, _, target, prop_ab, _, ma, mb = _make_toy_world(0)
    nz_e, z_c = 18, 8.75
    zz = np.arange(nz_e, dtype=np.float64)[:, None, None]
    mix = 1.0 / (1.0 + np.exp(-(zz - z_c) / 0.55))
    ew = rng["noise_1"].normal(0.0, 0.45, size=(nz_e, n_xy, n_xy))
    vt = (1.0 - mix) * ta + mix * tb + ew
    gap = np.exp(-0.5 * ((zz - (z_c + 1.25)) / 0.35) ** 2)
    vt = vt * (1.0 - 0.9 * gap) - 2.6 * gap
    vt = np.where(zz >= (z_c + 1.65), ta + ew, vt)
    sa_r = cv._build_surface_grid("A", vt, pitch, pitch, 480.0, pitch * (z_c - 0.425))
    sb_r = cv._build_surface_grid("B", vt, pitch, pitch, 480.0, pitch * (z_c + 0.425))
    _, ma_e, mb_e = trace_buffered_target_evaluation_voxels(sa_r, sb_r, target, prop_ab)
    vs = r8.make_unified_dense_ray_sampler(vt, vt, pitch_um=pitch)
    s0, d0, _ = r8.reobserve_surfaces_with_unified_ray_d0(vs, sa_r, sb_r)
    res = r8.evaluate_m3_profile_shadow_v108(vs, s0, d0, target, prop_ab, surrogate_seed=99, src_buffered_mask=ma_e, dst_buffered_mask=mb_e, n_null=39)
    assert res["verdict"] == "ABSTAIN"


def test_09_unavailable_verdict_never_abstain_and_separate_draw_labels():
    rec = r8.make_unavailable_arm_record("exp106_a4_operator_null", "DISABLED_TEST")
    assert rec["verdict"] == "UNAVAILABLE" and rec["arm_available"] is False
    summ = r8.summarize_native_arms_v108([{**rec, "realized_truth_type": "CORRECT", "true_median_error_um": 0.0}], ["exp106_a4_operator_null"])
    assert summ["native_decision_table"]["exp106_a4_operator_null"]["n_attempts"] == 0
    assert summ["native_decision_table"]["exp106_a4_operator_null"]["n_unavailable_excluded"] == 1


def test_10_m3_with_m2_veto_label_and_conflict_abstention():
    m3 = {"method": "exp108_m3_profile_shadow", "verdict": "SUPPORT", "reason": "SUPPORTED_OUTWARD", "error_estimate_um": 12.0, "error_ci_low_um": 4.0, "error_ci_high_um": 20.0, "failure_flags": []}
    m2 = {"method": "exp108_m2_cond_null", "verdict": "CONTRADICT", "reason": "CONTRADICT_M2", "error_estimate_um": 34.0, "error_ci_low_um": 28.0, "error_ci_high_um": 40.0}
    out, entry = r8.combine_m3_with_m2_veto_v108(m3, m2, case_id="C_TEST")
    assert out["method"] == "exp108_m3_with_m2_veto" and out["display_label"] == "M3 with M2 veto"
    assert out["verdict"] == "ABSTAIN" and entry is not None and entry["combined_label"] == "M3 with M2 veto"


def test_11_dual_channel_null_replays_separate_dog_raw_masks_and_negative_weights():
    cv, rng, pitch, nz, n_xy, mid, dz, ta, _, _, _, e1, target, prop_ab, _, ma, mb = _make_toy_world(0)
    vol_y = np.broadcast_to(ta, (nz, n_xy, n_xy)) + e1
    vs = r8.make_unified_dense_ray_sampler(vol_y, vol_y, pitch_um=pitch)
    sa_r = cv._build_surface_grid("A", vol_y, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
    sb_r = cv._build_surface_grid("B", vol_y, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
    s0, d0, _ = r8.reobserve_surfaces_with_unified_ray_d0(vs, sa_r, sb_r)
    lm = r8.freeze_original_observable_landmarks(s0, d0, target, prop_ab)
    fit = r8._compute_common_coord_dual_channel_fit_and_ci_v108(cv, s0, d0, target, prop_ab, ma, mb, lm, ci_seed=7, n_boot=12)
    assert fit["valid"] and fit["boot_n_valid"] > 0
    # Inject a negative weight copy to confirm negative weights survive filtering!
    w_neg = s0.footprint.weights.copy() * -0.5
    fp_neg = cv.TrilinearFootprint(voxel_ids=s0.footprint.voxel_ids.copy(), weights=w_neg, volume_shape=s0.footprint.volume_shape)
    s0_n = s0.__class__(**{**s0.__dict__, "footprint": fp_neg})
    op = r8.compute_unified_surface_chart_3d_operator_null_v108(
        cv, s0_n, d0, prop_ab, ma, mb, fit["dog_surf"], raw_surf=fit["raw_surf"],
        uv_origin_phys=lm["uv_origin_phys"], uv_scale_phys=lm["uv_scale_phys"],
        surrogate_seed=7, n_surrogates=9, run_dual_channel=True,
    )
    assert op["valid"] and op["run_dual_channel"] is True and op["null_n_eff_raw_median"] is not None


def test_12_m3_mask_only_mode_runs_with_frozen_fields_and_weights():
    cv, rng, pitch, nz, n_xy, mid, dz, ta, _, _, _, e1, target, prop_ab, _, ma, mb = _make_toy_world(0)
    vol_y = np.broadcast_to(ta, (nz, n_xy, n_xy)) + e1
    vs = r8.make_unified_dense_ray_sampler(vol_y, vol_y, pitch_um=pitch)
    sa_r = cv._build_surface_grid("A", vol_y, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
    sb_r = cv._build_surface_grid("B", vol_y, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
    s0, d0, _ = r8.reobserve_surfaces_with_unified_ray_d0(vs, sa_r, sb_r)
    full = r8.evaluate_m3_profile_shadow_v108(vs, s0, d0, target, prop_ab, surrogate_seed=11, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=99)
    assert full["verdict"] == "SUPPORT" and "_mask_only_bundle" in full
    b = full["_mask_only_bundle"]
    mo = r8.evaluate_m3_profile_shadow_v108(
        vs, s0, d0, target, prop_ab, surrogate_seed=11, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=99,
        frozen_weights_for_mask_only=b["frozen_weights"],
        fixed_dog_fields_for_mask_only=b["fixed_dog_fields"],
        fixed_raw_fields_for_mask_only=b["fixed_raw_fields"],
    )
    assert mo["is_mask_only"] is True and mo["verdict"] == "SUPPORT"


def test_13_same_acquisition_reversal_and_paper_only_design_384():
    p = materialize_continuous_parent_source(experiment_ns=r8.EXP_NS_10_8_UNIT_TESTS, source_idx=0, texture_family="F3_voronoi_cellular")
    sc = realize_scene_from_continuous_parent(
        p, experiment_ns=r8.EXP_NS_10_8_UNIT_TESTS, source_idx=0, cell_id=0, scene_id="REV_TEST",
        pitch_um=8.640, direction="A_to_B", overlap_geom="separated_dz2p50", target_radius_um=95.0, jump_um=0.0,
    )
    vol_c = sc.sig_vol + sc.noise_vol_1
    rev = r8._reverse_scene_same_acquisition(sc, vol_c, 8.640)
    assert rev["proposal"].direction == "B_to_A" and rev["surface_src"].name == "B" and rev["surface_dst"].name == "A"
    design = r8.build_paper_only_validation_design_v108()
    assert design["reserved_seed_sequence_root"] == 1070000 and design["reserved_root_spent_in_10_8"] is False
    assert design["primary_allocation_384"]["total_directed_primary_observations"] == 384
    assert len(design["primary_allocation_384"]["eight_physical_cell_table"]) == 8


def test_14_zero_step_real_ct_style_surface_invariant_on_both_sides():
    cv = load_coscientist_verifier_readonly()
    nz, ny, nx, pitch = 16, 48, 48, 8.640
    rng = np.random.default_rng(7)
    vol = rng.normal(100.0, 20.0, size=(nz, ny, nx))
    vs = r8.make_unified_dense_ray_sampler(vol, vol, pitch_um=pitch)
    sa_r = cv._build_surface_grid("A", vol, pitch, pitch, 120.0, pitch * 6.5)
    sb_r = cv._build_surface_grid("B", vol, pitch, pitch, 120.0, pitch * 7.8)
    s0, d0, z_aud = r8.reobserve_surfaces_with_unified_ray_d0(vs, sa_r, sb_r)
    assert z_aud["A_zero_step"]["n_above_1"] == 0 and z_aud["B_zero_step"]["n_above_1"] == 0
    assert z_aud["A_zero_step"]["max_abs_diff"] == 0.0 and z_aud["B_zero_step"]["max_abs_diff"] == 0.0


def test_15_separated_timing_and_memory_profile_v108_smoke():
    prof = r8.measure_fixed_thread_timing_and_memory_v108(radii_um=(55.0,), methods=("exp108_m3_profile_shadow",), n_null=9)
    assert prof["timing_separated_from_tracemalloc"] is True and len(prof["rows"]) == 1
    assert prof["rows"][0]["wall_ms_no_tracemalloc"] > 0 and prof["rows"][0]["fresh_subprocess_peak_rss_mb"] > 0


def test_16_no_nan_json_strict_and_coordinate_free_helper():
    cleaned = r8.sanitize_json_strict({"a": float("nan"), "b": np.float64(1.5), "c": np.bool_(True)})
    assert json.loads(json.dumps(cleaned, allow_nan=False)) == {"a": None, "b": 1.5, "c": True}
