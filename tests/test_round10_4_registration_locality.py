"""Focused regression tests for Round 10.4 locality path parity, full-context reserves & censoring.

Every test verifies a Round 10.3 finding/counterexample from `ADA_ROUND10_3_REVIEW.md`
without modifying any historical source file or manifest hash.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_round10_local_realct_dev_pilot as pilot_mod  # noqa: E402
from vesuvius_lab.round10_1_b1_b2 import _make_textured_sheet, _shift_image, compute_mask_normalized_dog_2d  # noqa: E402
from vesuvius_lab.round10_4_registration import (  # noqa: E402
    _run_2d_pair_three_paths,
    _wrap_2d_pair_as_planar_surfaces,
    build_locality_domain_with_availability_audit,
    compute_exact_finite_reserve_radii_px,
    compute_target_views_shared_voxels_at_proposal,
    evaluate_locality_domain_with_same_mask_raw_comparators,
    evaluate_target_local_consistency_check_v2,
    replay_family9_split_three_paths,
    solve_forward_displacement_from_inverse_warp_v2,
)


def test_small_target_dog_support_loss_and_full_context_recovery_on_real_b02_masks() -> None:
    expected = {
        "PHerc0813_B02_w04_cc1821": (181, 0, 181),
        "PHerc0813_B02_w05_cc1801": (258, 31, 258),
        "PHerc0813_B02_w01_cc0046": (331, 0, 331),
        "PHerc0813_B02_w02_cc0054": (249, 0, 249),
    }
    spec = pilot_mod.BAND_SPECS[1]
    pitch = float(spec["voxel_um"])
    rad = compute_exact_finite_reserve_radii_px(pitch, use_dog_context=True)
    assert rad["r_dog_px"] == 24
    assert rad["full_context_r_b_on_a_px"] == 52

    with np.load(pilot_mod.REPLAY_DIR / str(spec["archive_npz"]), allow_pickle=False) as arc:
        for cid, (orig_n, strict_n, full_n) in expected.items():
            wid = int(cid.split("_w")[1].split("_")[0])
            cc_id = int(cid.split("_cc")[1])
            pfx = f"w{wid:02d}_"
            obs = arc[pfx + "obs_mid_2d"] > 0
            pr = arc[pfx + "p_champ_2d"]
            ct = arc[pfx + "ct_mid_2d"].astype(np.float64)
            lbl = ndi.label(obs & np.isfinite(pr) & (pr >= 0.16))[0]
            sel = lbl == cc_id
            pos = np.argwhere(sel)
            lo, hi = pos.min(0), pos.max(0) + 1
            ha, wa = sel.shape
            rh = max(160, min(512, hi[0] - lo[0] + 160))
            rw = max(160, min(512, hi[1] - lo[1] + 160))
            u0 = max(0, min(ha - min(ha, rh), (lo[0] + hi[0]) // 2 - rh // 2))
            u1 = min(ha, u0 + min(ha, rh))
            v0 = max(0, min(wa - min(wa, rw), (lo[1] + hi[1]) // 2 - rw // 2))
            v1 = min(wa, v0 + min(wa, rw))
            cm = sel[u0:u1, v0:v1]
            ct_sub = ct[u0:u1, v0:v1]
            m_sub = obs[u0:u1, v0:v1] & np.isfinite(ct_sub)
            assert int(cm.sum()) == orig_n

            # Strict target-only DoG reproduces exact loss
            _, vd_strict = compute_mask_normalized_dog_2d(ct_sub, cm & m_sub, pitch)
            assert int((vd_strict & cm).sum()) == strict_n

            # Full-context buffered reserve recovers 100% of target centers with 0 shared fit/reserve voxels
            sa, sb, p_ab, p_ba, vshp = _wrap_2d_pair_as_planar_surfaces(ct_sub, m_sub, ct_sub, m_sub, pitch)
            dom_fc = build_locality_domain_with_availability_audit(
                sa, sb, p_ab, p_ba, cm, vshp, r_a_px=rad["full_context_r_a_px"], r_b_on_a_px=rad["full_context_r_b_on_a_px"]
            )
            assert dom_fc["audit"]["shared_input_voxels"] == 0
            _, vd_full = compute_mask_normalized_dog_2d(ct_sub, dom_fc["res_a"], pitch)
            assert int((vd_full & cm).sum()) == full_n


def test_support_loss_waterfall_separates_empty_target_filter_erosion_and_partner_loss() -> None:
    rng = np.random.default_rng(11)
    h, w = 160, 160
    pitch = 8.640
    img = _make_textured_sheet(rng, h, w, pitch) + rng.normal(0.0, 2.0, (h, w))
    ones = np.ones((h, w), dtype=bool)
    # 1. Empty original target in reserve (masked out on A)
    ma_empty = ones.copy()
    cm_s = np.zeros((h, w), dtype=bool)
    cm_s[72:88, 72:88] = True
    ma_empty[cm_s] = False
    sa1, sb1, p1, q1, v1 = _wrap_2d_pair_as_planar_surfaces(img, ma_empty, img, ones, pitch)
    d1 = build_locality_domain_with_availability_audit(sa1, sb1, p1, q1, cm_s, v1, r_a_px=0, r_b_on_a_px=31)
    r1 = evaluate_locality_domain_with_same_mask_raw_comparators(sa1, sb1, p1, q1, d1, cm_s, v1, eval_dog=True, eval_raw=False)
    assert r1["MaskNorm_DoG"]["fit_two_dir_pass"] is True
    assert r1["MaskNorm_DoG"]["target_support_status"] == "empty_original_target_in_reserve"
    assert r1["MaskNorm_DoG"]["int_local"]["outcome"] == "absent_support"

    # 2. Non-empty 10x10 target lost completely after target-only DoG filtering
    cm_tiny = np.zeros((h, w), dtype=bool)
    cm_tiny[75:85, 75:85] = True  # 100 px -> 0 after DoG(r_a=0)!
    sa2, sb2, p2, q2, v2 = _wrap_2d_pair_as_planar_surfaces(img, ones, img, ones, pitch)
    d2 = build_locality_domain_with_availability_audit(sa2, sb2, p2, q2, cm_tiny, v2, r_a_px=0, r_b_on_a_px=43)
    r2 = evaluate_locality_domain_with_same_mask_raw_comparators(sa2, sb2, p2, q2, d2, cm_tiny, v2, eval_dog=True, eval_raw=False)
    assert r2["MaskNorm_DoG"]["prefilter_target_reserve_px"] == 100
    assert r2["MaskNorm_DoG"]["postfilter_target_px"] == 0
    assert r2["MaskNorm_DoG"]["target_support_status"] == "lost_all_target_pixels_after_filtering"
    assert r2["MaskNorm_DoG"]["int_local"]["outcome"] == "absent_support"

    # 3. Non-empty target passing filter (>=64 px) but partner reserve hole causes alignment loss
    mb_hole = ones.copy()
    cm_med = np.zeros((h, w), dtype=bool)
    cm_med[68:92, 68:92] = True
    mb_hole[60:100, 60:100] = False
    sa3, sb3, p3, q3, v3 = _wrap_2d_pair_as_planar_surfaces(img, ones, img, mb_hole, pitch)
    d3 = build_locality_domain_with_availability_audit(sa3, sb3, p3, q3, cm_med, v3, r_a_px=0, r_b_on_a_px=31)
    r3 = evaluate_locality_domain_with_same_mask_raw_comparators(sa3, sb3, p3, q3, d3, cm_med, v3, eval_dog=False, eval_raw=True)
    assert r3["Raw_CT_on_same_context_masks"]["postfilter_target_px"] == 576
    assert r3["Raw_CT_on_same_context_masks"]["target_support_status"] in ("lost_at_partner_alignment_lt16", "no_partner_reserve_support")


def test_pm14_search_edge_peak_flagged_censored_never_silent_agreement() -> None:
    rng = np.random.default_rng(29)
    h, w = 96, 96
    base = _make_textured_sheet(rng, h, w, 8.640)
    ia = base + rng.normal(0.0, 1.5, (h, w))
    # True shift is (+14.2, 0.0) -> local grid peak hits boundary +14 (distance 0.2 px = 1.73 um <= 25 um!)
    ib = _shift_image(base, 14.2, 0.0) + rng.normal(0.0, 1.5, (h, w))
    ones = np.ones((h, w), dtype=bool)
    cm = np.zeros((h, w), dtype=bool)
    cm[32:56, 32:56] = True
    res = evaluate_target_local_consistency_check_v2(ia, ones, ib, ones, cm, (14.2, 0.0), 8.640, refine_subpixel=False, search_lag_px=14)
    assert res["search_box_edge_peak"] is True
    assert res["peak_censored"] is True
    assert res["outcome"] == "censored_boundary"
    assert res["verdict"] == "censored_boundary_peak"
    assert res["flagged_by_local_check"] is True


def test_target_view_shared_voxels_at_proposal_detected_independently_of_fit_reserve_disjointness() -> None:
    rng = np.random.default_rng(31)
    h, w = 128, 128
    img = _make_textured_sheet(rng, h, w, 8.640)
    ones = np.ones((h, w), dtype=bool)
    cm = np.zeros((h, w), dtype=bool)
    cm[56:72, 56:72] = True

    # Case A: close sheets (z_sep = 0.4 vx) -> fit/reserve share 0 voxels, target views DO share voxels!
    sa_c, sb_c, p_c, q_c, v_c = _wrap_2d_pair_as_planar_surfaces(img, ones, img, ones, 8.640, z_sep_vx=0.4)
    # Build manually with min_3d_sep_vx=0.0 so close sheet pixels survive in reserve
    d_close = build_locality_domain_with_availability_audit(sa_c, sb_c, p_c, q_c, cm, v_c, r_a_px=0, r_b_on_a_px=2, min_3d_sep_vx=0.0)
    assert d_close["audit"]["shared_input_voxels"] == 0
    sh_close = compute_target_views_shared_voxels_at_proposal(sa_c, sb_c, p_c, d_close, cm, d_close["res_a"], d_close["mba_res"], (0.0, 0.0), v_c, use_dog=False)
    assert sh_close["direct_center_shared_voxels"] > 0
    assert sh_close["pointwise_shared_frac"] == 1.0

    # Case B: separated sheets (z_sep = 6.0 vx) -> 0 on both
    sa_f, sb_f, p_f, q_f, v_f = _wrap_2d_pair_as_planar_surfaces(img, ones, img, ones, 8.640, z_sep_vx=6.0)
    d_far = build_locality_domain_with_availability_audit(sa_f, sb_f, p_f, q_f, cm, v_f, r_a_px=0, r_b_on_a_px=2)
    sh_far = compute_target_views_shared_voxels_at_proposal(sa_f, sb_f, p_f, d_far, cm, d_far["res_a"], d_far["mba_res"], (0.0, 0.0), v_f, use_dog=False)
    assert sh_far["direct_center_shared_voxels"] == 0
    assert sh_far["pointwise_shared_px"] == 0


def test_borrowed_context_unrelated_target_and_raw_same_mask_same_proposal_comparator() -> None:
    rng = np.random.default_rng(77)
    w = 224
    pitch = 8.640
    base = _make_textured_sheet(rng, w, w, pitch)
    unrel = _make_textured_sheet(rng, w, w, pitch)
    ia = base + rng.normal(0.0, 2.0, (w, w))
    flank = _shift_image(base, 4.25, -3.5)
    cm = np.zeros((w, w), dtype=bool)
    cm[105:119, 105:119] = True  # 14x14 target
    dest = np.zeros((w, w), dtype=bool)
    dest[108:125, 100:117] = True
    ib = np.where(dest, unrel, flank) + rng.normal(0.0, 2.0, (w, w))
    ones = np.ones((w, w), dtype=bool)

    res = _run_2d_pair_three_paths(ia, ones, ib, ones, cm, pitch, run_full_patch=False)
    fc = res["full_context_buffered_flank"]
    assert fc["MaskNorm_DoG"]["fit_two_dir_pass"] is True
    assert fc["MaskNorm_DoG"]["postfilter_target_px"] == 196
    assert fc["Raw_CT_on_same_context_masks"]["postfilter_target_px"] == 196
    assert fc["Raw_CT_at_same_DoG_proposal"]["frozen_shift_ab_uv_px"] == fc["MaskNorm_DoG"]["frozen_shift_ab_uv_px"]


def test_sinusoidal_analytic_contraction_bound_and_local_grid_determinant_labeling() -> None:
    h, w = 160, 160
    amp_px = 18.0 / 8.640
    per_u, per_v = float(h), float(w)
    # Worst-case 64x64 period gives exact bound < 0.205
    b_worst = amp_px * (2.0 * math.pi / 64.0)
    assert b_worst < 0.205

    def field_fn(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return 3.0 + amp_px * np.sin(2.0 * math.pi * v / per_v + 0.4), -2.0 + amp_px * np.cos(2.0 * math.pi * u / per_u - 0.3)

    valid_b = np.ones((h, w), dtype=bool)
    valid_b[:, -10:] = False
    tu, tv = np.meshgrid(np.arange(40.0, 120.0, 8.0), np.arange(40.0, 159.0, 8.0), indexing="ij")
    sol = solve_forward_displacement_from_inverse_warp_v2(
        tu, tv, field_fn, valid_b, (h, w), sinusoidal_amp_px=amp_px, sinusoidal_periods_uv=(64.0, 64.0)
    )
    assert sol["local_grid_jacobian_determinant_positive"] is True
    assert sol["analytic_global_contraction_on_r2"] is True
    assert sol["analytic_l_inf_row_sum_bound"] < 0.205
    assert sol["n_unsupported_dest"] > 0


def test_discordant_shift_tested_against_truth_and_split_from_unrelated_no_match() -> None:
    f9 = replay_family9_split_three_paths(seed=42)
    unrel = f9["unrelated_no_correspondence_n6"]["full_patch_reference::MaskNorm_DoG"]["sub"]
    disc = f9["discordant_shift_known_truth_n6"]["full_patch_reference::MaskNorm_DoG"]["sub"]
    ctrl = f9["paired_correct_controls_n12"]["full_patch_reference::MaskNorm_DoG"]["sub"]
    assert unrel["n"] == 6 and disc["n"] == 6 and ctrl["n"] == 12
    assert "false_acceptance_agreement" in unrel
    assert "wrong_n" not in unrel  # never assign fictitious shift errors to unrelated tissue!
    assert disc["wrong_n"] == 6
    assert ctrl["correct_kept_agreement"] == 12
