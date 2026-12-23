"""Focused regression tests for Round 10.5 registration comparison & shared-input controls.

Verifies all 5 Section-3 Weaver corrections, all 6 Section-4 Co-Scientist pre-import repairs,
and untouched Co-Scientist Round 10.3 return parity against `check_commission.json`.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import sys
import warnings

import pytest
import numpy as np
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from vesuvius_lab.round10_1_b1_b2 import _make_textured_sheet, _shift_image, compute_mask_normalized_dog_2d  # noqa: E402
from vesuvius_lab.round10_4_registration import _wrap_2d_pair_as_planar_surfaces  # noqa: E402
from vesuvius_lab.round10_5_registration import (  # noqa: E402
    ADA_10_4_CHECK_COMMISSION_JSON,
    COSCI_10_3_EXPECTED_FILES,
    COSCI_10_3_RETURN_DIR,
    _clopper_pearson_group_upper_95,
    _peak_rss_mb,
    _surface_trilinear_ids_and_weights,
    adapt_weaver_pair_to_verifier_inputs,
    build_fresh_crossed_design_spec,
    build_locality_domain_with_availability_audit_v2,
    build_union_shifted_bilinear_replacement_mask,
    compute_exact_signed_operator_noise_rho,
    compute_repaired_availability_audit,
    evaluate_all_arms_on_sampled_surfaces,
    evaluate_target_local_consistency_check_v3,
    generate_balanced_3d_paired_cases,
    load_coscientist_verifier_readonly,
    measure_standalone_end_to_end_runtime_and_rss,
    retrace_case_after_proposal_override,
    run_balanced_separating_tests_s1_s2,
    run_parent224_cropped128_paired_canvas_stress,
    valid_bilinear_truth_centers,
    verify_coscientist_10_3_commission_tables,
)


def test_coscientist_10_3_return_intact_and_matches_ada_check_commission_json() -> None:
    for fname in COSCI_10_3_EXPECTED_FILES:
        assert (COSCI_10_3_RETURN_DIR / fname).exists(), f"Missing {fname}"
    assert not (COSCI_10_3_RETURN_DIR / "__pycache__").exists()
    ver = verify_coscientist_10_3_commission_tables(COSCI_10_3_RETURN_DIR, ADA_10_4_CHECK_COMMISSION_JSON)
    assert ver["verified_exact_parity_with_check_commission_json"] is True
    assert ver["n_return_files_verified"] == 19
    assert not (COSCI_10_3_RETURN_DIR / "__pycache__").exists()


def test_repaired_availability_bounded_0_1_surplus_logged_and_zero_denom_unavailable() -> None:
    h, w = 48, 48
    cm = np.zeros((h, w), dtype=bool)
    cm[20:28, 20:28] = True
    req_a = cm.copy()
    req_b = np.zeros((h, w), dtype=bool)
    req_b[16:32, 16:32] = True  # 256 requested pixels
    # Simulate reprojected mba_res spilling 20 pixels beyond req_b (like real-CT pullback surplus!)
    mba_res = np.zeros((h, w), dtype=bool)
    mba_res[16:32, 16:32] = True
    mba_res[15, 16:32] = True  # 16 surplus pixels outside req_b
    mba_res[14, 16:20] = True  # 4 more surplus pixels -> 276 total (> 256!)
    dom = {"res_a": cm.copy(), "mba_res": mba_res, "fit_a": ~cm, "fit_b": ~cm, "mba_fit": ~cm, "mab_fit": ~cm}
    aud = compute_repaired_availability_audit(dom, cm, req_a, req_b, r_a_px=0, r_b_on_a_px=4)
    assert aud["mba_res_available"] is True
    assert aud["mba_res_completeness"] == 1.0  # bounded in [0, 1], never 276/256 = 1.0781!
    assert aud["surplus_mba_res_outside_req_px"] == 20
    assert aud["available_mba_res_in_req_px"] + aud["surplus_mba_res_outside_req_px"] == aud["total_mba_res_px"]
    # Zero denominator for req_ext_a (r_a=0) and empty req_b -> explicitly unavailable (None)!
    assert aud["context_ext_available_a"] is False and aud["context_ext_completeness_a"] is None
    empty = np.zeros((h, w), dtype=bool)
    aud_zero = compute_repaired_availability_audit(dom, empty, empty, empty, r_a_px=0, r_b_on_a_px=0)
    assert aud_zero["mba_res_available"] is False and aud_zero["mba_res_completeness"] is None


def test_parent224_cropped128_identical_center_crossed_directions_and_common_attempts() -> None:
    res = run_parent224_cropped128_paired_canvas_stress(seed=42105, n_textures_per_pitch=1, radii=(0.0, 28.0))
    assert res["parent_canvas_px"] == 224 and res["cropped_canvas_px"] == 128 and res["crop_slice"] == [48, 176]
    # 1 texture x 4 directions x 2 radii x 2 sizes x 2 pitches = 32 attempts
    assert res["n_total_attempts"] == 32
    dirs_seen = Counter(r["direction_idx"] for r in res["records"])
    assert len(dirs_seen) == 4 and set(dirs_seen.values()) == {8}
    # Buffered DoG refuses all 128^2 attempts while evaluating 224^2 -> common_evaluated == 0 reported explicitly!
    p_buf = res["paired_common_attempt_summary"]["full_context_buffered_flank::MaskNorm_DoG"]
    assert p_buf["n_evaluated_128"] == 0 and p_buf["n_common_evaluated"] == 0
    assert p_buf["n_evaluated_224"] > 0


def test_family9_union_replacement_1024_of_1024_vs_legacy_812_992_and_nan_unrelated() -> None:
    h, w = 128, 128
    tm = np.zeros((h, w), dtype=bool)
    tm[68:100, 68:100] = True
    decoy_s, disc_s = (4.25, -3.50), (-7.50, 6.25)
    legacy = np.zeros((h, w), dtype=bool)
    legacy[64:104, 64:104] = True
    union_m = build_union_shifted_bilinear_replacement_mask(tm, (decoy_s, disc_s), (h, w), interp_pad_px=1)
    assert int(np.count_nonzero(valid_bilinear_truth_centers(tm, union_m, disc_s))) == 1024
    assert int(np.count_nonzero(valid_bilinear_truth_centers(tm, union_m, decoy_s))) == 1024
    assert int(np.count_nonzero(valid_bilinear_truth_centers(tm, legacy, disc_s))) == 812
    assert int(np.count_nonzero(valid_bilinear_truth_centers(tm, legacy, decoy_s))) == 992


def test_boundary_censoring_preserved_alongside_weak_or_contradiction_and_search_origin_audit() -> None:
    rng = np.random.default_rng(19)
    h, w = 96, 96
    base = _make_textured_sheet(rng, h, w, 8.640)
    ia = base + rng.normal(0.0, 1.5, (h, w))
    # True shift at (+14.0, 0.0) while proposal is (+6.0, 0.0) -> local peak hits search edge +14 AND contradicts (>25 um)!
    ib = _shift_image(base, 14.0, 0.0) + rng.normal(0.0, 1.5, (h, w))
    ones = np.ones((h, w), dtype=bool)
    cm = np.zeros((h, w), dtype=bool)
    cm[32:56, 32:56] = True
    chk_zero = evaluate_target_local_consistency_check_v3(
        ia, ones, ib, ones, cm, (6.0, 0.0), 8.640, refine_subpixel=True, search_lag_px=14, center_on_proposal=False
    )
    assert chk_zero["peak_censored"] is True
    assert chk_zero["search_box_edge_peak"] is True
    assert chk_zero["detailed_outcome"] in ("contradiction_censored_edge", "weak_evidence_censored_edge")
    assert chk_zero["search_origin_uv_px"] == [0.0, 0.0]
    assert chk_zero["search_contains_proposal"] is True
    assert chk_zero["search_contains_full_tolerance_neighborhood"] is True

    # Proposal outside ±14 zero-origin box fails containment on zero-origin, passes on proposal-centered!
    chk_out = evaluate_target_local_consistency_check_v3(
        ia, ones, ib, ones, cm, (13.0, 0.0), 8.640, refine_subpixel=True, search_lag_px=14, center_on_proposal=False
    )
    chk_pc = evaluate_target_local_consistency_check_v3(
        ia, ones, ib, ones, cm, (13.0, 0.0), 8.640, refine_subpixel=True, search_lag_px=14, center_on_proposal=True
    )
    assert chk_out["search_contains_full_tolerance_neighborhood"] is False
    assert chk_pc["search_contains_full_tolerance_neighborhood"] is True


def test_exact_signed_operator_noise_rho_matches_monte_carlo_and_differs_from_unsigned_v421() -> None:
    cv = load_coscientist_verifier_readonly()
    # Two sheets separated by dz=0.4 vx in a shared 3D white-noise volume (zero signal!)
    pitch = 8.640
    Nz, Ny, Nx = 12, 72, 72
    rng = np.random.default_rng(701)
    vol0 = np.zeros((Nz, Ny, Nx), dtype=np.float64)
    sa = cv._build_surface_grid("A", vol0, pitch, pitch, 240.0, 5.2 * pitch)
    sb = cv._build_surface_grid("B", vol0, pitch, pitch, 240.0, 5.6 * pitch)
    # Displace query by (1.5 px, 0.5 px) so signed DoG filter weights introduce negative side-lobe cancellation vs V421!
    h, w = sa.shape
    tm = np.zeros((h, w), dtype=bool)
    tm[h // 2 - 6 : h // 2 + 6, w // 2 - 6 : w // 2 + 6] = True
    au, av = np.where(tm)
    qu = au.astype(np.float64) + 1.5
    qv = av.astype(np.float64) + 0.5

    op_res = compute_exact_signed_operator_noise_rho(
        sa.footprint.voxel_ids, sa.footprint.weights, sa.valid_mask,
        sb.footprint.voxel_ids, sb.footprint.weights, sb.valid_mask,
        (au, av), (qu, qv), pitch, pitch, use_dog=True,
    )
    rho_exact = op_res["rho_signed_op_exact"]

    # Empirical Monte Carlo expectation of zero-mean DoG inner product on iid 3D white noise
    num_acc, da_acc, db_acc = 0.0, 0.0, 0.0
    for _ in range(180):
        v_n = rng.standard_normal((Nz, Ny, Nx))
        ia, _, _ = cv.sample_volume_trilinear(v_n, sa.positions_um, pitch, sa.valid_mask)
        ib, _, _ = cv.sample_volume_trilinear(v_n, sb.positions_um, pitch, sb.valid_mask)
        da, _ = compute_mask_normalized_dog_2d(ia, sa.valid_mask, pitch)
        db, _ = compute_mask_normalized_dog_2d(ib, sb.valid_mask, pitch)
        va = da[au, av]
        vb = ndi.map_coordinates(np.where(np.isfinite(db), db, 0.0), [qu, qv], order=1, mode="constant", cval=0.0)
        va = va - np.mean(va)
        vb = vb - np.mean(vb)
        num_acc += float(np.dot(va, vb))
        da_acc += float(np.dot(va, va))
        db_acc += float(np.dot(vb, vb))
    rho_mc = num_acc / math.sqrt(da_acc * db_acc)
    assert abs(rho_exact - rho_mc) < 0.03, f"Exact signed operator rho={rho_exact} vs MC={rho_mc}"
    # Contrast with V421 unsigned aggregate cosine (which ignores signed DoG & shift resampling)
    _, _, tch = cv.bilinear_sample_and_support(sb.intensities, sb.valid_mask, qu, qv)
    _, rho_v421 = cv.compute_shared_voxel_overlap(sa.footprint, tm, sb.footprint, tch)
    assert abs(rho_exact - rho_v421) > 0.05


def test_weaver_to_cosci_axis_adapter_and_proposal_corr_floor_and_min64_enforcement() -> None:
    rng = np.random.default_rng(88)
    h, w = 144, 144
    pitch = 8.640
    base = _make_textured_sheet(rng, h, w, pitch)
    s_row, s_col = 4.25, -3.50
    ib = _shift_image(base, s_row, s_col)
    ones = np.ones((h, w), dtype=bool)
    cm = np.zeros((h, w), dtype=bool)
    cm[60:84, 60:84] = True
    sa, sb, p_ab, p_ba, vshp = _wrap_2d_pair_as_planar_surfaces(base, ones, ib, ones, pitch)
    dom = build_locality_domain_with_availability_audit_v2(sa, sb, p_ab, p_ba, cm, vshp, r_a_px=26, r_b_on_a_px=56)
    ad = adapt_weaver_pair_to_verifier_inputs(sa, sb, p_ab, dom["ct_a"], dom["res_a"], dom["ct_ba_res"], dom["mba_res"], cm, (s_row, s_col), vshp)

    # Verify exact (row=u, col=v) <-> (col=u_um, row=v_um) coordinate parity to < 1e-12
    au, av = np.where(cm)
    q_uv = ad["proposal"].predict_partner_uv(ad["surface_src"].uv_coords_um[au, av])
    qr, qc = ad["surface_dst"].uv_to_rc(q_uv)
    assert np.max(np.abs(qr - (au + s_row))) < 1e-12
    assert np.max(np.abs(qc - (av + s_col))) < 1e-12

    # Verify proposal-floor r0>=0.15 (V2161) and min_joint>=64 on a 7x7=49 px target (<64 -> ABSTAIN on exp arms!)
    cm_small = np.zeros((h, w), dtype=bool)
    cm_small[68:75, 68:75] = True  # 49 pixels (< 64, >= 25)
    ev_sm = evaluate_all_arms_on_sampled_surfaces(
        ad["surface_src"], ad["surface_dst"], cm_small, ad["proposal"],
        surrogate_seed=12, src_buffered_mask=dom["res_a"], dst_buffered_mask=dom["mba_res"],
        weaver_raw_pair=(dom["ct_a"], dom["res_a"], dom["ct_ba_res"], dom["mba_res"], (s_row, s_col), pitch),
    )
    for m in ("exp_raw_quad_pcentered", "exp_c3b_buffered_quad_pcentered", "exp_a3_calibrated", "exp_a4_calibrated"):
        assert ev_sm["arms"][m]["verdict"] == "ABSTAIN"


def test_interval_straddling_25um_and_null_nonrejection_abstain_and_group_clopper_pearson_bound() -> None:
    # Unrelated target -> exp_a3 & exp_a4 must NEVER emit CONTRADICT_ABSENT (V2548 fix)
    packs = generate_balanced_3d_paired_cases(
        seed=9101, source_group="U_TEST", pair_id="U_TEST_p0", split="dev",
        texture_family="F3_voronoi_cellular", scenario="unrel_test", direction="A_to_B",
        pitch_um=8.640, correct_jump_um=23.5, wrong_jump_um=26.5, include_unrelated=True,
        delta_z_voxels=2.5, noise_std=0.55,
    )
    for pk in packs:
        c = pk["case"]
        ev = evaluate_all_arms_on_sampled_surfaces(
            c.surface_src, c.surface_dst, c.target_mask, c.proposal,
            surrogate_seed=9101, src_buffered_mask=pk["buffered_src_mask"], dst_buffered_mask=pk["buffered_dst_mask"],
            cosci_case_for_ref=c,
        )
        for m in ("exp_a3_calibrated", "exp_a4_calibrated", "exp_a3_a4_consensus"):
            a = ev["arms"][m]
            assert "ABSENT" not in str(a["reason"]), f"{m} emitted forbidden ABSENT claim: {a['reason']}"
            if a["error_ci_low_um"] is not None and a["error_ci_high_um"] is not None:
                if float(a["error_ci_low_um"]) <= 25.0 <= float(a["error_ci_high_um"]):
                    assert a["verdict"] != "CONTRADICT", f"{m} contradicted despite CI straddling 25 um!"
    # Exact Clopper-Pearson upper bound on 0/20 independent source groups is ~13.91% (never 0.0%!)
    u95 = _clopper_pearson_group_upper_95(0, 20)
    assert 0.13 < u95 < 0.15


def test_independent_reserved_ring_complete_footprint_disjoint_and_post_override_retrace_and_balance() -> None:
    # 1. Reserved ring disjointness (V1207/1235/1322) + post-override retrace (R556)
    packs = generate_balanced_3d_paired_cases(
        seed=9202, source_group="R_TEST", pair_id="R_TEST_p0", split="dev",
        texture_family="F3_voronoi_cellular", scenario="ring_test", direction="A_to_B",
        pitch_um=8.640, delta_z_voxels=0.25, noise_std=0.9, contrast_scale=0.0, include_unrelated=False,
    )
    pk = packs[0]
    assert pk["ring_audit"]["v_fit_ring_overlap"] == 0
    assert pk["v_fit_buffered_target_overlap"] == 0
    pk = retrace_case_after_proposal_override(pk, np.eye(2), np.zeros(2))
    assert pk["case"].shared_voxel_count_at_proposal > 0 and pk["case"].shared_voxel_rho_at_proposal > 0.3

    # 2. Exact factorial balance of fresh 20-source design (R141/147/153)
    specs = build_fresh_crossed_design_spec(n_groups=20)
    assert len(specs) == 160
    sc_p = Counter((s["scenario"], s["pitch_um"]) for s in specs)
    fam_p = Counter((s["texture_family"], s["pitch_um"]) for s in specs)
    for sc in {s["scenario"] for s in specs}:
        assert sc_p[(sc, 8.640)] == sc_p[(sc, 9.362)] == 8
    for fam in {s["texture_family"] for s in specs}:
        assert fam_p[(fam, 8.640)] == fam_p[(fam, 9.362)] > 0

    # 3. Balanced S1 separating test scores BOTH CORRECT and WRONG rotation/shear members across pitches & dirs (R716)
    s1 = run_balanced_separating_tests_s1_s2(seed=105900)
    assert s1["summary"]["CORRECT"]["n"] > 0 and s1["summary"]["WRONG"]["n"] > 0
    assert set(s1["summary"]["CORRECT"]["pitches"].keys()) == {8.640, 9.362}
    assert set(s1["summary"]["WRONG"]["pitches"].keys()) == {8.640, 9.362}
    assert set(s1["summary"]["WRONG"]["directions"].keys()) == {"A_to_B", "B_to_A"}


def test_standalone_runtime_and_peak_rss_json_clean() -> None:
    # 1. Peak RSS unpacks (kb, ok) cleanly and returns finite positive MiB
    rss_now = _peak_rss_mb()
    assert math.isfinite(rss_now) and rss_now > 0.0

    # 2. _surface_trilinear_ids_and_weights emits zero RuntimeWarning on NaN masked coordinates
    pos = np.full((6, 6, 3), np.nan, dtype=np.float64)
    pos[1:5, 1:5, 0] = 2.25
    pos[1:5, 1:5, 1] = 3.50
    pos[1:5, 1:5, 2] = 4.75
    valid = np.zeros((6, 6), dtype=bool)
    valid[1:5, 1:5] = True
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ids, wts = _surface_trilinear_ids_and_weights(pos, valid, (8, 8, 8))
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert np.all(ids[~valid] == -1) and np.allclose(wts[valid].sum(axis=-1), 1.0, atol=1e-6)

    # 3. include_ref_arms=False matches include_ref_arms=True bit-for-bit on all exp DoG arms & rho_signed_op_exact
    pk = generate_balanced_3d_paired_cases(
        seed=9303, source_group="FAST_TEST", pair_id="FAST_TEST_p0", split="dev",
        texture_family="F3_voronoi_cellular", scenario="fast_parity", direction="A_to_B",
        pitch_um=8.640, target_radius_um=75.0, include_unrelated=False, delta_z_voxels=0.85,
    )[0]
    c = pk["case"]
    ev_full = evaluate_all_arms_on_sampled_surfaces(
        c.surface_src, c.surface_dst, c.target_mask, c.proposal,
        surrogate_seed=77, src_buffered_mask=pk["buffered_src_mask"], dst_buffered_mask=pk["buffered_dst_mask"],
        cosci_case_for_ref=c, include_ref_arms=True,
    )
    ev_exp = evaluate_all_arms_on_sampled_surfaces(
        c.surface_src, c.surface_dst, c.target_mask, c.proposal,
        surrogate_seed=77, src_buffered_mask=pk["buffered_src_mask"], dst_buffered_mask=pk["buffered_dst_mask"],
        include_ref_arms=False,
    )
    assert ev_exp["rho_signed_op_exact"] == ev_full["rho_signed_op_exact"]
    assert ev_exp["shared_operator_voxels"] == ev_full["shared_operator_voxels"]
    for m in ("exp_c3b_buffered_quad_pcentered", "exp_a3_calibrated", "exp_a4_calibrated", "exp_a3_a4_consensus"):
        assert ev_exp["arms"][m] == ev_full["arms"][m], f"include_ref_arms parity mismatch on {m}"

    # 4. Standalone end-to-end runtime & OS peak RSS profile succeeds and is strict-JSON clean
    prof = measure_standalone_end_to_end_runtime_and_rss(seed=105999)
    assert len(prof["rows"]) == 12
    for row in prof["rows"]:
        assert float(row["median_runtime_ms"]) > 0.0
        assert float(row["process_peak_rss_mb"]) > 0.0
    dumped = json.dumps(prof, allow_nan=False)
    assert len(dumped) > 100


def test_round10_5_coordinate_free_dir_helper(tmp_path: Path) -> None:
    from run_round10_5_registration_isolated import assert_round10_5_dir_coordinate_free

    (tmp_path / "ROUND10_5_REGISTRATION_REPORT.md").write_text("# Clean Report\n", encoding="utf-8")
    (tmp_path / "round10_5_realct_side_ledger_144.csv").write_text("component_id,side\nc0,plus_side\n", encoding="utf-8")
    (tmp_path / "round10_5_fresh_sources_480_draws.csv").write_text("case_id,verdict\nk0,SUPPORT\n", encoding="utf-8")
    for jf in (
        "round10_5_registration_summary.json",
        "round10_5_realct_side_ledger_144.json",
        "round10_5_cause_and_borrowed_draws.json",
    ):
        (tmp_path / jf).write_text(json.dumps({"ok": True}), encoding="utf-8")
    assert_round10_5_dir_coordinate_free(tmp_path)

    # Inject a forbidden S3 disclosure token and verify the gate catches it
    (tmp_path / "ROUND10_5_REGISTRATION_REPORT.md").write_text(
        "leak s3://vesuvius-challenge-open-data/test\n", encoding="utf-8"
    )
    with pytest.raises(AssertionError):
        assert_round10_5_dir_coordinate_free(tmp_path)
