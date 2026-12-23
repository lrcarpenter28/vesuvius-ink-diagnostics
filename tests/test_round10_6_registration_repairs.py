"""12 focused regression tests for Round 10.6 repairs & shared-input controls (`0.00 CU`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from vesuvius_lab.round10_5_registration import (  # noqa: E402
    _evaluate_buffered_zncc_surface_harmonized,
    load_coscientist_verifier_readonly,
)
from vesuvius_lab.round10_6_registration import (  # noqa: E402
    EXP_NS_UNIT_TESTS,
    ROUND10_6_ARMS_ORDER,
    _drop_shared_reserve_voxels,
    _evaluate_core_arms_v106_on_surface,
    build_proposed_source_level_validation_design,
    draw_matched_joint_support_shams,
    evaluate_all_round10_6_arms,
    evaluate_surface_with_fixed_filtered_fields,
    loewner_psd_upper_envelope,
    materialize_continuous_parent_source,
    materialize_immutable_3d_scene,
    measure_end_to_end_full_operator_and_fresh_rss,
    observe_immutable_scene,
    rank_within_native_supports_only,
    realize_scene_from_continuous_parent,
    recompute_truth_and_retrace_after_override,
    run_flat_counterexample_matrix_v106,
    spawn_role_rngs,
    summarize_separated_endpoints_and_parent_bootstrap,
)


def test_01_seed_sequence_decoupling_zero_drift_across_noise_modes() -> None:
    scene = materialize_immutable_3d_scene(
        scene_id="UT_DECOUPLE_01", experiment_ns=EXP_NS_UNIT_TESTS, source_id=1, cell_id=0,
        overlap_geom="tilted_partial_overlap", pitch_um=8.640, direction="A_to_B",
        jump_um=19.0, noise_std=0.55,
    )
    obs_c = observe_immutable_scene(scene, "common_noise_volume")
    obs_i = observe_immutable_scene(scene, "independent_second_noise")
    obs_s = observe_immutable_scene(scene, "shared_signal_only")

    for o1, o2 in ((obs_c, obs_i), (obs_c, obs_s)):
        assert np.array_equal(o1["surface_src"].positions_um, o2["surface_src"].positions_um)
        assert np.array_equal(o1["surface_src"].footprint.voxel_ids, o2["surface_src"].footprint.voxel_ids)
        assert np.array_equal(o1["surface_dst"].footprint.weights, o2["surface_dst"].footprint.weights)
        assert np.array_equal(o1["target_mask"], o2["target_mask"])
        assert np.array_equal(o1["buffered_src_mask"], o2["buffered_src_mask"])
        assert o1["truth"]["truth_type"] == o2["truth"]["truth_type"]
        assert o1["truth"]["true_median_error_um"] == o2["truth"]["true_median_error_um"]
        assert np.array_equal(o1["truth"]["eligible_landmark_ids"], o2["truth"]["eligible_landmark_ids"])
    # Verify distinct noise_1 / noise_2 realizations on B when toggling noise mode
    assert not np.allclose(obs_c["surface_dst"].intensities, obs_i["surface_dst"].intensities)
    assert np.array_equal(obs_c["surface_src"].intensities, obs_i["surface_src"].intensities)
    # Disjoint SeedSequence tuples
    r1 = spawn_role_rngs(EXP_NS_UNIT_TESTS, 1, 0)
    r2 = spawn_role_rngs(EXP_NS_UNIT_TESTS, 1, 1)
    assert r1["entropy_tuple"] != r2["entropy_tuple"] and r1["surrogate_seed_int"] != r2["surrogate_seed_int"]


def test_02_pure_noise_null_truth_and_post_override_truth_recomputation() -> None:
    sc_noise = materialize_immutable_3d_scene(
        scene_id="UT_PURE_NOISE", experiment_ns=EXP_NS_UNIT_TESTS, source_id=2, cell_id=0,
        overlap_geom="flat_subvoxel_dz0p25", is_pure_noise=True, force_zero_proposal=True,
    )
    assert sc_noise.truth["truth_type"] == "PURE_NOISE_NULL"
    assert sc_noise.truth["true_median_error_um"] is None
    assert sc_noise.truth["eligible_landmark_ids"].size == 0

    # Override proposal on a true match (shift by 40 um) -> truth MUST recompute from CORRECT to WRONG!
    sc_true = materialize_immutable_3d_scene(
        scene_id="UT_OVERRIDE_TRUTH", experiment_ns=EXP_NS_UNIT_TESTS, source_id=2, cell_id=1,
        overlap_geom="separated_dz2p50", jump_um=0.0, force_zero_proposal=False,
    )
    assert sc_true.truth["truth_type"] == "CORRECT"
    old_t = sc_true.frozen_proposal.trans_um.copy()
    sc_ovr = recompute_truth_and_retrace_after_override(sc_true, sc_true.frozen_proposal.affine_A, old_t + np.array([40.0, 0.0]))
    assert sc_ovr.truth["truth_type"] == "WRONG"
    assert sc_ovr.truth["true_median_error_um"] is not None and sc_ovr.truth["true_median_error_um"] > 30.0


def test_03_partial_and_asymmetric_overlap_preserve_ge64_after_exclusion_vs_flat_unavailable() -> None:
    cv = load_coscientist_verifier_readonly()
    for og, expect_ge64 in (("flat_subvoxel_dz0p25", False), ("tilted_partial_overlap", True), ("asymmetric_pinch_fold", True)):
        sc = materialize_immutable_3d_scene(
            scene_id=f"UT_OV_{og}", experiment_ns=EXP_NS_UNIT_TESTS, source_id=3, cell_id=hash(og) % 97,
            overlap_geom=og, pitch_um=8.640, direction="A_to_B", jump_um=0.0, force_zero_proposal=True,
        )
        obs = observe_immutable_scene(sc, "common_noise_volume")
        sa, sb = obs["surface_src"], obs["surface_dst"]
        ra, rb = obs["buffered_src_mask"] & sa.valid_mask, obs["buffered_dst_mask"] & sb.valid_mask
        common_v = np.intersect1d(sa.footprint.voxels_for_mask(ra), sb.footprint.voxels_for_mask(rb), assume_unique=True)
        assert common_v.size > 0
        ra_ex = _drop_shared_reserve_voxels(sa, ra, common_v)
        rb_ex = _drop_shared_reserve_voxels(sb, rb, common_v)
        s_ea = _evaluate_buffered_zncc_surface_harmonized(cv, sa, sb, obs["target_mask"], obs["proposal"], use_dog=True, src_filter_mask=ra_ex, dst_filter_mask=rb)
        s_eb = _evaluate_buffered_zncc_surface_harmonized(cv, sa, sb, obs["target_mask"], obs["proposal"], use_dog=True, src_filter_mask=ra, dst_filter_mask=rb_ex)
        if expect_ge64:
            assert s_ea["n_ov0"] >= 64 and s_eb["n_ov0"] >= 64, f"{og} failed >=64 residual: A={s_ea['n_ov0']}, B={s_eb['n_ov0']}"
        else:
            assert s_ea["n_ov0"] == 0 and s_eb["n_ov0"] == 0


def test_04_continuous_parent_reuses_common_geometry_across_pitch_and_reversal() -> None:
    parent = materialize_continuous_parent_source(experiment_ns=EXP_NS_UNIT_TESTS, source_idx=4, texture_family="F3_voronoi_cellular")
    s_ab_864 = realize_scene_from_continuous_parent(
        parent, experiment_ns=EXP_NS_UNIT_TESTS, source_idx=4, cell_id=0, scene_id="UT_CP_AB_864",
        pitch_um=8.640, direction="A_to_B", overlap_geom="separated_dz2p50", jump_um=8.0, local_rot_rad=math.radians(8.0), local_shear=0.06,
    )
    s_ba_936 = realize_scene_from_continuous_parent(
        parent, experiment_ns=EXP_NS_UNIT_TESTS, source_idx=4, cell_id=1, scene_id="UT_CP_BA_936",
        pitch_um=9.362, direction="B_to_A", overlap_geom="separated_dz2p50", jump_um=8.0, local_rot_rad=math.radians(-8.0), local_shear=-0.06,
    )
    assert s_ab_864.parent_source_id == s_ba_936.parent_source_id
    assert s_ab_864.rot_sign == +1 and s_ba_936.rot_sign == -1
    assert s_ab_864.shear_sign == +1 and s_ba_936.shear_sign == -1
    assert s_ab_864.truth["truth_type"] == "CORRECT" and s_ba_936.truth["truth_type"] == "CORRECT"


def test_05_loewner_psd_envelope_beats_entrywise_max_counterexample() -> None:
    # Construct two non-commuting 6x6 SPD matrices where entrywise max fails PSD dominance!
    rng = np.random.default_rng(10605)
    Q1, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    Q2, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    A = Q1 @ np.diag([20.0, 4.0, 1.5, 0.5, 0.2, 0.1]) @ Q1.T
    B = Q2 @ np.diag([18.0, 6.0, 2.0, 0.4, 0.25, 0.08]) @ Q2.T
    M_entrywise = 0.5 * (A + B) + 0.5 * np.maximum(A - B, 0.0)
    # Entrywise max fails to dominate both A and B in Loewner order
    assert min(float(np.min(np.linalg.eigvalsh(M_entrywise - A))), float(np.min(np.linalg.eigvalsh(M_entrywise - B)))) < -1e-3

    M_env, aud = loewner_psd_upper_envelope(A, B)
    assert aud["min_eig_minus_A"] >= -1e-9 and aud["min_eig_minus_B"] >= -1e-9
    assert aud["min_quad_minus_A"] >= -1e-9 and aud["min_quad_minus_B"] >= -1e-9
    assert float(np.min(np.linalg.eigvalsh(M_env))) > 0.0


def test_06_unified_landmarks_no_subsampling_and_mc_batch_telemetry() -> None:
    sc = materialize_immutable_3d_scene(
        scene_id="UT_UNIFIED_LM", experiment_ns=EXP_NS_UNIT_TESTS, source_id=6, cell_id=0,
        overlap_geom="separated_dz2p50", target_radius_um=110.0, jump_um=5.0,
    )
    obs = observe_immutable_scene(sc, "common_noise_volume")
    ev = evaluate_all_round10_6_arms(
        obs["surface_src"], obs["surface_dst"], obs["target_mask"], obs["proposal"],
        surrogate_seed=sc.surrogate_seed, src_buffered_mask=obs["buffered_src_mask"], dst_buffered_mask=obs["buffered_dst_mask"],
        truth_err_map=sc.truth["per_pixel_error_map"], run_excl_both=False, run_operator_null=False, run_legacy_control=False,
    )
    a4 = ev["arms"]["exp106_a4_affine"]
    assert a4["n_eval_landmarks"] > 200  # larger than old 120 subsample cap!
    assert a4["true_median_on_eval_um"] is not None
    assert a4["loewner_meat_min_eig_A"] >= -1e-9 and a4["loewner_meat_min_eig_B"] >= -1e-9
    assert a4["mc_batch_ci_hi_range_um"] >= 0.0


def test_07_decision_consistency_censoring_first_r0_floor_and_symmetric_conjunction() -> None:
    cv = load_coscientist_verifier_readonly()
    # 1. Low-proposal-correlation regression case (`r0 < 0.15` while affine peak aligns nearby!)
    sc = materialize_immutable_3d_scene(
        scene_id="UT_LOW_R0", experiment_ns=EXP_NS_UNIT_TESTS, source_id=7, cell_id=0,
        overlap_geom="separated_dz2p50", jump_um=17.0, noise_std=0.25, force_zero_proposal=True,
    )
    obs = observe_immutable_scene(sc, "common_noise_volume")
    dog_s = _evaluate_buffered_zncc_surface_harmonized(
        cv, obs["surface_src"], obs["surface_dst"], obs["target_mask"], obs["proposal"],
        use_dog=True, src_filter_mask=obs["buffered_src_mask"], dst_filter_mask=obs["buffered_dst_mask"],
    )
    # Artificially depress proposal center cell `r0` to 0.05 (< 0.15) while keeping peak in-tolerance!
    dog_mod = dict(dog_s)
    g_mod = dog_s["zncc_grid"].copy()
    cidx = dog_s["center_idx"]
    g_mod[cidx, cidx] = 0.05
    dog_mod["zncc_grid"] = g_mod
    core = _evaluate_core_arms_v106_on_surface(
        cv, obs["surface_src"], obs["surface_dst"], obs["target_mask"], obs["proposal"], dog_mod,
        surrogate_seed=sc.surrogate_seed, geom_metrics={"n_shared_operator_voxels": 0},
    )
    assert core["exp106_a4_affine"]["verdict"] == "ABSTAIN"
    assert core["exp106_a4_affine"]["reason"] == "ABSTAIN_LOW_OR_NONFINITE_PROPOSAL_CORR"

    # 2. Censored edge peak MUST abstain BEFORE CONTRADICT!
    g_edge = np.full_like(dog_s["zncc_grid"], 0.05)
    g_edge[0, cidx] = 0.92
    dog_edge = dict(dog_s)
    dog_edge["zncc_grid"] = g_edge
    core_edge = _evaluate_core_arms_v106_on_surface(
        cv, obs["surface_src"], obs["surface_dst"], obs["target_mask"], obs["proposal"], dog_edge,
        surrogate_seed=sc.surrogate_seed, geom_metrics={"n_shared_operator_voxels": 0},
    )
    assert core_edge["exp106_a3_rigid"]["verdict"] == "ABSTAIN" and core_edge["exp106_a3_rigid"]["reason"] == "ABSTAIN_CENSORED_BOUNDARY_PEAK"
    assert core_edge["exp106_a4_affine"]["verdict"] == "ABSTAIN" and core_edge["exp106_a4_affine"]["reason"] == "ABSTAIN_CENSORED_BOUNDARY_PEAK"

    # 3. Symmetric conjunction stores separate A3/A4 intervals (error_ci_low_um is None on scalar slot!)
    conj = core["exp106_a3_a4_conjunction"]
    assert conj["error_ci_low_um"] is None and conj["error_ci_high_um"] is None
    assert "a3_interval_um" in conj and "a4_interval_um" in conj


def test_08_operator_null_rejects_mixed_unrelated_counterexample_and_retains_true_matches() -> None:
    res = run_flat_counterexample_matrix_v106(n_worlds=2, op_null_n_surrogates=29)
    sg = res["summary_grid"]
    # Zero false supports on common noise & mixed unrelated quiet across ALL dz!
    for cond in ("null_noise_common", "null_latents_mixed_common", "null_latents_mixed_independent", "null_latents_mixed_quiet"):
        for dz in ("dz_0.25", "dz_0.85", "dz_2.50"):
            assert sg[cond][dz]["exp106_a4_operator_null"]["support"] == 0, f"Op-null leaked on {cond} {dz}!"
            assert sg[cond][dz]["exp106_a4_excl_both"]["support"] == 0, f"Excl-both leaked on {cond} {dz}!"
    # Retains true matches at dz=0.85 and dz=2.50!
    assert sg["positive_same_independent"]["dz_0.85"]["exp106_a4_operator_null"]["support"] == 2
    assert sg["positive_same_independent"]["dz_2.50"]["exp106_a4_operator_null"]["support"] == 2


def test_09_exact_mask_only_lag_grid_parity_and_matched_joint_support_shams() -> None:
    cv = load_coscientist_verifier_readonly()
    sc = materialize_immutable_3d_scene(
        scene_id="UT_MASKONLY_SHAM", experiment_ns=EXP_NS_UNIT_TESTS, source_id=9, cell_id=0,
        overlap_geom="tilted_partial_overlap", pitch_um=8.640, direction="A_to_B", jump_um=0.0, force_zero_proposal=True,
    )
    obs = observe_immutable_scene(sc, "common_noise_volume")
    sa, sb = obs["surface_src"], obs["surface_dst"]
    ra, rb = obs["buffered_src_mask"] & sa.valid_mask, obs["buffered_dst_mask"] & sb.valid_mask
    full_s = _evaluate_buffered_zncc_surface_harmonized(cv, sa, sb, obs["target_mask"], obs["proposal"], use_dog=True, src_filter_mask=ra, dst_filter_mask=rb)
    common_v = np.intersect1d(sa.footprint.voxels_for_mask(ra), sb.footprint.voxels_for_mask(rb), assume_unique=True)
    rb_ex = _drop_shared_reserve_voxels(sb, rb, common_v)
    refilt_eb = _evaluate_buffered_zncc_surface_harmonized(cv, sa, sb, obs["target_mask"], obs["proposal"], use_dog=True, src_filter_mask=ra, dst_filter_mask=rb_ex)
    mo_eb = evaluate_surface_with_fixed_filtered_fields(
        cv, sa, sb, obs["target_mask"], obs["proposal"],
        full_s["field_src"], full_s["field_dst"], refilt_eb["valid_src"], refilt_eb["valid_dst"],
        refiltered_surf_for_assert=refilt_eb,
    )
    assert np.array_equal(mo_eb["n_ov_grid"], refilt_eb["n_ov_grid"])
    ng = refilt_eb["n_ov_grid"]
    lag_med = float(np.median(ng[ng > 0]))
    shams = draw_matched_joint_support_shams(
        cv, sa, sb, obs["target_mask"], obs["proposal"], ra, rb,
        side_to_drop="dst", target_n_ov0=int(refilt_eb["n_ov0"]), target_lag_med=lag_med,
        target_excl_dropped_mask=rb & (~rb_ex), n_shams=2, seed=10609, max_candidates=12,
    )
    assert len(shams) == 2
    assert all("match_feasible" in s and "infeasibility_reason" in s for s in shams)


def test_10_direction_matched_reserved_ring_for_b_to_a_and_zero_overlaps() -> None:
    sc_ba = materialize_immutable_3d_scene(
        scene_id="UT_RING_BA", experiment_ns=EXP_NS_UNIT_TESTS, source_id=10, cell_id=0,
        overlap_geom="separated_dz2p50", pitch_um=9.362, direction="B_to_A", jump_um=6.0,
    )
    assert sc_ba.ring_audit["actual_ring_direction"] == "B_to_A"
    assert sc_ba.ring_audit["v_fit_ring_overlap"] == 0
    assert sc_ba.v_fit_buffered_overlap == 0
    assert sc_ba.v_ring_target_buffered_overlap == 0
    assert sc_ba.ring_audit["fb_cycle_error_ab_um"] is not None and sc_ba.ring_audit["fb_cycle_error_ba_um"] is not None


def test_11_native_support_only_ranking_infeasibility_and_whole_parent_bootstrap() -> None:
    dummy_rows = []
    for p in range(3):
        for i, (tt, vd, sc) in enumerate((
            ("CORRECT", "SUPPORT", 0.90),
            ("WRONG", "ABSTAIN", 0.99),  # high score but ABSTAIN -> MUST NOT enter native ranking!
            ("NO_CORRESPONDENCE", "CONTRADICT", 0.98),
        )):
            for m in ("exp106_c3b_buffered_quad", "exp106_a4_affine"):
                dummy_rows.append({
                    "case_id": f"P{p}_c{i}", "parent_source_id": f"P{p}", "method": m,
                    "realized_truth_type": tt, "true_median_error_um": 5.0 if tt == "CORRECT" else None,
                    "verdict": vd, "reason": "TEST", "calibrated_score": sc,
                    "error_ci_low_um": None, "error_ci_high_um": None, "voter_count_at_proposal": 100, "peak_censored": False,
                })
    rk = rank_within_native_supports_only([r for r in dummy_rows if r["method"] == "exp106_a4_affine"], quotas_k=(2, 3, 4))
    assert rk["quotas"]["k3"]["feasible"] is True and rk["quotas"]["k3"]["bad_among_top_k"] == 0
    assert rk["quotas"]["k4"]["feasible"] is False and rk["quotas"]["k4"]["bad_among_top_k"] is None
    ep = summarize_separated_endpoints_and_parent_bootstrap(dummy_rows, ("exp106_c3b_buffered_quad", "exp106_a4_affine"), quotas_k=(2, 4), n_boot=200)
    assert ep["whole_parent_bootstrap"]["n_parent_sources"] == 3


def test_12_true_legacy_non_alias_fresh_subprocess_rss_and_coordinate_free_gate(tmp_path: Path) -> None:
    # 1. Proposed validation design is unscored and disjoint from 10.6 namespaces
    vd = build_proposed_source_level_validation_design()
    assert vd["reserved_seed_sequence_root"] == 1070000 and vd["source_unit"]["n_independent_continuous_parents"] == 24

    # 2. Fresh subprocess RSS & full-operator timing works cleanly
    prof = measure_end_to_end_full_operator_and_fresh_rss(radii_um=(55.0,), methods=("exp106_c3b_buffered_quad", "exp106_a4_affine"))
    assert len(prof["rows"]) == 2
    assert all(r["end_to_end_full_operator_ms"] > 0 and r["fresh_subprocess_peak_rss_mb"] > 0 for r in prof["rows"])
    assert len(json.dumps(prof, allow_nan=False)) > 50

    # 3. True legacy zero-origin control is NOT a duplicate alias of proposal-centered C3b on shifted scenes
    sc = materialize_immutable_3d_scene(
        scene_id="UT_LEGACY_DIFF", experiment_ns=EXP_NS_UNIT_TESTS, source_id=12, cell_id=0,
        overlap_geom="separated_dz2p50", jump_um=0.0, bg_rot_rad=0.08, force_zero_proposal=False,
    )
    obs = observe_immutable_scene(sc, "common_noise_volume")
    ev = evaluate_all_round10_6_arms(
        obs["surface_src"], obs["surface_dst"], obs["target_mask"], obs["proposal"],
        surrogate_seed=sc.surrogate_seed, src_buffered_mask=obs["buffered_src_mask"], dst_buffered_mask=obs["buffered_dst_mask"],
        run_excl_both=False, run_operator_null=False, run_legacy_control=True,
    )
    leg = ev["arms"]["ref106_weaver_legacy_zero_origin_dog"]
    c3b = ev["arms"]["exp106_c3b_buffered_quad"]
    assert leg["method"] != c3b["method"]
    assert leg["reason"] != c3b["reason"]

    # 4. Coordinate-free directory gate passes clean dir and catches S3 leak
    from run_round10_6_registration_isolated import assert_round10_6_dir_coordinate_free

    (tmp_path / "ROUND10_6_REGISTRATION_REPORT.md").write_text("# Clean\n", encoding="utf-8")
    (tmp_path / "round10_6_dev_matrix_rows.csv").write_text("case_id,verdict\nc0,ABSTAIN\n", encoding="utf-8")
    for jf in ("round10_6_registration_summary.json", "round10_6_realct_50_paired_audit.json", "round10_6_proposed_validation_design.json"):
        (tmp_path / jf).write_text(json.dumps({"ok": True}), encoding="utf-8")
    assert_round10_6_dir_coordinate_free(tmp_path)
    (tmp_path / "ROUND10_6_REGISTRATION_REPORT.md").write_text("s3://vesuvius-challenge-open-data/leak\n", encoding="utf-8")
    with pytest.raises(AssertionError):
        assert_round10_6_dir_coordinate_free(tmp_path)
