"""Unit tests for `round10_12_veto.py` (0-raw-overlap, monotonicity, tangent pullback, smoke separation)."""

from __future__ import annotations

from vesuvius_lab import round10_11_v2_builder as v2
from vesuvius_lab import round10_12_veto as veto


def test_apply_monotonic_veto_contract() -> None:
    assert veto.apply_monotonic_veto("SUPPORT", "OK", {"veto_pass": True}) == ("SUPPORT", "OK")
    assert veto.apply_monotonic_veto("CONTRADICT", "WRONG", {"veto_pass": True}) == ("CONTRADICT", "WRONG")
    assert veto.apply_monotonic_veto("SUPPORT", "OK", {"veto_pass": False, "abstain_reason": "R"}) == ("ABSTAIN", "R")
    assert veto.apply_monotonic_veto("CONTRADICT", "WRONG", {"veto_pass": False, "abstain_reason": "R"}) == ("ABSTAIN", "R")
    assert veto.apply_monotonic_veto("ABSTAIN", "OLD", {"veto_pass": True}) == ("ABSTAIN", "OLD")


def test_veto_zero_raw_overlap_and_smoke_separation() -> None:
    sched = v2.build_validation_schedule_v2_schedule_b()
    # C0 positive shift 15 um (F4, 9.362 um) -> strong `S_H1_pred` over `S_H0_common`!
    o_c0 = v2.materialize_v2_cell_observations(
        sched[0], "F4_bandpass_warped", 0, 9.362,
        root_ns=1069600, experiment_ns=10696302, texture_backend="python",
    )[0]
    v_c0 = veto.evaluate_external_flank_25pair_veto_v1012(
        o_c0.vol_sampler, o_c0.surface_src_d0, o_c0.surface_dst_d0, o_c0.target_mask, o_c0.proposal,
        cfg=veto.VetoConfigV1012(station_set="outward4"),
    )
    assert v_c0["raw_ov_flank_target"] == 0 and v_c0["raw_ov_flank_ab"] == 0
    assert v_c0["n_cross_pairs"] == 16
    assert v_c0["veto_pass"] is True
    assert v_c0["margin"] > 0.25

    # C14 oblique share=0.50 s=2.0 (unequal grid spb=1.08!) -> `S_H0_common` dominates!
    o_c14 = [
        o for o in v2.materialize_v2_cell_observations(
            sched[0], "F4_bandpass_warped", 14, 9.362,
            root_ns=1069600, experiment_ns=10696302, texture_backend="python",
        )
        if o.common_variance_share == 0.50 and o.slope_um_per_vx == 2.0 and o.direction == "A_to_B"
    ][0]
    v_c14 = veto.evaluate_external_flank_25pair_veto_v1012(
        o_c14.vol_sampler, o_c14.surface_src_d0, o_c14.surface_dst_d0, o_c14.target_mask, o_c14.proposal,
        cfg=veto.VetoConfigV1012(station_set="outward4"),
    )
    assert v_c14["raw_ov_flank_target"] == 0 and v_c14["raw_ov_flank_ab"] == 0
    assert not v_c14["veto_pass"]
    assert v_c14["margin"] < 0.15

    # C8 static common -> `S_H0_common` dominates!
    o_c8 = v2.materialize_v2_cell_observations(
        sched[0], "F4_bandpass_warped", 8, 9.362,
        root_ns=1069600, experiment_ns=10696302, texture_backend="python",
    )[0]
    v_c8 = veto.evaluate_external_flank_25pair_veto_v1012(
        o_c8.vol_sampler, o_c8.surface_src_d0, o_c8.surface_dst_d0, o_c8.target_mask, o_c8.proposal,
        cfg=veto.VetoConfigV1012(station_set="outward4"),
    )
    assert not v_c8["veto_pass"]


def test_corrected_parent_arm_restores_bindings_and_runs_cleanly() -> None:
    from vesuvius_lab import round10_10_registration as r10_10
    from vesuvius_lab import round10_11_candidate_arm as cand_arm

    b_cov = r10_10._joint_multistation_pair_cov
    b_cmb = r10_10._combine_multi_station_footprints
    b_anc = r10_10.check_physical_anchor_total_map_consistency
    b_apw = cand_arm.anchor_piecewise_v1011
    b_nui = r10_10._estimate_defensible_3d_nuisances_v108

    sched = v2.build_validation_schedule_v2_schedule_b()
    o_c0 = v2.materialize_v2_cell_observations(
        sched[0], "F4_bandpass_warped", 0, 9.362,
        root_ns=1069600, experiment_ns=10696302, texture_backend="python",
    )[0]
    res = veto.evaluate_round10_12_corrected_parent_arm(
        o_c0.vol_sampler, o_c0.surface_src_d0, o_c0.surface_dst_d0, o_c0.target_mask, o_c0.proposal,
        surrogate_seed=o_c0.surrogate_seed,
        src_buffered_mask=o_c0.buffered_src_mask, dst_buffered_mask=o_c0.buffered_dst_mask,
        n_null=19, run_native=True,
    )
    assert res["noise_estimate"]["identifiable"] is True
    assert res["native"] is not None and res["corrected"] is not None
    assert r10_10._joint_multistation_pair_cov is b_cov
    assert r10_10._combine_multi_station_footprints is b_cmb
    assert r10_10.check_physical_anchor_total_map_consistency is b_anc
    assert cand_arm.anchor_piecewise_v1011 is b_apw
    assert r10_10._estimate_defensible_3d_nuisances_v108 is b_nui
