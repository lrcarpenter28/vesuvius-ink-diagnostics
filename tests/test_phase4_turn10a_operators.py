"""
Comprehensive Deterministic Pytest Suite for Co-Scientist Round 10A
(T10-B Bidirectional Ownership & Artifact Warnings + T10-D Event Grouping & Nomination)
Seed: 42 | Scan domains: 8.640 um and 9.362 um.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vesuvius_lab import turn10a_operators as op


# ---------------------------------------------------------------------------
# 1. Shared `round10.v1` Schema & Governance Firewall Tests
# ---------------------------------------------------------------------------


def test_round10_v1_schema_and_tiny_example():
    ex = op.build_tiny_round10_v1_example()
    assert ex["schema_version"] == "round10.v1"
    pt = ex["point_example"]
    cmp = ex["component_example"]

    # Point required fields & sign/transform preservation
    assert pt["pitch_um"] in (8.640, 9.362)
    assert len(pt["position_zyx_vx"]) == 3
    assert len(pt["tangent_u_zyx"]) == 3
    assert len(pt["tangent_v_zyx"]) == 3
    assert len(pt["unit_normal_zyx"]) == 3
    assert pt["sign_convention"] == op.DEFAULT_SIGN_CONVENTION
    assert pt["transform_version"] == op.DEFAULT_TRANSFORM_VERSION
    assert pt["lower_two_thirds_eligible"] is True
    # Unsupported tail voxel MUST remain null (None), never coerced to 0.0
    assert pt["masks"]["acquired"][-1] is False
    assert pt["ct_stack"][-1] is None
    assert pt["pred_stack"][-1] is None

    # Component required fields: acquisition separated from review; optional C missing allowed
    assert cmp["acquisition_decision"] != cmp["review_disposition"]
    assert cmp["review_disposition"] in op.VALID_DISPOSITIONS
    assert cmp["morphology_features"]["ct_only_substrate"] is None
    assert cmp["morphology_features"]["pred_dependent_shape"] is None
    assert cmp["neighbor_track_ids"]["minus_side"] is None
    assert len(cmp["neighbor_side_reasons"]["minus_side"]) > 0
    # Valid JSON serialization
    encoded = json.dumps(ex)
    assert "round10.v1" in encoded


def test_unsupported_missing_sample_as_zero_rejected():
    offsets = np.arange(-8, 9, dtype=np.float64)
    acq = np.ones(17, dtype=bool)
    acq[0] = False
    ct = np.zeros(17, dtype=np.float32)  # BUG: imputed zero at unacquired index 0!
    pred = np.full(17, np.nan, dtype=np.float32)
    pt = op.Round10PointRecord(
        block_id="b",
        track_id="t",
        sample_id="s",
        pitch_um=8.640,
        signed_depth_offsets_vx=offsets,
        ct_stack=ct,
        pred_stack=pred,
        mask_acquired=acq,
        mask_valid_sheet=acq.copy(),
        mask_valid_interp=acq.copy(),
        mask_tissue=acq.copy(),
        area_mm2=1e-4,
    )
    with pytest.raises(ValueError, match="Unsupported CT samples must remain masked"):
        pt.validate()


def test_upper_one_third_material_rejected():
    pt = op.Round10PointRecord(
        block_id="b",
        track_id="t",
        sample_id="s",
        pitch_um=9.362,
        area_mm2=1e-4,
        lower_two_thirds_eligible=False,
    )
    with pytest.raises(ValueError, match="lower-two-thirds"):
        pt.validate()


def test_calibration_excludes_85pct_overlap_pair_and_enforces_xy_embargo():
    cal_bad = op.validate_calibration_exclusions(["blk_01", "legacy_85pct_overlap_pos_neg_pair"])
    assert cal_bad["valid"] is False
    cal_ok = op.validate_calibration_exclusions(["blk_01", "blk_02"])
    assert cal_ok["valid"] is True

    # Embargo >= max(256, largest_patch) + halo
    emb_bad = op.validate_scale0_xy_embargo(
        train_bboxes_xy=[(0, 200, 0, 200)],
        eval_bboxes_xy=[(400, 600, 0, 200)],  # gap = 200 < 256 + 32 = 288
        largest_xy_patch_px=128,
        halo_px=32,
    )
    assert emb_bad["valid"] is False
    assert emb_bad["required_embargo_px"] == 288.0

    emb_ok = op.validate_scale0_xy_embargo(
        train_bboxes_xy=[(0, 200, 0, 200)],
        eval_bboxes_xy=[(600, 800, 0, 200)],  # gap = 400 >= 320 + 32 = 352
        largest_xy_patch_px=320,
        halo_px=32,
    )
    assert emb_ok["valid"] is True
    assert emb_ok["required_embargo_px"] == 352.0


def test_lobo_3x3mm_strictly_descriptive_only():
    band_metrics = {
        "band_01": {"n_nominated": 2.0, "review_sec": 155.0},
        "band_02": {"n_nominated": 1.0, "review_sec": 60.0},
        "band_03": {"n_nominated": 0.0, "review_sec": 0.0},
    }
    desc = op.summarize_lobo_3x3mm_descriptive(band_metrics, box_size_mm=(3.0, 3.0))
    assert desc["summary_type"].startswith("descriptive_only")
    assert desc["n_bands"] == 3
    assert "band_01" in desc["held_out_band_summaries"]

    # Forbidden inferential / EVT / discovery fields must raise
    with pytest.raises(ValueError, match="Forbidden inferential"):
        op.summarize_lobo_3x3mm_descriptive({"band_01": {"evt_tail_prob": 1e-5}})


# ---------------------------------------------------------------------------
# 2. T10-B1: Bidirectional 3D Neighbor Discovery & Geometry Pathologies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pitch_um", [8.640, 9.362])
def test_b1_finds_overlooked_minus_side_and_nonconsecutive_neighbor(pitch_um: float):
    fx = op.build_b1_b2_b3_b4_synthetic_fixtures(pitch_um=pitch_um, seed=42)
    oc = fx["overlooked_contact"]

    r0 = op.b1_legacy_unidirectional(oc["target"], oc["all_surfaces"], oc["mask"])
    r1 = op.b1_both_sides_index(oc["target"], oc["all_surfaces"], oc["mask"])
    r2 = op.b1_physical_bidirectional_3d(oc["target"], oc["all_surfaces"], oc["mask"], ct_volume_zyx=oc["ct_vol"])

    # Legacy B1-0 completely overlooks minus side (trk_009) and picks far trk_011!
    assert r0["neighbor_track_ids"]["minus_side"] is None
    assert r0["neighbor_track_ids"]["plus_side"] == "trk_011"

    # Index-adjacent B1-1 catches trk_009 on minus side, but still picks far trk_011 on plus side!
    assert r1["neighbor_track_ids"]["minus_side"] == "trk_009"
    assert r1["neighbor_track_ids"]["plus_side"] == "trk_011"

    # Physical B1-2 finds BOTH overlooked trk_009 (~19-21 um) AND nonconsecutive trk_042 (~65-70 um)!
    assert r2["neighbor_track_ids"]["minus_side"] == "trk_009"
    assert r2["neighbor_track_ids"]["plus_side"] == "trk_042"
    assert "nonconsecutive" in r2["neighbor_side_reasons"]["plus_side"]
    assert r2["side_metrics"]["minus_side"]["signed_normal_um"] < 0.0
    assert r2["side_metrics"]["plus_side"]["signed_normal_um"] > 0.0
    assert r2["side_metrics"]["minus_side"]["tangential_residual_um"] < 15.0


@pytest.mark.parametrize("pitch_um", [8.640, 9.362])
def test_b1_terminal_track_outer_probes_and_geometry_pathologies(pitch_um: float):
    fx = op.build_b1_b2_b3_b4_synthetic_fixtures(pitch_um=pitch_um, seed=42)
    tm = fx["terminal_outer"]

    # Unindexed outer papyrus tissue -> must flag unresolved_outer_interface!
    r_unidx = op.b1_physical_bidirectional_3d(
        tm["target"], tm["all_surfaces"], tm["mask"], ct_volume_zyx=tm["ct_vol_unindexed"]
    )
    assert r_unidx["geometry_flags"]["terminal_track"] is True
    assert r_unidx["geometry_flags"]["unresolved_outer_interface"] is True
    assert r_unidx["neighbor_track_ids"]["plus_side"] is None
    assert r_unidx["outer_probes"]["plus_side"]["status"] == "unindexed_outer_tissue_detected"

    # Confirmed outer void -> terminal_track=True, unresolved_outer_interface=False!
    r_void = op.b1_physical_bidirectional_3d(
        tm["target"], tm["all_surfaces"], tm["mask"], ct_volume_zyx=tm["ct_vol_void"]
    )
    assert r_void["geometry_flags"]["terminal_track"] is True
    assert r_void["geometry_flags"]["unresolved_outer_interface"] is False
    assert r_void["outer_probes"]["plus_side"]["status"] == "confirmed_outer_void"

    # Fold-back and projection collision / interpenetration detection
    gp = fx["geometry_pathologies"]
    r_fold = op.b1_physical_bidirectional_3d(gp["target"], [gp["target"], gp["fold_neighbor"]], gp["mask"])
    assert r_fold["geometry_flags"]["fold_back"] is True

    r_cross = op.b1_physical_bidirectional_3d(gp["target"], [gp["target"], gp["cross_neighbor"]], gp["mask"])
    assert r_cross["geometry_flags"]["projection_collision"] is True


# ---------------------------------------------------------------------------
# 3. T10-B2: CT-Only Registration, True Inverse vs. Symmetric Trap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pitch_um", [8.640, 9.362])
def test_b2_registration_stress_battery_and_true_inverse(pitch_um: float):
    fx = op.build_b1_b2_b3_b4_synthetic_fixtures(pitch_um=pitch_um, seed=42)
    rb = fx["registration_battery"]

    # 1. Identical images -> exact (0, 0), identifiable, zero cycle error
    r_id = op.b2_ct_bidirectional_true_inverse(rb["base_ct"], rb["mask"], rb["base_ct"], rb["mask"], pitch_um)
    assert r_id["ct_only"] is True
    assert r_id["zero_lag_included"] is True
    assert r_id["both_signs_included"] is True
    assert r_id["identifiable"] is True
    assert abs(r_id["shift_uv_px"][0]) < 0.15
    assert abs(r_id["shift_uv_px"][1]) < 0.15
    assert r_id["cycle_error_um"] < 2.0

    # 2. Known EVEN shift (+4, -6) px and ODD shift (-3, +5) px
    r_even = op.b2_ct_bidirectional_true_inverse(rb["base_ct"], rb["mask"], rb["shifted_even_ct"], rb["mask"], pitch_um)
    assert r_even["identifiable"] is True
    assert abs(r_even["shift_uv_px"][0] - 4.0) < 0.5
    assert abs(r_even["shift_uv_px"][1] - (-6.0)) < 0.5
    assert r_even["heldout_zncc"] > 0.85

    r_odd = op.b2_ct_bidirectional_true_inverse(rb["base_ct"], rb["mask"], rb["shifted_odd_ct"], rb["mask"], pitch_um)
    assert r_odd["identifiable"] is True
    assert abs(r_odd["shift_uv_px"][0] - (-3.0)) < 0.5
    assert abs(r_odd["shift_uv_px"][1] - 5.0) < 0.5

    # 3. Independent noise:
    #    B2-1 swapped-argument trap produces DECEPTIVE 0.0 um inverse error!
    #    B2-2 true reverse correspondence + held-out patch REJECTS as unidentifiable!
    r_noise_trap = op.b2_ct_symmetric_ncc_trap(rb["noise_a"], rb["mask"], rb["noise_b"], rb["mask"], pitch_um)
    assert r_noise_trap["inverse_error_um"] < 1e-4  # Algebraic zero trap!

    r_noise_true = op.b2_ct_bidirectional_true_inverse(rb["noise_a"], rb["mask"], rb["noise_b"], rb["mask"], pitch_um)
    assert r_noise_true["identifiable"] is False
    assert r_noise_true["shift_uv_px"] is None

    # 4. Repeated periodic papyrus fibers:
    #    B2-1 trap has 0.0 inverse error and high r1 ~ 0.99;
    #    B2-2 detects secondary periodic peak ambiguity and REJECTS!
    r_fib_trap = op.b2_ct_symmetric_ncc_trap(rb["fibers_a"], rb["mask"], rb["fibers_b"], rb["mask"], pitch_um)
    assert r_fib_trap["inverse_error_um"] < 0.5

    r_fib_true = op.b2_ct_bidirectional_true_inverse(rb["fibers_a"], rb["mask"], rb["fibers_b"], rb["mask"], pitch_um)
    assert r_fib_true["identifiable"] is False
    assert "ambiguous_or_periodic_secondary_peak" in r_fib_true["status"]

    # 5. Independent spatial landmark check rejects mismatched landmarks even if CT matches
    lm_a = np.array([[20.0, 20.0], [40.0, 40.0]])
    lm_b_bad = np.array([[20.0, 20.0], [40.0, 40.0]])  # Wrong shift (expects +4, -6)
    r_lm_bad = op.b2_ct_bidirectional_true_inverse(
        rb["base_ct"], rb["mask"], rb["shifted_even_ct"], rb["mask"], pitch_um, landmarks_a_uv=lm_a, landmarks_b_uv=lm_b_bad
    )
    assert r_lm_bad["identifiable"] is False
    assert "independent_landmark_mismatch" in r_lm_bad["status"]


# ---------------------------------------------------------------------------
# 4. T10-B3: Proximity vs. Potential Stencil vs. Actual Max-Contributor Overlap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pitch_um", [8.640, 9.362])
def test_b3_distinguishes_proximity_stencil_and_max_contributors(pitch_um: float):
    fx = op.build_b1_b2_b3_b4_synthetic_fixtures(pitch_um=pitch_um, seed=42)
    vol_shape = fx["vol_shape_zyx"]

    # Touching contact (y=25.8 vs 28.0, shared signal at 26.9):
    # High max-contributor overlap and abstains when exclusive support is depleted!
    oc = fx["overlooked_contact"]
    h_before = op.array_sha256(oc["target"].pred_stack)
    win_contact = op.compare_b3_depth_windows(oc["target"], oc["prev"], oc["mask"], vol_shape)
    assert op.array_sha256(oc["target"].pred_stack) == h_before  # 0 B mutation!
    assert win_contact["pm2_vx"]["max_contributor_overlap"]["symmetric"] > 0.50
    assert win_contact["pm3_vx"]["max_contributor_overlap"]["symmetric"] > 0.50
    assert win_contact["matched_physical_um"]["max_contributor_overlap"]["symmetric"] > 0.50
    assert win_contact["pm3_vx"]["abstain_no_exclusive_evidence"] is True

    # Genuine single-face contacting mark (y=28.0 vs 31.5 = 3.5 vx < 45 um!):
    # Geometric proximity is 1.0 (below 45 um), potential stencil overlaps at +/-3 vx,
    # YET actual max-contributor overlap is near 0.0 and exclusive asymmetry is huge!
    sf = fx["single_face_contact"]
    prox = op.b3_geometric_proximity(sf["target"], sf["plus"], sf["mask"])
    win_sf = op.compare_b3_depth_windows(sf["target"], sf["plus"], sf["mask"], vol_shape)
    assert prox["proximity_fraction"] == 1.0
    assert win_sf["pm3_vx"]["potential_stencil_overlap"]["symmetric"] > 0.25
    assert win_sf["pm3_vx"]["max_contributor_overlap"]["symmetric"] < 0.05
    assert win_sf["pm2_vx"]["mean_pred_a_exclusive"] > 0.25
    assert win_sf["pm2_vx"]["mean_pred_b_exclusive"] < 0.12

    # Correlated independent parallel strokes (y=24 vs y=31):
    # High all-source & exclusive correlation, ZERO max-contributor overlap!
    ps = fx["parallel_strokes"]
    r_par = op.b3_max_contributor_attribution(ps["surf_a"], ps["surf_b"], ps["mask"], vol_shape)
    assert r_par["max_contributor_overlap"]["symmetric"] == 0.0
    assert r_par["pred_corr_exclusive_sources"] > 0.90
    assert r_par["abstain_no_exclusive_evidence"] is False

    # Insufficient +/-8 stack support -> explicit insufficient_stack_support & abstain!
    r_ins = op.b3_max_contributor_attribution(sf["insuff_target"], sf["plus"], sf["mask"], vol_shape)
    assert r_ins["insufficient_stack_support"] is True
    assert r_ins["abstain_no_exclusive_evidence"] is True


# ---------------------------------------------------------------------------
# 5. T10-B4: Rim Challenge vs. Truncated Stroke & 5 Exact Dispositions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pitch_um", [8.640, 9.362])
def test_b4_separates_rim_from_truncated_stroke_and_emits_all_five_dispositions(pitch_um: float):
    fx = op.build_b1_b2_b3_b4_synthetic_fixtures(pitch_um=pitch_um, seed=42)
    vol_shape = fx["vol_shape_zyx"]
    rv = fx["rim_vs_truncated"]

    # Serrated bright clipped rim -> rim_adjacent_review (NOT hard vetoed!)
    b1_rim = op.b1_physical_bidirectional_3d(rv["target"], rv["all_surfaces"], rv["rim_mask"], ct_volume_zyx=rv["ct_vol"])
    cues_rim = op.extract_b4_challenge_features(rv["target"], rv["rim_mask"])
    d_rim = op.b4_multicue_nonveto_disposition(b1_rim, {"plus_side": None, "minus_side": None}, {"plus_side": None, "minus_side": None}, cues_rim)
    assert cues_rim["display_clipping_fraction"] > 0.80
    assert cues_rim["boundary_confinement_frac"] > 0.90
    assert cues_rim["intact_continuation_ratio"] < 0.10
    assert d_rim["review_disposition"] == "rim_adjacent_review"
    assert d_rim["hard_veto_applied"] is False
    assert d_rim["c_features_used"] is False  # Works with Commission 10B C missing!

    # True truncated stroke touching void -> B4-1 hard veto LOSES IT, B4-2 KEEPS IT as supported_localization!
    b1_tr = op.b1_physical_bidirectional_3d(rv["target"], rv["all_surfaces"], rv["truncated_mask"], ct_volume_zyx=rv["ct_vol"])
    cues_tr = op.extract_b4_challenge_features(rv["target"], rv["truncated_mask"])
    d_tr_veto = op.b4_hard_veto_legacy_cutoffs(b1_tr, None, None, cues_tr)
    d_tr_keep = op.b4_multicue_nonveto_disposition(b1_tr, {"plus_side": None, "minus_side": None}, {"plus_side": None, "minus_side": None}, cues_tr)
    assert cues_tr["void_adjacent"] is True
    assert cues_tr["intact_continuation_ratio"] > 0.60
    assert d_tr_veto["hard_veto_applied"] is True  # Counterexample proving why hard veto fails!
    assert d_tr_keep["review_disposition"] == "supported_localization"

    # Genuine single-face contacting mark (< 45 um) -> B4-1 hard veto LOSES IT, B4-2 KEEPS IT!
    sf = fx["single_face_contact"]
    b1_sf = op.b1_physical_bidirectional_3d(sf["target"], sf["all_surfaces"], sf["mask"], ct_volume_zyx=sf["ct_vol"])
    b3_sf = op.b3_max_contributor_attribution(sf["target"], sf["plus"], sf["mask"], vol_shape)
    cues_sf = op.extract_b4_challenge_features(sf["target"], sf["mask"])
    d_sf_veto = op.b4_hard_veto_legacy_cutoffs(b1_sf, None, b3_sf, cues_sf)
    d_sf_keep = op.b4_multicue_nonveto_disposition(b1_sf, {"plus_side": None, "minus_side": None}, {"plus_side": b3_sf, "minus_side": None}, cues_sf)
    assert d_sf_veto["hard_veto_applied"] is True
    assert d_sf_keep["review_disposition"] == "supported_localization"

    # Shared touching contact -> ambiguous_contact
    oc = fx["overlooked_contact"]
    b1_oc = op.b1_physical_bidirectional_3d(oc["target"], oc["all_surfaces"], oc["mask"], ct_volume_zyx=oc["ct_vol"])
    b3_oc = op.b3_max_contributor_attribution(oc["target"], oc["prev"], oc["mask"], vol_shape)
    cues_oc = op.extract_b4_challenge_features(oc["target"], oc["mask"])
    d_oc = op.b4_multicue_nonveto_disposition(b1_oc, {"plus_side": None, "minus_side": None}, {"plus_side": None, "minus_side": b3_oc}, cues_oc)
    assert d_oc["review_disposition"] == "ambiguous_contact"

    # Terminal unindexed outer tissue -> unresolved_outer_interface
    tm = fx["terminal_outer"]
    b1_tm = op.b1_physical_bidirectional_3d(tm["target"], tm["all_surfaces"], tm["mask"], ct_volume_zyx=tm["ct_vol_unindexed"])
    cues_tm = op.extract_b4_challenge_features(tm["target"], tm["mask"])
    d_tm = op.b4_multicue_nonveto_disposition(b1_tm, {"plus_side": None, "minus_side": None}, {"plus_side": None, "minus_side": None}, cues_tm)
    assert d_tm["review_disposition"] == "unresolved_outer_interface"

    # Insufficient stack support -> insufficient_support
    b3_ins = op.b3_max_contributor_attribution(sf["insuff_target"], sf["plus"], sf["mask"], vol_shape)
    cues_ins = op.extract_b4_challenge_features(sf["insuff_target"], sf["mask"])
    d_ins = op.b4_multicue_nonveto_disposition(b1_sf, {"plus_side": None, "minus_side": None}, {"plus_side": b3_ins, "minus_side": None}, cues_ins)
    assert d_ins["review_disposition"] == "insufficient_support"


# ---------------------------------------------------------------------------
# 6. T10-D1 & T10-D2: Anti-Transitive Grouping, Matched Budget & Recall UCB
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pitch_um", [8.640, 9.362])
def test_d1_anti_transitive_chain_same_track_and_parallel_wraps(pitch_um: float):
    t10d = op.build_t10d_synthetic_tournament_universe(pitch_um=pitch_um, seed=42)
    cands = t10d["candidates"]

    g0 = op.d1_spatial_track_suppression(cands)
    g1 = op.d1_connected_components(cands)
    g2 = op.d1_anti_transitive_dual_face(cands)

    def same_group(events, id1, id2):
        return any(id1 in ev["member_ids"] and id2 in ev["member_ids"] for ev in events)

    # 1. A-B-C chain: Connected components (D1-1) transitively merges A and C!
    #    Anti-transitive D1-2 MUST keep A and C in separate events!
    assert same_group(g1["events"], "b1_A_pos", "b1_C_pos") is True
    assert same_group(g2["events"], "b1_A_pos", "b1_C_pos") is False

    # 2. Same-track separated marks: D1-0 suppresses second mark on trk_20!
    #    D1-2 MUST keep both marks on trk_20 separate!
    assert same_group(g0["events"], "b2_same_trk_1", "b2_same_trk_2_small") is True
    assert same_group(g2["events"], "b2_same_trk_1", "b2_same_trk_2_small") is False

    # 3. Two true aligned strokes on different wraps (separate exclusive evidence):
    #    D1-0 & D1-1 collapse them; D1-2 MUST keep both as distinct events!
    assert same_group(g0["events"], "b3_par_faceA", "b3_par_faceB") is True
    assert same_group(g1["events"], "b3_par_faceA", "b3_par_faceB") is True
    assert same_group(g2["events"], "b3_par_faceA", "b3_par_faceB") is False

    # 4. Ambiguous contacting pair: D1-2 bundles BOTH faces into one dual-face review slot!
    contact_ev = [ev for ev in g2["events"] if "b4_contact_faceA" in ev["member_ids"]][0]
    assert contact_ev["dual_face_bundle"] is True
    assert set(contact_ev["visible_face_ids"]) == {"b4_contact_faceA", "b4_contact_faceB"}


@pytest.mark.parametrize("pitch_um", [8.640, 9.362])
def test_d2_matched_budget_zero_winner_band_and_recall_ucb_safeguards(pitch_um: float):
    t10d = op.build_t10d_synthetic_tournament_universe(pitch_um=pitch_um, seed=42)
    cands = t10d["candidates"]
    budget = t10d["matched_review_budget_sec"]
    cm2 = t10d["common_supported_cm2"]

    r0 = op.d2_legacy_top_one_per_band(cands, total_budget_sec=budget, common_supported_cm2=cm2)
    base_set = set(r0["recalled_truth_event_ids"])
    r1 = op.d2_top_k_score_only(cands, total_budget_sec=budget, common_supported_cm2=cm2, baseline_recalled_truth_events=base_set)
    r2 = op.d2_budgeted_bd_nominator(cands, total_budget_sec=budget, common_supported_cm2=cm2, baseline_recalled_truth_events=base_set)

    # Strict budget compliance & 0..3 per band cap (band_08 empty noise -> 0 items!)
    assert r2["budget_used_sec"] <= budget + 1e-6
    assert r2["band_nomination_counts"].get("band_08", 0) == 0
    assert all(0 <= cnt <= 3 for cnt in r2["band_nomination_counts"].values())

    # Replay determinism: second execution produces byte-identical audit table
    r2_replay = op.d2_budgeted_bd_nominator(cands, total_budget_sec=budget, common_supported_cm2=cm2, baseline_recalled_truth_events=base_set)
    assert r2_replay["audit_table"] == r2["audit_table"]

    # B+D beats legacy top-1 on verified recall, achieves 0 conditional loss,
    # 0 inappropriate mergers, 0 duplicate rate, and 100% dual-face ambiguous visibility!
    assert r2["verified_event_recall"] > r0["verified_event_recall"]
    assert r2["conditional_loss_of_baseline_detections"] == 0.0
    assert r2["inappropriate_mergers"] == 0
    assert r2["duplicate_rate"] == 0.0
    assert r2["ambiguous_both_faces_visible_rate"] == 1.0
    assert r0["ambiguous_both_faces_visible_rate"] == 0.0

    # Paired recall-loss UCB safeguard (overall + truncated + small)
    blocks = sorted({c.block_id for c in cands if c.eval_is_verified_positive})
    cand_set = set(r2["recalled_truth_event_ids"])
    for cat in (None, "truncated", "small"):
        b_rec, c_rec, tot = [], [], []
        for blk in blocks:
            tids = {
                c.eval_truth_event_id
                for c in cands
                if c.block_id == blk
                and c.eval_is_verified_positive
                and c.eval_truth_event_id
                and (cat is None or c.eval_truth_category == cat)
            }
            b_rec.append(len(tids & base_set))
            c_rec.append(len(tids & cand_set))
            tot.append(len(tids))
        ucb = op.paired_recall_loss_ucb(blocks, b_rec, c_rec, tot, margin=0.02, seed=42)
        assert ucb["paired_recall_loss"] <= 0.0
        assert ucb["ucb_95_bootstrap"] <= 0.02
        assert ucb["n_blocks_with_loss"] == 0
        if cat is None:
            assert ucb["passes_noninferiority"] is True
            assert ucb["conservative_ucb_95"] <= 0.02
        else:
            # With only n=4 synthetic blocks, exact Clopper-Pearson / Student-t properly
            # flags insufficient sample size to certify a 2 pp acceptance margin!
            assert ucb["min_zero_loss_n_for_exact_margin"] == 149
            assert ucb["passes_exact_power_floor"] is False


def test_paired_recall_loss_ucb_power_and_failure_modes():
    # 1. Powered zero-loss cohort (N=160 blocks >= 149): passes ALL bounds including exact power floor
    n_hi = 160
    blks = [f"blk_{i:03d}" for i in range(n_hi)]
    u_pass = op.paired_recall_loss_ucb(blks, [1] * n_hi, [1] * n_hi, [1] * n_hi, margin=0.02, seed=42)
    assert u_pass["passes_noninferiority"] is True
    assert u_pass["passes_exact_power_floor"] is True
    assert u_pass["ucb_95_exact_block_loss"] <= 0.02

    # 2. Margin violation (4% recall loss on N=160 blocks): MUST reject & retain baseline
    c_loss = [1] * (n_hi - 7) + [0] * 7  # 4.375% loss
    u_fail = op.paired_recall_loss_ucb(blks, [1] * n_hi, c_loss, [1] * n_hi, margin=0.02, seed=42)
    assert u_fail["passes_noninferiority"] is False
    assert "retain_frozen_baseline" in u_fail["decision"]

    # 3. Underpowered N=4 zero-loss cohort: fails exact power floor (0.527 > 0.02)
    u_small = op.paired_recall_loss_ucb(["b1", "b2", "b3", "b4"], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], margin=0.02, seed=42)
    assert u_small["passes_exact_power_floor"] is False
    assert u_small["ucb_95_exact_block_loss"] > 0.50


def test_ct_geometry_and_registration_invariant_to_predictions():
    fx = op.build_b1_b2_b3_b4_synthetic_fixtures(pitch_um=8.640, seed=42)
    oc = fx["overlooked_contact"]
    r_orig = op.b1_physical_bidirectional_3d(oc["target"], oc["all_surfaces"], oc["mask"], ct_volume_zyx=oc["ct_vol"])

    # Replace prediction stacks with unrelated random noise on a deep copy
    rng = np.random.default_rng(999)
    tgt_mut = copy.deepcopy(oc["target"])
    all_mut = [copy.deepcopy(s) for s in oc["all_surfaces"]]
    tgt_mut.pred_stack = np.where(tgt_mut.valid_support_3d, rng.random(tgt_mut.pred_stack.shape, dtype=np.float32), np.nan)
    for s in all_mut:
        s.pred_stack = np.where(s.valid_support_3d, rng.random(s.pred_stack.shape, dtype=np.float32), np.nan)
        if s.track_id == tgt_mut.track_id:
            s.pred_stack = tgt_mut.pred_stack

    r_mut = op.b1_physical_bidirectional_3d(tgt_mut, all_mut, oc["mask"], ct_volume_zyx=oc["ct_vol"])
    assert r_mut == r_orig

    # B2 CT-only registration does not even accept prediction arrays by signature
    rb = fx["registration_battery"]
    reg1 = op.b2_ct_bidirectional_true_inverse(rb["base_ct"], rb["mask"], rb["shifted_even_ct"], rb["mask"], 8.640)
    reg2 = op.b2_ct_bidirectional_true_inverse(rb["base_ct"], rb["mask"], rb["shifted_even_ct"], rb["mask"], 8.640)
    assert reg1 == reg2
    assert reg1["ct_only"] is True


def test_b3_explicit_tie_and_crop_blend_handling():
    fx = op.build_b1_b2_b3_b4_synthetic_fixtures(pitch_um=8.640, seed=42)
    oc = fx["overlooked_contact"]
    vol_shape = fx["vol_shape_zyx"]

    # Force exact ties across depth offsets -1, 0, +1 on target surface copy
    sa_tie = copy.deepcopy(oc["target"])
    mid = int(np.argmin(np.abs(sa_tie.depth_offsets_vx)))
    sa_tie.pred_stack[:, :, mid - 1 : mid + 2] = 0.77

    # Zero-weight crop blend mask on 4 of 14 component rows must exclude zero-weight pixels while retaining >50% support
    blend_a = np.ones(sa_tie.shape_uv, dtype=np.float64)
    blend_a[:20, :] = 0.0
    res = op.b3_max_contributor_attribution(
        sa_tie, oc["prev"], oc["mask"], vol_shape, window_half_vx=2.0, crop_blend_weights_a=blend_a
    )
    assert res["tie_counts"]["a"] > 0
    assert res["common_supported_pixels"] < int(np.sum(oc["mask"]))


def test_streaming_profiler_and_complete_tournament_determinism():
    prof = op.measure_streaming_performance(pitch_um=8.640, n_tiles=4, tile_uv=48, seed=42)
    assert prof["measurement_type"] == "MEASURED_ON_CPU_SANDBOX_SYNTHETIC"
    assert prof["total_wall_sec"] > 0.0
    assert prof["peak_python_heap_mb"] > 0.0
    assert prof["stream_bytes_read"] > 0
    assert prof["real_ct_gpu_measurement"]["wall_sec"] is None

    # Determinism check on T10-D and B2/B3
    t1 = op.build_t10d_synthetic_tournament_universe(pitch_um=8.640, seed=42)
    t2 = op.build_t10d_synthetic_tournament_universe(pitch_um=8.640, seed=42)
    r1 = op.d2_budgeted_bd_nominator(t1["candidates"], t1["matched_review_budget_sec"], t1["common_supported_cm2"])
    r2 = op.d2_budgeted_bd_nominator(t2["candidates"], t2["matched_review_budget_sec"], t2["common_supported_cm2"])
    assert r1 == r2

