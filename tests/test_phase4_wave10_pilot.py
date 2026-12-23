"""Comprehensive 0-CU regression suite for Phase 4 Wave-10 (reverses every Ada probe.json finding)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

import run_phase4_wave10_multiband_pilot as w10
from vesuvius_lab import turn9a_operators as t9a
from vesuvius_lab.phase3_3d_scout import (
    get_ribbon_grid_origins,
    plan_compliant_curved_ribbon_grid,
    plan_wave10_ribbon_band,
)
from vesuvius_lab.prize_3d_compliance import (
    RESERVED_SCROLL_INDEX,
    audit_training_region,
    normalize_scroll_id,
)
from vesuvius_lab.turn9b_operators import assert_coordinate_free_dict


def test_probe_reversal_empty_and_nonfinite_ribbon_qa() -> None:
    # Empty tensors/curves MUST fail (reverses probe.json empty_qa_passed=True)
    r_empty = t9a.validate_ribbon_diagnostics(
        "WAVE-10", expected_wave_tag="WAVE-10", wrap_tensors={}, displayed_z_curves={}
    )
    assert r_empty.passed is False
    assert r_empty.curve_norm_matches is False

    # Non-finite values MUST fail
    bad = np.full((16, 16), np.nan, dtype=np.float32)
    r_nan = t9a.validate_ribbon_diagnostics(
        "WAVE-10",
        expected_wave_tag="WAVE-10",
        wrap_tensors={"W0": bad},
        displayed_z_curves={"W0": np.zeros(16, dtype=np.float32)},
    )
    assert r_nan.passed is False


def test_probe_reversal_nan_and_small_stratum_never_flag_in_t9d() -> None:
    model = t9a.fit_scroll_empirical_null("test", {"weave": np.linspace(0.01, 0.5, 216)}, seed=42)
    f_nan = t9a.score_cluster_fdr_qvalues(model, [{"raw_score": float("nan"), "stratum": "weave"}])
    assert f_nan.records[0].p_empirical_plus_one == 1.0
    assert f_nan.n_flagged_primary == 0
    assert f_nan.n_flagged_evt == 0

    # Stratum < 50 blocks must NEVER emit a primary discovery flag
    small_model = t9a.fit_scroll_empirical_null("small", {"weave": np.linspace(0.01, 0.5, 20)}, seed=42)
    f_small = t9a.score_cluster_fdr_qvalues(small_model, [{"raw_score": 0.99, "stratum": "weave"}])
    assert f_small.n_flagged_primary == 0

    # Missing stratum fallback (tear_rim absent) must NEVER emit a primary flag
    f_fb = t9a.score_cluster_fdr_qvalues(model, [{"raw_score": 0.99, "stratum": "tear_rim"}])
    assert f_fb.n_flagged_primary == 0


def test_probe_reversal_target_only_wrap_attribution() -> None:
    ph = t9a.build_t9b_morphology_phantoms(seed=902)["prose_clean_multiline"]
    zeros = np.zeros_like(ph["p_stacks"][0])
    pos = ph["p_stacks"][0]

    # Order 1: blank target at index 0, positive neighbor at index 1 -> MUST score 0.0 / LOW_PRIORITY_ARTIFACT
    r_blank_first = t9a.score_interwrap_decorrelated_prose_v2(
        [zeros, pos], ph["ct_stacks"][::-1], nu_offsets_vx=ph["nu_offsets_vx"], voxel_um=ph["voxel_um"], target_wrap_index=0
    )
    assert r_blank_first.prose_score_v2 == 0.0
    assert r_blank_first.review_lane == "LOW_PRIORITY_ARTIFACT"
    assert r_blank_first.diagnostics["best_wrap_idx"] == 0.0

    # Order 2: positive target at index 1, blank neighbor at index 0 -> targeting index 1 scores high
    r_pos_second = t9a.score_interwrap_decorrelated_prose_v2(
        [zeros, pos], ph["ct_stacks"][::-1], nu_offsets_vx=ph["nu_offsets_vx"], voxel_um=ph["voxel_um"], target_wrap_index=1
    )
    assert r_pos_second.prose_score_v2 >= 0.50
    assert r_pos_second.review_lane == "PRIORITY_PROSE"
    assert r_pos_second.diagnostics["best_wrap_idx"] == 1.0

    # Single wrap case
    r_single = t9a.score_interwrap_decorrelated_prose_v2(
        [zeros], [ph["ct_stacks"][0]], nu_offsets_vx=ph["nu_offsets_vx"], voxel_um=ph["voxel_um"], target_wrap_index=0
    )
    assert r_single.prose_score_v2 == 0.0


@pytest.mark.parametrize("scroll", ["PHerc0813", "PHerc0800"])
def test_probe_reversal_4plus1_realized_embargo_gaps_and_stride_z(scroll: str) -> None:
    spec = RESERVED_SCROLL_INDEX[normalize_scroll_id(scroll)]
    vox = float(spec.voxel_um)
    strict_lim = int(spec.reserved_z_start)
    gap_vx = w10.compute_embargo_gap_vx(vox, min_gap_mm=2.0, min_gap_vx=256)

    # Steep profile that previously broke planner gap down to 0.215 mm / 0.484 mm
    plans = w10.plan_lower_4plus1_band_intervals(
        scroll_id=scroll,
        strict_lower_z_limit=strict_lim,
        voxel_um=vox,
        axial_intactness_profile=np.linspace(1.0, 0.0, 16) ** 6,
        n_adaptive=4,
        include_uniform_sentinel=True,
        band_height_vx=672,
    )
    assert len(plans) == 5
    roles = [p["band_role"] for p in plans]
    assert roles.count("adaptive_ct_intactness") == 4
    assert roles.count("uniform_lower_sentinel") == 1

    ivs = sorted((int(p["z0_s0"]), int(p["z1_s0_excl"])) for p in plans)
    chk = w10.verify_pairwise_realized_band_gaps(ivs, min_gap_vx=gap_vx, strict_lower_z_limit=strict_lim)
    assert chk["ok"] is True
    assert chk["min_gap_vx"] >= gap_vx
    assert (chk["min_gap_vx"] * vox / 1000.0) >= 2.0

    # Verify stride_z=208 gives >= 5.50 mm usable height after 16-vx edge trim on both pitches!
    rib = plan_wave10_ribbon_band(
        scroll,
        int(plans[0]["z_center_s0"]),
        (4000.0, 4000.0),
        (4000.0, 5600.0),
        n_z_steps=3,
        crop_side=256,
        stride=192,
        stride_z=208,
        max_xy_cells=8,
        axial_zone="lower_two_thirds",
    )
    origins = get_ribbon_grid_origins(rib)
    z_lo = min(o[0] for o in origins)
    z_hi = max(o[0] for o in origins) + 256
    assert (z_hi - z_lo) == 672
    usable_mm = (z_hi - z_lo - 16) * vox / 1000.0
    assert usable_mm >= 5.50
    assert audit_training_region(scroll, z_min=z_lo, z_max=z_hi - 1, label=f"t_{scroll}").compliant is True


def test_probe_reversal_control_gate_blocks_failed_nan_rounded_and_mismatched(tmp_path: Path) -> None:
    bounds = {
        "min_required_recall": 0.55,
        "max_allowed_hardneg_fpr": 0.45,
        "max_allowed_artifact_fpr": 0.52,
        "max_allowed_fpr_at_r70": 0.35,
        "min_required_auroc": 0.74,
        "min_labeled_coverage_frac": 0.90,
    }
    good_m = {
        "attained_recall": 0.75,
        "hardneg_fpr": 0.30,
        "artifact_neg_fpr": 0.35,
        "fpr_at_r70": 0.25,
        "auroc": 0.82,
        "labeled_coverage_frac": 0.98,
        "p3d_bytes_mutated": 0,
        "ribbon_qa_passed": True,
    }
    assert w10.evaluate_control_gate_bounds(good_m, bounds) == (True, [])

    # NaN MUST fail
    nan_m = {**good_m, "attained_recall": float("nan")}
    assert w10.evaluate_control_gate_bounds(nan_m, bounds)[0] is False

    # 0.549999 MUST fail (no rounding up to 0.55!)
    edge_m = {**good_m, "attained_recall": 0.549999}
    assert w10.evaluate_control_gate_bounds(edge_m, bounds)[0] is False

    # Failed manifest blocks Job 2 BEFORE touching any S3 store
    code_d = w10.compute_runner_code_digest()
    ckpts = dict(w10.PINNED_CHECKPOINT_SHA256)
    bad_p = tmp_path / "control_failed.json"
    bad_p.write_text(
        json.dumps({"state": "FAILED", "role": "stage0_pinned_control_pherc1447", "code_digest": code_d, "checkpoint_sha256": ckpts, "metrics": good_m, "acceptance_gate_bounds": bounds}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="CONTROL GATE BLOCK"):
        w10.validate_control_gate_manifest(bad_p, expected_code_digest=code_d, expected_ckpt_sha256=ckpts)

    # Digest mismatch blocks Job 2
    mm_p = tmp_path / "control_mismatch.json"
    mm_p.write_text(
        json.dumps({"state": "PASS", "role": "stage0_pinned_control_pherc1447", "code_digest": "deadbeef", "checkpoint_sha256": ckpts, "metrics": good_m, "acceptance_gate_bounds": bounds}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="code_digest mismatch"):
        w10.validate_control_gate_manifest(mm_p, expected_code_digest=code_d, expected_ckpt_sha256=ckpts)


def test_probe_reversal_descriptive_lobo_singleband_duplicate_and_no_pooling() -> None:
    # Single band -> UNAVAILABLE_SINGLE_BAND
    out1 = w10.compute_lobo_descriptive_tile_percentiles(
        scroll="PHerc0813",
        voxel_um=9.362,
        band_tile_records=[{"band_index": 0, "z0_s0": 0, "z1_s0_excl": 672, "tiles": []}],
        strict_lower_z_limit=11328,
    )
    assert out1["status"] == "UNAVAILABLE_SINGLE_BAND"
    assert out1["discovery_flags_enabled"] is False
    assert out1["n_flagged"] == 0

    # Duplicate band_index MUST raise
    with pytest.raises(RuntimeError, match="duplicate band_index"):
        w10.compute_lobo_descriptive_tile_percentiles(
            scroll="PHerc0813",
            voxel_um=9.362,
            band_tile_records=[
                {"band_index": 0, "z0_s0": 0, "z1_s0_excl": 672, "tiles": []},
                {"band_index": 0, "z0_s0": 2000, "z1_s0_excl": 2672, "tiles": []},
            ],
            strict_lower_z_limit=11328,
        )

    # Disjoint bands with <12 tear_rim tiles -> ABSTAIN_LT12_REF (zero pooling into weave!)
    b0_tiles = [{"tile_id": f"b0_{i}", "stratum": "weave", "tile_p99": 0.05 + 0.01 * i} for i in range(15)]
    b1_tiles = [{"tile_id": f"b1_{i}", "stratum": "tear_rim", "tile_p99": 0.10 + 0.01 * i} for i in range(5)]
    out2 = w10.compute_lobo_descriptive_tile_percentiles(
        scroll="PHerc0813",
        voxel_um=9.362,
        band_tile_records=[
            {"band_index": 0, "band_role": "adaptive_ct_intactness", "z0_s0": 0, "z1_s0_excl": 672, "tiles": b0_tiles},
            {"band_index": 1, "band_role": "uniform_lower_sentinel", "z0_s0": 2000, "z1_s0_excl": 2672, "tiles": b1_tiles},
        ],
        strict_lower_z_limit=11328,
    )
    assert out2["status"] == "DESCRIPTIVE_OK"
    assert out2["discovery_flags_enabled"] is False
    assert out2["n_flagged"] == 0
    b0_res = next(r for r in out2["band_results"] if r["band_index"] == 0)
    assert b0_res["n_distinct_ref_tiles_total"] == 5
    assert b0_res["strata"]["tear_rim"]["status"] == "ABSTAIN_LT12_REF"
    assert b0_res["strata"]["weave"]["status"] == "ABSTAIN_LT12_REF"


def test_shadow_void_gate_and_same_sheet_alert() -> None:
    cubes = t9a.build_t9a_cube_phantoms(voxel_um=9.362, cube_size=64, seed=101)
    seq = [cubes["intact_multiwrap"], cubes["empty_air_void"], cubes["crushed_isotropic_slush"]]
    vg = w10.evaluate_band_void_gate_shadow(seq, voxel_um=9.362, scroll="PHerc0813", band_index=0, device="cpu")
    assert vg["shadow_mode_frozen"] is True
    assert vg["infer_indices"] == [0, 1, 2]
    assert vg["n_would_skip"] >= 1

    # Same-sheet alert fires on p99 >= 0.45 OR frac05 >= 0.002 on ONE sheet
    sh_low = np.zeros((32, 32), dtype=np.float32)
    sh_hit = np.zeros((32, 32), dtype=np.float32)
    sh_hit[0, :4] = 0.60  # 4/1024 = 0.0039 >= 0.002 triggers same-sheet alert (and also verify single sheet count)
    msk = np.ones((32, 32), dtype=bool)
    al = w10.compute_same_sheet_shadow_alert([sh_low, sh_hit], [msk, msk])
    assert al["triggered"] is True
    assert al["n_sheets_alerted"] == 1


def test_private_hf_firewall_fails_closed() -> None:
    with pytest.raises(RuntimeError, match="PRIVATE HF FIREWALL ABORT"):
        w10.verify_private_hf_repo("bedraggler/wrong-public-repo", api=MagicMock())
    mock_api = MagicMock()
    mock_api.repo_info.return_value = SimpleNamespace(private=False)
    with pytest.raises(RuntimeError, match="NOT private"):
        w10.verify_private_hf_repo(w10.ALLOWED_PRIVATE_HF_REPO, api=mock_api)


def test_wave10_hardened_dry_run_end_to_end_zero_zfrac_no_coords(tmp_path: Path) -> None:
    priv_dir = tmp_path / "priv"
    pub_json = tmp_path / "pub.json"
    rc = w10.main(
        [
            "--mode", "dry-run-synthetic",
            "--private-out-dir", str(priv_dir),
            "--public-out-json", str(pub_json),
        ]
    )
    assert rc == 0
    raw = pub_json.read_text(encoding="utf-8")
    assert "z_frac_start" not in raw
    assert "z_frac_end" not in raw
    payload = json.loads(raw)
    assert payload["public_safe_no_coordinates"] is True
    assert t9a.assert_coordinate_free_payload(payload) == []
    assert_coordinate_free_dict(payload)
    srec = payload["scrolls"]["PHerc0813"]
    assert srec["adapter_formula"] == "0.5 * (p_t32 + p_t32b)"
    assert srec["shadow_void_gate_mode"] == "frozen_shadow_all_cubes_inferred"
    assert srec["lobo_descriptive_t9d"]["discovery_flags_enabled"] is False
    assert all(b["ribbon_qa_passed"] is True for b in srec["bands"])
