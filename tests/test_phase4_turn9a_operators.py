"""Deterministic unit & invariant test suite for Commission 9A Turn-9A operators.

Covers both the original `CO_SCIENTIST_TURN9_BRIEF.md` invariants and all superseding
Commission 9A evaluation amendments across tracks T9-A, T9-B, and T9-D:
  - Windows Python 3.12 and Linux Python 3.14 portability (no unconditional Unix-only imports).
  - Strictly coordinate-free outputs (`assert_coordinate_free_payload` firewall).
  - T9-A (`plan_multiband_axial_sweeps`, `gate_cube_for_ink_inference`):
      * Upper-1/3 reserved holdout compliance (`z_frac_end <= 2/3`).
      * Zero-overlap non-overlapping band placement.
      * Equal-CU fixed vs. adaptive comparison (`cm^2/CU` and multi-line estimate; `is_guarantee=False`).
      * Throughput gain decomposition capped at `1/(1-f)` before overhead and Tier-1 speedup.
      * CT-only enforcement (`ct_tracking_uses_ink_input == False`).
      * Zero false-skips on intact, faint low-contrast, and partially delaminated writable cubes.
      * Uncertain cube pass-through (`UNCERTAIN_PASS_THROUGH`) and deterministic stratified audit draws.
  - T9-B (`score_interwrap_decorrelated_prose_v2`, `validate_ribbon_diagnostics`):
      * Strictly read-only `p3d` (`p3d_bytes_mutated == 0`, SHA-256 preserved).
      * Component-wise ablation (`H8C2_alone`, `+H9B-1`, `+H9B-2`, `+H9B-3`, `H9B_full_all`).
      * Preservation of fragmented/crackled prose, prose near tears/folds/crop edges, and mixed ink+artifact.
      * Veto of `PHerc0813 W2` edge blob, `PHerc0826 W0` fissure rim, `PHerc0191 W6` blotch, and `PHerc1545` echo.
      * Cross-regime voxel scale invariance (`8.640` vs `9.362 um/vx`).
      * Blinded review lane (`UNCERTAIN_BLINDED_REVIEW`) preservation for high-activation uncertain cases.
      * Ribbon contact-sheet header and nonzero Z-curve norm regression checks.
  - T9-D (`calibrate_empirical_null_ranks`, `fit_tail_extrapolation_diagnostic`):
      * Exact Phipson & Smyth (2010) plus-one empirical p-values (`1/(n+1)` = `0.019608` at `n=50`, `0.004975` at `n=200`).
      * Automatic `q < 0.0001` marked unattainable & `insufficient_calibration=True` at `n=50..200`.
      * Dependence discipline: `BH` without `prds_justified=True` falls back to `BY` and flags `insufficient_calibration`.
      * Separate POT/GPD tail extrapolation with threshold sweep, held-out KS validation, bootstrap CI, and
        explicit `insufficient_calibration` flagging when external held-out blocks are missing or uncertainty is wide.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import math
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

from vesuvius_lab import turn9a_operators as ops


# =============================================================================
# PORTABILITY & SAFETY INVARIANTS (WINDOWS PY 3.12 / LINUX PY 3.14)
# =============================================================================


def test_windows_linux_portability_no_unconditional_unix_imports() -> None:
    """Ensure `turn9a_operators.py` guards `resource` (and never unconditionally imports POSIX-only modules)."""
    src_path = Path(ops.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    # Top-level unconditional `import resource` / `import fcntl` / `import pwd` must not appear
    unix_only = {"resource", "fcntl", "termios", "pwd", "grp", "posix"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in unix_only, (
                    f"Unconditional Unix-only import {alias.name!r} breaks Windows Python 3.12 portability"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in unix_only, (
                f"Unconditional Unix-only from-import {node.module!r} breaks Windows Python 3.12 portability"
            )


def test_coordinate_free_firewall_detects_violations_and_clears_public_outputs() -> None:
    """Verify `assert_coordinate_free_payload` blocks forbidden coordinate keys and passes clean payloads."""
    dirty = {
        "scroll_id": "PHerc0813",
        "nested": {"zyx_center": [100, 200, 300], "theta_bounds_deg": [10.0, 40.0]},
    }
    viols = ops.assert_coordinate_free_payload(dirty)
    assert len(viols) >= 2
    assert any("zyx_center" in v for v in viols)
    assert any("theta_bounds_deg" in v for v in viols)

    clean = {
        "scroll_id": "PHerc0813",
        "axial_coverage_fraction": 0.4517,
        "unique_intact_cm2_per_cu": 5.4512,
    }
    assert ops.assert_coordinate_free_payload(clean) == []


def test_ct_only_signatures_exclude_ink_arguments() -> None:
    """Confirm T9-A planner and cube gate accept zero ink/probability arguments."""
    forbidden = {"p3d", "p3d_volume", "ink", "ink_prob", "prob"}
    for fn in (ops.plan_multiband_axial_sweeps, ops.gate_cube_for_ink_inference):
        params = set(inspect.signature(fn).parameters.keys())
        assert not (params & forbidden), f"{fn.__name__} must be strictly CT-only; found {params & forbidden}"


# =============================================================================
# T9-A TESTS: MULTI-BAND AXIAL COVERAGE PLANNER & CT-ONLY VOID GATE
# =============================================================================


def test_t9a_multiband_reserved_upper_third_and_non_overlapping() -> None:
    """Planned axial bands must stay strictly below z_frac = 2/3, non-overlapping, and coordinate-free."""
    prof = np.clip(0.30 + 0.60 * np.sin(np.linspace(0.0, 3.0 * np.pi, 64)) ** 2, 0.15, 0.92)
    for mode in ("fixed", "adaptive"):
        plan = ops.plan_multiband_axial_sweeps(
            "PHerc0813",
            eligible_axial_span_mm=53.04,
            voxel_um=9.362,
            cu_budget=14.84,
            axial_intactness_profile=prof,
            mode=mode,
        )
        assert plan.reserved_upper_third_compliant is True
        assert plan.non_overlapping is True
        assert plan.ct_tracking_uses_ink_input is False
        assert plan.is_guarantee is False
        assert 0.0 < plan.prob_hit_multilines_estimate < 1.0
        assert ops.assert_coordinate_free_payload(asdict(plan)) == []

        prev_end = -1.0
        for b in plan.bands:
            assert 0.0 <= b.z_frac_start < b.z_frac_end <= (2.0 / 3.0) + 1e-6
            assert b.z_frac_start >= prev_end - 1e-6
            prev_end = b.z_frac_end


def test_t9a_equal_cu_fixed_vs_adaptive_and_gain_decomposition() -> None:
    """Verify equal-CU comparison and exact 1/(1-f) skip-gain ceiling with overhead decomposition."""
    prof = np.array([0.20] * 16 + [0.88] * 16 + [0.22] * 16 + [0.86] * 16, dtype=np.float64)
    p_fix = ops.plan_multiband_axial_sweeps(
        "PHerc0800",
        eligible_axial_span_mm=69.98,
        voxel_um=8.640,
        cu_budget=14.84,
        axial_intactness_profile=prof,
        mode="fixed",
        void_skip_fraction=0.0,
    )
    p_adp = ops.plan_multiband_axial_sweeps(
        "PHerc0800",
        eligible_axial_span_mm=69.98,
        voxel_um=8.640,
        cu_budget=14.84,
        axial_intactness_profile=prof,
        mode="adaptive",
        void_skip_fraction=0.0,
    )
    assert math.isclose(p_fix.total_cu_allocated, p_adp.total_cu_allocated, rel_tol=1e-6)
    assert p_adp.unique_intact_cm2_per_cu > p_fix.unique_intact_cm2_per_cu
    assert p_adp.prob_hit_multilines_estimate >= p_fix.prob_hit_multilines_estimate

    # Check 30-40% skip theoretical cap 1/(1-f) = 1.4286x..1.6667x and overhead drag
    for f_skip, expected_ideal in ((0.30, 1.0 / 0.70), (0.40, 1.0 / 0.60)):
        p_skip = ops.plan_multiband_axial_sweeps(
            "PHerc0800",
            eligible_axial_span_mm=69.98,
            voxel_um=8.640,
            cu_budget=14.84,
            axial_intactness_profile=prof,
            mode="adaptive",
            void_skip_fraction=f_skip,
            overhead_fraction=0.12,
            tier1_speedup_factor=1.0,
        )
        assert math.isclose(p_skip.ideal_skip_gain, expected_ideal, rel_tol=1e-3)
        assert p_skip.net_skip_gain_after_overhead < p_skip.ideal_skip_gain
        assert math.isclose(p_skip.total_effective_gain, p_skip.net_skip_gain_after_overhead, rel_tol=1e-3)


def test_t9a_void_gate_zero_false_skip_and_uncertain_pass_through() -> None:
    """Writable/faint/partial-delam cubes must NEVER be skipped; empty/casing/void/slush cubes must skip."""
    cubes = ops.build_t9a_cube_phantoms(voxel_um=9.362, cube_size=96, seed=901)

    for writable_key in ("intact_multiwrap", "faint_low_contrast_writable", "partial_delam_writable"):
        res = ops.gate_cube_for_ink_inference(
            cubes[writable_key], voxel_um=9.362, audit_sample_prob=0.0, cube_key=writable_key, device="cpu"
        )
        assert res.should_infer is True, f"False skip on writable cube {writable_key}: {res}"
        assert res.decision in {"KEEP", "UNCERTAIN_PASS_THROUGH"}
        assert res.ct_tracking_uses_ink_input is False

    # Partial delamination specifically exercises the safety-first UNCERTAIN_PASS_THROUGH state
    res_partial = ops.gate_cube_for_ink_inference(
        cubes["partial_delam_writable"], voxel_um=9.362, audit_sample_prob=0.0, cube_key="partial", device="cpu"
    )
    assert res_partial.decision == "UNCERTAIN_PASS_THROUGH"
    assert res_partial.should_infer is True

    for skip_key in ("empty_air_void", "uniform_casing", "macro_void_dominated", "crushed_isotropic_slush"):
        res = ops.gate_cube_for_ink_inference(
            cubes[skip_key], voxel_um=9.362, audit_sample_prob=0.0, cube_key=skip_key, device="cpu"
        )
        assert res.decision == "SKIP", f"Expected SKIP on {skip_key}, got {res}"
        assert res.should_infer is False
        assert res.skip_reason != "none"


def test_t9a_void_gate_stratified_audit_sampling_and_scale_consistency() -> None:
    """Rejected cubes must undergo deterministic random audit sampling; 8.640 vs 9.362 um agree."""
    cubes_936 = ops.build_t9a_cube_phantoms(voxel_um=9.362, cube_size=80, seed=911)
    cubes_864 = ops.build_t9a_cube_phantoms(voxel_um=8.640, cube_size=80, seed=911)

    # Audit rate ~ 0.25 over 80 deterministic keys should select ~20 cubes (`should_infer=True`, `selected_for_audit=True`)
    n_aud = 0
    for i in range(80):
        r = ops.gate_cube_for_ink_inference(
            cubes_936["empty_air_void"],
            voxel_um=9.362,
            audit_sample_prob=0.25,
            audit_seed=1234,
            cube_key=f"void_cube_{i:03d}",
            device="cpu",
        )
        assert r.decision == "SKIP"
        assert r.should_infer == r.selected_for_audit
        if r.selected_for_audit:
            n_aud += 1
    assert 10 <= n_aud <= 35

    # Cross-regime scale check (intact & faint cubes both infer on 8.640 and 9.362 um)
    for k in ("intact_multiwrap", "faint_low_contrast_writable"):
        r1 = ops.gate_cube_for_ink_inference(cubes_936[k], voxel_um=9.362, audit_sample_prob=0.0, device="cpu")
        r2 = ops.gate_cube_for_ink_inference(cubes_864[k], voxel_um=8.640, audit_sample_prob=0.0, device="cpu")
        assert r1.should_infer is True and r2.should_infer is True


# =============================================================================
# T9-B TESTS: MORPHOLOGY ABLATION, READ-ONLY P3D, SCALE INVARIANCE & RIBBON QA
# =============================================================================


@pytest.fixture(scope="module")
def t9b_phantoms_936() -> Dict[str, dict]:
    return ops.build_t9b_morphology_phantoms(voxel_um=9.362, seed=902)


def test_t9b_p3d_strictly_read_only_sha256_zero_bytes_mutated(t9b_phantoms_936: Dict[str, dict]) -> None:
    """Ranker must never mutate P_3d probability arrays (`p3d_bytes_mutated == 0`, exact SHA-256 match)."""
    ph = t9b_phantoms_936["prose_clean_multiline"]
    p_copy = [arr.copy() for arr in ph["p_stacks"]]
    sha_before = [hashlib.sha256(arr.tobytes()).hexdigest() for arr in p_copy]

    res = ops.score_interwrap_decorrelated_prose_v2(
        p_copy,
        ph["ct_stacks"],
        nu_offsets_vx=ph["nu_offsets_vx"],
        voxel_um=ph["voxel_um"],
        p3d_volume_for_audit=p_copy[0],
    )
    sha_after = [hashlib.sha256(arr.tobytes()).hexdigest() for arr in p_copy]
    assert sha_before == sha_after
    assert res.p3d_bytes_mutated == 0
    assert res.p3d_sha256_preserved is True
    assert ops.assert_coordinate_free_payload(asdict(res)) == []


def test_t9b_full_regression_and_component_ablation(t9b_phantoms_936: Dict[str, dict]) -> None:
    """Synthetic regression check: full H9B-1..3 improves separation over H8C-2 alone while preserving damaged/mixed prose."""
    configs = {
        "H8C2_alone": (False, False, False),
        "H8C2_plus_H9B1": (True, False, False),
        "H8C2_plus_H9B2": (False, True, False),
        "H8C2_plus_H9B3": (False, False, True),
        "H9B_full_all": (True, True, True),
    }
    ratios: Dict[str, float] = {}
    full_scores: Dict[str, ops.InterWrapProseV2Result] = {}

    for cname, (f1, f2, f3) in configs.items():
        pos_s, neg_s = [], []
        for pname, pdict in t9b_phantoms_936.items():
            r = ops.score_interwrap_decorrelated_prose_v2(
                pdict["p_stacks"],
                pdict["ct_stacks"],
                nu_offsets_vx=pdict["nu_offsets_vx"],
                voxel_um=pdict["voxel_um"],
                enable_stroke_blob_fissure_penalty=f1,
                enable_tear_rim_attenuation=f2,
                enable_population_and_edge_penalty=f3,
                method=cname,
            )
            if cname == "H9B_full_all":
                full_scores[pname] = r
            if pdict["label"].startswith("positive"):
                pos_s.append(r.prose_score_v2)
            else:
                neg_s.append(r.prose_score_v2)
        ratios[cname] = min(pos_s) / max(max(neg_s), 1e-6)

    # Full model must vastly outperform H8C-2 alone on synthetic regression phantoms
    assert ratios["H9B_full_all"] > 50.0 * ratios["H8C2_alone"]
    assert ratios["H8C2_plus_H9B1"] > 10.0 * ratios["H8C2_alone"]
    assert ratios["H8C2_plus_H9B3"] > 5.0 * ratios["H8C2_alone"]

    # Every positive prose case (clean, fragmented, near tear/fold/crop-edge, mixed ink+artifact) must survive into PRIORITY_PROSE
    for pos_name in (
        "prose_clean_multiline",
        "prose_fragmented_crackled",
        "prose_near_tear",
        "prose_near_fold",
        "prose_near_crop_edge",
        "mixed_ink_plus_artifact",
    ):
        assert full_scores[pos_name].prose_score_v2 >= 0.50, f"Positive case {pos_name} over-penalized: {full_scores[pos_name]}"
        assert full_scores[pos_name].review_lane == "PRIORITY_PROSE"

    # Tear-rim attenuation alone must suppress PHerc0826 fissure rim while sparing prose_near_tear
    r_fiss_b2 = ops.score_interwrap_decorrelated_prose_v2(
        t9b_phantoms_936["artifact_pherc0826_w0_fissure_rim"]["p_stacks"],
        t9b_phantoms_936["artifact_pherc0826_w0_fissure_rim"]["ct_stacks"],
        nu_offsets_vx=t9b_phantoms_936["artifact_pherc0826_w0_fissure_rim"]["nu_offsets_vx"],
        voxel_um=t9b_phantoms_936["artifact_pherc0826_w0_fissure_rim"]["voxel_um"],
        enable_stroke_blob_fissure_penalty=False,
        enable_tear_rim_attenuation=True,
        enable_population_and_edge_penalty=False,
    )
    assert r_fiss_b2.h9b2_tear_rim_retention < 0.75
    assert full_scores["prose_near_tear"].h9b2_tear_rim_retention >= 0.95

    # Blinded uncertain review lane must remain active for high-activation single-wrap edge/tear anomalies
    assert full_scores["artifact_pherc0813_w2_edge_blob"].review_lane == "UNCERTAIN_BLINDED_REVIEW"
    assert full_scores["artifact_pherc0826_w0_fissure_rim"].review_lane == "UNCERTAIN_BLINDED_REVIEW"
    assert full_scores["artifact_pherc0813_w2_edge_blob"].prose_score_v2 < 0.01
    assert full_scores["artifact_pherc0826_w0_fissure_rim"].prose_score_v2 < 0.01
    assert full_scores["artifact_pherc0191_w6_diffuse_blotch"].prose_score_v2 < 0.01
    assert full_scores["artifact_pherc1545_crosswrap_echo"].prose_score_v2 < 0.001


def test_t9b_voxel_scale_invariance_8640_vs_9362_um(t9b_phantoms_936: Dict[str, dict]) -> None:
    """Physical-size-matched prose and artifacts must score consistently across 8.640 and 9.362 um/vx."""
    ph_864 = ops.build_t9b_morphology_phantoms(voxel_um=8.640, seed=902)
    for k in ("prose_clean_multiline", "mixed_ink_plus_artifact", "artifact_pherc0813_w2_edge_blob"):
        r936 = ops.score_interwrap_decorrelated_prose_v2(
            t9b_phantoms_936[k]["p_stacks"],
            t9b_phantoms_936[k]["ct_stacks"],
            nu_offsets_vx=t9b_phantoms_936[k]["nu_offsets_vx"],
            voxel_um=t9b_phantoms_936[k]["voxel_um"],
        )
        r864 = ops.score_interwrap_decorrelated_prose_v2(
            ph_864[k]["p_stacks"],
            ph_864[k]["ct_stacks"],
            nu_offsets_vx=ph_864[k]["nu_offsets_vx"],
            voxel_um=ph_864[k]["voxel_um"],
        )
        rel = abs(r936.prose_score_v2 - r864.prose_score_v2) / max(r936.prose_score_v2, r864.prose_score_v2, 0.05)
        assert rel < 0.10, f"Excessive scale drift between 9.362 and 8.640 um on {k}: {r936.prose_score_v2} vs {r864.prose_score_v2}"


def test_t9b_ribbon_diagnostics_catches_stale_header_and_flat_zero_curve() -> None:
    """Prevent Wave-9's stale WAVE-8 header and PHerc0826 W1-W3 flat-zero comparator curve regressions."""
    rng = np.random.default_rng(77)
    w0 = rng.uniform(0.05, 0.40, size=(64, 128)).astype(np.float32)
    w1 = rng.uniform(0.05, 0.35, size=(64, 128)).astype(np.float32)

    good = ops.validate_ribbon_diagnostics(
        header_text="WAVE-10 PILOT RIBBON CONTACT SHEET | PHerc0813",
        expected_wave_tag="WAVE-10",
        wrap_tensors={"W0": w0, "W1": w1},
        displayed_z_curves={"W0": w0.mean(axis=1), "W1": w1.mean(axis=1)},
        metadata_payload={"scroll_id": "PHerc0813", "band_index": 0},
    )
    assert good.passed is True

    bad_header = ops.validate_ribbon_diagnostics(
        header_text="WAVE-8 DISCOVERY RIBBON | PHerc0826",
        expected_wave_tag="WAVE-10",
        wrap_tensors={"W0": w0, "W1": w1},
        displayed_z_curves={"W0": w0.mean(axis=1), "W1": np.zeros(64, dtype=np.float32)},
        metadata_payload={"scroll_id": "PHerc0826", "zyx_center": [10, 20, 30]},
    )
    assert bad_header.passed is False
    assert bad_header.header_wave_matches is False
    assert bad_header.curve_norm_matches is False
    assert bad_header.coordinate_free is False
    assert any("flat_zero_curve" in m for m in bad_header.mismatched_wraps)
    assert len(bad_header.coordinate_violations) >= 1


# =============================================================================
# T9-D TESTS: REVISED EMPIRICAL PLUS-ONE CALIBRATION & SEPARATE POT/GPD TAIL FIT
# =============================================================================


def test_t9d_plus_one_resolution_and_unattainable_q_0001_flag() -> None:
    """Exact plus-one floor 1/(n+1) = 0.019608 (n=50) to 0.004975 (n=200); q<0.0001 must flag unattainable."""
    rng = np.random.default_rng(909)
    n50 = rng.gamma(shape=1.8, scale=0.015, size=50)
    n200 = rng.gamma(shape=1.8, scale=0.015, size=200)

    c50 = ops.calibrate_empirical_null_ranks(
        observed_scores=[0.25, 0.12, 0.04, 0.01],
        observed_nuisance_classes=["clean", "clean", "clean", "clean"],
        null_scores_by_class={"clean": n50},
        dependence_mode="BY",
        alpha=0.05,
        target_q_requested=1e-4,
    )
    assert math.isclose(c50.min_attainable_p_by_class["clean"], 1.0 / 51.0, abs_tol=1e-5)
    assert math.isclose(c50.p_empirical_plus_one[0], 1.0 / 51.0, abs_tol=1e-5)
    assert c50.target_q_attainable is False
    assert c50.insufficient_calibration is True
    assert c50.ranks_descending == [1, 2, 3, 4]
    assert c50.rejected_indices_primary == []

    c200 = ops.calibrate_empirical_null_ranks(
        observed_scores=[0.25, 0.12, 0.04, 0.01],
        observed_nuisance_classes=["clean", "clean", "clean", "clean"],
        null_scores_by_class={"clean": n200},
        dependence_mode="BY",
        alpha=0.05,
        target_q_requested=None,
    )
    assert math.isclose(c200.min_attainable_p_by_class["clean"], 1.0 / 201.0, abs_tol=1e-5)
    assert math.isclose(c200.p_empirical_plus_one[0], 1.0 / 201.0, abs_tol=1e-5)
    assert c200.insufficient_calibration is False
    assert 0 in c200.rejected_indices_primary


def test_t9d_bh_requires_prds_justification_otherwise_falls_back_to_by() -> None:
    """Requesting BH without PRDS justification must fall back to BY and mark insufficient_calibration."""
    rng = np.random.default_rng(101)
    n200 = rng.exponential(scale=0.02, size=200)

    c_unjust = ops.calibrate_empirical_null_ranks(
        observed_scores=[0.30, 0.05, 0.01],
        observed_nuisance_classes=["tear", "tear", "tear"],
        null_scores_by_class={"tear": n200},
        dependence_mode="BH",
        prds_justified=False,
    )
    assert c_unjust.dependence_mode == "BY"
    assert c_unjust.insufficient_calibration is True
    assert any("PRDS" in r for r in c_unjust.insufficient_calibration_reasons)

    c_just = ops.calibrate_empirical_null_ranks(
        observed_scores=[0.30, 0.05, 0.01],
        observed_nuisance_classes=["tear", "tear", "tear"],
        null_scores_by_class={"tear": n200},
        dependence_mode="BH",
        prds_justified=True,
    )
    assert c_just.dependence_mode == "BH"
    assert c_just.insufficient_calibration is False
    assert c_just.q_primary == c_just.q_bh


def test_t9d_separate_pot_gpd_validation_uncertainty_and_insufficient_flag() -> None:
    """POT/GPD tail diagnostic must report threshold sweep, held-out KS, bootstrap CI, and honest flags."""
    rng = np.random.default_rng(2026)
    null_fit = rng.exponential(scale=0.02, size=240)
    null_val = rng.exponential(scale=0.02, size=240)

    # Moderate exceedance inside reliable range with external held-out validation
    pot_ok = ops.fit_tail_extrapolation_diagnostic(
        null_fit,
        observed_scores=[0.065, 0.045, 0.015],
        heldout_null_scores=null_val,
        n_bootstrap=80,
        seed=42,
    )
    assert pot_ok.used_external_heldout is True
    assert len(pot_ok.threshold_sweep) == 4
    assert 0.0 <= pot_ok.heldout_ks_pvalue <= 1.0
    for lo, mid, hi in zip(pot_ok.observed_tail_p_ci_low, pot_ok.observed_tail_p_mle, pot_ok.observed_tail_p_ci_high):
        assert lo <= hi + 1e-12
        assert 0.0 <= mid <= 1.0

    # Without external held-out null blocks -> MUST flag insufficient_calibration=True
    pot_no_val = ops.fit_tail_extrapolation_diagnostic(
        null_fit[:60],
        observed_scores=[0.20, 0.05],
        heldout_null_scores=None,
        n_bootstrap=60,
        seed=42,
    )
    assert pot_no_val.used_external_heldout is False
    assert pot_no_val.insufficient_calibration is True
    assert any("no_external_heldout" in r for r in pot_no_val.insufficient_calibration_reasons)


# =============================================================================
# T9-D EXTENDED TESTS: SCROLL-LOCAL EMPIRICAL NULL, AUTOCORRELATION N_EFF,
# +/-25 UINT8 SCAN-ENERGY SHIFT INVARIANCE & CLUSTER BH/BY FDR CONTROL
# =============================================================================


def test_t9d_scroll_empirical_null_enforces_reserved_upper_third_and_unsupervised_ct() -> None:
    """`fit_scroll_empirical_null` must reject z_frac > 2/3, use zero ink labels, and stay coordinate-free."""
    rng = np.random.default_rng(701)
    null_dict = {
        "weave": rng.exponential(scale=0.005, size=120),
        "tear_rim": rng.exponential(scale=0.008, size=120),
        "fold_crest": rng.exponential(scale=0.006, size=120),
    }
    held_dict = {
        "weave": rng.exponential(scale=0.005, size=120),
        "tear_rim": rng.exponential(scale=0.008, size=120),
        "fold_crest": rng.exponential(scale=0.006, size=120),
    }

    with pytest.raises(ValueError, match="upper-1/3"):
        ops.fit_scroll_empirical_null(
            "PHerc0813", null_dict, voxel_um=9.362, z_frac_max_sampled=0.72, seed=42
        )

    model = ops.fit_scroll_empirical_null(
        "PHerc0813",
        null_dict,
        voxel_um=9.362,
        scan_kev=113.0,
        z_frac_max_sampled=0.665,
        heldout_stratum_scores=held_dict,
        seed=42,
    )
    assert model.reserved_upper_third_compliant is True
    assert model.ct_strata_unsupervised is True
    assert model.zero_ink_labels_used is True
    assert set(model.strata.keys()) == {"weave", "tear_rim", "fold_crest"}
    assert ops.assert_coordinate_free_payload(asdict(model)) == []

    # Check unsupervised CT stratum classifier across weave, tear_rim, and fold_crest patches
    h, w = 80, 120
    yy = np.arange(h, dtype=np.float32)[:, None] * 0.04
    xx = np.arange(w, dtype=np.float32)[None, :] * 0.04
    weave_ct = np.clip(105.0 + 4.0 * np.sin(2.0 * np.pi * yy / 0.25) + rng.normal(0, 1.5, (h, w)), 20, 255)
    tear_ct = weave_ct.copy()
    tear_ct[20:45, 30:70] = 3.0
    fold_ct = np.clip(105.0 + 75.0 * np.exp(-0.5 * ((xx - 2.4) / 0.10) ** 2) + rng.normal(0, 1.0, (h, w)), 20, 255)

    assert ops.classify_unsupervised_ct_stratum(weave_ct, voxel_um=40.0) == "weave"
    assert ops.classify_unsupervised_ct_stratum(tear_ct, voxel_um=40.0) == "tear_rim"
    assert ops.classify_unsupervised_ct_stratum(fold_ct, voxel_um=40.0) == "fold_crest"


def test_t9d_spatial_autocorrelation_neff_deflates_correlated_1mm_edge_blob() -> None:
    """A single ~1.0 mm correlated PHerc0813 W2 blob must collapse from >300 pixels to N_eff <= 2.0."""
    rng = np.random.default_rng(702)
    dx_um = 37.448
    dx_mm = dx_um / 1000.0
    h, w = 160, 320
    yy = np.arange(h, dtype=np.float32)[:, None] * dx_mm
    xx = np.arange(w, dtype=np.float32)[None, :] * dx_mm

    blob_map = 0.88 * np.exp(-0.5 * (((yy - 0.45) ** 2 + (xx - 6.0) ** 2) / (0.45 ** 2))).astype(np.float32)
    prose_map = ops._draw_greek_like_stroke_rows(h, w, dx_mm=dx_mm, rng=rng, row_y_mm=(1.5, 4.5), amp=0.78)

    ac_blob = ops.estimate_spatial_autocorrelation_neff(blob_map, voxel_um=dx_um)
    ac_prose = ops.estimate_spatial_autocorrelation_neff(prose_map, voxel_um=dx_um)

    # Blob has hundreds of naive pixels, yet its spatial correlation area matches its footprint -> N_eff ~ 1
    assert ac_blob["n_pixels_naive"] >= 300
    assert ac_blob["n_eff"] <= 2.0
    assert ac_blob["corr_len_z_mm"] >= 0.45
    assert ac_blob["corr_len_s_mm"] >= 0.45

    # Genuine multi-character Greek prose has narrow stroke correlation length -> much larger N_eff
    assert ac_prose["corr_len_z_mm"] < ac_blob["corr_len_z_mm"]
    assert ac_prose["n_eff"] >= 5.0 * ac_blob["n_eff"]


def test_t9d_shifted_null_fdr_control_and_cross_scroll_rank_invariance() -> None:
    """Verify +/-25 uint8 scan-energy-shifted null FDR control (0 false flags) and 100% rank invariance."""
    res = ops.build_t9d_shifted_null_benchmark(n_null_per_stratum=200, seed=905)
    assert ops.assert_coordinate_free_payload(res) == []

    pure = res["pure_shifted_null_scroll"]
    assert pure["fdr_controlled_zero_false_discoveries"] is True
    assert pure["n_flagged_primary"] == 0
    assert pure["n_flagged_evt"] == 0
    assert pure["blob_n_pixels_naive"] >= 300
    assert pure["blob_n_eff"] <= 2.0
    assert pure["blob_q_by_empirical"] > 0.05
    assert pure["blob_q_bh_evt"] > 0.05

    mixed = res["mixed_prose_vs_artifacts"]
    assert mixed["cross_scroll_rank_invariant_minus25"] is True
    assert mixed["cross_scroll_rank_invariant_plus25"] is True
    assert mixed["max_standardized_drift_minus25"] < 1e-3
    assert mixed["max_standardized_drift_plus25"] < 1e-3

    # Real prose clusters must be strongly significant while all 4 artifacts remain unflagged
    reg_a = mixed["regime_a_116kev"]
    assert reg_a["n_flagged_primary"] == 2
    assert reg_a["n_flagged_evt"] == 2
    assert reg_a["prose_q_bh_evt"] < 1e-4
    rec_by_id = {r["cluster_id"]: r for r in reg_a["records"]}
    for art_id in (
        "artifact_pherc0813_w2_blob",
        "artifact_pherc0826_w0_fissure",
        "artifact_pherc0191_w6_blotch",
        "artifact_pherc1545_echo",
    ):
        assert rec_by_id[art_id]["flagged_primary"] is False
        assert rec_by_id[art_id]["flagged_evt"] is False


def test_t9d_score_cluster_fdr_qvalues_prds_fallback_and_evt_flag() -> None:
    """Requesting BH without PRDS justification in `score_cluster_fdr_qvalues` must fall back to BY."""
    rng = np.random.default_rng(703)
    nm = ops.fit_scroll_empirical_null(
        "PHerc0800",
        {"weave": rng.exponential(scale=0.005, size=150)},
        voxel_um=8.640,
        heldout_stratum_scores={"weave": rng.exponential(scale=0.005, size=150)},
        seed=42,
    )
    cands = [
        {"cluster_id": "c_high", "stratum": "weave", "raw_score": 0.45},
        {"cluster_id": "c_low", "stratum": "weave", "raw_score": 0.003},
    ]
    out_unjust = ops.score_cluster_fdr_qvalues(
        nm, cands, dependence_mode_primary="BH", prds_justified=False
    )
    assert out_unjust.dependence_mode_primary == "BY"
    assert out_unjust.insufficient_calibration is True
    assert any("PRDS" in r for r in out_unjust.insufficient_calibration_reasons)
    assert ops.assert_coordinate_free_payload(asdict(out_unjust)) == []


def test_t9c_zero_cu_frozen_rank_logodds_fusion_suppresses_single_model_spikes() -> None:
    """Zero-retrain soft-AND PoE and rank fusion must suppress single-model blank-sheet spikes."""
    rng = np.random.default_rng(704)
    n = 2000
    pa = np.clip(rng.beta(1.2, 11.0, size=n), 1e-4, 0.999)
    pb = np.clip(rng.beta(1.0, 14.0, size=n), 1e-4, 0.999)
    # True shared ink on first 150 voxels
    pa[:150] = np.clip(rng.beta(5.0, 2.0, size=150), 1e-4, 0.999)
    pb[:150] = np.clip(rng.beta(4.5, 2.2, size=150), 1e-4, 0.999)
    # Single-model rogue spikes on blank voxels 150:200 in model A only
    pa[150:200] = rng.uniform(0.75, 0.92, size=50)

    poe = ops.fuse_frozen_rank_logodds(pa, pb, weight_a=0.70, disagreement_beta=0.30, mode="soft_and_poe")
    lin = ops.fuse_frozen_rank_logodds(pa, pb, weight_a=0.70, disagreement_beta=0.0, mode="logit_linear")
    rnk = ops.fuse_frozen_rank_logodds(pa, pb, weight_a=0.70, disagreement_beta=0.0, mode="rank_avg")

    # Model A alone ranks rogue spikes above true ink; soft-AND PoE suppresses spikes and restores >2.2x ink margin
    assert float(np.mean(pa[150:200])) > float(np.mean(pa[:150]))
    assert float(np.mean(poe.fused_scores[150:200])) < 0.35 * float(np.mean(pa[150:200]))
    assert float(np.mean(poe.fused_scores[:150])) > 0.50
    assert float(np.mean(poe.fused_scores[:150])) > 2.2 * float(np.mean(poe.fused_scores[150:200]))
    assert lin.fused_scores.shape == pa.shape
    assert rnk.fused_scores.shape == pa.shape

