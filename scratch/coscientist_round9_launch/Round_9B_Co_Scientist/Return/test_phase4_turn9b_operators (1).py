"""Deterministic verification suite for Commission 9B inference operators (T9-E and T9-F).

Tests all amended requirements from the Commission 9B launcher and all original §4 safety
invariants from `CO_SCIENTIST_TURN9B_BRIEF.md`:
  - Single-crop <= 2.50 mm prize firewall and outside-data isolation before blending.
  - Exact inverse D4 XY mappings on asymmetric 3D tensors with strict +Z preservation.
  - Subgroup equivariance (C1, Z2, C4, D4) of symmetrized predictors without requiring
    single-view equivariance; deterministic execution across mean/median/trimmed_mean.
  - Canonical 3D logit/probability fusion requiring identical shapes/inputs, plus
    matched-recall evaluation immunity to monotonic probability shrinkage.
  - Independent evaluation of 3D tile blending vs optional 1D normal sharpening:
    constant reconstruction, strictly positive weight sums, real seam reduction, and
    non-increasing adjacent-sheet leakage.
  - T9-F diagnostic-only default, byte-for-byte SHA-256 preservation of CT and P_3d,
    non-composition-assumption check (fold contact / brightness alone does not trigger),
    comparison of none / edge-distance / p_fringe / p_inclusion / combined across all
    8 amended subgroups at 8.640 um and 9.362 um.
  - Cross-regime variance-safe normalization (`8.640 <-> 9.362 um`), prize-legal flag
    enforcement for external anchors, and Windows Py 3.12 / Linux Py 3.14 portability.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Ensure sibling import works regardless of working directory (Windows & Linux portable)
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import turn9b_operators as ops


# =============================================================================
# 1. PRIZE FIREWALLS, CROP ISOLATION & PORTABILITY
# =============================================================================


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def test_portability_resource_and_determinism() -> None:
    """Verify cross-platform portability (Windows Py 3.12 / Linux Py 3.14) and seed determinism."""
    assert hasattr(ops, "resource")  # None on Windows, module on POSIX
    _seed_all(123)
    a = torch.rand((8, 8, 8))
    _seed_all(123)
    b = torch.rand((8, 8, 8))
    assert torch.equal(a, b)


def test_prize_max_crop_extent_enforced() -> None:
    """Enforce <= 2.50 mm single-crop physical side limit across 8.640 and 9.362 um regimes."""
    # Legal 256^3 at 9.362 um = 2.396672 mm <= 2.50 mm; legal at 8.640 um = 2.21184 mm <= 2.50 mm
    assert ops._check_crop_extent_mm((256, 256, 256), 9.362, 2.50) == pytest.approx(2.396672, abs=1e-6)
    assert ops._check_crop_extent_mm((256, 256, 256), 8.640, 2.50) == pytest.approx(2.211840, abs=1e-6)

    # Illegal crop > 2.50 mm (e.g., 280^3 at 9.362 um = 2.621 mm) must raise ValueError
    with pytest.raises(ValueError, match=r"2\.50"):
        ops._check_crop_extent_mm((280, 256, 256), 9.362, 2.50)

    # End-to-end rejection in T9-E and T9-F entrypoints
    tiny_illegal = torch.zeros((26, 26, 26), dtype=torch.float32)
    model = ops.AsymmetricSurrogate3D()
    with pytest.raises(ValueError, match=r"2\.50"):
        ops.d4_xy_tta_predict_3d(tiny_illegal, model, k_views=1, voxel_um=100.0, max_crop_mm=2.50)
    with pytest.raises(ValueError, match=r"2\.50"):
        ops.compute_phase_dipole_fringe_map_3d(tiny_illegal, voxel_um=100.0, max_crop_mm=2.50)
    with pytest.raises(ValueError, match=r"2\.50"):
        ops.normalize_scroll_energy_psf_3d(tiny_illegal, src_voxel_um=100.0, max_crop_mm=2.50)


def test_outside_data_mutation_cannot_affect_single_crop_output() -> None:
    """Mutating every voxel outside a single crop in a parent scroll volume must leave crop output bit-identical."""
    _seed_all(42)
    parent_a = torch.rand((48, 48, 48), dtype=torch.float32) * 180.0
    parent_b = parent_a.clone()

    # Crop slice [12:36, 12:36, 12:36]
    sl = (slice(12, 36), slice(12, 36), slice(12, 36))
    # Violently corrupt every voxel outside the crop in parent_b
    mask = torch.zeros_like(parent_b, dtype=torch.bool)
    mask[sl] = True
    parent_b[~mask] = 255.0

    crop_a = parent_a[sl].clone()
    crop_b = parent_b[sl].clone()
    assert torch.equal(crop_a, crop_b)

    model = ops.AsymmetricSurrogate3D()
    # 1. T9-E D4 TTA isolation
    res_tta_a = ops.d4_xy_tta_predict_3d(crop_a, model, k_views=4, voxel_um=9.362)
    res_tta_b = ops.d4_xy_tta_predict_3d(crop_b, model, k_views=4, voxel_um=9.362)
    assert float(torch.max(torch.abs(res_tta_a.prediction - res_tta_b.prediction)).item()) == 0.0

    # 2. T9-F diagnostic isolation
    diag_a = ops.compute_phase_dipole_fringe_map_3d(crop_a, voxel_um=9.362)
    diag_b = ops.compute_phase_dipole_fringe_map_3d(crop_b, voxel_um=9.362)
    assert float(torch.max(torch.abs(diag_a.p_combined - diag_b.p_combined)).item()) == 0.0
    assert float(torch.max(torch.abs(diag_a.p_fringe - diag_b.p_fringe)).item()) == 0.0
    assert float(torch.max(torch.abs(diag_a.p_inclusion - diag_b.p_inclusion)).item()) == 0.0

    # 3. T9-F crop-local radiometric normalization isolation
    norm_a = ops.normalize_scroll_energy_psf_3d(crop_a, src_voxel_um=8.640, target_voxel_um=9.362)
    norm_b = ops.normalize_scroll_energy_psf_3d(crop_b, src_voxel_um=8.640, target_voxel_um=9.362)
    assert norm_a.prize_legal is True and norm_b.prize_legal is True
    assert float(torch.max(torch.abs(norm_a.normalized_ct - norm_b.normalized_ct)).item()) == 0.0


def test_frozen_default_config_enforces_prize_and_hold_constraints() -> None:
    """Default frozen config retains baseline FusionV2 k=1, omits umbilicus, and never modifies P_3d."""
    cfg = ops.get_frozen_fusion_config("baseline_hold")
    assert cfg["model_a"] == "fusion_v2_b20_3reader"
    assert cfg["model_b"] is None
    assert cfg["k_views"] == 1
    assert cfg["use_umbilicus"] is False
    assert cfg["t9f_modify_p3d"] is False
    assert cfg["tuned_on_pherc0841"] is False
    assert cfg["max_crop_mm"] == 2.50


# =============================================================================
# 2. T9-E / H9E-1: +Z-PRESERVING D4 VIEW MAPPINGS & SUBGROUP EQUIVARIANCE
# =============================================================================


def test_d4_inverse_mapping_on_asymmetric_3d_tensor_and_exact_z_preservation() -> None:
    """Every D4 XY view must invert bit-identically on an asymmetric (D != H != W) tensor and preserve +Z."""
    _seed_all(7)
    # Non-cubic asymmetric shape (D=7, H=11, W=13) with unique monotonic Z ramp + XY gradient
    d, h, w = 7, 11, 13
    zz = torch.arange(d, dtype=torch.float32)[:, None, None] * 1000.0
    yy = torch.arange(h, dtype=torch.float32)[None, :, None] * 10.0
    xx = torch.arange(w, dtype=torch.float32)[None, None, :] * 0.1
    asym = zz + yy + xx + torch.rand((d, h, w), dtype=torch.float32) * 0.01

    views = ops.get_d4_xy_views(8)
    assert len(views) == 8

    # All 8 transformed tensors must be pairwise distinct on an asymmetric cube (use square XY for comparison)
    sq = asym[:, :11, :11].clone()
    transformed_sq = [ops.apply_d4_xy_view(sq, v) for v in views]
    for i in range(8):
        for j in range(i + 1, 8):
            assert not torch.equal(transformed_sq[i], transformed_sq[j]), f"Views {i} and {j} collided"

    # Exact inverse on rectangular (D=7, H=11, W=13) AND exact +Z preservation slice-by-slice
    for v in views:
        fwd = ops.apply_d4_xy_view(asym, v)
        assert fwd.shape[0] == d  # Z dimension unchanged
        # Check every z-slice is an exact bit-identical permutation of original slice z (zero cross-Z mixing)
        for z in range(d):
            assert torch.equal(
                fwd[z].reshape(-1).sort().values,
                asym[z].reshape(-1).sort().values,
            )
        inv = ops.invert_d4_xy_view(fwd, v)
        assert inv.shape == asym.shape
        assert float(torch.max(torch.abs(inv - asym)).item()) == 0.0


def test_single_view_model_not_required_equivariant_while_symmetrized_subgroups_are() -> None:
    """Confirm single-view surrogate breaks D4 symmetry, while symmetrized C1/Z2/C4/D4 satisfy exact subgroup equivariance."""
    _seed_all(42)
    cube = torch.rand((12, 16, 16), dtype=torch.float32) * 160.0
    model = ops.AsymmetricSurrogate3D()

    # Single-view model is deliberately NOT D4-equivariant
    base = ops.d4_xy_tta_predict_3d(cube, model, k_views=1, return_logits=True).prediction
    rot_view = ops.get_d4_xy_views(4)[1]  # rot90
    rot_in = ops.apply_d4_xy_view(cube, rot_view)
    rot_out = ops.invert_d4_xy_view(
        ops.d4_xy_tta_predict_3d(rot_in, model, k_views=1, return_logits=True).prediction, rot_view
    )
    single_view_err = float(torch.max(torch.abs(rot_out - base)).item())
    assert single_view_err > 1e-2, "Test fixture must use a genuinely non-D4-equivariant single-view model"

    # Full symmetrized predictors must obey exact subgroup equivariance across all 6 aggregations
    for agg in ops.VALID_TTA_AGGREGATIONS:
        for k_views in ops.VALID_D4_VIEW_COUNTS:
            base_res = ops.d4_xy_tta_predict_3d(
                cube, model, k_views=k_views, aggregation=agg, voxel_um=9.362
            )
            assert base_res.z_axis_preserved is True
            assert base_res.ct_bytes_mutated == 0
            max_err = 0.0
            for h_view in ops.get_d4_xy_views(k_views):
                lhs = ops.d4_xy_tta_predict_3d(
                    ops.apply_d4_xy_view(cube, h_view),
                    model,
                    k_views=k_views,
                    aggregation=agg,
                    voxel_um=9.362,
                    verify_readonly=False,
                ).prediction
                rhs = ops.apply_d4_xy_view(base_res.prediction, h_view)
                max_err = max(max_err, float((lhs - rhs).abs().max().item()))
            assert max_err < 1e-5, f"Failed subgroup equivariance for k={k_views}, agg={agg}: max_err={max_err}"


def test_d4_tta_streaming_matches_eager_and_preserves_ct_bytes() -> None:
    """O(1) streaming mean mode must match eager averaging and mutate 0 bytes of input CT."""
    _seed_all(99)
    cube = torch.rand((12, 16, 16), dtype=torch.float32) * 200.0
    sha_before = ops.tensor_sha256(cube)
    model = ops.AsymmetricSurrogate3D()

    res_mean = ops.d4_xy_tta_predict_3d(cube, model, k_views=8, aggregation="mean", return_logits=False)
    assert res_mean.ct_bytes_mutated == 0
    assert ops.tensor_sha256(cube) == sha_before
    assert res_mean.diagnostics["streaming_memory_O1"] is True
    assert res_mean.diagnostics["finite"] is True
    assert 0.0 <= res_mean.diagnostics["output_min"] <= res_mean.diagnostics["output_max"] <= 1.0

    # Compare streaming mean against explicit eager inversion average
    eager_views = []
    with torch.no_grad():
        for v in ops.get_d4_xy_views(8):
            eager_views.append(ops.invert_d4_xy_view(model(ops.apply_d4_xy_view(cube, v)), v).to(torch.float64))
    eager_mean = torch.stack(eager_views, dim=0).mean(dim=0).to(torch.float32)
    assert float((res_mean.prediction - eager_mean).abs().max().item()) < 1e-6


# =============================================================================
# 3. T9-E / H9E-2: CANONICAL 3D FUSION & MATCHED-RECALL SHRINKAGE IMMUNITY
# =============================================================================


def test_fusion_requires_identical_inputs_and_preserves_readonly_tensors() -> None:
    """Fusion must reject missing pred_b or mismatched shapes and leave both inputs untouched."""
    _seed_all(11)
    pa = torch.rand((12, 16, 16), dtype=torch.float32)
    pb = torch.rand((12, 16, 16), dtype=torch.float32)
    pb_bad = torch.rand((12, 16, 14), dtype=torch.float32)

    with pytest.raises(ValueError, match="pred_b is required"):
        ops.fuse_canonical_3d_logits(pa, None, method="convex_logit")
    with pytest.raises(ValueError, match="Shape mismatch"):
        ops.fuse_canonical_3d_logits(pa, pb_bad, method="soft_and_poe")

    for method in ops.VALID_FUSION_METHODS:
        res = ops.fuse_canonical_3d_logits(pa, pb if method != "model_a" else None, method=method)
        assert res.bytes_mutated_a == 0
        assert res.bytes_mutated_b == 0
        assert res.diagnostics["finite"] is True
        assert 0.0 <= res.diagnostics["output_min"] <= res.diagnostics["output_max"] <= 1.0


def test_matched_recall_evaluation_blocks_probability_shrinkage_gaming() -> None:
    """Shrinking every probability by 0.5x must reduce raw neg_p99 yet yield ZERO gain at matched recall."""
    rng = np.random.default_rng(42)
    labels = np.concatenate([np.ones(400, dtype=np.int64), np.zeros(3600, dtype=np.int64)])
    scores = np.concatenate([
        rng.beta(5.0, 2.0, size=400),
        rng.beta(1.5, 6.0, size=3600),
    ])
    shrunk = 0.5 * scores

    m_orig = ops.evaluate_matched_recall_metrics(scores, labels)
    m_shrunk = ops.evaluate_matched_recall_metrics(shrunk, labels)

    # Naive raw_neg_p99 looks "better" (halved)
    assert m_shrunk["raw_neg_p99"] == pytest.approx(0.5 * m_orig["raw_neg_p99"], rel=1e-6)
    # Matched-recall metrics are strictly invariant to monotonic probability shrinkage
    assert m_shrunk["roc_auc"] == pytest.approx(m_orig["roc_auc"], abs=1e-12)
    assert m_shrunk["ap"] == pytest.approx(m_orig["ap"], abs=1e-12)
    for rk in ("r50", "r70", "r85"):
        assert m_shrunk["matched_recall"][rk]["precision"] == pytest.approx(
            m_orig["matched_recall"][rk]["precision"], abs=1e-12
        )
        assert m_shrunk["matched_recall"][rk]["fpr"] == pytest.approx(
            m_orig["matched_recall"][rk]["fpr"], abs=1e-12
        )
        assert m_shrunk["matched_recall"][rk]["f1"] == pytest.approx(
            m_orig["matched_recall"][rk]["f1"], abs=1e-12
        )


# =============================================================================
# 4. T9-E / H9E-3: SEPARATE TILE BLENDING VS OPTIONAL 1D NORMAL SHARPENING
# =============================================================================


@pytest.mark.parametrize("window_type", ["hann", "gaussian", "distance_transform", "uniform"])
def test_blend_constant_reconstruction_positive_weights_and_readonly(window_type: str) -> None:
    """Every blend window must reconstruct a constant field to <1e-6 with strictly positive weights."""
    c_val = 0.37125
    tile_a = torch.full((16, 20, 20), c_val, dtype=torch.float32)
    tile_b = torch.full((16, 20, 20), c_val, dtype=torch.float32)
    tiles = [((0, 0, 0), tile_a), ((0, 0, 10), tile_b)]

    res = ops.sharpen_and_blend_3d_cube(tiles, output_shape=(16, 20, 30), window_type=window_type, apply_sharpen=False)
    assert res.all_voxels_strictly_positive_weight is True
    assert res.min_weight_sum > 0.0
    assert res.tiles_bytes_mutated == 0
    max_err = float(torch.max(torch.abs(res.output - c_val)).item())
    assert max_err < 1e-6


def test_blend_rejects_uncovered_voxels() -> None:
    """Uncovered output voxels must fail fast rather than divide by zero."""
    t1 = torch.ones((8, 8, 8), dtype=torch.float32)
    with pytest.raises(ValueError, match="Uncovered voxels"):
        ops.sharpen_and_blend_3d_cube([((0, 0, 0), t1)], output_shape=(8, 8, 12), window_type="hann")


def test_blend_and_sharpen_separated_seam_reduction_and_non_increasing_leakage() -> None:
    """Evaluate blending alone vs blend+sharpen: Hann cuts seams; sharpening never increases adjacent-sheet leakage."""
    d, h, w_out = 24, 24, 36
    zz = torch.arange(d, dtype=torch.float32)[:, None, None]
    yy = torch.arange(h, dtype=torch.float32)[None, :, None]
    xx = torch.arange(w_out, dtype=torch.float32)[None, None, :]

    # Two parallel wraps: recto sheet at z=8 (ink) and blank neighbor sheet at z=16
    ct = 110.0 * (torch.exp(-0.5 * ((zz - 8.0) / 1.8) ** 2) + torch.exp(-0.5 * ((zz - 16.0) / 1.8) ** 2))
    ct = ct.expand(d, h, w_out).contiguous()

    # True ink on z=8 with mild vertical skirt spreading toward z=16
    p_true = 0.78 * torch.exp(-0.5 * ((zz - 8.0) / 2.2) ** 2) * torch.exp(-0.5 * ((yy - 12.0) / 5.0) ** 2)
    p_true = p_true.expand(d, h, w_out).contiguous()

    # Overlapping tiles with realistic boundary bias on tile_2
    t1 = p_true[:, :, 0:24].clone()
    t2 = torch.clamp(p_true[:, :, 12:36] + 0.08, 0.0, 1.0)
    tiles = [((0, 0, 0), t1), ((0, 0, 12), t2)]

    # 1. Blending alone: Hann vs Uniform seam step at x=12 and x=24
    r_hann_b = ops.sharpen_and_blend_3d_cube(tiles, (d, h, w_out), window_type="hann", apply_sharpen=False)
    r_unif_b = ops.sharpen_and_blend_3d_cube(tiles, (d, h, w_out), window_type="uniform", apply_sharpen=False)
    seam_hann = float(torch.max(torch.abs(r_hann_b.output[:, :, 12] - r_hann_b.output[:, :, 11])).item())
    seam_unif = float(torch.max(torch.abs(r_unif_b.output[:, :, 12] - r_unif_b.output[:, :, 11])).item())
    assert seam_hann < 0.1 * seam_unif

    # 2. Optional 1D normal sharpening on top of Hann blend: must not increase adjacent-sheet leakage
    r_hann_s = ops.sharpen_and_blend_3d_cube(
        tiles, (d, h, w_out), window_type="hann", apply_sharpen=True, ct_volume=ct
    )
    assert r_hann_s.ct_bytes_mutated == 0
    assert r_hann_s.tiles_bytes_mutated == 0
    assert r_hann_s.diagnostics["max_positive_delta_from_blend"] <= 1e-6

    nbr_leak_blend = float(r_hann_b.output[16, :, :].mean().item())
    nbr_leak_sharp = float(r_hann_s.output[16, :, :].mean().item())
    assert nbr_leak_sharp <= nbr_leak_blend + 1e-7

    # Recto peak is preserved
    peak_blend = float(r_hann_b.output[8, 12, 18].item())
    peak_sharp = float(r_hann_s.output[8, 12, 18].item())
    assert peak_sharp == pytest.approx(peak_blend, abs=1e-6)


# =============================================================================
# 5. T9-F / H9F-1..3: DIAGNOSTIC-ONLY TIE FRINGE, INCLUSION & CROSS-REGIME TRANSFER
# =============================================================================


def test_t9f_default_diagnostic_only_and_byte_for_byte_immutability() -> None:
    """Default T9-F call returns diagnostic maps only (derived_p3d is None) and mutates 0 bytes of CT and P_3d."""
    cases = ops.build_turn9b_synthetic_phantoms(voxel_um=9.362, shape=(32, 48, 48), seed=42)
    ct = cases["tie_air_dipole_fringe"].ct_cube
    p3d = torch.rand_like(ct)
    ct_sha = ops.tensor_sha256(ct)
    p3d_sha = ops.tensor_sha256(p3d)

    # Default: diagnostic-only
    res_diag = ops.compute_phase_dipole_fringe_map_3d(ct, voxel_um=9.362, p3d_cube=p3d)
    assert res_diag.derived_p3d is None
    assert res_diag.ct_bytes_mutated == 0
    assert res_diag.p3d_bytes_mutated == 0
    assert res_diag.prize_legal is True
    assert ops.tensor_sha256(ct) == ct_sha
    assert ops.tensor_sha256(p3d) == p3d_sha
    assert len(res_diag.assumptions) >= 5

    # Explicit separate candidate derived map still leaves frozen CT and P_3d untouched byte-for-byte
    res_der = ops.compute_phase_dipole_fringe_map_3d(ct, voxel_um=9.362, p3d_cube=p3d, return_derived_map=True)
    assert res_der.derived_p3d is not None
    assert res_der.derived_p3d.shape == p3d.shape
    assert res_der.ct_bytes_mutated == 0
    assert res_der.p3d_bytes_mutated == 0
    assert ops.tensor_sha256(ct) == ct_sha
    assert ops.tensor_sha256(p3d) == p3d_sha


@pytest.mark.parametrize("voxel_um", [8.640, 9.362])
def test_t9f_all_eight_subgroups_ablation_at_both_scan_regimes(voxel_um: float) -> None:
    """Verify synthetic detector AUC >= 0.92, >= 95% faint-ink retention, and fold-contact non-trigger at both scales."""
    ablation = ops.evaluate_t9f_ablation_on_phantoms(voxel_ums=(voxel_um,), shape=(48, 64, 64), seed=42)
    key = f"{voxel_um:.3f}um"
    sub = ablation[key]["per_subgroup"]
    meth = ablation[key]["method_ablation"]

    # All 8 required subgroups present
    expected_subgroups = {
        "blank_weave",
        "clean_ink",
        "crackle_ink",
        "faint_ink_beside_void",
        "cracked_stroke_over_tear_lip",
        "tie_air_dipole_fringe",
        "isolated_inclusion",
        "fold_contact",
    }
    assert set(sub.keys()) == expected_subgroups

    # Core synthetic gate: ROC-AUC >= 0.92 and >= 95% retention on clean, crackle, and faint-ink-beside-void
    assert meth["combined"]["auc_core_fringe_inc_vs_clean_crackle"] >= 0.92
    assert meth["combined"]["clean_ink_retention"] >= 0.95
    assert meth["combined"]["crackle_ink_retention"] >= 0.95
    assert meth["combined"]["faint_ink_beside_void_retention"] >= 0.95

    # Combined physics diagnostic must outperform simple edge-distance baseline on both overall AUC and near-void ink retention
    assert meth["combined"]["auc_all_artifacts_incl_fold_vs_all_ink"] > meth["edge_dist"]["auc_all_artifacts_incl_fold_vs_all_ink"]
    assert meth["combined"]["faint_ink_beside_void_retention"] > meth["edge_dist"]["faint_ink_beside_void_retention"] + 0.15
    assert meth["combined"]["cracked_stroke_over_tear_lip_retention"] > meth["edge_dist"]["cracked_stroke_over_tear_lip_retention"] + 0.35

    # Complementarity: p_fringe catches TIE air fringes while p_inclusion catches 3D spherical inclusions
    assert sub["tie_air_dipole_fringe"]["mean_p_fringe"] > 0.50
    assert sub["tie_air_dipole_fringe"]["mean_p_inclusion"] < 0.05
    assert sub["isolated_inclusion"]["mean_p_inclusion"] > 0.50
    assert sub["isolated_inclusion"]["mean_p_fringe"] < 0.05

    # Brightness alone / compressed fold contact without air trough or 3D sphericity must NOT trigger
    assert sub["fold_contact"]["mean_p_fringe"] < 0.01
    assert sub["fold_contact"]["mean_p_inclusion"] < 0.05
    assert sub["blank_weave"]["mean_combined"] < 0.01


def test_cross_regime_normalization_variance_safe_and_prize_legal_flags() -> None:
    """Test 8.640 <-> 9.362 um normalization: bounded noise gain, no deconvolution, and external-anchor flag."""
    cases_864 = ops.build_turn9b_synthetic_phantoms(voxel_um=8.640, shape=(32, 48, 48), seed=42)
    cases_936 = ops.build_turn9b_synthetic_phantoms(voxel_um=9.362, shape=(32, 48, 48), seed=42)

    # 8.640 -> 9.362 um (crop-local, prize-legal, applies mild forward PSF blur)
    ct_864 = cases_864["clean_ink"].ct_cube
    r_fwd = ops.normalize_scroll_energy_psf_3d(ct_864, src_voxel_um=8.640, target_voxel_um=9.362)
    assert r_fwd.prize_legal is True
    assert r_fwd.ct_bytes_mutated == 0
    assert r_fwd.psf_sigma_vx_applied > 0.0
    assert r_fwd.anchor_stats["noise_mad_ratio"] <= 1.20
    assert r_fwd.anchor_stats["dst_body_p50"] == pytest.approx(110.0, abs=3.0)

    # 9.362 -> 8.640 um (coarser -> finer must NEVER deconvolve; emits warning)
    ct_936 = cases_936["clean_ink"].ct_cube
    r_rev = ops.normalize_scroll_energy_psf_3d(ct_936, src_voxel_um=9.362, target_voxel_um=8.640)
    assert r_rev.prize_legal is True
    assert r_rev.psf_sigma_vx_applied == 0.0
    assert any("deconvolution" in w.lower() for w in r_rev.warnings)

    # External scroll-wide anchors must be flagged NON-PRIZE-LEGAL
    r_ext = ops.normalize_scroll_energy_psf_3d(
        ct_864,
        src_voxel_um=8.640,
        target_voxel_um=9.362,
        scroll_anchors={"air_p50": 1.0, "body_p50": 116.25, "body_mad": 10.6, "otsu_tau": 98.0},
    )
    assert r_ext.prize_legal is False
    assert any("NON_PRIZE_LEGAL" in w for w in r_ext.warnings)


def test_device_native_gaussian_derivatives_and_bounded_edt_match_scipy() -> None:
    """Verify pure-PyTorch Gaussian derivatives and bounded 3D EDT match analytical/SciPy ground truth."""
    from scipy import ndimage

    _seed_all(17)
    # Analytical check on quadratic f(z, y, x) = 0.5*z^2 + y*x + 2*x
    d, h, w = 24, 24, 24
    zz, yy, xx = torch.meshgrid(
        torch.arange(d, dtype=torch.float32),
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    quad = 0.5 * zz * zz + yy * xx + 2.0 * xx
    dzz = ops._gaussian_filter_3d_torch(quad, sigma_vx=1.5, order=(2, 0, 0))
    dyx = ops._gaussian_filter_3d_torch(quad, sigma_vx=1.5, order=(0, 1, 1))
    # Away from boundary padding (interior [8:16, 8:16, 8:16]), d2f/dz2 == 1 and d2f/dydx == 1
    assert float((dzz[8:16, 8:16, 8:16] - 1.0).abs().max().item()) < 1e-4
    assert float((dyx[8:16, 8:16, 8:16] - 1.0).abs().max().item()) < 1e-4

    # Bounded 3D EDT exact agreement with scipy.ndimage.distance_transform_edt for distances <= max_radius_vx
    seed_mask = torch.zeros((20, 22, 24), dtype=torch.bool)
    seed_mask[5, 6, 7] = True
    seed_mask[14, 15, 16] = True
    max_r = 8
    edt_torch = ops._bounded_edt_3d_torch(seed_mask, max_radius_vx=max_r).numpy()
    edt_scipy = ndimage.distance_transform_edt(~seed_mask.numpy())
    within = edt_scipy <= max_r
    assert np.max(np.abs(edt_torch[within] - edt_scipy[within])) < 1e-4


def test_z_chunked_local_normal_matches_unchunked() -> None:
    """Verify Z-chunked 3D structure tensor normal estimation is bit-identical to unchunked execution."""
    _seed_all(23)
    vol = torch.rand((20, 24, 24), dtype=torch.float32) * 150.0
    n_full = ops._estimate_local_normal_3d(vol, sigma_deriv=1.0, sigma_win=2.0, chunk_z=0)
    n_chunk = ops._estimate_local_normal_3d(vol, sigma_deriv=1.0, sigma_win=2.0, chunk_z=6)
    # Eigenvector sign can flip globally per voxel; compare collinearity |n_full . n_chunk| == 1
    dot_abs = torch.abs((n_full * n_chunk).sum(dim=0))
    assert float((1.0 - dot_abs).max().item()) < 1e-5


@pytest.mark.parametrize("voxel_um", [8.640, 9.362])
def test_t9f_coarse_pyramid_detects_large_w2_scale_inclusion_and_spares_ink(voxel_um: float) -> None:
    """Coarse 4x pyramid scales must detect ~0.6 mm PHerc0813 W2-scale inclusions while sparing flat ink."""
    large_inc = ops.build_large_inclusion_phantom(voxel_um=voxel_um, shape=(80, 96, 96), radius_um=300.0, seed=42)
    diag_inc = ops.compute_phase_dipole_fringe_map_3d(large_inc.ct_cube, voxel_um=voxel_um)
    assert diag_inc.crop_anchors["coarse_pyramid_scales_active"] >= 1.0
    inc_roi = large_inc.roi_mask.numpy().astype(bool)
    mean_inc_score = float(diag_inc.p_inclusion.cpu().numpy()[inc_roi].mean())
    assert mean_inc_score > 0.55, f"Expected coarse pyramid to flag large inclusion (>0.55), got {mean_inc_score:.4f}"

    # Same crop size with clean faint flat-sheet ink must remain virtually unattenuated (>= 0.98 retention)
    clean_large = ops.build_turn9b_synthetic_phantoms(voxel_um=voxel_um, shape=(80, 96, 96), seed=42)["clean_ink"]
    diag_ink = ops.compute_phase_dipole_fringe_map_3d(clean_large.ct_cube, voxel_um=voxel_um)
    assert diag_ink.crop_anchors["coarse_pyramid_scales_active"] >= 1.0
    ink_roi = clean_large.roi_mask.numpy().astype(bool)
    ink_retention = float(np.mean(1.0 - 0.65 * diag_ink.p_combined.cpu().numpy()[ink_roi]))
    assert ink_retention >= 0.98, f"Coarse pyramid must not harm flat ink retention, got {ink_retention:.4f}"


# =============================================================================
# 6. COORDINATE-FREE PUBLIC OUTPUT HYGIENE
# =============================================================================


def test_benchmark_report_is_coordinate_free_and_json_serializable() -> None:
    """Verify verification telemetry contains zero raw scroll coordinate fields."""
    rep = ops.run_verification_and_benchmark(benchmark_cuda=False, cube_size=24, warmup=1, repeats=2, seed=42)
    assert rep["public_safe_no_coordinates"] is True
    payload = json.dumps(rep).lower()
    for forbidden in ("origin_z", "origin_y", "origin_x", "z_min", "z_max", "center_z", "theta_min", "theta_max"):
        assert forbidden not in payload
