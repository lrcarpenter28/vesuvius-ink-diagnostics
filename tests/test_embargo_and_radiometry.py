"""Unit & invariant tests for upstream mask bug reproduction, embargoed splits, and scroll-anchored radiometry."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import wasserstein_distance

from vesuvius_lab.embargo import (
    audit_sliding_window_leakage,
    check_upstream_bitwise_invert_bug,
    generate_embargoed_split,
)
from vesuvius_lab.radiometry import (
    estimate_scroll_anchors,
    evaluate_void_fraction_drift,
    normalize_fixed_global_zscore,
    normalize_patch_robust_mad,
    normalize_scroll_anchored,
)


def test_upstream_bitwise_invert_bug_reproduction_and_fix() -> None:
    # Case 1: uint8 255 supervision vs uint8 1 validation on a PURE validation patch.
    sup_255 = np.full((32, 32), 255, dtype=np.uint8)
    val_1 = np.full((32, 32), 1, dtype=np.uint8)
    res_u8 = check_upstream_bitwise_invert_bug(sup_255, val_1)
    assert res_u8["fixed_result"] is False
    assert res_u8["upstream_result"] is True
    assert res_u8["disagrees"] is True

    # Case 2: float32 masks crash upstream with TypeError on `~val`.
    sup_f32 = np.ones((16, 16), dtype=np.float32)
    val_f32 = np.ones((16, 16), dtype=np.float32)
    res_f32 = check_upstream_bitwise_invert_bug(sup_f32, val_f32)
    assert res_f32["fixed_result"] is False
    assert res_f32["upstream_error"] is not None
    assert "TypeError" in res_f32["upstream_error"]
    assert res_f32["disagrees"] is True

    # Case 3: matching uint8 255/255 agrees.
    res_match = check_upstream_bitwise_invert_bug(sup_255, sup_255)
    assert res_match["fixed_result"] is False
    assert res_match["upstream_result"] is False
    assert res_match["disagrees"] is False


def test_embargoed_split_guarantees_zero_ct_voxel_leakage_and_whole_components() -> None:
    # Build a synthetic 2048x2048 segment with distinct letter-like ink strokes and blank papyrus.
    h, w = 2048, 2048
    sup = np.zeros((h, w), dtype=np.uint8)
    sup[128:1920, 128:1920] = 255

    ink = np.zeros((h, w), dtype=np.uint8)
    # Place 6 bands of synthetic ink strokes in the top half, leaving bottom half clean papyrus for hard negatives.
    for row_band in range(6):
        y0 = 180 + row_band * 140
        for col in range(10):
            x0 = 200 + col * 150
            ink[y0 : y0 + 28, x0 : x0 + 20] = 255

    # First verify that an un-embargoed contiguous split DOES leak CT voxels across sliding windows.
    naive_val = np.zeros((h, w), dtype=np.uint8)
    naive_val[128:512, 128:1920] = 255
    naive_audit = audit_sliding_window_leakage(
        sup, ink, naive_val, patch_yx=(128, 128), overlap=0.5, min_labeled_coverage=0.01
    )
    assert naive_audit["val_ct_voxel_leak_fraction"] > 0.0
    assert naive_audit["overlapping_val_patches"] > 0

    # Now verify our embargoed split eliminates ALL CT receptive-field overlap and splits 0 components.
    res = generate_embargoed_split(
        sup,
        ink,
        patch_yx=(128, 128),
        embargo_px=256,
        target_val_ink_fraction=0.20,
        hardneg_min_side=256,
        overlap=0.5,
        min_labeled_coverage=0.01,
        seed=42,
    )
    m = res["metrics"]
    assert m["split_ink_components"] == 0
    assert m["val_ink_components"] > 0
    assert m["train_ink_components"] > 0
    assert m["hard_negative"]["found"] is True
    assert m["hard_negative"]["side_px"] >= 256
    assert m["post_embargo_leakage_audit"]["overlapping_val_patches"] == 0
    assert m["post_embargo_leakage_audit"]["val_ct_voxel_leak_fraction"] == 0.0
    assert m["post_embargo_leakage_audit"]["sup_val_pixel_overlap"] == 0

    # Hard-negative mask must contain zero ink pixels and zero overlap with train/val.
    hn = res["hard_negative_mask"] > 0
    assert not np.any(hn & (ink > 0))
    assert not np.any(hn & (res["train_supervision_mask"] > 0))
    assert not np.any(hn & (res["validation_mask"] > 0))


def test_scroll_anchored_radiometry_reduces_energy_drift_and_eliminates_void_drift() -> None:
    rng = np.random.default_rng(7)
    # Simulate two scans of the same scroll at two X-ray energies (shifted mean & scale).
    air_a = np.clip(rng.normal(28.0, 4.0, size=10000), 1, 255).astype(np.uint8)
    pap_a = np.clip(rng.normal(92.0, 12.0, size=20000), 1, 255).astype(np.uint8)
    vol_a = np.concatenate([air_a, pap_a])

    air_b = np.clip(rng.normal(48.0, 6.0, size=10000), 1, 255).astype(np.uint8)
    pap_b = np.clip(rng.normal(148.0, 18.0, size=20000), 1, 255).astype(np.uint8)
    vol_b = np.concatenate([air_b, pap_b])

    prof_a = estimate_scroll_anchors(vol_a, scroll_id="sim_74keV", energy_kev=74.0)
    prof_b = estimate_scroll_anchors(vol_b, scroll_id="sim_110keV", energy_kev=110.0)

    w_fixed = float(
        wasserstein_distance(
            normalize_fixed_global_zscore(pap_a),
            normalize_fixed_global_zscore(pap_b),
        )
    )
    w_anchored = float(
        wasserstein_distance(
            normalize_scroll_anchored(pap_a, prof_a),
            normalize_scroll_anchored(pap_b, prof_b),
        )
    )
    assert w_anchored < w_fixed * 0.25, f"Expected strong cross-energy alignment: {w_anchored} vs {w_fixed}"

    # Verify void-fraction drift: scroll_anchored has 0.0 drift while per-patch robust_mad drifts heavily.
    drift = evaluate_void_fraction_drift(pap_a, air_a, prof_a)
    assert drift["max_scroll_anchored_median_drift"] == pytest.approx(0.0, abs=1e-5)
    assert drift["max_patch_robust_mad_median_drift"] > 0.5
    # Sanity check direct per-patch robust_mad output is finite.
    assert np.isfinite(normalize_patch_robust_mad(vol_a)).all()
