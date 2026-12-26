"""Unit tests for Round 10.12 Gate-0 bounded-footprint support & capacity invariants."""

from __future__ import annotations

import numpy as np

from vesuvius_lab import round10_12_support as sup


def test_keys_cubic_partition_of_unity_and_exact_linear_reproduction() -> None:
    ts = np.linspace(0.0, 1.0 - 1e-9, 17)
    offs, wts = sup.keys_cubic_weights_1d(ts)
    assert offs.tolist() == [-1, 0, 1, 2]
    assert np.allclose(wts.sum(axis=-1), 1.0, atol=1e-14, rtol=0.0)
    # Exact reproduction of linear ramp on interior points
    yy, xx = np.indices((20, 20), dtype=np.float64)
    img = 2.5 * yy - 1.3 * xx + 7.0
    rr = np.linspace(4.0, 15.0, 25)
    cc = np.linspace(4.1, 14.9, 25)
    vals, ok = sup.keys_cubic_sample_2d(img, rr, cc)
    assert bool(ok.all())
    assert np.allclose(vals, 2.5 * rr - 1.3 * cc + 7.0, atol=1e-12, rtol=0.0)


def test_keys_cubic_strict_locality_zero_global_leakage() -> None:
    img = np.zeros((32, 32), dtype=np.float64)
    # Large impulse 3 pixels away from query point (10.3, 10.7) -> must have EXACT 0.0 effect!
    img[14, 14] = 1e9
    img[6, 10] = 1e9
    val, ok = sup.keys_cubic_sample_2d(img, np.array([10.3]), np.array([10.7]))
    assert bool(ok[0])
    assert float(val[0]) == 0.0


def test_compact_footprint_strictly_smaller_than_legacy_iir_padded_rect() -> None:
    coords = (np.arange(120, dtype=np.float64) - 59.5) * 9.0
    uu, vv = np.meshgrid(coords, coords)
    uv = np.stack([uu, vv], axis=-1)
    src_m = np.hypot(uu, vv) <= 95.0
    fp_keys = sup.enumerate_compact_footprint_mask_2d(uv, src_m, uv, src_m.shape, use_iir_padded_margin=False)
    fp_iir = sup.enumerate_compact_footprint_mask_2d(uv, src_m, uv, src_m.shape, use_iir_padded_margin=True)
    # Corners of the bounding rectangle lie inside IIR rect but outside compact disk dilation.
    assert int(fp_keys.sum()) < int(fp_iir.sum())
    assert bool(np.all(fp_iir[fp_keys]))


def test_v2_capacity_audit_reproduces_ada_note021_and_zero_overlap_invariants() -> None:
    res = sup.audit_v2_external_flank_and_target_capacity()
    s = res["summary"]
    ada = s["ada_note021_reproduction"]
    assert s["n_total_layouts"] == 40
    assert s["n_nonparallel_layouts"] == 24
    # Exact reproduction of Ada Note 021 (22/24 two-window non-parallel failures, 0/12 at 9.362 um)
    assert ada["two_window_nonparallel_fail"] == 22
    assert ada["two_window_9p362_nonparallel_pass"] == 0
    # Exact reproduction of Ada Note 021 single-window d=0 padded survival (118-214, 24/24 >= 100)
    assert ada["single_window_d0_nonparallel_ok"] == 24
    assert ada["single_window_d0_nonparallel_min"] == 118
    assert ada["single_window_d0_nonparallel_max"] == 214
    # Zero raw overlap assertions enforced across every layout and policy
    for r in res["rows"]:
        for pol in ("ext_iir_all5", "ext_keys_all5", "ext_keys_outward4", "ext_keys_far3"):
            d = r[pol]
            assert d["ov_tgt_ab"] == 0
            assert d["ov_flank_L_ab"] == 0 and d["ov_flank_L_tp"] == 0
            assert d["ov_flank_R_ab"] == 0 and d["ov_flank_R_tp"] == 0
            assert d["ov_prop_tgt"] == 0
