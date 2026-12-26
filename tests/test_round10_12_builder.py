"""Unit tests for versioned `round10_12_builder.py` (reserved roots, Markov innovation, determinism)."""

from __future__ import annotations

import math
import numpy as np
import pytest

from vesuvius_lab import round10_5_registration as r10_5
from vesuvius_lab import round10_11_v2_builder as v2
from vesuvius_lab import round10_12_builder as b12


def test_builder_refuses_reserved_validation_roots() -> None:
    sched = v2.build_validation_schedule_v2_schedule_b()
    for bad_root in (1070000, 1080000):
        with pytest.raises(ValueError, match="Reserved validation root"):
            b12.materialize_round10_12_dev_suite(
                sched[0], "F4_bandpass_warped", 9.362,
                root_ns=bad_root, experiment_ns=1, suites=("S_CORE",), core_cells=(0,),
            )


def test_markov_innovation_depth_autocorrelation_and_slab() -> None:
    cv = r10_5.load_coscientist_verifier_readonly()
    rng = np.random.default_rng(12345)
    base = v2._generate_texture_2d(cv, rng, "F4_bandpass_warped", 48, 48, 9.362, fiber_angle_rad=0.4, period_um=56.0, contrast_scale=1.0)
    slab = b12._sample_markov_field_stack(
        cv, rng, base, "F4_bandpass_warped", 48, 9.362,
        fiber_angle_rad=0.4, period_um=56.0, contrast_scale=1.0, nz=24, innovation_length_vx=None,
    )
    assert np.allclose(slab[0], slab[-1])

    L = 3.0
    st = b12._sample_markov_field_stack(
        cv, np.random.default_rng(999), base, "F4_bandpass_warped", 48, 9.362,
        fiber_angle_rad=0.4, period_um=56.0, contrast_scale=1.0, nz=120, innovation_length_vx=L,
    )
    flat = (st - st.mean(axis=(1, 2), keepdims=True)).reshape(120, -1)
    flat /= np.maximum(np.std(flat, axis=1, keepdims=True), 1e-12)
    lag1 = float(np.mean([np.mean(flat[k] * flat[k + 1]) for k in range(119)]))
    lag3 = float(np.mean([np.mean(flat[k] * flat[k + 3]) for k in range(117)]))
    assert abs(lag1 - math.exp(-1.0 / L)) < 0.08
    assert abs(lag3 - math.exp(-3.0 / L)) < 0.12


def test_dev_suite_deterministic_and_zero_fit_overlap() -> None:
    sched = v2.build_validation_schedule_v2_schedule_b()
    o1 = b12.materialize_round10_12_dev_suite(
        sched[0], "F4_bandpass_warped", 9.362,
        root_ns=1069600, experiment_ns=10696302,
        suites=("S_CORE", "S_OBLIQUE_DEPLOY", "S_INNOVATION_STRESS"),
        core_cells=(0,),
        oblique_shares=(0.35,), oblique_slopes=(2.0,), oblique_axes=("along",),
        oblique_geoms=(("tilted_partial_overlap", 1.08, 0),),
    )
    o2 = b12.materialize_round10_12_dev_suite(
        sched[0], "F4_bandpass_warped", 9.362,
        root_ns=1069600, experiment_ns=10696302,
        suites=("S_CORE", "S_OBLIQUE_DEPLOY", "S_INNOVATION_STRESS"),
        core_cells=(0,),
        oblique_shares=(0.35,), oblique_slopes=(2.0,), oblique_axes=("along",),
        oblique_geoms=(("tilted_partial_overlap", 1.08, 0),),
    )
    assert len(o1) == len(o2) == 1 + 3 + 9
    assert [x.obs.volume_sha256_16 for x in o1] == [x.obs.volume_sha256_16 for x in o2]
    # Core C0 has ring-fitted proposal -> verify strict 0 fit-vs-buffered-target raw ID overlap.
    c0 = o1[0].obs
    assert c0.proposal.v_fit_ids.size > 0
    v_buf = np.union1d(
        c0.surface_src_d0.footprint.voxels_for_mask(c0.buffered_src_mask),
        c0.surface_dst_d0.footprint.voxels_for_mask(c0.buffered_dst_mask),
    )
    assert np.intersect1d(c0.proposal.v_fit_ids, v_buf, assume_unique=True).size == 0
