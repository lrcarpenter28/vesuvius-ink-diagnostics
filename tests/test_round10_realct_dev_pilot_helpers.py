"""Unit tests for local real-CT development pilot helper invariants and coordinate-free guards."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_round10_local_realct_dev_pilot as pilot  # noqa: E402


def test_rebase_points_local_frame_nans_invalid_and_preserves_input() -> None:
    pts = np.array([[[100.25, 200.5, 300.75], [101.0, 202.0, 303.0]]], dtype=np.float64)
    pts_copy = pts.copy()
    mask = np.array([[True, False]], dtype=bool)
    org = np.array([90.0, 190.0, 290.0], dtype=np.float64)

    rebased = pilot.rebase_points_local_frame(pts, mask, org)
    assert np.array_equal(pts, pts_copy)
    assert np.allclose(rebased[0, 0], [10.25, 10.5, 10.75], rtol=0.0, atol=0.0)
    assert np.all(np.isnan(rebased[0, 1]))


def test_assert_coordinate_free_outputs_blocks_leaks() -> None:
    clean_payload = {"schema_version": "round10_realct_dev_pilot.v1", "band_id": "PHerc0800_B04", "colab_cu_spent": 0.0}
    pilot.assert_coordinate_free_outputs(clean_payload, "# Clean Report\nZero coordinates here.")

    with pytest.raises(AssertionError):
        pilot.assert_coordinate_free_outputs(clean_payload, "Leak: s3://vesuvius-challenge-open-data/foo")

    with pytest.raises(Exception):
        pilot.assert_coordinate_free_outputs({"origin_zyx": [1, 2, 3]}, "# Clean MD")


def test_min_dist_to_cube_boundary_vx_exact() -> None:
    # Single 256^3 cube at origin (100, 200, 300)
    pts = np.array(
        [
            [[100.0, 250.0, 350.0], [110.0, 250.0, 350.0], [227.0, 327.0, 427.0]],
        ],
        dtype=np.float32,
    )
    d = pilot._min_dist_to_cube_boundary_vx(pts, [(100, 200, 300)], side=256)
    assert d[0, 0] == pytest.approx(0.0, abs=1e-4)
    assert d[0, 1] == pytest.approx(10.0, abs=1e-4)
    assert d[0, 2] == pytest.approx(127.0, abs=1e-4)
