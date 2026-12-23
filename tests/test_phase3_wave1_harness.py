"""Local zero-CU verification tests for Phase 3 Wave 1 evaluator, private pilot, and Colab runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_normalize_dense_band_and_normal_aligns_channel_order_and_rejects_bad_normals() -> None:
    ev = _load_script("colab_eval_phase3_wave1")
    side = 32
    yy, xx = np.mgrid[8:24, 8:24].astype(np.float32)
    pts = [np.stack([np.full_like(yy, 16.0), yy, xx], axis=-1)]
    nrm = [np.stack([np.ones_like(yy), np.zeros_like(yy), np.zeros_like(yy)], axis=-1)]  # +z unit normal
    msk = [np.ones(yy.shape, dtype=bool)]

    # Band logits outside [0, 1] -> sigmoid applied; normal given in reversed (x, y, z) channel order!
    band_logits = np.full((1, 1, side, side, side), 2.5, dtype=np.float32)
    norm_xyz_reversed = np.zeros((3, side, side, side), dtype=np.float32)
    norm_xyz_reversed[2] = -1.0  # -z stored in channel 2 (reversed + flipped sign)

    b_out, n_out = ev.normalize_dense_band_and_normal(
        band_logits, norm_xyz_reversed, pts, nrm, msk, cube_side=side
    )
    assert b_out is not None and b_out.shape == (side, side, side)
    assert 0.90 < float(b_out.mean()) < 0.95
    assert n_out is not None and n_out.shape == (3, side, side, side)
    assert float(n_out[0, 16, 16, 16]) == pytest.approx(1.0, abs=1e-5)

    # Orthogonal misaligned normal -> rejected (returns None so splat never gets corrupted).
    norm_ortho = np.zeros((3, side, side, side), dtype=np.float32)
    norm_ortho[1] = 1.0  # pure y normal vs z sheet normal
    _, n_bad = ev.normalize_dense_band_and_normal(band_logits, norm_ortho, pts, nrm, msk, cube_side=side)
    assert n_bad is None


def test_evaluate_promotion_gates_selects_passing_splat_and_fusion() -> None:
    ev = _load_script("colab_eval_phase3_wave1")
    mock_track_a = {
        "reader_v3_q4fft_std": {
            "scrolls": {
                "PHerc1447": {"auc_3d_bandmax4": 0.770, "elai_nbr_bleed": 0.34, "elai_air_spill": 0.37, "hessian_sheet_energy": 0.75, "sec_per_cube": 9.0},
                "PHerc0841": {"auc_3d_bandmax4": 0.820, "elai_nbr_bleed": 0.14, "elai_air_spill": 0.35, "hessian_sheet_energy": 0.78, "sec_per_cube": 9.0},
            }
        },
        "reader_v3_q4fft_pressed_seam": {
            "scrolls": {
                "PHerc1447": {"auc_3d_bandmax4": 0.772, "elai_nbr_bleed": 0.12, "elai_air_spill": 0.16, "hessian_sheet_energy": 0.91, "sec_per_cube": 10.5},
                "PHerc0841": {"auc_3d_bandmax4": 0.822, "elai_nbr_bleed": 0.08, "elai_air_spill": 0.14, "hessian_sheet_energy": 0.92, "sec_per_cube": 10.5},
            }
        },
        "reader_v3_q4fft_pressed_seam_dense": {
            "scrolls": {
                "PHerc1447": {"auc_3d_bandmax4": 0.774, "elai_nbr_bleed": 0.07, "elai_air_spill": 0.11, "hessian_sheet_energy": 0.94, "sec_per_cube": 11.2},
                "PHerc0841": {"auc_3d_bandmax4": 0.824, "elai_nbr_bleed": 0.06, "elai_air_spill": 0.10, "hessian_sheet_energy": 0.95, "sec_per_cube": 11.2},
            }
        },
        "t3_1_cal_fusion_pressed_seam_dense": {
            "scrolls": {
                "PHerc1447": {"auc_3d_bandmax4": 0.780, "elai_nbr_bleed": 0.06, "elai_air_spill": 0.10, "hessian_sheet_energy": 0.95, "sec_per_cube": 12.0},
                "PHerc0841": {"auc_3d_bandmax4": 0.830, "elai_nbr_bleed": 0.05, "elai_air_spill": 0.09, "hessian_sheet_energy": 0.96, "sec_per_cube": 12.0},
            }
        },
    }
    res = ev.evaluate_promotion_gates(mock_track_a)
    assert res["gates"]["T3_0_reader_v3_q4fft_pressed_seam_dense"]["passed"] is True
    assert res["recommended_pilot_splat"] == "pressed_seam_dense"
    assert res["recommended_pilot_fusion"] == "t3_1_cal_fusion"


def test_pilot_compliance_rejection_and_figure_rendering(tmp_path: Path) -> None:
    pilot = _load_script("colab_scout_phase3_pilot")

    # Reject non-reserved z0 on PHerc0358 (reserved_z_start == 9829).
    bad_entry = {
        "scroll": "PHerc0358",
        "voxel_um": 9.362,
        "safe_reserved_z_start": 9829,
        "planned_roi_grid": {
            "crop_side": 256,
            "roi_origin_zyx": [9000, 2000, 2000],
            "crop_origins_zyx": [[9000, 2000, 2000]],
        },
    }
    with pytest.raises(ValueError, match="non-reserved zone"):
        pilot.validate_pilot_roi_compliance(bad_entry)

    # Verify private multi-panel PNG rendering works cleanly without display backend.
    roi_ct = np.full((64, 64, 64), 120, dtype=np.uint8)
    stitched = np.zeros((64, 64, 64), dtype=np.float32)
    stitched[30:34, 20:44, 20:44] = 0.72
    sh_mask = np.ones((48, 48), dtype=bool)
    top_sheets = [
        {
            "cube_idx": 0,
            "sheet_idx": 1,
            "fusion_name": "t3_1_cal_fusion",
            "fiber_angle_deg": 12.5,
            "coherence": 0.68,
            "valid_frac": 0.85,
            "score": 0.51,
            "p995": 0.78,
            "p50": 0.05,
            "mid_ct_u8": np.full((48, 48), 128, dtype=np.uint8),
            "prob_rv3_rescaled": np.full((48, 48), 0.30, dtype=np.float32),
            "prob_fused": np.full((48, 48), 0.42, dtype=np.float32),
            "valid_mask": sh_mask,
        }
    ]
    out_png = tmp_path / "private_pilot_PHerc0358.png"
    pilot.render_private_pilot_figure(
        "PHerc0358",
        9.362,
        (12512, 2976, 2016),
        9829,
        roi_ct,
        stitched,
        top_sheets,
        {"vox_frac_ge_05": 0.012, "hessian_sheet_energy": 0.93, "hessian_air_spill": 0.04},
        out_png,
    )
    assert out_png.is_file() and out_png.stat().st_size > 15_000


def test_phase3_wave1_runner_script_is_lf_clean() -> None:
    sh_path = REPO_ROOT / "scripts" / "colab_run_phase3_wave1.sh"
    raw = sh_path.read_bytes()
    assert b"\r" not in raw, "colab_run_phase3_wave1.sh contains CRLF bytes!"
    text = raw.decode("utf-8")
    assert "colab_eval_phase3_wave1.py" in text
    assert "colab_scout_phase3_pilot.py" in text
    assert "phase3_private_scout" in text
    assert "assert info.private is True" in text
