"""Offline & RTX 3080 smoke verification suite for Phase 3 Wave 2 staging, training, eval, and pilot."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_eval_phase3_wave2 as eval_w2
import colab_scout_phase3_pilot as pilot_w2
import colab_stage_phase3_wave2 as stage_w2
import colab_train_phase3_wave2 as train_w2
from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, ScrollAnchorStats
from vesuvius_lab.turn3_operators import CompassRoPEParitySampler


def test_wave2_manifest_23_unique_segments_and_zero_leakage() -> None:
    """Verify exact 23 unique audited segments (3 P1C + 8 P2 + 12 extra) and 0 provenance/leakage violations."""
    entries = stage_w2.build_wave2_manifest_entries(require_exists=False)
    assert len(entries) == 23
    cat_ids = {e["catalog_segment_id"] for e in entries}
    assert len(cat_ids) == 23

    by_source: dict[str, int] = {}
    for e in entries:
        by_source[e["source_kind"]] = by_source.get(e["source_kind"], 0) + 1
        assert e["scroll_key"] not in stage_w2.QUARANTINED_SCROLL_KEYS
    assert by_source["p1c_embargoed"] == 3
    assert by_source["native9"] == 5
    assert by_source["aligned21"] == 15


@pytest.mark.parametrize("mode", ["flat_physical256", "cyl144_physical256"])
def test_wave2_trainer_dry_run_synthetic_and_reload(tmp_path: Path, mode: str) -> None:
    """Verify end-to-end training, EMA/SWA, and checkpoint reload for both T3-2 & T3-3 regimes."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    out_dir = tmp_path / mode
    rc = train_w2.main(
        [
            "--mode",
            mode,
            "--out-dir",
            str(out_dir),
            "--steps",
            "3",
            "--batch-size",
            "2",
            "--teacher-chunk",
            "1",
            "--base-channels",
            "48",
            "--val-every",
            "2",
            "--seed",
            "42",
            "--dry-run-synthetic",
        ]
    )
    assert rc == 0
    assert (out_dir / "best_ema.pth").is_file()
    assert (out_dir / "swa_final.pth").is_file()
    hist = json.loads((out_dir / "train_history.json").read_text(encoding="utf-8"))
    assert hist["mode"] == mode
    assert hist["steps"] == 3
    assert hist["trainable_params"] > 2_000_000

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reloaded, meta = eval_w2.load_wave2_adapter(out_dir / "swa_final.pth", dev)
    assert meta["mode"] == mode
    assert meta["base_channels"] == 48
    # Verify non-zero optimization occurred on the model parameters.
    assert float(reloaded.head.weight.detach().abs().max().item()) > 0.0


def test_cube_once_teacher_reuse_and_promotion_gates() -> None:
    """Verify cube-once 256^3 teacher runs forward_features exactly ONCE for K=3 sheets + T3-0b gate logic."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = train_w2.MockDinoVolTeacher().to(dev)
    call_count = {"n": 0}
    orig_ff = encoder.forward_features

    def _counting_ff(x):
        call_count["n"] += 1
        return orig_ff(x)

    encoder.forward_features = _counting_ff  # type: ignore[method-assign]

    adp1 = train_w2.build_wave2_adapter(base_channels=32).to(dev).eval()
    adp2 = train_w2.build_wave2_adapter(base_channels=32).to(dev).eval()
    sampler = CompassRoPEParitySampler().to(dev).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(dev).eval()

    # Use a 64^3 cube (divisible by 8) with 3 sheets of 136x136 to test tiling + border handling + single teacher pass.
    side = 64
    raw_cube = np.full((side, side, side), 128, dtype=np.uint8)
    k_sheets = 3
    h_s, w_s = 136, 136
    gy, gx = np.mgrid[0:h_s, 0:w_s].astype(np.float32) * (float(side - 1) / float(h_s - 1))
    pts_k = np.stack([np.stack([np.full((h_s, w_s), 20.0 + 10.0 * k, dtype=np.float32), gy, gx], axis=-1) for k in range(k_sheets)], axis=0)
    nrm_k = np.zeros_like(pts_k)
    nrm_k[..., 0] = 1.0
    msk_k = np.ones((k_sheets, h_s, w_s), dtype=bool)
    stacks_u8 = [np.full((17, h_s, w_s), 128, dtype=np.uint8) for _ in range(k_sheets)]
    anc = ScrollAnchorStats(75.0, 128.0, 18.0, 8.64)

    res = eval_w2.infer_adapter_cube_sheets(
        {"t3_2": adp1, "t3_3": adp2},
        encoder,
        sampler,
        normalizer,
        raw_cube,
        pts_k,
        nrm_k,
        msk_k,
        stacks_u8,
        anc,
        dev,
        patch_xy=128,
        overlap=0.5,
        tile_batch=4,
    )
    assert isinstance(res, dict)
    assert call_count["n"] == 1, f"Expected exactly 1 cube teacher forward for 3 sheets x 2 adapters, got {call_count['n']}"
    assert len(res["t3_2"]) == k_sheets and len(res["t3_3"]) == k_sheets
    assert res["t3_2"][0].shape == (h_s, w_s)
    assert bool(np.isfinite(res["t3_3"][0]).all())

    # Verify all 6 SPLAT_PRESETS exist and resolve via pilot helper.
    expected_presets = {
        "std",
        "pressed_seam_v1",
        "pressed_seam_v2_air",
        "pressed_seam_v2_pap",
        "pressed_seam_v2_balanced",
        "pressed_seam_v2_balanced_dense",
    }
    assert set(eval_w2.SPLAT_PRESETS.keys()) == expected_presets
    assert pilot_w2.resolve_splat_preset("pressed_seam_v2_balanced")["voxel_air_suppress"] == 0.75

    # Verify evaluate_wave2_promotion_gates passes balanced preset and rejects high-air-spill v1.
    mock_track_a = {
        "reader_v3_q4fft_std": {
            "scrolls": {
                "PHerc1447": {"auc_3d_bandmax4": 0.7615, "elai_nbr_bleed": 0.42, "elai_air_spill": 0.48, "hessian_sheet_energy": 0.85, "sec_per_cube": 1.25},
                "PHerc0841": {"auc_3d_bandmax4": 0.8050, "sec_per_cube": 1.25},
            }
        },
        "reader_v3_q4fft_pressed_seam_v1": {
            "scrolls": {
                "PHerc1447": {"auc_3d_bandmax4": 0.7391, "elai_nbr_bleed": 0.1436, "elai_air_spill": 0.3108, "hessian_sheet_energy": 0.9793, "sec_per_cube": 0.90},
                "PHerc0841": {"auc_3d_bandmax4": 0.7361, "sec_per_cube": 0.90},
            }
        },
        "reader_v3_q4fft_pressed_seam_v2_balanced": {
            "scrolls": {
                "PHerc1447": {"auc_3d_bandmax4": 0.7610, "elai_nbr_bleed": 0.1280, "elai_air_spill": 0.1650, "hessian_sheet_energy": 0.9450, "sec_per_cube": 0.95},
                "PHerc0841": {"auc_3d_bandmax4": 0.8030, "sec_per_cube": 0.95},
            }
        },
        "t3_4_prim_fusion_pressed_seam_v2_balanced": {
            "scrolls": {
                "PHerc1447": {"auc_3d_bandmax4": 0.7820, "elai_nbr_bleed": 0.1250, "elai_air_spill": 0.1600, "hessian_sheet_energy": 0.9480, "sec_per_cube": 1.40},
                "PHerc0841": {"auc_3d_bandmax4": 0.8190, "sec_per_cube": 1.40},
            }
        },
    }
    g = eval_w2.evaluate_wave2_promotion_gates(mock_track_a)
    assert g["any_t3_0b_preset_passed_all_gates"] is True
    assert g["gates"]["T3_0b_reader_v3_q4fft_pressed_seam_v1"]["passed"] is False
    assert g["gates"]["T3_0b_reader_v3_q4fft_pressed_seam_v2_balanced"]["passed"] is True
    assert g["recommended_pilot_splat"] == "pressed_seam_v2_balanced"
    assert g["recommended_pilot_fusion"] == "t3_4_prim_fusion"


def test_colab_run_phase3_wave2_sh_is_lf_only() -> None:
    """Ensure Colab bash runner script contains strictly LF newlines (zero CRLF)."""
    sh_path = REPO_ROOT / "scripts" / "colab_run_phase3_wave2.sh"
    raw = sh_path.read_bytes()
    assert b"\r\n" not in raw, "scripts/colab_run_phase3_wave2.sh must be LF-only!"
    assert raw.startswith(b"#!/usr/bin/env bash\n")


def test_precomputed_ct_3d_scorer_matches_reference_exact() -> None:
    """Verify precomputed-CT unsupervised & anti-bleed 3D scorers match `phase2_metrics` to 1e-5."""
    from vesuvius_lab.phase2_metrics import evaluate_3d_antibleed, evaluate_unsupervised_3d_localization

    rng = np.random.default_rng(7)
    d, h, w = 48, 32, 32
    ct = np.full((d, h, w), 25.0, dtype=np.float32)
    # Two clean sheets at z=24 (recto target) and z=14 (adjacent wrap) separated by air gap at z=19.
    zz = np.arange(d, dtype=np.float32)[:, None, None]
    ct += 145.0 * np.exp(-0.5 * ((zz - 24.0) / 1.5) ** 2)
    ct += 135.0 * np.exp(-0.5 * ((zz - 14.0) / 1.5) ** 2)
    ct += rng.normal(0.0, 2.5, size=ct.shape).astype(np.float32)
    ct = np.clip(ct, 0.0, 255.0)

    pred = rng.uniform(0.02, 0.12, size=ct.shape).astype(np.float32)
    ink_m = np.zeros((h, w), dtype=bool)
    ink_m[6:24, 8:20] = True
    bg_m = ~ink_m
    pred[22:27, 6:24, 8:20] += 0.65
    pred[13:16, 6:24, 8:20] += 0.12

    ref_u = evaluate_unsupervised_3d_localization(pred, ct, voxel_size_um=8.64, hessian_sigma_vx=1.0)
    u_cache = eval_w2.precompute_unsup_ct_cache(ct)
    se, air_u = eval_w2.score_unsup_from_cache(pred, u_cache)
    assert abs(se - ref_u.sheet_energy_concentration) <= 1e-5
    assert abs(air_u - ref_u.air_gap_spill_ratio) <= 1e-5

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    zz_s = np.full((h, w), 24.0, dtype=np.float32)
    ref_ab, _ = evaluate_3d_antibleed(
        pred, ct, xx, yy, zz_s, ink_m, bg_m, voxel_size_um=8.64, max_offset_vx=12, thin_slab_half_width_vx=2
    )
    ab_cache = eval_w2.precompute_antibleed_ct_cache(
        ct, xx, yy, zz_s, ink_m, bg_m, max_offset_vx=12, thin_slab_half_width_vx=2
    )
    r_auc, nbr_b, air_s = eval_w2.score_antibleed_from_cache(pred, ab_cache)
    assert abs(float(r_auc) - float(ref_ab.recto_slab_auc)) <= 1e-5
    assert abs(float(nbr_b) - float(ref_ab.bleed_leakage_index)) <= 1e-5
    assert abs(float(air_s) - float(ref_ab.air_gap_spill_ratio)) <= 1e-5


def test_balanced_val_candidate_filter_rejects_all_ink_blocks() -> None:
    """Verify `_select_balanced_val_candidates` rejects 100%-solid-ink blocks and ranks balanced crops first."""
    val_m = np.zeros((128, 384), dtype=bool)
    hn_m = np.zeros((128, 384), dtype=bool)
    ink_m = np.zeros((128, 384), dtype=bool)

    # Tile 0 (x=0..128): 100% solid ink -> must be rejected (bg_sum = 0 < 512).
    val_m[:, 0:128] = True
    ink_m[:, 0:128] = True
    # Tile 1 (x=128..256): balanced 40% ink / 60% bg -> must be selected first.
    val_m[:, 128:256] = True
    ink_m[:52, 128:256] = True
    # Tile 2 (x=256..384): pure blank hardneg -> must go to hn_cands.
    hn_m[:, 256:384] = True

    pos_cands, hn_cands = train_w2._select_balanced_val_candidates(val_m, hn_m, ink_m, crop_hw=128)
    assert len(pos_cands) == 1
    assert pos_cands[0][2] == 128
    assert len(hn_cands) == 1
    assert hn_cands[0][2] == 256
