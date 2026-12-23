"""Zero-CU verification tests for the Phase 2 compliance, benchmark, 3D-crop adapter,
Patch 05 stack, and weight-space checkpoint averaging harness.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from average_ink_checkpoints import average_checkpoint_weights
from vesuvius_lab.crop3d_adapter import (
    align_slab_to_fiber_axis,
    compute_normal_air_valley_gate,
    estimate_tangent_fiber_angle,
    unrotate_prediction_map,
)
from vesuvius_lab.phase2_metrics import (
    HELD_OUT_BENCHMARK_UNITS,
    build_centerline_truth,
    compute_cldice,
    evaluate_3d_antibleed,
    evaluate_unsupervised_3d_localization,
    score_heldout_2d_map,
    select_orientation_by_spread,
    skeletonize_2d,
    tile_bootstrap_auc_diff,
)
from vesuvius_lab.prize_3d_compliance import (
    RESERVED_3D_INK_SCROLLS,
    audit_3d_crop_size,
    audit_checkpoint_and_manifest_provenance,
    audit_training_region,
    normalize_scroll_id,
)


def test_13_scroll_top_third_z_holdout_crop_limit_and_provenance() -> None:
    assert len(RESERVED_3D_INK_SCROLLS) == 13
    for spec in RESERVED_3D_INK_SCROLLS:
        assert spec.reserved_z_start == (2 * spec.z_total) // 3
        # Strictly inside allowed lower 2/3 -> PASS.
        ok = audit_training_region(spec.scroll, 0, spec.reserved_z_start - 1)
        assert ok.compliant is True
        # Touching exact reserved_z_start -> FAIL.
        bad = audit_training_region(spec.scroll, 0, spec.reserved_z_start)
        assert bad.compliant is False and bad.code == "UPPER_Z_HOLDOUT_VIOLATION"

    # Multi-level pyramid Z-bound check: PHerc1447 reserved_z_start = 16198 -> level-2 z=4050 covers [16200..16203] -> FAIL.
    assert audit_training_region("PHerc. 1447", 100, 4050, volume_level=2).compliant is False
    assert audit_training_region("1447", 100, 4048, volume_level=2).compliant is True

    # Center-crop half-depth padding catches crop spilling across reserved_z_start.
    assert (
        audit_training_region(
            "PHerc0125",
            1000,
            13850,
            crop_depth_voxels=128,
            z_is_center=True,
        ).compliant
        is False
    )
    # Dec 2 2026 PHerc0125 alt Paganin volume has Z=20976 -> reserved_z_start=13984,
    # while unspecified volume_id conservatively enforces the lower 13893 bound.
    assert audit_training_region("PHerc0125", 0, 13900).compliant is False
    assert audit_training_region("PHerc0125", 0, 13900, volume_id="20261202110721").compliant is True
    assert audit_training_region("PHerc0125", 0, 13984, volume_id="20261202110721").compliant is False

    # Non-reserved scroll passes freely.
    assert normalize_scroll_id("PHerc. 0841") == "pherc0841"
    assert audit_training_region("PHerc0841", 0, 50000).compliant is True

    # 3D Ink Prize 2.5 mm (2500 um) per-axis crop limit.
    assert audit_3d_crop_size((256, 256, 256), 9.366).compliant is True  # 2397.7 um
    assert audit_3d_crop_size((288, 288, 288), 8.640).compliant is True  # 2488.3 um
    assert audit_3d_crop_size((288, 256, 256), 9.362).compliant is False  # 2696.3 um

    # Checkpoint contamination & cross-scroll shared segment-ID provenance checks.
    findings = audit_checkpoint_and_manifest_provenance(
        checkpoint_names=["reader-v3.pth", "jeff-sub8-reader.pth", "dinovol_v3_9p6um.pt"],
        datasets=[
            {"split": "train", "sampling_scroll": "PHerc1667", "segments": ["shared_seg_01"]},
            {"split": "train", "sampling_scroll": "Paris4", "segments": ["shared_seg_01"]},
            {"split": "train", "sampling_scroll": "0841", "segments": ["w00"]},
        ],
        claim_zero_shot_scrolls=["PHerc0841"],
    )
    codes = {f.code for f in findings if not f.compliant}
    assert "CONTAMINATED_CHECKPOINT" in codes
    assert "ZERO_SHOT_SCROLL_IN_TRAIN" in codes
    assert "CROSS_SCROLL_SEGMENT_ID_COLLISION" in codes

    # Live anonymous S3 verification on two Grand Prize scrolls (PHerc1447 & PHerc0125).
    for sc in ("PHerc1447", "PHerc0125"):
        spec = next(s for s in RESERVED_3D_INK_SCROLLS if s.scroll == sc)
        g = zarr.open_group(
            f"s3://vesuvius-challenge-open-data/{spec.scroll}/volumes/{spec.zarr_name}",
            mode="r",
            storage_options={"anon": True},
        )
        assert tuple(int(v) for v in g["0"].shape) == spec.shape_zyx


def test_cldice_crossfit_bootstrap_spread_and_3d_antibleed() -> None:
    assert {"0841_w00", "0841_agA", "0841_agB", "1447_w058", "0009B_125754"} == set(HELD_OUT_BENCHMARK_UNITS)

    # 1. Skeletonization & clDice: crisp connected stroke vs broken/offset stroke.
    gt = np.zeros((64, 64), dtype=bool)
    gt[28:35, 10:54] = True  # thick horizontal stroke (7 px wide)
    gt[10:54, 28:35] = True  # thick vertical crossbar
    skel = skeletonize_2d(gt)
    assert skel.any() and skel.sum() < gt.sum() * 0.35

    pred_thin = np.zeros_like(gt)
    pred_thin[30:33, 10:54] = True
    pred_thin[10:54, 30:33] = True
    cl_good = compute_cldice(pred_thin, gt)
    assert cl_good["cldice"] > 0.90

    pred_broken = np.zeros_like(gt)
    pred_broken[5:12, 5:12] = True
    cl_bad = compute_cldice(pred_broken, gt)
    assert cl_bad["cldice"] < 0.05

    # Centerline truth converts thick human strokes into 1-px positives + full supervised blanks.
    sup = np.ones_like(gt)
    c_ink, c_blank = build_centerline_truth(gt, sup)
    assert c_ink.sum() == skel.sum() and not np.any(c_ink & c_blank)

    # 2. Cross-fitted 2D evaluation + FA@80 + tile bootstrap + FOR/REV spread selector.
    rng = np.random.default_rng(7)
    prob_strong = np.clip(0.15 + 0.65 * gt.astype(np.float32) + rng.normal(0, 0.08, gt.shape), 0, 1).astype(np.float32)
    prob_weak = np.clip(0.45 + 0.08 * gt.astype(np.float32) + rng.normal(0, 0.12, gt.shape), 0, 1).astype(np.float32)

    m_strong = score_heldout_2d_map(prob_strong, gt, ~gt, thresholds=21)
    m_weak = score_heldout_2d_map(prob_weak, gt, ~gt, thresholds=21)
    assert m_strong["roc_auc"] > 0.98 and m_strong["fa_at_80_recall"] < 0.05
    assert m_strong["cldice_cv"] > 0.85 and m_strong["dice_cv"] > 0.90
    assert m_strong["roc_auc"] > m_weak["roc_auc"] + 0.20

    boot = tile_bootstrap_auc_diff(prob_strong, prob_weak, gt, ~gt, tile=32, samples=200, seed=42)
    assert boot["ci95_low"] > 0.15

    chosen, chosen_map, sp = select_orientation_by_spread(prob_strong, prob_weak)
    assert chosen == "FOR" and chosen_map is prob_strong and sp["spread_for"] > sp["spread_rev"]

    # 3. 3D Anti-Bleed & Label-Free 3D Hessian Sheetness on a synthetic 3-wrap stack.
    d_vol, h, w = 41, 48, 48
    z_grid = np.arange(d_vol, dtype=np.float32)[:, None, None]
    # Three parallel papyrus wraps at z=10 (neighbor -), z=20 (recto), z=30 (neighbor +), air=20, papyrus=180.
    ct = 20.0 + 160.0 * (
        np.exp(-0.5 * ((z_grid - 10.0) / 1.5) ** 2)
        + np.exp(-0.5 * ((z_grid - 20.0) / 1.5) ** 2)
        + np.exp(-0.5 * ((z_grid - 30.0) / 1.5) ** 2)
    )
    ct_vol = np.broadcast_to(ct, (d_vol, h, w)).copy()

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    sz = np.full((h, w), 20.0, dtype=np.float32)
    ink_2d = np.zeros((h, w), dtype=bool)
    ink_2d[14:34, 16:32] = True
    bg_2d = ~ink_2d

    # Clean prediction: ink localized strictly on recto z=20.
    pred_clean = np.full((d_vol, h, w), 0.05, dtype=np.float32)
    pred_clean[19:22, ink_2d] = 0.92
    rep_clean, geom = evaluate_3d_antibleed(pred_clean, ct_vol, xx, yy, sz, ink_2d, bg_2d, max_offset_vx=14)
    assert geom.d_recto == 0 and geom.d_nbr_neg is not None and geom.d_nbr_pos is not None
    assert rep_clean.recto_slab_auc is not None and rep_clean.recto_slab_auc > 0.98
    assert rep_clean.bleed_leakage_index is not None and rep_clean.bleed_leakage_index < 0.05

    # Leaky prediction: same ink bleeds onto neighboring wrap z=10 and into air gap z=15.
    pred_leaky = pred_clean.copy()
    pred_leaky[9:12, ink_2d] = 0.85
    pred_leaky[14:17, ink_2d] = 0.70
    rep_leaky, _ = evaluate_3d_antibleed(pred_leaky, ct_vol, xx, yy, sz, ink_2d, bg_2d, max_offset_vx=14)
    assert rep_leaky.bleed_leakage_index is not None and rep_leaky.bleed_leakage_index > 0.80
    assert (rep_leaky.air_gap_spill_ratio or 0.0) > (rep_clean.air_gap_spill_ratio or 0.0) + 0.30

    # Label-free 3D Hessian localization scores clean wrap-localized prediction far above air-bleeding prediction.
    unsup_clean = evaluate_unsupervised_3d_localization(pred_clean, ct_vol)
    unsup_leaky = evaluate_unsupervised_3d_localization(pred_leaky, ct_vol)
    assert unsup_clean.sheet_energy_concentration > 0.90
    assert unsup_clean.air_gap_spill_ratio < unsup_leaky.air_gap_spill_ratio


def test_crop3d_fiber_alignment_roundtrip_and_air_valley_antibleed_gate() -> None:
    # 1. Fiber-angle recovery on a 28-deg tilted fiber grating + exact inverse prediction un-rotation.
    h, w = 96, 96
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    true_deg = 28.0
    th = np.deg2rad(true_deg)
    # Stripes whose ridge runs along (dx, dy) = (cos th, sin th).
    grating = 140.0 + 40.0 * np.cos(0.65 * (xx * np.sin(th) - yy * np.cos(th)))
    slab = np.repeat(grating[None, :, :], 17, axis=0).astype(np.float32)

    est = estimate_tangent_fiber_angle(slab)
    assert est["coherence"] > 0.90
    assert abs(est["fiber_angle_deg"] - true_deg) < 2.5

    rot_slab, meta = align_slab_to_fiber_axis(slab, est["fiber_angle_deg"])
    # After canonical alignment, dominant fibers should align close to 0 deg.
    post_est = estimate_tangent_fiber_angle(rot_slab)
    assert abs(post_est["fiber_angle_deg"]) < 3.0

    # Round-trip localization check for a centered ink patch.
    ink_spot = np.zeros((17, h, w), dtype=np.float32)
    ink_spot[:, 38:58, 38:58] = 1.0
    rot_spot, spot_meta = align_slab_to_fiber_axis(ink_spot, est["fiber_angle_deg"], fill_value=0.0)
    unrot = unrotate_prediction_map(rot_spot[8], spot_meta)
    assert unrot.shape == (h, w)
    assert float(unrot[42:54, 42:54].mean()) > 0.95
    assert float(unrot[:20, :20].mean()) < 0.02

    # 2. Normal air-valley gate suppresses neighboring wraps at d=+/-9 while preserving recto d=0 & fixing out-of-cube 0s.
    d_len = 21  # center index = 10 -> offsets -10..+10
    z_idx = np.arange(d_len, dtype=np.float32)[:, None, None]
    # Recto at z=10 (180), air valleys at z=5 and z=15 (25), neighboring wraps at z=1 and z=19 (175).
    prof = 25.0 + 155.0 * (
        np.exp(-0.5 * ((z_idx - 10.0) / 1.4) ** 2)
        + np.exp(-0.5 * ((z_idx - 1.0) / 1.4) ** 2)
        + np.exp(-0.5 * ((z_idx - 19.0) / 1.4) ** 2)
    )
    ct_multi = np.broadcast_to(prof, (d_len, 32, 32)).copy()
    valid = np.ones_like(ct_multi, dtype=bool)
    valid[0, :8, :8] = False
    ct_multi[0, :8, :8] = 0.0  # simulated incrop-3d-ink out-of-cube zero padding

    gated, gate = compute_normal_air_valley_gate(ct_multi, valid_slab_dhw=valid, recto_idx=10)
    assert float(gate[10].mean()) == pytest.approx(1.0)
    assert float(gated[10].mean()) > 170.0  # recto preserved
    assert float(gate[1].mean()) < 0.05 and float(gate[19].mean()) < 0.05  # adjacent wraps suppressed
    assert float(gated[1].mean()) < 40.0 and float(gated[19].mean()) < 40.0
    assert float(gated[0, :8, :8].mean()) > 20.0  # out-of-cube zero replaced by air_anchor (~25), not raw 0


def test_patch05_stack_apply_and_weight_space_checkpoint_averager(tmp_path: Path) -> None:
    # 1. Verify Patch 05 is strictly LF-clean with no BOM and stacks cleanly on 01 + 03 + 04.
    p5 = REPO_ROOT / "patches" / "05_feat_phase2_warmup_gate_swa_zflip.patch"
    assert p5.is_file() and p5.stat().st_size > 1000
    raw = p5.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw

    villa_dir = REPO_ROOT / "external" / "villa"
    if (villa_dir / ".git").exists():
        wt = tmp_path / "villa_stack_check"
        try:
            subprocess.run(
                ["git", "-C", str(villa_dir), "worktree", "add", "--detach", str(wt), "f182f60bde294c50583515b7a1e97e44386af848"],
                check=True,
                capture_output=True,
                text=True,
            )
            for pname in (
                "01_fix_patch_finding_boolean_mask.patch",
                "03_feat_coscientist_wave2_stack.patch",
                "04_feat_wave3_warmup_lse_regularization.patch",
                "05_feat_phase2_warmup_gate_swa_zflip.patch",
            ):
                res = subprocess.run(
                    ["git", "-C", str(wt), "apply", str(REPO_ROOT / "patches" / pname)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert res.returncode == 0, f"Failed applying {pname}: {res.stderr}"
        finally:
            subprocess.run(
                ["git", "-C", str(villa_dir), "worktree", "remove", "--force", str(wt)],
                capture_output=True,
                check=False,
            )
            subprocess.run(["git", "-C", str(villa_dir), "worktree", "prune"], capture_output=True, check=False)
            shutil.rmtree(wt, ignore_errors=True)

    # 2. Verify deterministic weight-space checkpoint averaging + CUDA fp16 forward compatibility.
    net_a = torch.nn.Sequential(torch.nn.Conv2d(2, 4, 3, padding=1), torch.nn.BatchNorm2d(4), torch.nn.ReLU())
    net_b = torch.nn.Sequential(torch.nn.Conv2d(2, 4, 3, padding=1), torch.nn.BatchNorm2d(4), torch.nn.ReLU())
    with torch.no_grad():
        for p in net_a.parameters():
            p.fill_(1.0)
        for p in net_b.parameters():
            p.fill_(3.0)
        net_a[1].num_batches_tracked.fill_(100)
        net_b[1].num_batches_tracked.fill_(300)

    c1 = tmp_path / "ckpt_a.pth"
    c2 = tmp_path / "ckpt_b.pth"
    out_avg = tmp_path / "ckpt_avg.pth"
    torch.save({"config": {"in_channels": 2}, "ema_model": net_a.state_dict(), "model": net_a.state_dict()}, c1)
    torch.save({"config": {"in_channels": 2}, "ema_model": net_b.state_dict(), "model": net_b.state_dict()}, c2)

    meta = average_checkpoint_weights([c1, c2], out_avg)
    assert meta["num_checkpoints"] == 2 and meta["has_config"] is True

    loaded = torch.load(out_avg, map_location="cpu", weights_only=False)
    assert loaded["config"] == {"in_channels": 2}
    assert torch.allclose(loaded["ema_model"]["0.weight"], torch.full_like(loaded["ema_model"]["0.weight"], 2.0))
    assert int(loaded["ema_model"]["1.num_batches_tracked"].item()) == 300

    # Local RTX 3080 CUDA fp16 forward check on averaged weights.
    net_avg = torch.nn.Sequential(torch.nn.Conv2d(2, 4, 3, padding=1), torch.nn.BatchNorm2d(4), torch.nn.ReLU()).eval()
    net_avg.load_state_dict(loaded["ema_model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net_avg = net_avg.to(device)
    x = torch.randn(1, 2, 32, 32, device=device)
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"), dtype=torch.float16):
        y = net_avg(x)
    assert y.shape == (1, 4, 32, 32) and torch.isfinite(y).all()
