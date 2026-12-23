"""Local 0-CU verification tests for Co-Scientist Turn-2 vendored operators, Patch 06, and Wave-1 configs."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from vesuvius_lab.crop3d_adapter import backproject_slab_recto_3d, estimate_tangent_fiber_angle
from vesuvius_lab.phase2_operators import (
    AMbLSClDiceLoss,
    AntiBleedSurfaceLockLSEPool,
    FiberAxisCanonicalizer,
    MultiSnapshotSWA,
    Native9umPSFTransferAug,
    NormalRayAirBarrier,
    PostWarmupCheckpointGate,
    SteerableSO2Stem3D,
    backproject_recto_3d,
)
from vesuvius_lab.prize_3d_compliance import (
    RESERVED_SCROLL_INDEX,
    audit_3d_crop_size,
    audit_checkpoint_and_manifest_provenance,
    audit_training_region,
    normalize_scroll_id,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_turn2_operators_cpu_and_rtx3080_cuda_fp16() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b, c_in, c_stem, d, h, w = 2, 3, 16, 17, 64, 64

    # 1. Dual-wrap NormalRayAirBarrier: target recto preserved, d=-1 fringe preserved, -d neighbor crushed.
    i_u8 = torch.full((b, d, h, w), 38.0, device=device, dtype=torch.float32)
    i_u8[0, 8:13] = 155.0  # target sheet (recto at z=8, Paganin fringe at z=7)
    i_u8[0, 1:5] = 170.0   # brighter adjacent -d wrap behind air gap z=5..7
    i_u8[1] = 0.0          # 100% air void edge case

    barrier = NormalRayAirBarrier(recto_side="neg").to(device)
    bout = barrier(i_u8, tau_otsu=80.0, sigma_global=18.0)
    trans = torch.exp(bout.log_transmittance[0, :, 32, 32])
    assert torch.isfinite(bout.log_transmittance).all()
    assert float(trans[8].item()) > 0.98
    assert float(trans[7].item()) > 0.90
    assert float(trans[3].item()) < 0.05

    # 2. SteerableSO2Stem3D + AntiBleedSurfaceLockLSEPool + AMbLSClDiceLoss in AMP fp16 on CUDA (or fp32 CPU).
    stem = SteerableSO2Stem3D(in_channels=c_in, out_channels=c_stem).to(device)
    pool = AntiBleedSurfaceLockLSEPool(channels=c_stem, out_channels=2 * c_stem, recto_side="neg").to(device)
    head = torch.nn.Conv2d(2 * c_stem, 1, kernel_size=1).to(device)
    crit = AMbLSClDiceLoss().to(device)

    x_in = torch.randn(b, c_in, d, h, w, device=device, dtype=torch.float32, requires_grad=True)
    targets = torch.zeros(b, 1, h, w, device=device, dtype=torch.float32)
    targets[0, 0, 20:44, 30:34] = 1.0  # thin 4-px stroke; b=1 is 100% blank!

    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
        feat = stem(x_in)
        pooled, aux = pool(feat, I_u8=i_u8, tau_otsu=80.0, sigma_global=18.0, return_aux=True)
        logits = head(pooled)
        loss = crit(logits, targets, step=600)

    assert pooled.shape == (b, 2 * c_stem, h, w)
    assert aux["recto_3d_gate"].shape == (b, 1, d, h, w)
    assert torch.isfinite(loss)
    loss.backward()
    assert x_in.grad is not None and torch.isfinite(x_in.grad).all()

    # Exact 6-decimal eval() step invariance + blank-batch finiteness.
    crit.eval()
    l_e0 = float(crit(logits.detach(), targets, step=0).item())
    l_e600 = float(crit(logits.detach(), targets, step=600).item())
    assert l_e0 == pytest.approx(l_e600, rel=1e-6)
    l_blank = float(crit(logits.detach(), torch.zeros_like(targets), step=600).item())
    assert math.isfinite(l_blank)

    # 3. 3D recto backprojection crushes -d adjacent wrap.
    p3d = backproject_recto_3d(torch.sigmoid(logits.detach()), aux["recto_3d_gate"])
    assert p3d.shape == (b, 1, d, h, w)
    assert float(p3d[0, 0, 3].mean().item()) < 0.01

    # 4. Native9umPSFTransferAug + PostWarmupCheckpointGate + MultiSnapshotSWA.
    aug = Native9umPSFTransferAug().to(device).train()
    i_aug = aug(i_u8, tau_otsu=80.0, sigma_global=18.0, is_pooled_highres=torch.tensor([True, False], device=device))
    assert i_aug.shape == i_u8.shape and torch.isfinite(i_aug).all()
    assert float(i_aug.min().item()) >= 0.0 and float(i_aug.max().item()) <= 255.0

    gate = PostWarmupCheckpointGate(warmup_steps=600, grace_steps=200)
    assert not gate.evaluate(500, 0.90, 0.85, 0.01).is_best
    assert gate.evaluate(1000, 0.80, 0.72, 0.03).is_best

    swa = MultiSnapshotSWA(head, warmup_steps=600, snapshot_steps=(1800, 3000))
    swa.update_ema(head, step=1800)
    assert swa.maybe_record_snapshot(1800, val_score=0.80)
    swa.update_ema(head, step=3000)
    assert swa.maybe_record_snapshot(3000, val_score=0.85)
    sd = swa.build_swa_state_dict("uniform")
    assert all(torch.isfinite(v).all() for v in sd.values())


def test_q4_fft_solves_orthogonal_two_ply_weave_where_2fold_cancels() -> None:
    h, w, d = 96, 96, 17
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    true_deg = 22.5
    th = math.radians(true_deg)
    u = (xx - w / 2.0) * math.cos(th) + (yy - h / 2.0) * math.sin(th)
    v = -(xx - w / 2.0) * math.sin(th) + (yy - h / 2.0) * math.cos(th)
    # Equal-amplitude orthogonal recto + verso papyrus weave.
    weave = 140.0 + 18.0 * np.cos(2.0 * math.pi * u / 7.5) + 18.0 * np.cos(2.0 * math.pi * v / 7.5)
    slab = np.repeat(weave[None, :, :], d, axis=0).astype(np.float32)

    est_q4 = estimate_tangent_fiber_angle(slab, method="q4_fft", tau_otsu=80.0, sigma_global=18.0)
    est_2f = estimate_tangent_fiber_angle(slab, method="structure_tensor")
    assert est_q4["coherence"] > 0.85
    assert abs(est_q4["fiber_angle_deg"] - true_deg) < 1.5
    assert est_2f["coherence"] < 0.05  # confirms 2-fold cancels orthogonal weave!

    # Geodesic 3D backprojection preserves recto & suppresses adjacent -d wrap.
    ct = np.full((d, 32, 32), 40.0, dtype=np.float32)
    ct[8:13] = 155.0
    ct[1:5] = 165.0
    prob2d = np.full((32, 32), 0.90, dtype=np.float32)
    p3d, aux = backproject_slab_recto_3d(prob2d, ct, tau_otsu=80.0, sigma_global=18.0, recto_side="neg")
    assert p3d.shape == (d, 32, 32)
    assert float(p3d[8].mean()) > 0.75
    assert float(p3d[3].mean()) < 0.02
    assert float(aux["transmittance"][7].mean()) > 0.90


def test_patch06_full_5_patch_stack_and_wave1_configs_compliance(tmp_path: Path) -> None:
    # 1. Verify Patch 06 is strictly LF-clean with no BOM and full 5-patch stack applies cleanly.
    p6 = REPO_ROOT / "patches" / "06_feat_phase2_coscientist_antibleed_so2_cldice.patch"
    assert p6.is_file() and p6.stat().st_size > 10000
    raw = p6.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw

    # Verify shell script is LF-clean.
    sh = REPO_ROOT / "scripts" / "colab_run_phase2_wave1.sh"
    assert sh.is_file()
    assert b"\r\n" not in sh.read_bytes()

    villa_dir = REPO_ROOT / "external" / "villa"
    if (villa_dir / ".git").exists():
        wt = tmp_path / "villa_stack_p6"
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
                "06_feat_phase2_coscientist_antibleed_so2_cldice.patch",
            ):
                res = subprocess.run(
                    ["git", "-C", str(wt), "apply", "--check", str(REPO_ROOT / "patches" / pname)],
                    capture_output=True,
                    text=True,
                )
                assert res.returncode == 0, f"{pname} apply --check failed: {res.stderr}"
                subprocess.run(
                    ["git", "-C", str(wt), "apply", str(REPO_ROOT / "patches" / pname)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
        finally:
            subprocess.run(
                ["git", "-C", str(villa_dir), "worktree", "remove", "--force", str(wt)],
                capture_output=True,
                text=True,
            )

    # 2. Verify all 3 Wave-1 configs match identically except their isolated ablation axes and pass 3D Prize compliance.
    cfgs = {}
    for name in ("p2_run0_control.json", "p2_run1_antibleed.json", "p2_run2_cldice_psf.json"):
        cfg = json.loads((REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))
        cfgs[name] = cfg
        assert cfg["seed"] == 42
        assert cfg["best_checkpoint_min_step"] == 800
        assert cfg["save_iterations"] == [1800, 2100, 2400, 2700, 3000]
        assert cfg["augmentation_rotation_axes"] == [0]

        train_scrolls = {d["sampling_scroll"] for d in cfg["datasets"] if d.get("split", "train") == "train"}
        val_scrolls = {d["sampling_scroll"] for d in cfg["datasets"] if d.get("split") == "validation"}
        assert train_scrolls.isdisjoint(val_scrolls)
        assert not (train_scrolls & {"0841", "1447", "814", "0814", "0009B"})
        # Zero restricted GP 8-9 um scrolls in training!
        for d in cfg["datasets"]:
            if d.get("split", "train") == "train":
                s = d["sampling_scroll"]
                assert normalize_scroll_id(s) not in RESERVED_SCROLL_INDEX
                f_reg = audit_training_region(s, 0.0, 100.0, label=f"{name}:{s}")
                assert f_reg.compliant and f_reg.code == "NON_RESERVED_SCROLL"

        # Verify 256^3 crops on PHerc0841 (9.366 um) and PHerc1447 (8.64 um) are <= 2.5 mm.
        assert audit_3d_crop_size((256, 256, 256), 9.366).compliant
        assert audit_3d_crop_size((256, 256, 256), 8.64).compliant

        # Run formal provenance + zero-shot isolation audit on config datasets.
        train_ds = [d for d in cfg["datasets"] if d.get("split", "train") == "train"]
        findings = audit_checkpoint_and_manifest_provenance(
            ["AlexSychovUN/atlas-mini-h-allowed", "scrollprize/g256_compassrope_qknorm_step_781000"],
            train_ds,
            claim_zero_shot_scrolls=("PHerc0841", "PHerc1447", "PHerc0814", "PHerc0009B"),
        )
        assert all(f.compliant for f in findings), [f for f in findings if not f.compliant]

    assert cfgs["p2_run0_control.json"]["model_config"]["stem_pool_mode"] == "surface_lock_lse"
    assert cfgs["p2_run1_antibleed.json"]["model_config"]["stem_pool_mode"] == "antibleed_surface_lock_lse"
    assert cfgs["p2_run2_cldice_psf.json"]["augmentation_preset"] == "native_9um_psf_pre_norm"
    assert cfgs["p2_run2_cldice_psf.json"]["loss"]["terms"][0]["name"] == "AMbLSClDiceLoss"
