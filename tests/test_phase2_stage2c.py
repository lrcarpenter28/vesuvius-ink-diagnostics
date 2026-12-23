"""Stage 2C local unit tests & RTX 3080 CUDA fp16 VRAM/gradient smoke gate (0.00 CU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from vesuvius_lab.coscientist_operators import LogSumExpZPool, SurfaceLockAttnZPool
from vesuvius_lab.crop3d_adapter import backproject_slab_recto_3d
from vesuvius_lab.phase2_operators import AntiBleedSurfaceLockLSEPool, SteerableSO2Stem3D

ROOT = Path(__file__).resolve().parent.parent


def test_steerable_so2_instancenorm_c8_rotation_and_z_asymmetry() -> None:
    torch.manual_seed(42)
    stem = SteerableSO2Stem3D(in_channels=3, out_channels=16, norm_type="instance").eval()
    assert isinstance(stem.norm, nn.InstanceNorm3d)

    # Create asymmetric Z + oriented XY signal with generous margin to avoid border effects.
    x = torch.randn(1, 3, 7, 32, 32)
    y0 = stem(x)
    assert y0.shape == (1, 16, 7, 32, 32)
    assert torch.isfinite(y0).all()

    # Exact 90/180/270-degree rotational invariance in interior away from padding border.
    for k in (1, 2, 3):
        x_rot = torch.rot90(x, k=k, dims=(-2, -1))
        y_rot = stem(x_rot)
        y_back = torch.rot90(y_rot, k=-k, dims=(-2, -1))
        diff = (y0[:, :, 1:-1, 4:-4, 4:-4] - y_back[:, :, 1:-1, 4:-4, 4:-4]).abs().max().item()
        assert diff < 1e-4, f"C8 90*{k} deg invariance broken: max_diff={diff}"

    # Z-flip MUST change output (recto/verso asymmetry strictly preserved).
    y_zflip = stem(torch.flip(x, dims=(2,)))
    z_diff = (y0 - torch.flip(y_zflip, dims=(2,))).abs().mean().item()
    assert z_diff > 1e-3, f"SteerableSO2Stem3D unexpectedly Z-symmetric: z_diff={z_diff}"


def test_antibleed_pool_skip_weight_init_and_instancenorm() -> None:
    pool = AntiBleedSurfaceLockLSEPool(channels=16, out_channels=32, norm_type="instance")
    assert isinstance(pool.fuse[1], nn.InstanceNorm2d)
    assert getattr(pool.depth_ctx, "_skip_weight_init", False) is True
    assert getattr(pool.attn_w, "_skip_weight_init", False) is True
    assert float(pool.depth_ctx.weight.abs().max().item()) == 0.0

    # Simulate train.py InitWeights_He pass.
    def _fake_he(m: nn.Module) -> None:
        if isinstance(m, (nn.Conv2d, nn.Conv3d)):
            if getattr(m, "_skip_weight_init", False):
                return
            nn.init.kaiming_normal_(m.weight, a=0.2)

    pool.apply(_fake_he)
    assert float(pool.depth_ctx.weight.abs().max().item()) == 0.0
    assert float(pool.attn_w.weight.std().item()) < 0.08


def test_band_hessian_backprojection_zero_bleed_and_peak_retention() -> None:
    # Build synthetic 17-slice CT slab with recto papyrus at z=8, air at z=4..5, neighbor wrap at z=1..3 & 13..15.
    d_len, h, w = 17, 24, 24
    slab = np.full((d_len, h, w), 25.0, dtype=np.float32)
    slab[7:11] = 140.0       # target recto sheet
    slab[1:4] = 145.0        # adjacent neighbor wrap across air gap
    slab[13:16] = 145.0      # pressed/opposite wrap
    prob_2d = np.full((h, w), 0.80, dtype=np.float32)

    p3d, aux = backproject_slab_recto_3d(
        prob_2d, slab, tau_otsu=75.0, sigma_global=18.0, recto_side="neg", mode="band_hessian"
    )
    assert p3d.shape == (d_len, h, w)
    # 1. Zero neighbor-wrap bleed at |z - 8| >= 3 (slices 0..5 and 11..16).
    assert float(p3d[:6].max()) == 0.0
    assert float(p3d[11:].max()) == 0.0
    # 2. Peak recto probability in [-1, +2] retains 100% of prob_2d (0.80).
    peak_recto = p3d[7:11].max(axis=0)
    assert np.allclose(peak_recto, 0.80, atol=1e-4)
    # 3. Air slice at z=6 (below target sheet) is strongly attenuated relative to papyrus core z=8.
    assert float(p3d[6].mean()) < 0.35 * float(p3d[8].mean())
    assert "recto_3d_gate" in aux


def test_stage2c_configs_and_patch07_integrity() -> None:
    patch07 = ROOT / "patches" / "07_feat_phase2_stage2c_so2_inorm_hybrid_aug.patch"
    assert patch07.is_file()
    raw = patch07.read_bytes()
    assert b"\r\n" not in raw, "Patch 07 must use strict LF line endings"
    assert b"native_9um_psf_hybrid" in raw and b"stem_norm" in raw

    for fname, exp_in_ch, exp_norm_mode, exp_seed in (
        ("p2_run3_so2_phys3.json", 3, "eb_phys3", 42),
        ("p2_run4_so2_ebdual.json", 2, "eb_dual", 137),
    ):
        cfg = json.loads((ROOT / "configs" / fname).read_text(encoding="utf-8"))
        assert cfg["seed"] == exp_seed
        assert cfg["in_channels"] == exp_in_ch
        assert cfg["image_normalization"]["mode"] == exp_norm_mode
        assert cfg["model_config"]["stem_type"] == "steerable_so2"
        assert cfg["model_config"]["stem_norm"] == "instance"
        assert cfg["model_config"]["stem_pool_mode"] == "surface_lock_lse"
        assert cfg["augmentation_preset"] == "native_9um_psf_hybrid"
        assert cfg["patch_size"] == [17, 192, 192]
        assert cfg["batch_size"] == 6
        assert len(cfg["loss"]["terms"]) == 2
        assert cfg["loss"]["terms"][0]["name"] == "AMbLSHardNegAndDiceLoss"
        assert cfg["loss"]["terms"][1]["name"] == "AMbLSClDiceLoss"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for RTX 3080 VRAM gate")
def test_stage2c_rtx3080_fp16_vram_and_finite_gradient_gate() -> None:
    """Measure exact CUDA fp16 VRAM of SteerableSO2Stem3D + SurfaceLock+LSE + 2D UNet proxy at [17, 192, 192]."""
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    class _Stage2CProxy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                SteerableSO2Stem3D(3, 16, norm_type="instance", use_checkpoint=True),
                nn.Conv3d(16, 16, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm3d(16, affine=True),
                nn.LeakyReLU(negative_slope=1e-2, inplace=True),
            )
            self.sl = SurfaceLockAttnZPool(16)
            self.lse = LogSumExpZPool(16, init_tau=1.5)
            self.head = nn.Sequential(
                nn.Conv2d(32, 64, 3, padding=1),
                nn.InstanceNorm2d(64, affine=True),
                nn.LeakyReLU(0.01, inplace=True),
                nn.Conv2d(64, 1, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            f = self.stem(x)
            fused = torch.cat([self.sl(f), self.lse(f)], dim=1)
            return self.head(fused)

    model = _Stage2CProxy().to(device)
    scaler = torch.amp.GradScaler("cuda")

    # Test B=4 on local 10 GB RTX 3080 (extrapolates linearly to B=6 on 24 GB L4: ~12 GB + 2.5 GB 2D UNet).
    x4 = torch.randn(4, 3, 17, 192, 192, device=device)
    y4 = torch.randint(0, 2, (4, 1, 192, 192), device=device, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        logits = model(x4)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y4)
    scaler.scale(loss).backward()
    peak_gb_b4 = torch.cuda.max_memory_allocated(device) / (1024**3)
    assert torch.isfinite(loss).item()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    assert peak_gb_b4 < 9.0, f"Peak VRAM at B=4 too high for L4 B=6: {peak_gb_b4:.2f} GB"
    print(f"[RTX3080-gate] 1x SteerableSO2(ckpt)+Conv3d [17,192,192] B=4 peak VRAM = {peak_gb_b4:.2f} GB (est L4 B=6 ~ {1.5*peak_gb_b4:.2f} GB)")
