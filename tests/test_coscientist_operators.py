"""Unit and RTX 3080 CUDA smoke tests for vendored Co-Scientist operators."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from vesuvius_lab.coscientist_operators import (
    AMbLSHardNegLoss,
    LogSumExpZPool,
    PhysicsRadiometricNormalizer,
    ScrollAnchorStats,
    SurfaceLockAttnZPool,
    compute_scroll_anchors,
    plan_physical_sampling,
)


def test_compute_scroll_anchors_bimodal_with_saturation_and_zero_guards() -> None:
    rng = np.random.default_rng(42)
    air = rng.normal(loc=28.0, scale=4.0, size=5000).clip(1, 70)
    papyrus = rng.normal(loc=142.0, scale=14.0, size=10000).clip(90, 220)
    clipped_zero = np.zeros(2000, dtype=np.float32)
    saturated = np.full(1000, 255.0, dtype=np.float32)
    sample = np.concatenate([air, papyrus, clipped_zero, saturated]).astype(np.uint8)

    stats = compute_scroll_anchors(sample, voxel_size_um=7.91)
    assert isinstance(stats, ScrollAnchorStats)
    assert 40.0 <= stats.tau_otsu <= 115.0
    assert 135.0 <= stats.mu_global <= 150.0
    assert 10.0 <= stats.sigma_global <= 20.0
    assert stats.voxel_size_um == pytest.approx(7.91)


@pytest.mark.parametrize(
    ("mode", "expected_channels"),
    [
        ("eb_pmln", 1),
        ("vm_eb_plane", 1),
        ("vm_eb_nc", 1),
        ("eb_dual", 2),
        ("eb_phys3", 3),
    ],
)
def test_physics_radiometric_normalizer_all_modes_and_edge_cases(
    mode: str, expected_channels: int
) -> None:
    torch.manual_seed(0)
    B, D, H, W = 4, 17, 128, 128
    x = torch.randint(110, 175, (B, D, H, W), dtype=torch.uint8)
    x[1] = 0  # pure clipped air void
    x[2] = 255  # pure saturated mineral/edge
    x[3] = 12  # 99% void with small papyrus corner
    x[3, :, :12, :12] = 145

    op = PhysicsRadiometricNormalizer(mode=mode)
    assert op.out_channels == expected_channels

    out = op(x, tau_otsu=75.0, mu_global=140.0, sigma_global=18.0)
    assert out.shape == (B, expected_channels, D, H, W)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert out.abs().max().item() <= 4.0001

    # Void-masked detrended channel must stay near zero inside pure air void (batch 1).
    if mode in {"vm_eb_nc", "vm_eb_plane"}:
        assert out[1, 0].abs().max().item() < 0.05
    elif mode in {"eb_dual", "eb_phys3"}:
        assert out[1, 1].abs().max().item() < 0.05


def test_plan_physical_sampling_target_levels() -> None:
    p_paris4 = plan_physical_sampling(7.91, target_voxel_um=7.91)
    assert p_paris4.pyramid_level == 0
    assert p_paris4.level_voxel_um == pytest.approx(7.91)

    p_0139 = plan_physical_sampling(2.40, target_voxel_um=7.91)
    assert p_0139.pyramid_level in (1, 2)
    assert p_0139.sigma_aa_px >= 0.0

    p_0814 = plan_physical_sampling(2.00, target_voxel_um=7.91)
    assert p_0814.pyramid_level in (1, 2)
    assert p_0814.level_voxel_um == pytest.approx(2.00 * (2 ** p_0814.pyramid_level))


@pytest.mark.parametrize("use_cuda", [False, True])
def test_surfacelock_and_ambls_loss_cpu_and_rtx3080_fp16(use_cuda: bool) -> None:
    if use_cuda and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    device = torch.device("cuda" if use_cuda else "cpu")
    torch.manual_seed(7)
    B, C, D, H, W = 3, 32, 17, 64, 64

    feat = torch.randn(B, C, D, H, W, device=device, requires_grad=True)
    pool = SurfaceLockAttnZPool(channels=C, return_depth_map=True).to(device)
    pool_no_depth = SurfaceLockAttnZPool(channels=C, return_depth_map=False).to(device)
    lse = LogSumExpZPool(channels=C).to(device)
    head = nn.Conv2d(C, 1, kernel_size=1).to(device)
    crit = AMbLSHardNegLoss(eps_pos=0.05, eps_neg=0.0, m_neg=2.0, lam_hn=0.5, m_cap=5.0, lam_cap=0.05)

    targets = torch.zeros(B, 1, H, W, device=device)
    targets[0, :, 16:40, 16:40] = 1.0  # batch 1 & 2 are 100% blank!
    hn_mask = torch.zeros_like(targets)
    hn_mask[1:] = 1.0
    halo_mask = torch.zeros_like(targets)
    halo_mask[0, :, 14:42, 14:42] = 1.0
    halo_mask[0, :, 16:40, 16:40] = 0.0

    if use_cuda:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pooled, z_hat = pool(feat)
            pooled2 = pool_no_depth(feat.detach())
            lse_out = lse(feat.detach())
            logits = head(pooled)
        loss = crit(
            logits.float(),
            targets,
            hard_neg_mask=hn_mask,
            boundary_halo_mask=halo_mask,
        )
    else:
        pooled, z_hat = pool(feat)
        pooled2 = pool_no_depth(feat.detach())
        lse_out = lse(feat.detach())
        logits = head(pooled)
        loss = crit(
            logits,
            targets,
            hard_neg_mask=hn_mask,
            boundary_halo_mask=halo_mask,
        )

    assert pooled.shape == (B, C, H, W)
    assert pooled2.shape == (B, C, H, W)
    assert z_hat.shape == (B, 1, H, W)
    assert lse_out.shape == (B, C, H, W)
    assert torch.isfinite(pooled).all()
    assert torch.isfinite(z_hat).all()
    assert torch.isfinite(loss)

    loss.backward()
    assert feat.grad is not None and torch.isfinite(feat.grad).all()
    assert feat.grad.norm().item() > 0.0
    for name, p in pool.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
        assert p.grad.norm().item() > 0.0, f"Zero gradient on {name}"
