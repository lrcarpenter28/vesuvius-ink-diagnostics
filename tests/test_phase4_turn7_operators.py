"""Unit tests verifying vendored Round-7 operators and all 4 surgical fixes."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest
import torch

from vesuvius_lab.turn7_operators import (
    CTPhysicsHardNegativeMiner,
    DirectVoxelInkStudent3D,
    HardNegativeDinoVolAdapterT33,
    HardNegativePhysicsInkLoss,
    NormalRayNonGenerativeCalibrator1D,
    _build_multiwrap_t7b_phantom,
    fuse_rank_preserving_epistemic_3reader,
    score_multilamina_normal_stack_ink,
)
from vesuvius_lab.wave3_pipeline import load_any_dinovol_adapter


def test_h7d2_exact_zero_lateral_grad_and_fast_cuda() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mod = NormalRayNonGenerativeCalibrator1D(n_readers=3, ray_depth=17, hidden_dim=32).to(dev)
    n_params = sum(p.numel() for p in mod.parameters() if p.requires_grad)
    assert n_params < 4000

    mod.eval()
    h, w = 15, 15
    z0, s0 = h // 2, w // 2
    p = (torch.rand((1, 3, h, w), device=dev) * 0.7 + 0.15).requires_grad_(True)
    ct = torch.randn((1, 17, h, w), device=dev, requires_grad=True)
    gm = (torch.rand((1, 2, h, w), device=dev) + 0.5).requires_grad_(True)
    out = mod(p, ct, gm)
    out[0, 0, z0, s0].backward()

    nbr = torch.ones((h, w), dtype=torch.bool, device=dev)
    nbr[z0, s0] = False
    assert float(p.grad[0, :, nbr].abs().max().item()) == 0.0
    assert float(ct.grad[0, :, nbr].abs().max().item()) == 0.0
    assert float(gm.grad[0, :, nbr].abs().max().item()) == 0.0
    assert float(p.grad[0, :, z0, s0].abs().sum().item()) > 0.0

    if dev.type == "cuda":
        mod_fp16 = mod.eval().to(torch.float16)
        rp = torch.rand((40, 3, 256, 256), device=dev, dtype=torch.float16)
        cr = torch.randn((40, 17, 256, 256), device=dev, dtype=torch.float16)
        gms = torch.rand((40, 2, 256, 256), device=dev, dtype=torch.float16)
        with torch.inference_mode():
            for _ in range(2):
                _ = mod_fp16(rp, cr, gms)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            y = mod_fp16(rp, cr, gms)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
        assert torch.isfinite(y).all()
        assert dt_ms <= 20.0, f"H7D-2 CUDA latency too high: {dt_ms:.2f} ms"


def test_h7b4_hybrid_multiwrap_separation() -> None:
    ph_pos = _build_multiwrap_t7b_phantom("true_ink_multiwrap", ink_amp=0.75, seed=7)
    ph_blis = _build_multiwrap_t7b_phantom("D6_blister_dome", ink_amp=0.75, seed=8)
    ph_fold = _build_multiwrap_t7b_phantom("D7_fold_phase_halo", ink_amp=0.75, seed=9)
    ph_blk = _build_multiwrap_t7b_phantom("D5_blank_noise", ink_amp=0.75, seed=10)

    def _run(ph: dict) -> float:
        r = score_multilamina_normal_stack_ink(
            ph["p_stack"],
            ph["ct_stack"],
            nu_offsets_vx=ph["nu_offsets_vx"],
            delta_nu_inner_vx=ph["delta_nu_inner_vx"],
            delta_nu_outer_vx=ph["delta_nu_outer_vx"],
            sheet_curvature_inv_mm=ph["sheet_curvature_inv_mm"],
            voxel_um=ph["voxel_um"],
            splat_fwhm_um=68.0,
            method="H7B-4",
        )
        assert r.lateral_stationarity_score == 1.0
        return r.h5b4_score

    s_pos = _run(ph_pos)
    s_blis = _run(ph_blis)
    s_fold = _run(ph_fold)
    s_blk = _run(ph_blk)
    assert s_pos > 0.15
    assert s_blis < 0.01
    assert s_fold < 0.02
    assert s_blk == 0.0


def test_h7d1_compassrope_pyramid_and_loader_roundtrip(tmp_path: Path) -> None:
    mod = HardNegativeDinoVolAdapterT33(
        dino_channels=384,
        ct_depth=17,
        base_channels=64,
        in_channels=3,
        s8_channels=480,
        teacher_scale_drop_p=0.10,
    )
    x_phys = torch.randn((2, 3, 17, 64, 64))
    pyr = {
        "s1_3d": torch.randn((2, 32, 17, 64, 64)),
        "s2_2d": torch.randn((2, 320, 32, 32)),
        "s4_2d": torch.randn((2, 384, 16, 16)),
        "s8_2d": torch.randn((2, 480, 8, 8)),
    }
    logits_tr, aux = mod(x_phys, pyr, return_aux=True)
    assert logits_tr.shape == (2, 1, 64, 64)
    assert aux.shape == (2, 3, 16, 16)
    assert torch.isfinite(logits_tr).all()

    mod.eval()
    with torch.no_grad():
        logits_ref = mod(x_phys, pyr)

    ckpt_p = tmp_path / "t3_3_test.pth"
    torch.save(
        {
            "arch": "HardNegativeDinoVolAdapterT33",
            "dino_channels": 384,
            "s8_channels": 480,
            "ct_depth": 17,
            "base_channels": 64,
            "in_channels": 3,
            "ls_floor": [0.025, 0.925],
            "model_state_dict": mod.state_dict(),
        },
        ckpt_p,
    )
    loaded, meta = load_any_dinovol_adapter(ckpt_p, "cpu")
    assert meta["ls_floor"] == [0.025, 0.925]
    with torch.no_grad():
        logits2 = loaded(x_phys, pyr)
    assert torch.allclose(logits_ref, logits2, atol=1e-5)


def test_h7d3_compassrope_pyramid_and_chunked_inference() -> None:
    mod = DirectVoxelInkStudent3D.from_compassrope_pyramid(in_channels=1).eval()
    ct_128 = torch.randn((1, 1, 128, 128, 128))
    pyr = {
        "tokens": torch.randn((1, 480, 16, 16, 16)),
        "skip4": torch.randn((1, 128, 32, 32, 32)),
    }
    with torch.no_grad():
        y_direct = mod.forward_from_pyramid(ct_128, pyr)
        y_chunk = mod.forward_chunked_256(ct_128, pyr, chunk_size=64, overlap=16)
    assert y_direct.shape == (1, 1, 128, 128, 128)
    assert y_chunk.shape == (1, 1, 128, 128, 128)
    assert torch.isfinite(y_direct).all() and torch.isfinite(y_chunk).all()


def test_h7c3_t33_custom_ls_floors_and_physics_loss() -> None:
    # Verify T3-3's (0.025, 0.925) asymmetric floor integrates cleanly into H7C-3
    p_rv3 = torch.full((1, 32, 32), 0.99)
    p_t32 = torch.full((1, 32, 32), 0.13)
    p_t33 = torch.full((1, 32, 32), 0.02)
    res = fuse_rank_preserving_epistemic_3reader(
        [p_rv3, p_t32, p_t33],
        ls_floors=((0.25, 0.50), (0.125, 0.75), (0.025, 0.925)),
        method="H7C-3",
    )
    assert float(res.consensus_prob.max().item()) < 0.08

    crit = HardNegativePhysicsInkLoss()
    ct_stack = torch.rand((2, 1, 17, 32, 32))
    logits = torch.randn((2, 1, 32, 32), requires_grad=True)
    y = (torch.rand((2, 1, 32, 32)) > 0.7).float()
    loss, diag = crit(logits, y, ct_stack=ct_stack)
    loss.backward()
    assert torch.isfinite(loss) and diag["loss_total"] > 0.0
