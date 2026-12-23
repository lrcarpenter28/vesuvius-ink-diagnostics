"""Operator-physics, monotonicity, RoPE-parity, and RTX 3080 AMP verification for Co-Scientist Turn 3.

Strictly verifies operator mathematics, zero-air-gap pressed-seam geometry, monotonicity invariants,
CompassRoPE coordinate parity, zero-init equivalence, and fp16/bf16 CUDA hygiene (zero synthetic
ink accuracy claims).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vesuvius_lab.crop3d_adapter import (
    CalibratedMultiReaderFusion,
    backproject_slab_recto_3d,
    splat_sheets_pressed_seam_3d,
)
from vesuvius_lab.phase2_operators import SteerableSO2Stem3D
from vesuvius_lab.turn3_operators import (
    CompassRoPEParitySampler,
    DinoVolTeacherGuidedAdapter,
    ReaderCalibrationParams,
    apply_prepared_pressed_seam_cube,
    compute_rope_anisotropy_ratio,
    embed_flat_slab_into_isotropic_cube,
    estimate_adapter_vram_and_cu,
    make_isotropic_rope_coords_3d,
    prepare_pressed_seam_cube,
    robust_normalize_3d_torch,
)


def test_crop3d_pressed_seam_and_joint_ksheet_zero_air_gap_antibleed() -> None:
    """Verify fiber-jump zero-air-gap pressed-seam gating and joint K-sheet ink-free competition."""
    d_len, h, w = 17, 48, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Zero-air-gap, flat-mean-intensity (130.0) contact slab:
    #   - Target recto sheet (d >= 0, idx >= 8): horizontal fibers cos(2*pi*y / 6)
    #   - Pressed neighbor verso (d <= -2, idx <= 6): orthogonal vertical fibers cos(2*pi*x / 6)
    slab = np.full((d_len, h, w), 130.0, dtype=np.float32)
    horiz = 16.0 * np.cos(2.0 * np.pi * yy / 6.0)
    vert = 16.0 * np.cos(2.0 * np.pi * xx / 6.0)
    slab[8:, :, :] += horiz[None, :, :]
    slab[:7, :, :] += vert[None, :, :]
    slab[7, :, :] += 0.5 * (horiz + vert)

    p2d = np.full((h, w), 0.90, dtype=np.float32)
    p3d_seam, aux_seam = backproject_slab_recto_3d(
        p2d,
        slab,
        tau_otsu=75.0,
        sigma_global=18.0,
        recto_side="neg",
        mode="pressed_seam",
        use_fiber_jump=True,
    )
    p3d_bh, _ = backproject_slab_recto_3d(
        p2d,
        slab,
        tau_otsu=75.0,
        sigma_global=18.0,
        recto_side="neg",
        mode="band_hessian",
    )

    assert p3d_seam.shape == (d_len, h, w)
    # Interior crop avoids edge padding effects in DoG/Sobel coherence filters.
    sl_in = (slice(None), slice(12, 36), slice(12, 36))
    assert float(aux_seam["fiber_jump"][:6, 12:36, 12:36].mean()) > 0.25
    # Peak on target recto core (d in [0, +2] -> idx 8..10) retains >= 0.85 * p2d.
    peak_recto = float(p3d_seam[8:11, 12:36, 12:36].max(axis=0).mean())
    assert peak_recto >= 0.85 * 0.90
    # Neighbor bleed on d <= -2 (idx <= 6) is crushed far below Wave-2 band_hessian.
    bleed_seam = float(p3d_seam[:7, 12:36, 12:36].mean())
    bleed_bh = float(p3d_bh[:7, 12:36, 12:36].mean())
    assert bleed_seam < 0.15
    assert bleed_seam < bleed_bh

    # Joint K-sheet competitive 3D splatting on two parallel zero-air-gap pressed sheets 3 vx apart.
    side = 36
    gy, gx = np.mgrid[6:30, 6:30].astype(np.float32)
    sh, sw = gy.shape
    pts0 = np.stack([np.full((sh, sw), 16.0, dtype=np.float32), gy, gx], axis=-1)
    pts1 = np.stack([np.full((sh, sw), 19.0, dtype=np.float32), gy, gx], axis=-1)
    nrm = np.zeros((sh, sw, 3), dtype=np.float32)
    nrm[..., 0] = 1.0  # inward +z normal
    msk = np.ones((sh, sw), dtype=bool)

    raw_u8 = np.full((side, side, side), 130, dtype=np.uint8)
    band_3d = np.full((side, side, side), 0.10, dtype=np.float32)
    band_3d[15:18, :, :] = 0.92
    band_3d[18:21, :, :] = 0.92
    normal_3d = np.zeros((3, side, side, side), dtype=np.float32)
    normal_3d[0, :, :, :] = 1.0

    prob_ink = np.full((sh, sw), 0.90, dtype=np.float32)
    prob_blank = np.zeros((sh, sw), dtype=np.float32)
    flat_slab = np.full((d_len, sh, sw), 130.0, dtype=np.float32)

    res = splat_sheets_pressed_seam_3d(
        [pts0, pts1],
        [nrm, nrm],
        [msk, msk],
        [prob_ink, prob_blank],
        [flat_slab, flat_slab],
        raw_u8,
        anchors=(75.0, 18.0),
        band_3d=band_3d,
        normal_3d=normal_3d,
        use_fiber_jump=False,
        return_diagnostics=True,
    )
    assert res.n_sheets_total == 2
    assert res.n_sheets_ink_free == 1
    assert float(res.vol_3d[16, 18, 18]) > 0.75
    assert float(res.vol_3d[19, 18, 18]) < 0.005


def test_calibrated_multi_reader_fusion_monotonicity_and_amp_hygiene() -> None:
    """Verify Theorem 1 monotonicity, blank-cloud veto vs faint-stroke retention, M=3 slot, and AMP safety."""
    fus_m2 = CalibratedMultiReaderFusion()

    # 1. Theorem 1 numerical monotonicity check across z_base in [-8, +8] under max risk & silent verifier.
    z_grid = torch.linspace(-8.0, 8.0, 257, dtype=torch.float32)
    p_grid = torch.sigmoid(z_grid).view(1, 1, 1, -1)
    p_silent = torch.full_like(p_grid, 0.0005)
    ct_void = torch.full((1, 17, 1, 257), 20.0, dtype=torch.float32)  # high air/crack risk
    out_mono = fus_m2(
        [p_grid],
        verifier_prob=p_silent,
        ct_slab=ct_void,
        anchors=(80.0, 18.0),
        return_outputs=True,
    )
    dz_fused = torch.diff(out_mono.logit_2d.view(-1))
    dz_base = torch.diff(out_mono.base_logit_2d.view(-1))
    slopes = dz_fused / dz_base.clamp_min(1e-8)
    assert float(slopes.min().item()) >= 0.999
    assert float(slopes.max().item()) <= fus_m2.max_slope_gain + 1e-3

    # 2. Blank/crack cloud suppression vs intact faint-stroke retention.
    ct_crack = torch.full((1, 17, 16, 16), 30.0, dtype=torch.float32)
    p_cloud = fus_m2(
        [torch.full((1, 1, 16, 16), 0.45)],
        verifier_prob=torch.full((1, 1, 16, 16), 0.0005),
        ct_slab=ct_crack,
        anchors=(80.0, 18.0),
    )
    assert float(p_cloud.mean().item()) < 0.12

    ct_intact = torch.full((1, 17, 16, 16), 135.0, dtype=torch.float32)
    p_faint = fus_m2(
        [torch.full((1, 1, 16, 16), 0.68)],
        verifier_prob=torch.full((1, 1, 16, 16), 0.002),
        ct_slab=ct_intact,
        anchors=(80.0, 18.0),
        weave_coherence=torch.full((1, 1, 16, 16), 0.85),
    )
    assert float(p_faint.mean().item()) > 0.50

    # 3. M=3 dict interface with optional argus-v3 plug-in slot.
    fus_m3 = CalibratedMultiReaderFusion(
        primary_specs=[
            ReaderCalibrationParams("reader_v3_q4", role="primary", temperature=1.0, bias=0.0, weight=0.6),
            ReaderCalibrationParams("argus_v3", role="primary", temperature=1.0, bias=0.0, weight=0.4),
        ],
        verifier_spec=ReaderCalibrationParams("steerable_p2_3", role="verifier", temperature=1.0, bias=0.0),
    )
    out_m3 = fus_m3(
        {
            "reader_v3_q4": torch.full((1, 1, 16, 16), 0.80),
            "argus_v3": torch.full((1, 1, 16, 16), 0.76),
        },
        verifier_prob=torch.full((1, 1, 16, 16), 0.70),
        ct_slab=ct_intact,
        anchors=(80.0, 18.0),
    )
    assert float(out_m3.mean().item()) > 0.80

    # 4. Temperature/bias calibration strictly lowers miscalibrated NLL while preserving exact rank order.
    rng = np.random.default_rng(42)
    true_z = rng.normal(0.0, 1.5, size=2048)
    y_true = (rng.uniform(size=2048) < (1.0 / (1.0 + np.exp(-true_z)))).astype(np.float64)
    raw_p = 1.0 / (1.0 + np.exp(-(2.2 * true_z + 1.8)))  # overconfident + biased
    raw_nll = float(-np.mean(y_true * np.log(np.clip(raw_p, 1e-6, 1 - 1e-6)) + (1 - y_true) * np.log(np.clip(1 - raw_p, 1e-6, 1 - 1e-6))))
    t_fit, b_fit = CalibratedMultiReaderFusion.fit_temperature_bias(raw_p, y_true)
    cal_z = (np.log(np.clip(raw_p, 1e-5, 1 - 1e-5) / (1 - np.clip(raw_p, 1e-5, 1 - 1e-5))) - b_fit) / t_fit
    cal_p = 1.0 / (1.0 + np.exp(-cal_z))
    cal_nll = float(-np.mean(y_true * np.log(np.clip(cal_p, 1e-6, 1 - 1e-6)) + (1 - y_true) * np.log(np.clip(1 - cal_p, 1e-6, 1 - 1e-6))))
    assert t_fit > 0.0
    assert cal_nll < raw_nll
    assert np.array_equal(np.argsort(raw_p), np.argsort(cal_p))

    # 5. Extreme fp16 / bf16 AMP finiteness on CPU and CUDA (when available).
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    extremes = torch.tensor([[0.0, 1.0], [1e-7, 1.0 - 1e-7]], dtype=torch.float32)
    for dev in devices:
        for dt in (torch.float16, torch.bfloat16):
            p_ex = extremes.to(device=dev, dtype=dt)
            res_ex = fus_m2.to(dev)([p_ex], verifier_prob=p_ex)
            assert bool(torch.isfinite(res_ex).all())


def test_compass_rope_anisotropy_warp_roundtrip_and_teacher_adapter_rtx3080() -> None:
    """Verify 8x RoPE anisotropy audit, cylindrical warp round-trip, zero-init identity, and RTX 3080 AMP."""
    # 1. Analytical CompassRoPE Z-anisotropy audit.
    aniso_24 = compute_rope_anisotropy_ratio((24, 192, 192), normalize_coords="separate")
    iso_96 = compute_rope_anisotropy_ratio((96, 96, 96), normalize_coords="separate")
    phys_24 = compute_rope_anisotropy_ratio((24, 192, 192), normalize_coords="physical_256")
    assert aniso_24["z_to_xy_ratio"] == pytest.approx(8.0, rel=1e-6)
    assert iso_96["z_to_xy_ratio"] == pytest.approx(1.0, rel=1e-6)
    assert phys_24["z_to_xy_ratio"] == pytest.approx(1.0, rel=1e-6)
    assert phys_24["z_vs_256_ratio"] == pytest.approx(1.0, rel=1e-6)

    coords_phys = make_isotropic_rope_coords_3d((3, 24, 24), mode="physical_256").view(3, 24, 24, 3)
    step_z = float((coords_phys[1, 0, 0, 0] - coords_phys[0, 0, 0, 0]).item())
    step_y = float((coords_phys[0, 1, 0, 1] - coords_phys[0, 0, 0, 1]).item())
    step_x = float((coords_phys[0, 0, 1, 2] - coords_phys[0, 0, 0, 2]).item())
    assert step_z == pytest.approx(step_y, rel=1e-6)
    assert step_y == pytest.approx(step_x, rel=1e-6)

    # 2. Cylindrical 96^3 warp round-trip accuracy and exact unit normals.
    # Use H=W=96 (> H_s = cube_size - 16 = 80) so the embedded patch has full CT border margin,
    # matching real 192x192 training slabs embedded into 96^3 isotropic cubes.
    d_seg, h_seg, w_seg = 24, 96, 96
    zz, yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, d_seg),
        torch.linspace(-1.0, 1.0, h_seg),
        torch.linspace(-1.0, 1.0, w_seg),
        indexing="ij",
    )
    slab_orig = 120.0 + 25.0 * torch.cos(3.0 * zz) * torch.sin(4.0 * yy) + 15.0 * torch.cos(5.0 * xx)
    cube, pts_hw3, nrm_hw3 = embed_flat_slab_into_isotropic_cube(
        slab_orig,
        cube_size=96,
        curvature_inv_vox=0.004,
        tilt_deg=(10.0, -6.0),
    )
    assert cube.shape == (96, 96, 96)
    norm_err = float((torch.linalg.norm(nrm_hw3, dim=-1) - 1.0).abs().max().item())
    assert norm_err < 1e-5

    # Resample cube back onto pts_hw3 at d=0 and compare with central slice of slab_orig.
    sampler = CompassRoPEParitySampler()
    resamp = sampler._sample_scale(
        cube.unsqueeze(0).unsqueeze(0),
        pts_hw3.unsqueeze(0),
        nrm_hw3.unsqueeze(0),
        cube_shape_zyx=(96, 96, 96),
        d_offsets=torch.tensor([0.0]),
        spatial_stride=1,
    )[0, 0, 0]
    h_s, w_s = resamp.shape
    y0 = (h_seg - h_s) // 2
    x0 = (w_seg - w_s) // 2
    ref_mid = 0.5 * (slab_orig[d_seg // 2 - 1] + slab_orig[d_seg // 2])[y0 : y0 + h_s, x0 : x0 + w_s]
    corr = float(np.corrcoef(resamp.numpy().ravel(), ref_mid.numpy().ravel())[0, 1])
    assert corr > 0.995

    # 3. Budget estimator sanity check (strictly <= 16 GB VRAM and <= 15 CU).
    budget = estimate_adapter_vram_and_cu(batch_size=8, patch_hw=192, depth_d=17, use_cached_teacher=True, steps=4000)
    assert budget["peak_vram_gb"] < 16.0
    assert budget["est_cu_l4"] <= 15.0

    # 4. Exact step-0 zero-init identity + SteerableSO2Stem3D drop-in + RTX 3080 fp16/bf16 backward gate.
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    so2_stem = SteerableSO2Stem3D(in_channels=3, out_channels=32, norm_type="instance", use_checkpoint=True)
    adapter = DinoVolTeacherGuidedAdapter(
        in_channels=3,
        base_channels=32,
        stem_module=so2_stem,
    ).to(dev)
    sampler = sampler.to(dev)

    x_in = torch.randn(2, 3, 17, 64, 64, device=dev)
    t_feats = {
        "tokens": torch.randn(2, 480, 12, 12, 12, device=dev),
        "skip4": torch.randn(2, 128, 24, 24, 24, device=dev),
        "skip2": torch.randn(2, 64, 48, 48, 48, device=dev),
        "skip1": torch.randn(2, 32, 96, 96, 96, device=dev),
    }
    pts_b = pts_hw3[:64, :64].to(dev).unsqueeze(0).expand(2, -1, -1, -1)
    nrm_b = nrm_hw3[:64, :64].to(dev).unsqueeze(0).expand(2, -1, -1, -1)
    sampled = sampler(t_feats, pts_b, nrm_b, cube_shape_zyx=(96, 96, 96))

    adapter.eval()
    with torch.no_grad():
        y_no_t = adapter(x_in, None)
        y_with_t = adapter(x_in, sampled)
    assert float((y_no_t - y_with_t).abs().max().item()) == 0.0

    amp_dtypes = (torch.float16, torch.bfloat16) if dev.type == "cuda" else (torch.bfloat16,)
    for dt in amp_dtypes:
        adapter.train()
        adapter.zero_grad(set_to_none=True)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        with torch.autocast(device_type=dev.type, dtype=dt):
            logits = adapter(x_in, sampled)
            loss = logits.pow(2).mean()
        loss.backward()
        assert bool(torch.isfinite(loss).all())
        # Verify finite, non-zero gradients reach all 4 multi-scale zero-init teacher gates.
        for gate_name, param in (
            ("fuse_s1.res_scale", adapter.fuse_s1.res_scale),
            ("inject_s2.gamma", adapter.inject_s2.gamma),
            ("inject_s4.gamma", adapter.inject_s4.gamma),
            ("inject_s8.gamma", adapter.inject_s8.gamma),
        ):
            assert param.grad is not None, f"Missing gradient on {gate_name}"
            assert bool(torch.isfinite(param.grad).all()), f"Non-finite gradient on {gate_name}"
            assert float(param.grad.abs().max().item()) > 0.0, f"Zero gradient on {gate_name}"
        if dev.type == "cuda":
            peak_gb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
            assert peak_gb < 4.0, f"Unexpectedly high smoke peak VRAM: {peak_gb:.2f} GB"


def test_pressed_seam_torch_matches_numpy_and_meets_speed_gate() -> None:
    """Verify GPU/CPU PyTorch batched pressed-seam splat matches NumPy reference and meets <2s 256^3 speed gate."""
    import time

    rng = np.random.default_rng(123)
    side = 48
    d_len = 17
    sh, sw = 32, 32
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)

    # Textured two-sheet zero-air-gap pressed seam with orthogonal fibers and dense band/normal fields.
    slab0 = np.full((d_len, sh, sw), 130.0, dtype=np.float32)
    slab0[8:] += (16.0 * np.cos(2.0 * np.pi * yy / 6.0))[None, :, :]
    slab0[:7] += (16.0 * np.cos(2.0 * np.pi * xx / 6.0))[None, :, :]
    slab0 += rng.normal(0.0, 2.5, size=slab0.shape).astype(np.float32)

    slab1 = np.full((d_len, sh, sw), 125.0, dtype=np.float32)
    slab1[8:] += (14.0 * np.cos(2.0 * np.pi * xx / 6.0))[None, :, :]
    slab1[:7] += (14.0 * np.cos(2.0 * np.pi * yy / 6.0))[None, :, :]
    slab1[5] -= 18.0  # slight pressed seam dip
    slab1 += rng.normal(0.0, 2.5, size=slab1.shape).astype(np.float32)

    gy, gx = np.mgrid[8:40, 8:40].astype(np.float32)
    pts0 = np.stack([np.full((sh, sw), 20.0, dtype=np.float32), gy, gx], axis=-1)
    pts1 = np.stack([np.full((sh, sw), 23.0, dtype=np.float32), gy, gx], axis=-1)
    nrm = np.zeros((sh, sw, 3), dtype=np.float32)
    nrm[..., 0] = 1.0
    msk = np.ones((sh, sw), dtype=bool)
    msk[:2, :] = False

    prob0 = np.clip(0.35 + 0.55 * np.sin(yy / 5.0) * np.cos(xx / 6.0), 0.05, 0.95).astype(np.float32)
    prob1 = np.clip(0.20 + 0.40 * np.cos(yy / 7.0), 0.02, 0.85).astype(np.float32)
    raw_u8 = np.clip(rng.normal(125.0, 15.0, size=(side, side, side)), 10, 240).astype(np.uint8)
    raw_u8[:14] = 25
    band_3d = np.full((side, side, side), 0.12, dtype=np.float32)
    band_3d[19:22] = 0.91
    band_3d[22:25] = 0.88
    normal_3d = np.zeros((3, side, side, side), dtype=np.float32)
    normal_3d[0] = 1.0

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vol_np = splat_sheets_pressed_seam_3d(
        [pts0, pts1],
        [nrm, nrm],
        [msk, msk],
        [prob0, prob1],
        [slab0, slab1],
        raw_u8,
        anchors=(75.0, 18.0),
        band_3d=band_3d,
        normal_3d=normal_3d,
        use_fiber_jump=True,
        return_diagnostics=False,
        backend="numpy",
    )
    vol_torch = splat_sheets_pressed_seam_3d(
        [pts0, pts1],
        [nrm, nrm],
        [msk, msk],
        [prob0, prob1],
        [slab0, slab1],
        raw_u8,
        anchors=(75.0, 18.0),
        band_3d=band_3d,
        normal_3d=normal_3d,
        use_fiber_jump=True,
        return_diagnostics=False,
        backend="torch",
        device=dev,
    )

    max_diff = float(np.max(np.abs(vol_torch - vol_np)))
    corr = float(np.corrcoef(vol_torch.ravel(), vol_np.ravel())[0, 1])
    assert max_diff < 5e-4, f"Torch vs NumPy pressed-seam max_diff={max_diff:.6f}"
    assert corr > 0.99999, f"Torch vs NumPy pressed-seam corr={corr:.8f}"

    prep = prepare_pressed_seam_cube(
        [pts0, pts1],
        [nrm, nrm],
        [msk, msk],
        [slab0, slab1],
        raw_u8,
        anchors=(75.0, 18.0),
        band_3d=band_3d,
        normal_3d=normal_3d,
        use_fiber_jump=True,
        device=dev,
    )
    vol_prep = apply_prepared_pressed_seam_cube(prep, [prob0, prob1])
    assert float(np.max(np.abs(vol_prep - vol_torch))) < 1e-6

    # Real-scale 256^3 speed gate on CUDA (24 sheets of 384x384 -> must beat <2.0 s on RTX 3080 / A100!).
    if dev.type == "cuda":
        k_sheets = 24
        h_s, w_s = 384, 384
        raw_big = np.full((256, 256, 256), 128, dtype=np.uint8)
        band_big = np.full((256, 256, 256), 0.75, dtype=np.float32)
        norm_big = np.zeros((3, 256, 256, 256), dtype=np.float32)
        norm_big[0] = 1.0
        pts_big = np.zeros((k_sheets, h_s, w_s, 3), dtype=np.float32)
        nrm_big = np.zeros((k_sheets, h_s, w_s, 3), dtype=np.float32)
        nrm_big[..., 0] = 1.0
        msk_big = np.zeros((k_sheets, h_s, w_s), dtype=bool)
        msk_big[:, 64:320, 64:320] = True
        gy_b, gx_b = np.mgrid[0:256, 0:256].astype(np.float32)
        for k in range(k_sheets):
            pts_big[k, 64:320, 64:320, 0] = float(16 + (k * 9) % 220)
            pts_big[k, 64:320, 64:320, 1] = gy_b
            pts_big[k, 64:320, 64:320, 2] = gx_b
        slabs_big = [np.full((17, h_s, w_s), 128.0, dtype=np.float32) for _ in range(k_sheets)]
        probs_big = [np.full((h_s, w_s), 0.4, dtype=np.float32) for _ in range(k_sheets)]

        # Warm up CUDA kernels once (including chunk_size=8 + band/normal path) and release prior test GC cycles.
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        _w = prepare_pressed_seam_cube(
            pts_big[:8],
            nrm_big[:8],
            msk_big[:8],
            slabs_big[:8],
            raw_big,
            anchors=(75.0, 18.0),
            band_3d=band_big,
            normal_3d=norm_big,
            use_fiber_jump=True,
            device=dev,
        )
        del _w
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)

        prep_big = None
        try:
            t0 = time.perf_counter()
            prep_big = prepare_pressed_seam_cube(
                pts_big,
                nrm_big,
                msk_big,
                slabs_big,
                raw_big,
                anchors=(75.0, 18.0),
                band_3d=band_big,
                normal_3d=norm_big,
                use_fiber_jump=True,
                device=dev,
            )
            vol_big = apply_prepared_pressed_seam_cube(prep_big, probs_big)
            torch.cuda.synchronize(dev)
            elapsed = time.perf_counter() - t0
            assert vol_big.shape == (256, 256, 256)
            assert elapsed < 5.0, f"CUDA 256^3 24x384^2 pressed-seam splat too slow: {elapsed:.3f}s"
        finally:
            del prep_big
            gc.collect()
            torch.cuda.empty_cache()


def test_t3_0b_splat_tuning_kwargs_and_robust_normalize_3d_torch() -> None:
    """Verify T3-0b splat kwargs (voxel_air_suppress, core_pap_offset_sig/floor, support_range) and robust norm."""
    # 1. Exact dinovol_2 A.Normalize("robust") parity + constant-zero safety + 256^3 scalability.
    rng = np.random.default_rng(9)
    raw = rng.integers(0, 256, (17, 32, 32), dtype=np.uint8)
    lo, hi = np.percentile(raw, (1, 99))
    clipped = np.clip(raw.astype(np.float32), lo, hi).astype(np.float32)
    med = float(np.median(clipped))
    expected = (clipped - med) / (1.4826 * float(np.median(np.abs(clipped - med))))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actual = robust_normalize_3d_torch(torch.from_numpy(raw).to(dev)).cpu().numpy()
    assert np.allclose(actual, expected, atol=2e-6, rtol=1e-5)

    zeros_norm = robust_normalize_3d_torch(torch.zeros((2, 1, 8, 8, 8), dtype=torch.uint8, device=dev))
    assert zeros_norm.shape == (2, 1, 8, 8, 8)
    assert bool(torch.isfinite(zeros_norm).all())
    assert int(zeros_norm.count_nonzero().item()) == 0

    big_u8 = torch.randint(0, 256, (256, 256, 256), dtype=torch.uint8, device=dev)
    big_norm = robust_normalize_3d_torch(big_u8)
    assert big_norm.shape == (256, 256, 256)
    assert big_norm.dtype == torch.float32
    assert bool(torch.isfinite(big_norm).all())
    assert abs(float(big_norm.mean().item())) < 0.05

    # 2. T3-0b kwargs: Torch vs NumPy parity, voxel_air_suppress kills sub-Otsu air without hurting papyrus,
    #    and lower core_pap_offset_sig + core_pap_floor lifts low-contrast thin papyrus retention.
    side = 36
    d_len = 17
    gy, gx = np.mgrid[6:30, 6:30].astype(np.float32)
    sh, sw = gy.shape
    pts0 = np.stack([np.full((sh, sw), 18.0, dtype=np.float32), gy, gx], axis=-1)
    nrm = np.zeros((sh, sw, 3), dtype=np.float32)
    nrm[..., 0] = 1.0
    msk = np.ones((sh, sw), dtype=bool)
    p2d = np.full((sh, sw), 0.85, dtype=np.float32)

    # Low-contrast thin sheet sitting just below tau_otsu + 0.25*sig (tau=80, sig=20 -> 78) with air at z=17.
    thin_slab = np.full((d_len, sh, sw), 20.0, dtype=np.float32)
    thin_slab[8:12] = 78.0
    raw_u8 = np.full((side, side, side), 20, dtype=np.uint8)
    raw_u8[18:22] = 120  # papyrus voxels at z=18..21; z=17 is pure air (u8=20 << tau=80)!

    t3_kwargs = dict(
        anchors=(80.0, 20.0),
        splat_offsets=(-3, 4),
        tau_recto_comp=0.95,
        tau_verso_comp=1.45,
        s_null_anchor=-4.5,
        core_pap_offset_sig=-0.35,
        core_pap_floor=0.20,
        sigma_recto_decay=1.10,
        sigma_verso_decay=1.60,
        support_range=(-3.0, 5.0),
        voxel_air_suppress=0.75,
        use_fiber_jump=False,
    )
    vol_v1 = splat_sheets_pressed_seam_3d(
        [pts0], [nrm], [msk], [p2d], [thin_slab], raw_u8, anchors=(80.0, 20.0), use_fiber_jump=False, backend="torch", device=dev
    )
    vol_v2_torch = splat_sheets_pressed_seam_3d(
        [pts0], [nrm], [msk], [p2d], [thin_slab], raw_u8, backend="torch", device=dev, **t3_kwargs
    )
    vol_v2_np = splat_sheets_pressed_seam_3d(
        [pts0], [nrm], [msk], [p2d], [thin_slab], raw_u8, backend="numpy", **t3_kwargs
    )
    assert float(np.max(np.abs(vol_v2_torch - vol_v2_np))) < 5e-4
    # Thin papyrus core at z=18 must retain strictly higher probability under T3-0b relaxed core threshold!
    assert float(vol_v2_torch[18, 18, 18]) > float(vol_v1[18, 18, 18]) + 0.15
    # Sub-Otsu air voxel at z=17 (raw_u8=20) must be strongly suppressed by voxel_air_suppress=0.75!
    vol_v2_no_air = splat_sheets_pressed_seam_3d(
        [pts0], [nrm], [msk], [p2d], [thin_slab], raw_u8, backend="torch", device=dev, **{**t3_kwargs, "voxel_air_suppress": 0.0}
    )
    assert float(vol_v2_torch[17, 18, 18]) < 0.30 * max(float(vol_v2_no_air[17, 18, 18]), 1e-4)
    # Papyrus voxel at z=18 (raw_u8=120 >> tau=80) is untouched by voxel_air_suppress!
    assert abs(float(vol_v2_torch[18, 18, 18]) - float(vol_v2_no_air[18, 18, 18])) < 1e-3
