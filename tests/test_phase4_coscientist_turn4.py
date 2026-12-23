"""0-CU Local RTX 3080 Verification & Head-to-Head Gate for Co-Scientist Turn-4 Operators."""

from __future__ import annotations

import gc
import time

import numpy as np
import torch

from vesuvius_lab.coscientist_operators import compute_scroll_anchors
from vesuvius_lab.phase2_operators import SteerableSO2Stem3D
from vesuvius_lab.splat_gate_3d import (
    apply_two_level_rank_splat_cube,
    build_tilted_multiwrap_fixture,
    prepare_two_level_rank_splat_cube,
    score_splat_volume_3d,
    splat_std_cube_np,
)
from vesuvius_lab.turn3_operators import robust_normalize_3d_torch
from vesuvius_lab.turn4_operators import (
    CalibratedMultiReaderFusionV2,
    DinoVolTeacherGuidedAdapterV2,
    DinoVolTeacherSpecV2,
    MultiWrapCurvedPacker,
    ReaderSpecV2,
    SingleKernelCubePyramidSampler,
    apply_prepared_rank_preserving_cube,
    batch_q4fft_align_torch,
    batch_q4fft_unrotate_torch,
    compute_tear_rim_suppression,
    estimate_wave3_cube_latency_and_cu,
    prepare_flat_slab_for_adapter_v2,
    prepare_rank_preserving_cube,
    robust_normalize_3d_masked_torch,
    tifxyz_robust_normalize_batch_torch,
)


def _cuda_cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def test_turn4_splat_passes_independent_tilted_porous_ls05_gate_and_vram() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        for tilt in (0.0, 48.0):
            fx = build_tilted_multiwrap_fixture(side=128, tilt_deg=tilt, gap_vx=4.5, nbr_vx=9.0, seed=42)
            pred_std = splat_std_cube_np(fx["probs_2d_clean"], fx["pts_k"], fx["nrm_k"], fx["msk_k"], fx["side"])
            m_std = score_splat_volume_3d(pred_std, fx, ref_prob_2d=fx["probs_2d_clean"][0])

            # Independent local two-level baseline
            prep_2l = prepare_two_level_rank_splat_cube(
                fx["pts_k"], fx["nrm_k"], fx["msk_k"], fx["stacks_np"], fx["raw_u8"], fx["anchors"], layers=fx["layers"], device=device
            )
            pred_2l = apply_two_level_rank_splat_cube(prep_2l, fx["probs_2d_ls05"], rescale_ls05=True)
            m_2l = score_splat_volume_3d(pred_2l, fx, ref_prob_2d=fx["probs_2d_clean"][0])

            # Co-Scientist Turn-4 H4A-4 winner (normal_step=0.5, 6-separating tilt plateau)
            prep_t4 = prepare_rank_preserving_cube(
                fx["pts_k"],
                fx["nrm_k"],
                fx["msk_k"],
                fx["stacks_np"],
                fx["raw_u8"],
                fx["anchors"],
                layers=fx["layers"],
                splat_offsets=(-3, 3),
                normal_step=0.5,
                chunk_size=4,
                device=device,
            )
            pred_t4 = apply_prepared_rank_preserving_cube(prep_t4, fx["probs_2d_ls05"], rescale_ls05=True, return_numpy=True)
            m_t4 = score_splat_volume_3d(pred_t4, fx, ref_prob_2d=fx["probs_2d_clean"][0])

            print(
                f"[T4-vs-2L tilt={tilt:4.1f}] "
                f"std: AUC={m_std['auc_3d_bandmax4']:.4f} H={m_std['hessian_sheet_energy']} | "
                f"2L: AUC={m_2l['auc_3d_bandmax4']:.4f} nbr={m_2l['elai_nbr_bleed']} air={m_2l['elai_air_spill']} H={m_2l['hessian_sheet_energy']} peak={m_2l['peak_ret_mean']} | "
                f"T4(H4A-4): AUC={m_t4['auc_3d_bandmax4']:.4f} nbr={m_t4['elai_nbr_bleed']} air={m_t4['elai_air_spill']} H={m_t4['hessian_sheet_energy']} peak={m_t4['peak_ret_mean']} (min={m_t4['peak_ret_min']})"
            )

            assert m_t4["auc_3d_bandmax4"] >= m_std["auc_3d_bandmax4"] - 0.002, f"tilt={tilt}: {m_t4} vs {m_std}"
            assert m_t4["peak_ret_mean"] is not None and m_t4["peak_ret_mean"] >= 0.97, f"tilt={tilt}: {m_t4}"
            assert m_t4["elai_nbr_bleed"] is not None and m_t4["elai_nbr_bleed"] <= 0.15, f"tilt={tilt}: {m_t4}"
            assert m_t4["elai_air_spill"] is not None and m_t4["elai_air_spill"] <= 0.20, f"tilt={tilt}: {m_t4}"
            assert m_t4["hessian_sheet_energy"] is not None and m_t4["hessian_sheet_energy"] >= 0.88, f"tilt={tilt}: {m_t4}"

            del prep_2l, pred_2l, prep_t4, pred_t4, fx

        # Real-CUDA 256^3 K=24 timing & working-VRAM gate on RTX 3080
        if device.type == "cuda":
            _cuda_cleanup()
            rng = np.random.default_rng(123)
            side = 256
            raw256 = rng.integers(35, 175, size=(side, side, side), dtype=np.uint8)
            anc256 = compute_scroll_anchors(raw256[::4, ::4, ::4], voxel_size_um=8.64)
            k_n, hs, ws = 24, 128, 128
            uu, vv = np.meshgrid(np.linspace(32, 224, hs), np.linspace(32, 224, ws), indexing="ij")
            pts256 = np.zeros((k_n, hs, ws, 3), dtype=np.float32)
            nrm256 = np.zeros((k_n, hs, ws, 3), dtype=np.float32)
            for k in range(k_n):
                pts256[k, ..., 0] = 16.0 + k * 9.0 + 0.15 * (uu - 128.0)
                pts256[k, ..., 1] = uu
                pts256[k, ..., 2] = vv
                nrm256[k, ..., 0] = 0.85
                nrm256[k, ..., 1] = 0.45
                nrm256[k, ..., 2] = 0.27386
            msk256 = np.ones((k_n, hs, ws), dtype=bool)
            stacks256 = [rng.uniform(40.0, 165.0, size=(17, hs, ws)).astype(np.float32) for _ in range(k_n)]
            probs256 = [rng.uniform(0.0, 1.0, size=(hs, ws)).astype(np.float32) for _ in range(k_n)]

            # Warmup once
            _p = prepare_rank_preserving_cube(pts256[:2], nrm256[:2], msk256[:2], stacks256[:2], raw256, anc256, chunk_size=2, device=device)
            _ = apply_prepared_rank_preserving_cube(_p, probs256[:2], return_numpy=False)
            del _p
            _cuda_cleanup()
            torch.cuda.reset_peak_memory_stats(device)
            base_mb = torch.cuda.memory_allocated(device) / (1024.0 ** 2)

            t0 = time.perf_counter()
            prep256 = prepare_rank_preserving_cube(pts256, nrm256, msk256, stacks256, raw256, anc256, chunk_size=4, device=device)
            out256 = apply_prepared_rank_preserving_cube(prep256, probs256, return_numpy=False)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            work_mb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) - base_mb
            assert out256.shape == (256, 256, 256) and torch.isfinite(out256).all()
            print(f"[T4 256^3 K={k_n} RTX3080] elapsed={dt:.3f}s | working_vram={work_mb:.1f} MB | est_vram={prep256.peak_working_bytes_est/(1024**2):.1f} MB")
            assert dt < 1.5, f"Turn-4 256^3 K={k_n} splat too slow on RTX 3080: {dt:.3f}s"
            assert work_mb < 550.0, f"Turn-4 256^3 K={k_n} working VRAM too high: {work_mb:.1f} MB"
    finally:
        _cuda_cleanup()


def test_turn4_tear_rim_and_masked_mad_and_packer_and_adapter_v2() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(77)
    try:
        # 1. Tear-rim suppression: interior hole Paganin rim high, intact interior ~0, outer cube wall 0
        h, w = 96, 96
        ct_slab = np.full((17, h, w), 140.0, dtype=np.float32) + rng.normal(0.0, 3.0, (17, h, w)).astype(np.float32)
        valid = np.ones((h, w), dtype=bool)
        yy, xx = np.mgrid[0:h, 0:w]
        hole = ((yy - 48) ** 2 + (xx - 48) ** 2) <= 9 ** 2
        rim = (((yy - 48) ** 2 + (xx - 48) ** 2) > 9 ** 2) & (((yy - 48) ** 2 + (xx - 48) ** 2) <= 12 ** 2)
        valid[hole] = False
        ct_slab[:, hole] = 32.0
        ct_slab[6:11, rim] = 195.0  # bright Paganin tear rim
        pts = np.zeros((h, w, 3), dtype=np.float32)
        pts[..., 0] = 128.0
        pts[..., 1] = yy.astype(np.float32)  # touches y=0 wall!
        pts[..., 2] = xx.astype(np.float32) + 80.0
        risk = compute_tear_rim_suppression(ct_slab, valid, anchors=(80.0, 18.0), pts_hw3=pts, vol_shape_zyx=(256, 256, 256))
        risk_np = risk.detach().cpu().numpy() if isinstance(risk, torch.Tensor) else np.asarray(risk)
        assert float(risk_np[rim].mean()) > 0.45, f"Expected high interior tear-rim risk, got {risk_np[rim].mean()}"
        assert float(risk_np[15:30, 15:30].mean()) < 0.05, f"Expected low intact interior risk, got {risk_np[15:30, 15:30].mean()}"
        assert float(risk_np[:3, :].max()) == 0.0, f"Cube wall should have 0 tear-rim risk, got {risk_np[:3, :].max()}"

        # 2. Masked 3D MAD invariance vs Turn-3 unmasked collapse at 85% air-fill
        dense = torch.from_numpy(rng.normal(125.0, 22.0, size=(32, 64, 64)).astype(np.float32)).to(device)
        ref_norm = robust_normalize_3d_masked_torch(dense, auto_detect_constant_pad=False)
        padded = torch.full((128, 128, 128), 35.0, device=device, dtype=torch.float32)
        sup = torch.zeros((128, 128, 128), device=device, dtype=torch.bool)
        padded[48:80, 32:96, 32:96] = dense
        sup[48:80, 32:96, 32:96] = True
        t3_unmasked = robust_normalize_3d_torch(padded)[48:80, 32:96, 32:96]
        t4_masked = robust_normalize_3d_masked_torch(padded, support_mask=sup)[48:80, 32:96, 32:96]
        assert float(t3_unmasked.std().item()) < 1e-4, "Expected unmasked MAD=0 collapse at >85% constant pad"
        assert float((t4_masked - ref_norm).abs().max().item()) < 1e-4

        # 3. MultiWrapCurvedPacker + SteerableSO2Stem3D plug-in into DinoVolTeacherGuidedAdapterV2 + flat helper
        packer = MultiWrapCurvedPacker(vol_shape_dhw=(64, 128, 128))
        slabs = [torch.from_numpy(rng.normal(125.0, 20.0, (24, 128, 128)).astype(np.float32)).to(device) for _ in range(4)]
        packed = packer.pack(slabs[0], slabs[1:], rng=np.random.default_rng(9))
        assert packed.ct_norm_dhw.shape == (64, 128, 128)
        assert packed.air_pad_fraction < 0.15
        assert torch.isfinite(packed.ct_norm_dhw).all()

        ct_flat, rope_flat, pts_flat, nrm_flat = prepare_flat_slab_for_adapter_v2(slabs[0], target_depth_ctx=48)
        assert ct_flat.shape == (1, 1, 48, 128, 128) and pts_flat.shape == (1, 128, 128, 3)

        spec = DinoVolTeacherSpecV2(embed_dim=64, skip4_dim=32, skip2_dim=16, skip1_dim=8)
        stem = SteerableSO2Stem3D(in_channels=3, out_channels=16, norm_type="instance")
        adp = DinoVolTeacherGuidedAdapterV2(in_channels=3, base_channels=16, spec=spec, use_refine1=False, stem_module=stem).to(device)
        pyr = {
            "skip1": torch.randn(1, 8, 32, 32, 32, device=device),
            "skip2": torch.randn(1, 16, 16, 16, 16, device=device),
            "skip4": torch.randn(1, 32, 8, 8, 8, device=device),
            "tokens": torch.randn(1, 64, 4, 4, 4, device=device),
        }
        sam = SingleKernelCubePyramidSampler().to(device)
        pts_q = torch.empty(2, 16, 16, 3, device=device).uniform_(6.0, 26.0)
        nrm_q = torch.zeros_like(pts_q)
        nrm_q[..., 0] = 1.0
        samp = sam(pyr, pts_q, nrm_q, cube_shape_zyx=(32, 32, 32))
        x_eb = torch.randn(2, 3, 17, 16, 16, device=device, requires_grad=True)
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = adp(x_eb, samp)
        assert logits.shape == (2, 1, 16, 16) and torch.isfinite(logits).all()
        logits.float().mean().backward()
        assert x_eb.grad is not None and torch.isfinite(x_eb.grad).all()
        assert adp.fuse_s1.res_scale.grad is not None and float(adp.fuse_s1.res_scale.grad.abs().sum().item()) > 0.0
    finally:
        _cuda_cleanup()


def test_turn4_fusion_v2_gpu_q4fft_and_tifxyz_valid_box() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(19)
    try:
        # 1. Sub-384 zero-padded sheet: global MAD collapses to 0, while fallback & valid_box stay finite/well-scaled!
        x_sub = torch.zeros((2, 1, 17, 384, 384), device=device, dtype=torch.float32)
        x_sub[:, :, :, :220, :220] = torch.from_numpy(rng.normal(125.0, 20.0, (2, 1, 17, 220, 220)).astype(np.float32)).to(device)
        out_pad = tifxyz_robust_normalize_batch_torch(x_sub, valid_hw=[(220, 220), (220, 220)], stats_over_valid_box=False, zero_mad_fallback_std=True)
        out_val = tifxyz_robust_normalize_batch_torch(x_sub, valid_hw=[(220, 220), (220, 220)], stats_over_valid_box=True)
        assert torch.isfinite(out_pad).all() and torch.isfinite(out_val).all()
        assert abs(float(out_val[0, 0, :, :220, :220].median().item())) < 0.05

        # 2. Batched GPU Q4^FFT align + unrotate on CUDA
        gy, gx = np.meshgrid(np.arange(160, dtype=np.float32), np.arange(160, dtype=np.float32), indexing="ij")
        pat = (np.sin(2.0 * np.pi * gx / 16.0) + 0.5 * np.cos(2.0 * np.pi * gy / 12.0)).astype(np.float32)
        al = batch_q4fft_align_torch([np.broadcast_to(pat[None], (17, 160, 160)).copy() for _ in range(3)], canvas_size=256, angles_deg=[0.0, 22.0, -35.0], device=device)
        ur = batch_q4fft_unrotate_torch(al.packed_b1dhw[:, :, 8, :, :], al)
        for idx in (1, 2):
            r = float(np.corrcoef(ur[idx].detach().cpu().numpy()[8:-8, 8:-8].ravel(), pat[8:-8, 8:-8].ravel())[0, 1])
            assert r > 0.998, f"GPU Q4^FFT round-trip corr too low for idx={idx}: {r}"

        # 3. FusionV2 M=2 default & M=3 optional argus-v3 slot monotonicity & AMP safety
        fus2 = CalibratedMultiReaderFusionV2(
            primary_specs=[ReaderSpecV2("reader_v3_q4", "primary", 1.0, 0.0, 1.0, is_ls05=True)],
            collaborator_spec=ReaderSpecV2("adapter_v2", "collaborator", 1.0, 0.0, 1.0, is_ls05=False),
        ).to(device)
        fus3 = CalibratedMultiReaderFusionV2(
            primary_specs=[
                ReaderSpecV2("reader_v3_q4", "primary", 1.0, 0.0, 0.65, is_ls05=True),
                ReaderSpecV2("argus_v3", "primary", 1.0, 0.0, 0.35, is_ls05=False),
            ],
            collaborator_spec=ReaderSpecV2("adapter_v2", "collaborator", 1.0, 0.0, 1.0, is_ls05=False),
        ).to(device)
        # Use full 16x16 spatial fields per operating regime so sigma=2.0 collaborator blur stays in-regime
        p_rv3_ink = torch.full((16, 16), 0.69, device=device)   # LS0.5 -> rescaled 0.88
        p_adp_ink = torch.full((16, 16), 0.82, device=device)
        p_arg_ink = torch.full((16, 16), 0.85, device=device)
        rim_zero = torch.zeros((16, 16), device=device)

        p_rv3_rim = torch.full((16, 16), 0.48, device=device)   # LS0.5 -> rescaled 0.46
        p_adp_rim = torch.full((16, 16), 0.002, device=device)
        p_arg_rim = torch.full((16, 16), 0.15, device=device)
        rim_hi = torch.full((16, 16), 0.90, device=device)

        out2_ink = fus2({"reader_v3_q4": p_rv3_ink}, p_adp_ink, tear_rim_risk=rim_zero)
        out2_rim = fus2({"reader_v3_q4": p_rv3_rim}, p_adp_rim, tear_rim_risk=rim_hi)
        out3_ink = fus3({"reader_v3_q4": p_rv3_ink, "argus_v3": p_arg_ink}, p_adp_ink, tear_rim_risk=rim_zero)
        out3_rim = fus3({"reader_v3_q4": p_rv3_rim, "argus_v3": p_arg_rim}, p_adp_rim, tear_rim_risk=rim_hi)
        assert float(out2_ink.mean()) > 0.92 and float(out2_rim.mean()) < 0.20
        assert float(out3_ink.mean()) > 0.92 and float(out3_rim.mean()) < 0.20

        # 4. Latency estimator sanity check (<= 15 s/cube across K=16..46)
        est24 = estimate_wave3_cube_latency_and_cu(n_sheets=24, train_steps=4400, train_vol_mode="hybrid_70_30")
        est46 = estimate_wave3_cube_latency_and_cu(n_sheets=46, train_steps=4400, train_vol_mode="hybrid_70_30")
        assert est24["t_total_cube_s"] <= 15.0 and est46["t_total_cube_s"] <= 15.0
        assert est24["session_total_cu"] < 15.0
    finally:
        _cuda_cleanup()
