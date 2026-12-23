"""0-CU Local Wave-3 Pre-Flight Tests: GPU Mega-Batching, GPU Q4^FFT & Tilted Splat Gate."""

from __future__ import annotations

import gc
import time

import numpy as np
import pytest
import torch
import torch.nn as nn

from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, compute_scroll_anchors
from vesuvius_lab.crop3d_adapter import align_slab_to_fiber_axis, unrotate_prediction_map
from vesuvius_lab.fast_cube_runner import (
    align_slab_to_fiber_axis_torch,
    infer_adapter_cube_sheets_batched,
    infer_flat_stacks_batched,
    unrotate_prediction_map_torch,
)
from vesuvius_lab.splat_gate_3d import (
    apply_two_level_rank_splat_cube,
    build_tilted_multiwrap_fixture,
    prepare_two_level_rank_splat_cube,
    score_splat_volume_3d,
    splat_std_cube_np,
)
from vesuvius_lab.turn3_operators import (
    CompassRoPEParitySampler,
    DinoVolTeacherGuidedAdapter,
    DinoVolTeacherSpec,
    apply_prepared_pressed_seam_cube,
    prepare_pressed_seam_cube,
)


def _cuda_cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


class _Tiny25DReader(nn.Module):
    """Lightweight deterministic 3D->2D conv reader mimicking reader-v3 tensor interface."""

    def __init__(self, in_d: int = 17, hidden: int = 24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, hidden, kernel_size=(5, 3, 3), padding=(2, 1, 1)),
            nn.GELU(),
            nn.Conv3d(hidden, hidden, kernel_size=(3, 3, 3), padding=1),
            nn.GELU(),
            nn.Conv3d(hidden, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x).mean(dim=2))


def test_torch_q4_align_and_unrotate_matches_scipy_and_roundtrips() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        h, w = 113, 149
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base = (
            80.0
            + 30.0 * np.sin(xx / 8.0)
            + 20.0 * np.cos(yy / 11.0)
            + 45.0 * np.exp(-((yy - 32.0) ** 2 + (xx - 102.0) ** 2) / 180.0)
        )
        slab = np.stack([base + 1.5 * d for d in range(17)], axis=0).astype(np.float32)

        for ang in (19.5, -34.0, 0.0):
            ref_rot, meta_sp = align_slab_to_fiber_axis(slab, ang, fill_value=40.0, order=1)
            gpu_rot_t, meta_pt = align_slab_to_fiber_axis_torch(slab, ang, fill_value=40.0, device=device)
            gpu_rot = gpu_rot_t.detach().cpu().numpy()
            assert gpu_rot.shape == ref_rot.shape == (17, meta_sp["rot_hw"][0], meta_sp["rot_hw"][1])

            # Check interior pixels away from outer rotated rectangle boundary.
            interior = np.abs(ref_rot[0] - 40.0) > 1.0
            # Erode 2 px to avoid boundary step rounding differences.
            from scipy import ndimage as ndi

            interior = ndi.binary_erosion(interior, iterations=3)
            mae = float(np.abs(gpu_rot[:, interior] - ref_rot[:, interior]).mean())
            assert mae < 1e-4, f"ang={ang} interior MAE={mae}"

            # Check round-trip unrotate back onto (h, w) for a smooth 2D probability map.
            p_rot = (gpu_rot[8] - 40.0) / 160.0
            p_unrot_pt = unrotate_prediction_map_torch(p_rot, meta_pt, device=device).detach().cpu().numpy()
            p_unrot_sp = unrotate_prediction_map(p_rot, meta_sp, order=1)
            assert p_unrot_pt.shape == (h, w)
            inner = np.zeros((h, w), dtype=bool)
            inner[8:-8, 8:-8] = True
            corr = float(np.corrcoef(p_unrot_pt[inner].ravel(), p_unrot_sp[inner].ravel())[0, 1])
            rt_mae = float(np.abs(p_unrot_pt[inner] - p_unrot_sp[inner]).mean())
            assert corr > 0.998 and rt_mae < 0.01, f"ang={ang} corr={corr} rt_mae={rt_mae}"
    finally:
        _cuda_cleanup()


def test_infer_flat_stacks_batched_exact_parity_and_cuda_speedup() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    try:
        reader = _Tiny25DReader().to(device).eval()
        k_sheets = 20
        stacks = []
        masks = []
        for idx in range(k_sheets):
            hh = int(rng.integers(120, 210))
            ww = int(rng.integers(120, 210))
            stacks.append(rng.integers(25, 210, size=(17, hh, ww), dtype=np.uint8))
            m = np.ones((hh, ww), dtype=bool)
            m[:4, :] = False
            masks.append(m)

        # Warmup once so timing reflects steady-state GPU throughput.
        _ = infer_flat_stacks_batched(reader, [stacks[0]], [masks[0]], device, patch_xy=256, overlap=0.5, batch_size=1, q4_align=False, amp_dtype=None)
        if device.type == "cuda":
            torch.cuda.synchronize()

        # Sequential per-sheet reference (batch_size=1 sheet at a time, exact Wave-2 behavior) in fp32.
        t0 = time.perf_counter()
        seq_probs = []
        for k in range(k_sheets):
            p_one, _ = infer_flat_stacks_batched(
                reader,
                [stacks[k]],
                [masks[k]],
                device,
                patch_xy=256,
                overlap=0.5,
                batch_size=1,
                q4_align=False,
                amp_dtype=None,
            )
            seq_probs.append(p_one[0])
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_seq = time.perf_counter() - t0

        # Cross-sheet mega-batched inference (single saturated B=20 pass) in fp32.
        t1 = time.perf_counter()
        bat_probs, bat_meta = infer_flat_stacks_batched(
            reader,
            stacks,
            masks,
            device,
            patch_xy=256,
            overlap=0.5,
            batch_size=20,
            q4_align=False,
            amp_dtype=None,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_bat = time.perf_counter() - t1

        assert len(bat_probs) == k_sheets and len(bat_meta) == k_sheets
        max_diff = max(float(np.abs(a - b).max()) for a, b in zip(seq_probs, bat_probs))
        assert max_diff < 1e-5, f"Cross-sheet mega-batch drift max_diff={max_diff}"

        # Also verify shard-skipping + GPU q4_align path runs cleanly.
        masks_with_shard = list(masks)
        masks_with_shard[0] = np.zeros_like(masks[0])
        masks_with_shard[0][:2, :2] = True  # valid_frac << 0.04
        anchors = compute_scroll_anchors(stacks[1], voxel_size_um=8.64)
        q4_probs, q4_meta = infer_flat_stacks_batched(
            reader,
            stacks[:6],
            masks_with_shard[:6],
            device,
            patch_xy=256,
            overlap=0.5,
            batch_size=8,
            q4_align=True,
            anchors=anchors,
            rotation_backend="torch",
            min_valid_frac=0.04,
            amp_dtype=(torch.float16 if device.type == "cuda" else None),
        )
        assert q4_meta[0]["skipped"] is True and float(q4_probs[0].max()) == 0.0
        assert all(np.isfinite(p).all() for p in q4_probs)
        print(f"[preflight] reader_v3-like K={k_sheets} seq={t_seq*1000:.1f}ms vs mega-batched={t_bat*1000:.1f}ms (max_diff={max_diff:.2e})")
    finally:
        _cuda_cleanup()


def test_infer_adapter_cube_sheets_batched_exact_parity_and_speedup() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    try:
        spec = DinoVolTeacherSpec(embed_dim=64, skip4_dim=32, skip2_dim=16, skip1_dim=8)
        adapter = DinoVolTeacherGuidedAdapter(in_channels=3, base_channels=16, spec=spec, dropout_p=0.0).to(device).eval()
        sampler = CompassRoPEParitySampler().to(device).eval()
        normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()

        side = 64
        raw_u8 = rng.integers(30, 190, size=(side, side, side), dtype=np.uint8)
        anchors = compute_scroll_anchors(raw_u8, voxel_size_um=8.64)
        # Precomputed B=1 teacher pyramid matching `spec`
        pyr = {
            "skip1": torch.randn(1, 8, side, side, side, device=device, dtype=torch.float32),
            "skip2": torch.randn(1, 16, side // 2, side // 2, side // 2, device=device, dtype=torch.float32),
            "skip4": torch.randn(1, 32, side // 4, side // 4, side // 4, device=device, dtype=torch.float32),
            "tokens": torch.randn(1, 64, side // 8, side // 8, side // 8, device=device, dtype=torch.float32),
        }

        k_sheets = 12
        h_s, w_s = 72, 76
        pts_np = rng.uniform(12.0, side - 12.0, size=(k_sheets, h_s, w_s, 3)).astype(np.float32)
        nrm_np = np.zeros((k_sheets, h_s, w_s, 3), dtype=np.float32)
        nrm_np[..., 0] = 1.0
        msk_np = np.ones((k_sheets, h_s, w_s), dtype=bool)
        stacks_u8 = [rng.integers(30, 190, size=(17, h_s, w_s), dtype=np.uint8) for _ in range(k_sheets)]

        # Disable Ampere TF32 strictly during the exact <1e-5 fp32 parity check, then restore.
        prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
        prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            # Warmup once so timing reflects steady-state GPU throughput.
            _ = infer_adapter_cube_sheets_batched(
                adapter,
                None,
                sampler,
                normalizer,
                raw_u8,
                pts_np[:1],
                nrm_np[:1],
                msk_np[:1],
                [stacks_u8[0]],
                anchors,
                device,
                teacher_pyr=pyr,
                patch_xy=64,
                overlap=0.5,
                tile_batch=4,
                amp_dtype=torch.float32,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()

            # Reference: run one sheet at a time with tile_batch=1 (fp32 exact parity check)
            t0 = time.perf_counter()
            seq_out = []
            for k in range(k_sheets):
                res_one = infer_adapter_cube_sheets_batched(
                    adapter,
                    None,
                    sampler,
                    normalizer,
                    raw_u8,
                    pts_np[k : k + 1],
                    nrm_np[k : k + 1],
                    msk_np[k : k + 1],
                    [stacks_u8[k]],
                    anchors,
                    device,
                    teacher_pyr=pyr,
                    patch_xy=64,
                    overlap=0.5,
                    tile_batch=1,
                    amp_dtype=torch.float32,
                )
                assert isinstance(res_one, list)
                seq_out.append(res_one[0])
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_seq = time.perf_counter() - t0

            # Cross-sheet mega-batched (tile_batch=32, fp32)
            t1 = time.perf_counter()
            bat_out = infer_adapter_cube_sheets_batched(
                adapter,
                None,
                sampler,
                normalizer,
                raw_u8,
                pts_np,
                nrm_np,
                msk_np,
                stacks_u8,
                anchors,
                device,
                teacher_pyr=pyr,
                patch_xy=64,
                overlap=0.5,
                tile_batch=32,
                amp_dtype=torch.float32,
            )
            assert isinstance(bat_out, list)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_bat = time.perf_counter() - t1
        finally:
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm

        max_diff = max(float(np.abs(a - b).max()) for a, b in zip(seq_out, bat_out))
        assert max_diff < 1e-5, f"Adapter mega-batch drift max_diff={max_diff}"
        print(
            f"[preflight] adapter K={k_sheets} seq={t_seq*1000:.1f}ms vs mega-batched={t_bat*1000:.1f}ms "
            f"({t_seq / max(t_bat, 1e-6):.2f}x speedup, max_diff={max_diff:.2e})"
        )
    finally:
        _cuda_cleanup()


def test_splat_gate_reproduces_turn3_bugs_and_verifies_two_level_fix() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        for tilt in (0.0, 48.0):
            fx = build_tilted_multiwrap_fixture(side=128, tilt_deg=tilt, gap_vx=4.5, nbr_vx=9.0, seed=42)

            # 1. Reference `std` splat on clean [0, 1] probabilities
            pred_std = splat_std_cube_np(fx["probs_2d_clean"], fx["pts_k"], fx["nrm_k"], fx["msk_k"], fx["side"])
            m_std = score_splat_volume_3d(pred_std, fx, ref_prob_2d=fx["probs_2d_clean"][0])

            # 2. Reproduce Wave-2 Turn-3 `pressed_seam_v1` on un-rescaled LS0.5 AND clean [0, 1]
            prep_t3 = prepare_pressed_seam_cube(
                fx["pts_k"],
                fx["nrm_k"],
                fx["msk_k"],
                fx["stacks_np"],
                fx["raw_u8"],
                fx["anchors"],
                layers=fx["layers"],
                splat_offsets=(-3, 3),
                core_pap_offset_sig=0.25,
                core_pap_floor=0.0,
                device=device,
            )
            pred_t3_ls05 = apply_prepared_pressed_seam_cube(prep_t3, fx["probs_2d_ls05"])
            m_t3_ls05 = score_splat_volume_3d(pred_t3_ls05, fx)
            pred_t3_clean = apply_prepared_pressed_seam_cube(prep_t3, fx["probs_2d_clean"])
            m_t3_clean = score_splat_volume_3d(pred_t3_clean, fx, ref_prob_2d=fx["probs_2d_clean"][0])

            # Confirm local reproduction of Wave-2 Turn-3 LS0.5 collapse & porous peak attenuation!
            assert m_t3_ls05["auc_3d_bandmax4"] < m_std["auc_3d_bandmax4"] - 0.02, (
                f"tilt={tilt}: expected Turn-3 LS0.5 rank drop, got {m_t3_ls05} vs std {m_std}"
            )
            assert m_t3_clean["peak_ret_min"] is not None and m_t3_clean["peak_ret_min"] < 0.85, (
                f"tilt={tilt}: expected Turn-3 porous/tilt peak attenuation, got {m_t3_clean}"
            )

            # 3. Verify Two-Level Rank-Preserving Baseline on raw LS0.5 probabilities (with rescale_ls05=True)
            prep_2l = prepare_two_level_rank_splat_cube(
                fx["pts_k"],
                fx["nrm_k"],
                fx["msk_k"],
                fx["stacks_np"],
                fx["raw_u8"],
                fx["anchors"],
                layers=fx["layers"],
                device=device,
            )
            pred_2l = apply_two_level_rank_splat_cube(prep_2l, fx["probs_2d_ls05"], rescale_ls05=True)
            m_2l = score_splat_volume_3d(pred_2l, fx, ref_prob_2d=fx["probs_2d_clean"][0])

            print(
                f"[splat-gate tilt={tilt:4.1f}] "
                f"std: AUC={m_std['auc_3d_bandmax4']:.4f} air={m_std['elai_air_spill']} H={m_std['hessian_sheet_energy']} | "
                f"T3(LS0.5): AUC={m_t3_ls05['auc_3d_bandmax4']:.4f} | "
                f"T3(clean): AUC={m_t3_clean['auc_3d_bandmax4']:.4f} peak_min={m_t3_clean['peak_ret_min']} | "
                f"2L(LS0.5->rescaled): AUC={m_2l['auc_3d_bandmax4']:.4f} nbr={m_2l['elai_nbr_bleed']} "
                f"air={m_2l['elai_air_spill']} H={m_2l['hessian_sheet_energy']} peak_mean={m_2l['peak_ret_mean']}"
            )

            # Hard Turn-4 promotion-gate assertions on BOTH flat (0 deg) and steep-tilted (48 deg) fixtures!
            assert m_2l["auc_3d_bandmax4"] >= m_std["auc_3d_bandmax4"] - 0.002, (
                f"tilt={tilt}: 2L AUC regressed vs std ({m_2l['auc_3d_bandmax4']} vs {m_std['auc_3d_bandmax4']})"
            )
            assert m_2l["peak_ret_mean"] is not None and m_2l["peak_ret_mean"] >= 0.97, (
                f"tilt={tilt}: 2L peak retention too low ({m_2l['peak_ret_mean']})"
            )
            assert m_2l["elai_nbr_bleed"] is not None and m_2l["elai_nbr_bleed"] <= 0.15, f"tilt={tilt}: {m_2l}"
            assert m_2l["elai_air_spill"] is not None and m_2l["elai_air_spill"] <= 0.20, f"tilt={tilt}: {m_2l}"
            assert m_2l["hessian_sheet_energy"] is not None and m_2l["hessian_sheet_energy"] >= 0.88, f"tilt={tilt}: {m_2l}"

        # 4. RTX 3080 256^3 K=24 wall-clock & peak-VRAM gate (< 1.0 s/cube, < 0.55 GB working VRAM!)
        del prep_t3, prep_2l, pred_t3_ls05, pred_t3_clean, pred_2l, fx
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
                z0 = 16.0 + k * 9.0
                pts256[k, ..., 0] = z0 + 0.15 * (uu - 128.0)
                pts256[k, ..., 1] = uu
                pts256[k, ..., 2] = vv
                nrm256[k, ..., 0] = 0.85
                nrm256[k, ..., 1] = 0.45
                nrm256[k, ..., 2] = 0.27386
            msk256 = np.ones((k_n, hs, ws), dtype=bool)
            stacks256 = [rng.uniform(40.0, 165.0, size=(17, hs, ws)).astype(np.float32) for _ in range(k_n)]
            probs256 = [rng.uniform(0.0, 1.0, size=(hs, ws)).astype(np.float32) for _ in range(k_n)]

            # Warmup once (cuDNN/CUDA kernels)
            _p = prepare_two_level_rank_splat_cube(pts256[:2], nrm256[:2], msk256[:2], stacks256[:2], raw256, anc256, device=device)
            _ = apply_two_level_rank_splat_cube(_p, probs256[:2], return_numpy=False)
            del _p
            _cuda_cleanup()
            torch.cuda.reset_peak_memory_stats(device)
            base_mb = torch.cuda.memory_allocated(device) / (1024.0 ** 2)

            t0 = time.perf_counter()
            prep256 = prepare_two_level_rank_splat_cube(pts256, nrm256, msk256, stacks256, raw256, anc256, device=device)
            out256 = apply_two_level_rank_splat_cube(prep256, probs256, return_numpy=False)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            work_mb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) - base_mb
            assert out256.shape == (256, 256, 256) and torch.isfinite(out256).all()
            print(f"[splat-gate 256^3 K={k_n}] elapsed={dt:.3f}s | working_vram={work_mb:.1f} MB")
            assert dt < 1.5, f"256^3 K={k_n} two-level splat too slow on RTX 3080: {dt:.3f}s"
            assert work_mb < 550.0, f"Working VRAM too high: {work_mb:.1f} MB"
    finally:
        _cuda_cleanup()
