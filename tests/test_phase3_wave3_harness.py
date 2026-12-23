"""Zero-CU local RTX 3080 & Colab Py3.14 verification harness for Phase 3 Wave 3."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
for cand in (ROOT / "src", ROOT / "scripts"):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from colab_eval_phase3_wave2 import (
    _splat_std_cube,
    precompute_antibleed_ct_cache,
    score_antibleed_extended_from_cache,
    score_antibleed_from_cache,
)
from colab_eval_phase3_wave3 import evaluate_wave3_hard_gates
from colab_scout_phase3_wave3_pilot import resolve_wave3_pilot_config
from colab_train_phase3_wave2 import MockDinoVolTeacher, extract_teacher_pyramid
from colab_train_phase3_wave3 import main as train_wave3_main
from colab_train_phase3_wave3b import build_crisp_z48_volume, main as train_wave3b_main
from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, ScrollAnchorStats
from vesuvius_lab.phase2_metrics import evaluate_3d_antibleed
from vesuvius_lab.phase2_operators import SteerableSO2Stem3D
from vesuvius_lab.turn3_operators import DinoVolTeacherGuidedAdapter
from vesuvius_lab.turn4_operators import MultiWrapCurvedPacker, SingleKernelCubePyramidSampler
from vesuvius_lab.wave3_pipeline import (
    WAVE3B_SPLAT_PRESETS,
    FastConv3DStem,
    apply_fusion_v2_cube_sheets,
    build_wave3_adapter_v2,
    build_wave3_fusion_v2,
    compute_voxel_papyrus_gate_3d,
    has_fast_eval_stem,
    infer_adapter_v2_cube_sheets_batched,
    infer_adapter_v2_flat_stack,
    infer_reader_v3_cube_sheets_batched,
    is_fast_conv_adapter,
    load_any_dinovol_adapter,
    reflect_pad_flat_stack_centered,
    sample_raw_student_slab_17,
    splat_cube_rank_preserving,
    splat_std_cube_torch,
    tifxyz_robust_normalize_masked_batch_torch,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _TinyReader384(nn.Module):
    """Lightweight differentiable mock mimicking `reader-v3` (`[B, 1, 17, 384, 384] -> [B, 1, 384, 384]`)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv3d(1, 1, kernel_size=(17, 3, 3), padding=(0, 1, 1))
        nn.init.constant_(self.conv.weight, 0.01)
        nn.init.constant_(self.conv.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Return LS=0.5-like [0.25, 0.75] probabilities matching reader-v3 contract.
        return 0.25 + 0.50 * torch.sigmoid(self.conv(x)[:, :, 0])


def test_wave3_raw_student_slab_and_centered_reflect_pad() -> None:
    dev = _device()
    rng = np.random.default_rng(7)
    tgt = torch.from_numpy(rng.integers(55, 195, size=(21, 128, 128), dtype=np.uint8).astype(np.float32)).to(dev)
    nbrs = [torch.from_numpy(rng.integers(55, 195, size=(21, 128, 128), dtype=np.uint8).astype(np.float32)).to(dev) for _ in range(4)]

    packer = MultiWrapCurvedPacker(vol_shape_dhw=(64, 128, 128), normal_jitter_range=(-1.5, 1.5))
    packed = packer.pack(tgt, nbrs, out_patch_hw=(128, 128), rng=rng)
    raw17 = sample_raw_student_slab_17(packed.ct_vol_dhw, packed.pts_hw3, packed.nrm_hw3, depth=17)
    assert raw17.shape == (17, 128, 128)
    assert float(raw17.mean().item()) > 40.0, "Student slab must stay in raw [0, 255] CT units, not z-scored!"
    assert torch.isfinite(raw17).all()

    # Centered zero-void reflect-padding must place d=0 at exact index 24 across 17, 21, 24, and 65 depths.
    for d_in in (17, 21, 24, 65):
        arr = np.arange(d_in, dtype=np.float32)[:, None, None] * np.ones((1, 8, 8), dtype=np.float32) + 50.0
        ctx, c_out = reflect_pad_flat_stack_centered(arr, target_depth_ctx=48)
        assert ctx.shape == (48, 8, 8)
        assert c_out == 24
        assert float(ctx[c_out, 0, 0]) == float(arr[d_in // 2, 0, 0])
        assert float(ctx.min()) >= 50.0


def test_wave3_batched_reader_v3_masked_tifxyz_and_end_to_end_m2() -> None:
    dev = _device()
    rng = np.random.default_rng(11)

    # 1. Verify masked tifxyz_robust avoids MAD=0 collapse on centered/rotated 256x256 sheet in 384x384 canvas.
    x_canvas = torch.zeros((2, 1, 17, 384, 384), device=dev, dtype=torch.float32)
    msk_canvas = torch.zeros((2, 1, 384, 384), device=dev, dtype=torch.bool)
    vals = torch.from_numpy(rng.normal(130.0, 18.0, size=(2, 1, 17, 220, 220)).clip(20, 240).astype(np.float32)).to(dev)
    x_canvas[:, :, :, 82:302, 82:302] = vals
    msk_canvas[:, :, 82:302, 82:302] = True

    z_vb_false = tifxyz_robust_normalize_masked_batch_torch(x_canvas, msk_canvas, stats_over_valid_box=False)
    z_vb_true = tifxyz_robust_normalize_masked_batch_torch(x_canvas, msk_canvas, stats_over_valid_box=True)
    assert torch.isfinite(z_vb_false).all() and torch.isfinite(z_vb_true).all()
    # Inside valid box, stats_over_valid_box=True should be tightly zero-median, unit-std (~1.0)!
    inside_std = float(z_vb_true[:, :, :, 82:302, 82:302].std().item())
    inside_med = float(z_vb_true[:, :, :, 82:302, 82:302].median().item())
    assert abs(inside_med) < 0.08
    assert 0.85 <= inside_std <= 1.25

    # 2. Verify full M=2 cube pipeline on synthetic 64^3 cube with 4 sheets (reader-v3 + AdapterV2 + FusionV2 + H4A-4).
    tiny_rv3 = _TinyReader384().to(dev).eval()
    side = 64
    k_sheets = 4
    raw_u8 = rng.integers(40, 180, size=(side, side, side), dtype=np.uint8)
    stacks_u8 = [rng.integers(50, 185, size=(17, 48, 48), dtype=np.uint8) for _ in range(k_sheets)]
    mask_np = np.ones((k_sheets, 48, 48), dtype=bool)
    yy, xx = np.meshgrid(np.arange(8, 56, dtype=np.float32), np.arange(8, 56, dtype=np.float32), indexing="ij")
    pts_np = np.stack([np.stack([np.full_like(yy, 12.0 + 12.0 * k), yy, xx], axis=-1) for k in range(k_sheets)], axis=0)
    nrm_np = np.zeros_like(pts_np)
    nrm_np[..., 0] = 1.0
    anchors = ScrollAnchorStats(75.0, 128.0, 18.0, 9.0)

    for vb in (False, True):
        p_rv3, meta = infer_reader_v3_cube_sheets_batched(
            tiny_rv3,
            stacks_u8,
            mask_np,
            dev,
            canvas_size=384,
            batch_size=4,
            q4_align=True,
            stats_over_valid_box=vb,
        )
        assert len(p_rv3) == k_sheets
        assert all(p.shape == (48, 48) and np.isfinite(p).all() for p in p_rv3)
        assert all(m["fast_1tile"] is True for m in meta)

    encoder = MockDinoVolTeacher().to(dev).eval()
    adapter = build_wave3_adapter_v2(base_channels=32, in_channels=3).to(dev).eval()
    normalizer = PhysicsRadiometricNormalizer("eb_phys3").to(dev).eval()
    sk_sampler = SingleKernelCubePyramidSampler().to(dev).eval()

    p_adp, t_info = infer_adapter_v2_cube_sheets_batched(
        adapter,
        encoder,
        normalizer,
        raw_u8,
        pts_np,
        nrm_np,
        mask_np,
        stacks_u8,
        anchors,
        dev,
        sampler=sk_sampler,
        extract_teacher_fn=extract_teacher_pyramid,
        patch_xy=32,
        overlap=0.5,
        tile_batch=8,
        return_timings=True,
    )
    assert len(p_adp) == k_sheets
    assert t_info["n_tiles"] > 0

    fmod = build_wave3_fusion_v2(collab_blend_weight=0.0)
    p_fus, tear_m = apply_fusion_v2_cube_sheets(
        fmod,
        p_rv3,
        p_adp,
        stacks_u8,
        mask_np,
        pts_np,
        anchors,
        vol_shape_zyx=(side, side, side),
        use_tear_rim=True,
        device=dev,
    )
    assert len(p_fus) == k_sheets and len(tear_m) == k_sheets

    vol3d, st = splat_cube_rank_preserving(
        pts_np,
        nrm_np,
        mask_np,
        p_fus,
        stacks_u8,
        raw_u8,
        anchors,
        splat_offsets=(-3, 3),
        normal_step=0.5,
        rescale_ls05=False,
        device=dev,
    )
    assert vol3d.shape == (side, side, side)
    assert np.isfinite(vol3d).all() and 0.0 <= float(vol3d.min()) and float(vol3d.max()) <= 1.0
    assert st["active_voxels"] > 0

    # Single-checkpoint flat inference parity (single + 4-way D4 TTA)
    flat_stack = rng.integers(50, 185, size=(24, 96, 96), dtype=np.uint8)
    p_flat = infer_adapter_v2_flat_stack(
        adapter,
        encoder,
        extract_teacher_pyramid,
        normalizer,
        flat_stack,
        anchors,
        dev,
        target_depth_ctx=48,
        patch_xy=64,
        overlap=0.5,
        batch_size=2,
        d4_tta=False,
    )
    p_flat_tta = infer_adapter_v2_flat_stack(
        adapter,
        encoder,
        extract_teacher_pyramid,
        normalizer,
        flat_stack,
        anchors,
        dev,
        target_depth_ctx=48,
        patch_xy=64,
        overlap=0.5,
        batch_size=2,
        d4_tta=True,
    )
    assert p_flat.shape == (96, 96) and p_flat_tta.shape == (96, 96)
    assert np.isfinite(p_flat).all() and np.isfinite(p_flat_tta).all()


def test_wave3_trainer_dry_run_hybrid_70_30_and_reload(tmp_path: Path) -> None:
    out_dir = tmp_path / "w3_1_dry"
    rc = train_wave3_main(
        [
            "--out-dir",
            str(out_dir),
            "--steps",
            "4",
            "--batch-size",
            "2",
            "--teacher-chunk",
            "1",
            "--base-channels",
            "32",
            "--val-every",
            "2",
            "--seed",
            "123",
            "--dry-run-synthetic",
        ]
    )
    assert rc == 0
    hist = json.loads((out_dir / "train_history.json").read_text(encoding="utf-8"))
    assert hist["slab64_steps"] == 2 and hist["cube96_steps"] == 2
    assert hist["mean_air_pad_frac"] < 0.15
    assert (out_dir / "swa_final.pth").is_file()

    # Reload via load_any_dinovol_adapter and verify exact forward finiteness.
    dev = _device()
    model, meta = load_any_dinovol_adapter(out_dir / "swa_final.pth", dev)
    assert meta["arch"] == "DinoVolTeacherGuidedAdapterV2"
    x = torch.randn(1, 3, 17, 64, 64, device=dev)
    with torch.no_grad():
        out = model(x, None)
    assert out.shape == (1, 1, 64, 64) and torch.isfinite(out).all()


def test_wave3_hard_gates_pilot_resolver_and_lf_bash(tmp_path: Path) -> None:
    # 1. Verify bash runner has strict LF line endings (zero CRLF \r\n bytes for Linux Colab!).
    sh_path = ROOT / "scripts" / "colab_run_phase3_wave3.sh"
    if sh_path.is_file():
        raw_bytes = sh_path.read_bytes()
        assert b"\r\n" not in raw_bytes, f"CRLF found in {sh_path}! Must be LF only."

    # 2. Verify 8-gate scorecard + pilot resolver selection.
    fake_track_a = {
        "best_valid_box": True,
        "results": {
            "fusion_v2_b0__t4_default": {
                "scrolls": {
                    "PHerc1447": {
                        "auc_3d_bandmax4": 0.781,
                        "delta_3d_auc_vs_std": -0.001,
                        "elai_nbr_bleed": 0.125,
                        "elai_air_spill": 0.152,
                        "hessian_sheet_energy": 0.955,
                        "sec_per_cube": 10.4,
                    },
                    "PHerc0841": {
                        "auc_3d_bandmax4": 0.854,
                        "delta_3d_auc_vs_std": -0.0015,
                        "elai_nbr_bleed": 0.118,
                        "elai_air_spill": 0.161,
                        "hessian_sheet_energy": 0.948,
                        "sec_per_cube": 11.2,
                    },
                }
            },
            "w3_1_adapter_v2_swa__std": {
                "scrolls": {
                    "PHerc1447": {"auc_3d_bandmax4": 0.740},
                    "PHerc0841": {"auc_3d_bandmax4": 0.778},
                }
            },
        },
    }
    fake_cal = {"intra_blank_hardneg": {"fusion_v2_b0": {"fpr_05": 0.0021}}}
    fake_flat = {"w3_1_adapter_v2_swa": {"mean_0841_auc": 0.782, "mean_1447_auc": 0.745}}
    gates = evaluate_wave3_hard_gates(fake_track_a, fake_cal, flat_res=fake_flat)
    assert gates["all_8_track_a_gates_passed"] is True
    assert gates["gates_passed"] == 8
    assert gates["adapter_standalone_gates"]["passes_flat_0841_ge_077"] is True
    assert gates["adapter_standalone_gates"]["passes_cube_gap_le_0015"] is True

    eval_p = tmp_path / "p3_wave3_eval_summary.json"
    eval_p.write_text(json.dumps({"hard_gates_summary": gates}), encoding="utf-8")
    pcfg = resolve_wave3_pilot_config(eval_p)
    assert pcfg["fusion_key"] == "fusion_v2_b0"
    assert pcfg["splat_key"] == "t4_default"
    assert pcfg["stats_over_valid_box"] is True
    assert pcfg["use_tear_rim"] is True


def test_wave3b_fast_stem_dynamic_vb_gpu_std_parity_and_soft_air_splat(tmp_path: Path) -> None:
    dev = _device()
    rng = np.random.default_rng(31)

    # 1. FastConv3DStem build, is_fast_conv_adapter detection, and round-trip reload across stems.
    m_so2 = build_wave3_adapter_v2(base_channels=32, in_channels=3, stem_type="steerable_so2").to(dev).eval()
    m_fast = build_wave3_adapter_v2(base_channels=32, in_channels=3, stem_type="fast_conv3d").to(dev).eval()
    assert not is_fast_conv_adapter(m_so2)
    assert is_fast_conv_adapter(m_fast)
    assert isinstance(m_fast.stem_3d, FastConv3DStem)

    ckpt_fast = tmp_path / "fast_conv3d.pth"
    torch.save(
        {
            "arch": "DinoVolTeacherGuidedAdapterV2",
            "stem_type": "fast_conv3d",
            "base_channels": 32,
            "in_channels": 3,
            "model_state_dict": m_fast.state_dict(),
        },
        ckpt_fast,
    )
    m_re, meta_re = load_any_dinovol_adapter(ckpt_fast, dev)
    assert meta_re["stem_type"] == "fast_conv3d" and is_fast_conv_adapter(m_re)
    x_in = torch.randn(2, 3, 17, 64, 64, device=dev)
    with torch.no_grad():
        assert torch.allclose(m_fast(x_in, None), m_re(x_in, None), atol=1e-5)

    # 2. valid_box_mode="dynamic": large sheet (220x220 = 48,400 px) matches "true"; tiny shard (60x60 = 3,600 px) matches "false".
    x_can = torch.zeros((2, 1, 17, 384, 384), device=dev, dtype=torch.float32)
    m_can = torch.zeros((2, 1, 384, 384), device=dev, dtype=torch.bool)
    x_can[0, :, :, 82:302, 82:302] = torch.from_numpy(rng.normal(130.0, 18.0, size=(1, 17, 220, 220)).clip(20, 240).astype(np.float32)).to(dev)
    m_can[0, :, 82:302, 82:302] = True
    x_can[1, :, :, 162:222, 162:222] = torch.from_numpy(rng.normal(130.0, 18.0, size=(1, 17, 60, 60)).clip(20, 240).astype(np.float32)).to(dev)
    m_can[1, :, 162:222, 162:222] = True

    z_f = tifxyz_robust_normalize_masked_batch_torch(x_can, m_can, valid_box_mode="false")
    z_t = tifxyz_robust_normalize_masked_batch_torch(x_can, m_can, valid_box_mode="true")
    z_d = tifxyz_robust_normalize_masked_batch_torch(x_can, m_can, valid_box_mode="dynamic")
    assert torch.isfinite(z_d).all()
    assert float((z_d[0] - z_t[0]).abs().max().item()) < 1e-5
    assert float((z_d[1] - z_f[1]).abs().max().item()) < 1e-5

    # 3. GPU splat_std_cube_torch exact numerical parity (< 1e-6) against CPU _splat_std_cube + soft-floor CT-air gate check.
    side = 64
    k_sheets = 3
    yy, xx = np.meshgrid(np.arange(8, 56, dtype=np.float32), np.arange(8, 56, dtype=np.float32), indexing="ij")
    pts_np = np.stack([np.stack([np.full_like(yy, 16.0 + 16.0 * k), yy, xx], axis=-1) for k in range(k_sheets)], axis=0)
    nrm_np = np.zeros_like(pts_np)
    nrm_np[..., 0] = 1.0
    msk_np = np.ones((k_sheets, 48, 48), dtype=bool)
    probs_2d = [rng.uniform(0.05, 0.95, size=(48, 48)).astype(np.float32) for _ in range(k_sheets)]

    cpu_std = _splat_std_cube(probs_2d, pts_np, nrm_np, msk_np, side)
    gpu_std = splat_std_cube_torch(probs_2d, pts_np, nrm_np, msk_np, side, device=dev, return_numpy=True)
    assert float(np.abs(cpu_std - gpu_std).max()) < 1e-5

    # Build a synthetic CT volume with dense papyrus slabs (I=150) at sheet centers and low air gaps (I=30) between wraps.
    raw_u8 = np.full((side, side, side), 30, dtype=np.uint8)
    for z_c in (16, 32, 48):
        raw_u8[z_c - 1 : z_c + 2] = 150
    anchors = ScrollAnchorStats(90.0, 110.0, 20.0, 9.0)
    gate_3d = compute_voxel_papyrus_gate_3d(raw_u8, anchors, air_suppress=0.88, tau_shift_sigma=-0.10, device=dev).cpu().numpy()
    assert float(gate_3d[16, 20, 20]) > 0.95, "Papyrus peak must retain > 0.95 gate weight"
    assert float(gate_3d[24, 20, 20]) < 0.20, "Inter-wrap air gap must be suppressed below 0.20"

    stacks_u8 = [np.full((17, 48, 48), 30, dtype=np.uint8) for _ in range(k_sheets)]
    for s_arr in stacks_u8:
        s_arr[7:10] = 150
    pcfg = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
    vol_soft, _ = splat_cube_rank_preserving(
        pts_np,
        nrm_np,
        msk_np,
        probs_2d,
        stacks_u8,
        raw_u8,
        anchors,
        splat_offsets=pcfg["splat_offsets"],
        normal_step=float(pcfg["normal_step"]),
        alpha_t4=float(pcfg["alpha_t4"]),
        air_suppress=float(pcfg["air_suppress"]),
        tau_shift_sigma=float(pcfg["tau_shift_sigma"]),
        device=dev,
    )
    assert vol_soft.shape == (side, side, side) and np.isfinite(vol_soft).all()
    assert float(vol_soft[16, 20, 20]) > 0.85 * float(probs_2d[0][12, 12])
    assert float(vol_soft[24, 20, 20]) < 0.05


def test_wave3b_crisp_z48_trainer_dry_run_and_lf_bash(tmp_path: Path) -> None:
    # 1. Verify zero-blur bit-for-bit preservation of ct17 = ct24[4:21] in build_crisp_z48_volume.
    rng = np.random.default_rng(99)
    ct24 = rng.integers(40, 200, size=(24, 64, 64), dtype=np.uint8)
    n_lo = rng.integers(40, 200, size=(21, 64, 64), dtype=np.uint8)
    n_hi = rng.integers(40, 200, size=(21, 64, 64), dtype=np.uint8)
    for use_nbr in (False, True):
        v48 = build_crisp_z48_volume(ct24, n_lo, n_hi, use_neighbors=use_nbr, rng=rng)
        assert v48.shape == (48, 64, 64)
        assert np.array_equal(v48[16:33], ct24[4:21].astype(np.float32)), f"Student core altered (use_nbr={use_nbr})!"

    # 2. Verify Wave-3B bash runner has strict LF line endings (zero CRLF \r\n bytes for Linux Colab!).
    sh_path = ROOT / "scripts" / "colab_run_phase3_wave3b.sh"
    assert sh_path.is_file()
    assert b"\r\n" not in sh_path.read_bytes(), f"CRLF found in {sh_path}! Must be LF only."

    # 3. Verify 4-step dry-run of colab_train_phase3_wave3b.py and round-trip reload + Pilot v3 resolver.
    out_dir = tmp_path / "t3_2b_dry"
    rc = train_wave3b_main(
        [
            "--out-dir",
            str(out_dir),
            "--steps",
            "4",
            "--batch-size",
            "2",
            "--teacher-chunk",
            "2",
            "--base-channels",
            "32",
            "--stem-type",
            "fast_conv3d",
            "--val-every",
            "2",
            "--seed",
            "123",
            "--dry-run-synthetic",
        ]
    )
    assert rc == 0
    hist = json.loads((out_dir / "train_history.json").read_text(encoding="utf-8"))
    assert hist["stem_type"] == "fast_conv3d"
    assert (out_dir / "swa_final.pth").is_file()

    dev = _device()
    model, meta = load_any_dinovol_adapter(out_dir / "swa_final.pth", dev)
    assert meta["arch"] == "DinoVolTeacherGuidedAdapterV2" and meta["stem_type"] == "fast_conv3d"
    assert is_fast_conv_adapter(model)

    # 4. Verify Wave-3B soft-floor air-gate selection in evaluate_wave3_hard_gates & resolve_wave3_pilot_config.
    fake_track_a = {
        "best_valid_box_mode": "dynamic",
        "results": {
            "fusion_v2_b20__t4_soft50_air88": {
                "scrolls": {
                    "PHerc1447": {
                        "auc_3d_bandmax4": 0.783,
                        "delta_3d_auc_vs_std": -0.0005,
                        "elai_nbr_bleed": 0.102,
                        "elai_air_spill": 0.145,
                        "hessian_sheet_energy": 0.946,
                        "sec_per_cube": 10.3,
                    },
                    "PHerc0841": {
                        "auc_3d_bandmax4": 0.855,
                        "delta_3d_auc_vs_std": -0.0012,
                        "elai_nbr_bleed": 0.0,
                        "elai_air_spill": 0.152,
                        "hessian_sheet_energy": 0.938,
                        "sec_per_cube": 11.4,
                    },
                }
            },
        },
    }
    fake_cal = {"intra_blank_hardneg": {"fusion_v2_b20": {"fpr_05": 0.0024}}}
    gates = evaluate_wave3_hard_gates(fake_track_a, fake_cal, primary_adp_key="t3_2b_fast_swa")
    assert gates["all_8_track_a_gates_passed"] is True
    eval_p = tmp_path / "p3_wave3b_eval_summary.json"
    eval_p.write_text(json.dumps({"hard_gates_summary": gates}), encoding="utf-8")
    pcfg = resolve_wave3_pilot_config(eval_p)
    assert pcfg["valid_box_mode"] == "dynamic"
    assert pcfg["splat_key"] == "t4_soft50_air88"
    assert pcfg["alpha_t4"] == 0.50
    assert pcfg["air_suppress"] == 0.88


def test_wave3c_fused_steerable_so2_exact_parity_and_vram() -> None:
    dev = _device()
    torch.manual_seed(42)

    stem = SteerableSO2Stem3D(3, 48, norm_type="instance", use_checkpoint=False)
    adp = DinoVolTeacherGuidedAdapter(
        in_channels=3,
        base_channels=48,
        use_refine1=False,
        dropout_p=0.15,
        stem_module=stem,
    ).to(dev).eval()

    # 1. state_dict keys/shapes are 100% untouched before and after fused eval caching.
    sd_before = {k: tuple(v.shape) for k, v in adp.state_dict().items()}
    assert not is_fast_conv_adapter(adp)
    assert has_fast_eval_stem(adp)
    stem.use_fused_eval = False
    assert not has_fast_eval_stem(adp)
    stem.use_fused_eval = True

    # 2. Exact IEEE fp32 parity (< 5e-5 with TF32 disabled) on full T3-2 V1 architecture.
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        x_f32 = torch.randn(2, 3, 17, 64, 64, device=dev, dtype=torch.float32)
        with torch.inference_mode():
            stem.use_fused_eval = False
            ref_f32 = adp(x_f32, None)
            stem.use_fused_eval = True
            fus_f32 = adp(x_f32, None)
        max_f32_diff = float((ref_f32 - fus_f32).abs().max().item())
        assert max_f32_diff < 5e-5, f"Expected exact IEEE fp32 parity (< 5e-5), got {max_f32_diff}"
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32

    sd_after = {k: tuple(v.shape) for k, v in adp.state_dict().items()}
    assert sd_after == sd_before, "Fused eval cache must NOT register buffers/parameters in state_dict!"

    # 3. Cache invalidation when weights mutate or .train() is called.
    assert stem._eval_fused_cache is not None
    with torch.no_grad():
        stem.coeffs.mul_(1.05)
        out_mut_fus = stem(x_f32)
        stem.use_fused_eval = False
        out_mut_ref = stem(x_f32)
        stem.use_fused_eval = True
    assert float((out_mut_fus - out_mut_ref).abs().max().item()) < 5e-3
    adp.train(True)
    assert stem._eval_fused_cache is None
    adp.eval()

    # 4. bf16 parity + B=16 (16, 3, 17, 128, 128) peak VRAM check (< 5.5 GB on 10 GB RTX 3080!).
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        x4 = torch.randn(4, 3, 17, 128, 128, device=dev, dtype=torch.float32)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stem.use_fused_eval = False
            p_ref = torch.sigmoid(adp(x4, None).float())
            stem.use_fused_eval = True
            p_fus = torch.sigmoid(adp(x4, None).float())
        mean_p_diff = float((p_ref - p_fus).abs().mean().item())
        max_p_diff = float((p_ref - p_fus).abs().max().item())
        assert mean_p_diff < 5e-3, f"Expected bf16 mean prob diff < 5e-3, got {mean_p_diff}"
        assert max_p_diff < 0.025, f"Expected bf16 max prob diff < 0.025, got {max_p_diff}"
        del x4, p_ref, p_fus
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

        stem.fused_eval_micro_batch = 4
        x16 = torch.randn(16, 3, 17, 128, 128, device=dev, dtype=torch.bfloat16)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out16 = stem(x16)
        torch.cuda.synchronize(dev)
        peak_gb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3)
        stem.fused_eval_micro_batch = None
        assert out16.shape == (16, 48, 17, 128, 128) and torch.isfinite(out16).all()
        assert peak_gb < 5.5, f"Expected fused SteerableSO2 B=16 (micro_b=4) peak VRAM < 5.5 GB, got {peak_gb:.2f} GB"


def test_wave3c_adaptive_local_d_gap_antibleed_and_lf_bash() -> None:
    # 1. Verify Wave-3C bash runner exists and has strict LF line endings (zero CRLF bytes!).
    sh_path = ROOT / "scripts" / "colab_run_phase3_wave3c.sh"
    assert sh_path.is_file()
    assert b"\r\n" not in sh_path.read_bytes(), f"CRLF found in {sh_path}! Must be LF only."

    # 2. Synthetic undulating multi-wrap CT cube:
    #    - Left half (x < 28): tight wrap spacing = 6 vx (air valley at d=+/-3, neighbor papyrus at d=+/-6).
    #    - Right half (x >= 28): wider wrap spacing = 11 vx (air valley at d=+/-5..6, neighbor papyrus at d=+/-11).
    #    Prediction places real ink strictly on solid papyrus (recto + neighbor wraps) with ZERO energy in true air!
    Z, H, W = 40, 64, 64
    z0 = 18.0
    zz = np.arange(Z, dtype=np.float32)[:, None, None]
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    spacing = np.where(xx < 28.0, 6.0, 11.0).astype(np.float32)

    ct_vol = np.full((Z, H, W), 25.0, dtype=np.float32)
    ct_vol += 135.0 * np.exp(-0.5 * ((zz - z0) / 0.85) ** 2)
    ct_vol += 135.0 * np.exp(-0.5 * ((zz - (z0 + spacing[None])) / 0.85) ** 2)
    ct_vol += 135.0 * np.exp(-0.5 * ((zz - (z0 - spacing[None])) / 0.85) ** 2)
    ct_vol = np.clip(ct_vol, 0.0, 255.0)

    # Balanced ink/bg pattern spanning both tight and wide wrap halves.
    roi = (yy >= 6) & (yy < 58) & (xx >= 6) & (xx < 58)
    ink_m = roi & (((yy.astype(np.int32) // 4) % 2) == 0)
    bg_m = roi & (~ink_m)

    # True ink strictly inside solid papyrus strata (zero energy in CT air < 60).
    pred_vol = np.zeros((Z, H, W), dtype=np.float32)
    for k_off in (-1, 0, 1):
        pred_vol[int(z0) + k_off, ink_m] = 0.95
    # Neighbor wrap carries its own solid-papyrus ink signal (tight half at z=12,24; wide half at z=7,29).
    for y_i in range(H):
        for x_i in range(W):
            if not ink_m[y_i, x_i]:
                continue
            sp = int(spacing[y_i, x_i])
            for z_n in (int(z0) - sp, int(z0) + sp):
                for k_off in (-1, 0, 1):
                    if 0 <= z_n + k_off < Z:
                        pred_vol[z_n + k_off, y_i, x_i] = 0.90
    # Zero out any accidental air voxel strictly below 60 CT intensity.
    pred_vol[ct_vol < 60.0] = 0.0

    sx = xx.copy()
    sy = yy.copy()
    sz = np.full((H, W), z0, dtype=np.float32)

    rep, _geom = evaluate_3d_antibleed(
        pred_vol,
        ct_vol,
        sx,
        sy,
        sz,
        ink_m,
        bg_m,
        max_offset_vx=12,
        thin_slab_half_width_vx=2,
        smooth_normal_sigma=0.5,
    )
    assert rep.air_gap_spill_ratio is not None and rep.air_gap_spill_ratio > 0.20, (
        f"Expected legacy global-scalar air_spill > 0.20 on undulating wrap, got {rep.air_gap_spill_ratio}"
    )
    assert rep.adaptive_air_gap_spill_ratio is not None and rep.adaptive_air_gap_spill_ratio < 0.05, (
        f"Expected adaptive per-column d_gap(u,v) air_spill < 0.05, got {rep.adaptive_air_gap_spill_ratio}"
    )
    assert rep.air_ray_coverage_frac is not None and rep.air_ray_coverage_frac > 0.90
    assert rep.local_d_gap_std_vx is not None and rep.local_d_gap_std_vx > 0.5

    # Exact parity between cached evaluator and evaluate_3d_antibleed (plus 3-tuple backward compat).
    cache = precompute_antibleed_ct_cache(
        ct_vol, sx, sy, sz, ink_m, bg_m, max_offset_vx=12, thin_slab_half_width_vx=2, smooth_normal_sigma=0.5
    )
    r3, l3, a3 = score_antibleed_from_cache(pred_vol, cache)
    r6, l6, a6, aa6, cov6, std6 = score_antibleed_extended_from_cache(pred_vol, cache)
    assert (r3, l3, a3) == (r6, l6, a6)
    assert abs(float(a6) - float(rep.air_gap_spill_ratio)) < 1e-4
    assert abs(float(aa6) - float(rep.adaptive_air_gap_spill_ratio)) < 1e-4
    assert abs(float(cov6) - float(rep.air_ray_coverage_frac)) < 1e-4
    assert abs(float(std6) - float(rep.local_d_gap_std_vx)) < 1e-4
