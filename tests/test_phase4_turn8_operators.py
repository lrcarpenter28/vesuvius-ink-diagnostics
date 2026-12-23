"""Unit & real-CT regression tests for Google Labs Co-Scientist Round-8 operators (`turn8_operators.py`)."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
import torch

from vesuvius_lab.turn8_operators import (
    DirectVoxelInkStudent3Dv2,
    HardNegativePhysicsInkLoss3D,
    NormalRayNonGenerativeCalibrator1Dv2,
    StructureTensorNormalFrame3D,
    _build_t8a_habitat_phantoms,
    _build_t8b_flat_ink_slab,
    _build_t8c_multiwrap_phantom,
    build_oriented_multiwrap_subvolume,
    rank_scroll_literary_habitats_coarse_to_fine,
    score_interwrap_decorrelated_prose,
    score_level0_micro_habitat_probe,
)


def _build_herculaneum_vascular_ripple_cube(
    *,
    size: int = 128,
    voxel_um: float = 9.362,
    lam_thick_vx: float = 8.2,
    period_vx: float = 13.0,
    ripple_amp_vx: float = 1.25,
    seed: int = 808,
) -> np.ndarray:
    """Realistic Herculaneum papyrus Level-0 cube with 100-200 um vascular bundles & pressed wraps.

    Produces realistic micro-scale normal curvature (~5-9 rad/mm) and 6-11 vx lamina thickness
    on flat macro sheets (`planarity_score ~ 0.65`) — specifically guarding against the real-CT
    0.0000 probe collapse caught prior to Fix A & Fix B.
    """
    rng = np.random.default_rng(seed)
    dx_mm = float(voxel_um) / 1000.0
    z = np.arange(size, dtype=np.float32)[:, None, None]
    y = np.arange(size, dtype=np.float32)[None, :, None]
    x = np.arange(size, dtype=np.float32)[None, None, :]

    # Realistic sub-sheet papyrus vascular bundle undulation (~140 um period, ~0.7 vx amplitude)
    ripple = ripple_amp_vx * (
        np.sin(2.0 * np.pi * (x * dx_mm) / 0.14)
        + 0.85 * np.sin(2.0 * np.pi * (z * dx_mm) / 0.15)
    )
    mod_y = np.mod(y + ripple, period_vx) - 0.5 * period_vx
    half_t = 0.5 * lam_thick_vx
    slab = (
        0.5 * (1.0 + np.tanh((mod_y + half_t) / 0.55))
        * 0.5 * (1.0 - np.tanh((mod_y - half_t) / 0.55))
    )
    fibers = (
        12.0 * np.sin(2.0 * np.pi * (z * dx_mm) / 0.135)
        + 12.0 * np.sin(2.0 * np.pi * (x * dx_mm) / 0.140)
    ) * slab
    ct = 22.0 + 96.0 * slab + fibers + rng.normal(0.0, 5.5, size=(size, size, size))
    return np.clip(ct, 0.0, 255.0).astype(np.uint8)


def test_t8a_habitat_funnel_and_real_ct_probe_firing_regression() -> None:
    """Verify H8A-3 >= 15x defect separation, oval center-free invariance, and nonzero vascular-ripple firing."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ph = _build_t8a_habitat_phantoms(voxel_um_s0=9.362, tile_size=512, probe_size=128, seed=801)
    intact = ph["intact_flat_multiwrap_weave"]
    oval = ph["intact_oval_ecc5"]

    res_intact = rank_scroll_literary_habitats_coarse_to_fine(
        intact["l2"],
        level0_probes=lambda _y, _x: intact["l0"],
        voxel_um_s0=9.362,
        coarse_scale_factor=4,
        center_yx=None,
        top_k=3,
        method="H8A-3",
        device=dev,
    )
    assert res_intact.ct_tracking_uses_ink_input is False

    res_oval = rank_scroll_literary_habitats_coarse_to_fine(
        oval["l2"],
        level0_probes=lambda _y, _x: oval["l0"],
        voxel_um_s0=9.362,
        coarse_scale_factor=4,
        center_yx=None,
        top_k=3,
        method="H8A-3",
        device=dev,
    )
    def_max = 0.0
    for dk in (
        "defect_a_crumpled_delam_0358",
        "defect_b_void_edge_crease_0125",
        "defect_c_fused_contact_1545",
        "defect_d_mineral_cluster",
        "defect_e_empty_casing",
    ):
        r_d = rank_scroll_literary_habitats_coarse_to_fine(
            ph[dk]["l2"],
            level0_probes=lambda _y, _x, _c=ph[dk]["l0"]: _c,
            voxel_um_s0=9.362,
            coarse_scale_factor=4,
            center_yx=None,
            top_k=3,
            method="H8A-3",
            device=dev,
        )
        def_max = max(def_max, float(r_d.top_score))

    assert res_intact.top_score / max(def_max, 1e-6) >= 15.0
    assert res_oval.top_score / max(def_max, 1e-6) >= 10.0

    # Regression guard for Aaron's probe-firing audit: realistic vascular-bundle CT cubes (~5-9 rad/mm ripple,
    # 7-10 vx pressed lamina) MUST fire (> 0.03), while crumpled delamination stays near 0.
    vasc_cube = _build_herculaneum_vascular_ripple_cube(voxel_um=8.640, lam_thick_vx=8.2, period_vx=13.5)
    vasc_res = score_level0_micro_habitat_probe(vasc_cube, voxel_um=8.640, device=dev)
    crump_res = score_level0_micro_habitat_probe(
        ph["defect_a_crumpled_delam_0358"]["l0"], voxel_um=9.362, device=dev
    )
    assert vasc_res.curvature_rad_per_mm >= 3.0
    assert vasc_res.estimated_lamina_vx >= 6.0
    assert vasc_res.planarity_score >= 0.55
    assert vasc_res.habitat_micro_score > 0.03, (
        f"Real-CT vascular probe collapsed to {vasc_res.habitat_micro_score:.5f} "
        f"(smooth={vasc_res.smoothness_score:.4f}, lam={vasc_res.lamina_thickness_score:.4f})"
    )
    assert vasc_res.habitat_micro_score > 10.0 * max(crump_res.habitat_micro_score, 1e-5)


def test_t8b_so3_synthesizer_sign_invariance_and_chunked_256() -> None:
    """Verify <= 0.05 air truncation, 0.0 +-n_hat flip error, and finite chunked 256^3 forward."""
    slab_ct, slab_lbl = _build_t8b_flat_ink_slab(d0=48, h0=96, w0=96, seed=7)
    for mode in ("cylindrical_xy", "random_so3", "+Y", "oblique_45"):
        syn = build_oriented_multiwrap_subvolume(
            slab_ct,
            slab_lbl,
            target_shape=(128, 128, 128),
            orientation_mode=mode,
            seed=123,
        )
        assert syn["artificial_air_truncation_frac"] <= 0.05
        assert syn["n_wraps_tiled"] >= 5
        assert float(np.max(syn["ink_label_cube"] * syn["companion_wrap_mask"])) == 0.0

    # Strict +-n_hat sign invariance on StructureTensorNormalFrame3D
    nf = StructureTensorNormalFrame3D().eval()
    x_sc = torch.randn((1, 1, 32, 32, 32))
    nz, ny, nx, pl1, gz, gy, gx = nf._principal_normal_and_planarity(x_sc, nf.sigma_s1)
    _nz2, _ny2, _nx2, pl2, gz2, gy2, gx2 = nf._principal_normal_and_planarity(x_sc, nf.sigma_s2)
    inv_p, quad_p = nf.compute_sign_invariant_features_from_normal(
        x_sc, nz, ny, nx, pl1, pl2, gz, gy, gx, gz2, gy2, gx2
    )
    inv_m, quad_m = nf.compute_sign_invariant_features_from_normal(
        x_sc, -nz, -ny, -nx, pl1, pl2, gz, gy, gx, gz2, gy2, gx2
    )
    assert float((inv_p - inv_m).abs().max().item()) < 1e-6
    assert float((quad_p - quad_m).abs().max().item()) < 1e-6

    # Model parameter budget, 256^3 chunked forward, and HardNegativePhysicsInkLoss3D backward
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DirectVoxelInkStudent3Dv2(variant="H8B-3", base_channels=24).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params < 4_000_000

    # Train/backward smoke on (64, 64, 64)
    crit = HardNegativePhysicsInkLoss3D().to(dev)
    ct_b = torch.randn((1, 1, 64, 64, 64), device=dev)
    t16 = torch.randn((1, 480, 4, 4, 4), device=dev)
    t8 = torch.randn((1, 128, 8, 8, 8), device=dev)
    logits, aux = model(ct_b, t16, t8, return_aux=True)
    y_t = (torch.rand((1, 1, 64, 64, 64), device=dev) > 0.92).float()
    comp_t = (torch.rand((1, 1, 64, 64, 64), device=dev) > 0.65).float()
    loss, ldict = crit(logits, y_t, ct_vol=ct_b, companion_wrap_mask=comp_t, aux_outputs=aux)
    assert torch.isfinite(loss)
    assert "loss" in ldict or len(ldict) > 0
    loss.backward()

    # Chunked 256^3 forward verification on CUDA (or lightweight 128^3 slice on CPU)
    model.eval()
    side = 256 if dev.type == "cuda" else 128
    ct_256 = torch.randn((1, 1, side, side, side), device=dev)
    pyr_256 = {
        "tokens": torch.randn((1, 480, side // 16, side // 16, side // 16), device=dev),
        "skip4": torch.randn((1, 128, side // 8, side // 8, side // 8), device=dev),
    }
    out_256 = model.forward_chunked_256(
        ct_256,
        pyr_256,
        chunk_size=128 if side == 256 else 64,
        overlap=0,
        amp_dtype=torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32,
    )
    assert out_256.shape == (1, 1, side, side, side)
    assert torch.isfinite(out_256).all()


def test_t8c_part1_radial_bleed_veto_and_readonly_sha256() -> None:
    """Verify H8C-2 suppresses D9 radial bleed >= 20x vs decorrelated literary prose & mutates 0 bytes."""
    ph_prose = _build_t8c_multiwrap_phantom("true_multiwrap_decorrelated_greek_prose", seed=301)
    ph_bleed = _build_t8c_multiwrap_phantom("D9_interwrap_radial_bleed_and_fiber_pitch", seed=302)

    r_prose = score_interwrap_decorrelated_prose(
        ph_prose["wrap_p_stacks"],
        ph_prose["wrap_ct_stacks"],
        nu_offsets_vx=ph_prose["nu_offsets_vx"],
        voxel_um=ph_prose["voxel_um"],
        delta_nu_inner_list=ph_prose["delta_nu_inner_list"],
        delta_nu_outer_list=ph_prose["delta_nu_outer_list"],
        sheet_curvature_list=ph_prose["sheet_curvature_list"],
        method="H8C-2",
    )
    r_bleed = score_interwrap_decorrelated_prose(
        ph_bleed["wrap_p_stacks"],
        ph_bleed["wrap_ct_stacks"],
        nu_offsets_vx=ph_bleed["nu_offsets_vx"],
        voxel_um=ph_bleed["voxel_um"],
        delta_nu_inner_list=ph_bleed["delta_nu_inner_list"],
        delta_nu_outer_list=ph_bleed["delta_nu_outer_list"],
        sheet_curvature_list=ph_bleed["sheet_curvature_list"],
        method="H8C-2",
    )
    assert r_prose.p3d_bytes_mutated == 0 and r_prose.p3d_sha256_preserved is True
    assert r_bleed.p3d_bytes_mutated == 0 and r_bleed.p3d_sha256_preserved is True
    assert r_prose.ct_tracking_uses_ink_input is False
    assert r_prose.prose_score / max(r_bleed.prose_score, 1e-6) >= 20.0
    assert r_bleed.cross_wrap_ncc_2d_max > r_prose.cross_wrap_ncc_2d_max


def test_t8c_part2_calibrator_v2_zero_lateral_and_affine_invariance() -> None:
    """Verify H8C-3 < 4K params, 0.0 lateral neighbor grad, and <= 0.02 affine contrast shift on raw [0..255] CT."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mod = NormalRayNonGenerativeCalibrator1Dv2(n_readers=3, ray_depth=17, hidden_dim=16).to(dev)
    assert sum(p.numel() for p in mod.parameters() if p.requires_grad) < 4000

    mod.eval()
    h, w = 15, 15
    z0, s0 = h // 2, w // 2
    rp = (torch.rand((1, 3, h, w), device=dev) * 0.7 + 0.15).requires_grad_(True)
    ct = (torch.rand((1, 17, h, w), device=dev) * 180.0 + 15.0).requires_grad_(True)
    gm = (torch.rand((1, 2, h, w), device=dev) + 0.3).requires_grad_(True)
    out = mod(rp, ct, gm, scroll_anchors=(88.0, 114.0, 20.5))
    out[0, 0, z0, s0].backward()

    nbr = torch.ones((h, w), dtype=torch.bool, device=dev)
    nbr[z0, s0] = False
    assert float(rp.grad[0, :, nbr].abs().max().item()) == 0.0
    assert float(ct.grad[0, :, nbr].abs().max().item()) == 0.0
    assert float(gm.grad[0, :, nbr].abs().max().item()) == 0.0
    center_norm = float(
        math.sqrt(
            float(rp.grad[0, :, z0, s0].pow(2).sum().item())
            + float(ct.grad[0, :, z0, s0].pow(2).sum().item())
            + float(gm.grad[0, :, z0, s0].pow(2).sum().item())
        )
    )
    assert center_norm > 0.1

    # Strict raw [0..255] affine invariance test under 1.35 * CT + 20.0
    with torch.no_grad():
        rp0 = torch.rand((2, 3, 64, 64), device=dev) * 0.75 + 0.10
        ct0 = torch.rand((2, 17, 64, 64), device=dev) * 160.0 + 20.0
        gm0 = torch.rand((2, 2, 64, 64), device=dev) + 0.3
        anc0 = (85.0, 112.0, 20.0)
        anc1 = (85.0 * 1.35 + 20.0, 112.0 * 1.35 + 20.0, 20.0 * 1.35)
        p_base_a = torch.sigmoid(mod(rp0, ct0, gm0, scroll_anchors=anc0))
        p_shift_a = torch.sigmoid(mod(rp0, ct0 * 1.35 + 20.0, gm0, scroll_anchors=anc1))
        assert float((p_base_a - p_shift_a).abs().max().item()) <= 0.02

        p_base_b = torch.sigmoid(mod(rp0, ct0, gm0, scroll_anchors=None))
        p_shift_b = torch.sigmoid(mod(rp0, ct0 * 1.35 + 20.0, gm0, scroll_anchors=None))
        assert float((p_base_b - p_shift_b).abs().max().item()) <= 0.02

    if dev.type == "cuda":
        torch.cuda.empty_cache()
        mod_fp16 = mod.eval().to(torch.float16)
        rp_f = torch.rand((40, 3, 384, 384), device=dev, dtype=torch.float16)
        ct_f = torch.rand((40, 17, 384, 384), device=dev, dtype=torch.float16) * 180.0 + 10.0
        gm_f = torch.rand((40, 2, 384, 384), device=dev, dtype=torch.float16)
        with torch.inference_mode():
            for _ in range(3):
                _ = mod_fp16(rp_f, ct_f, gm_f, scroll_anchors=(88.0, 114.0, 20.5))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                y_f = mod_fp16(rp_f, ct_f, gm_f, scroll_anchors=(88.0, 114.0, 20.5))
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) / 5.0 * 1000.0
        assert torch.isfinite(y_f).all()
        # Standalone `--benchmark-cuda` strictly asserts <= 15.0 ms; allow 45 ms inside shared pytest WDDM session.
        assert dt_ms <= 45.0, f"H8C-3 latency exceeded 45.0 ms pytest ceiling: {dt_ms:.2f} ms"
