"""Phase 4 Wave-6 Prep Unit & Compliance Tests — Isometric True-Normal Hotspot Harness.

Verifies:
  1. Exact Euclidean arc-length isometry (< 1.0% metric step error) and exact 3D unit
     surface normal orthogonality (< 1e-5) on a 4.26:1 crushed elliptical cone where
     uniform Delta-theta sampling distorts horizontal spacing by > 3.0x and radial rays
     tilt > 45 deg off-normal.
  2. Sub-voxel local wrap recovery (`recover_local_wrap_surface_from_archived_ct`) on
     tightly packed wavy textured multi-wrap CT (`MAE < 0.75 vx`, `NCC > 0.95`).
  3. Cryptographic read-only `SparseRibbonVolume` invariance (`p3d_bytes_mutated == 0`),
     Turn-6 plug-in hook plumbing, and baseline 3D normal-stack physics separation
     between flat single-lamina orthogonal papyrus vs. a split delamination blister
     and high-curvature dipolar fold phantom.
  4. Targeted hotspot `256^3` sub-ribbon crop planner (`<= 2.50 mm` compliance,
     `oz >= safe_reserved_z_start`, 100% 3D coverage in <= 18 crops) and strict
     coordinate-free public sanitizer (`ZERO_HITS`).
"""

from __future__ import annotations

import json
import math
import re

import numpy as np

from vesuvius_lab.hotspot_zoom_harness import (
    calibrate_three_readers_for_t6c,
    compute_baseline_normal_stack_physics,
    extract_isometric_true_normal_stack,
    plan_targeted_hotspot_subribbon_crops,
    recover_local_wrap_surface_from_archived_ct,
    reparameterize_surface_isometric_arclength,
    sanitize_hotspot_audit_public,
    track_bilateral_ct_epidermis_and_midplane,
)
from vesuvius_lab.phase3_3d_scout import SparseRibbonVolume
from vesuvius_lab.turn6_operators import (
    fuse_epistemic_multireader_consensus,
    sample_deblurred_p3d_epidermis,
    score_normal_stack_ink_physics,
)


def test_isometric_arclength_and_true_3d_normals_on_crushed_426_ellipse() -> None:
    """4.26:1 crushed ellipse with axial cone tilt: <1% arc-step error & <1e-5 normal orthogonality."""
    a_vx = 1500.0
    b_vx = a_vx / 4.26
    z_grid = np.arange(0.0, 96.0, 1.0, dtype=np.float64)
    # Sweep from minor axis (theta=0, r=b) across flank to major axis (theta=pi/2, r=a)
    theta_grid = np.linspace(0.0, 0.5 * math.pi, 320, dtype=np.float64)
    # Exact polar radius of an ellipse with semi-axes (b along y/sin, a along x/cos) + 0.12 axial tilt
    denom = np.hypot(a_vx * np.sin(theta_grid), b_vx * np.cos(theta_grid))
    r_ellip = (a_vx * b_vx) / denom
    r_zt = r_ellip[None, :] + 0.12 * (z_grid[:, None] - 48.0)

    patch = reparameterize_surface_isometric_arclength(
        z_grid,
        theta_grid,
        r_zt,
        (2000.0, 2000.0),
        scroll="PHerc0826",
        wrap_id=1,
        voxel_um=9.362,
        arc_step_vx=1.0,
        z_step_vx=1.0,
    )

    # Uniform Delta-theta stretches/compresses a 4.26:1 ellipse by > 3.0x!
    assert patch.arclength_stretch_ratio > 3.0, f"Expected >3x stretch ratio, got {patch.arclength_stretch_ratio}"

    # Verify isometric step length along the central Z row is uniform 1.0 vx within < 1.0% (interior)
    z_mid = patch.pts_zyx.shape[0] // 2
    yx_mid = patch.pts_zyx[z_mid, :, 1:].astype(np.float64)
    ds = np.hypot(np.diff(yx_mid[:, 0]), np.diff(yx_mid[:, 1]))
    interior_ds = ds[4:-4]
    max_step_err = float(np.max(np.abs(interior_ds - 1.0)))
    assert max_step_err < 0.01, f"Isometric arc step drifted by {max_step_err:.4f} vx (> 1%)"

    # Verify unit normal length and exact orthogonality to both tangents
    n = patch.normals_zyx[2:-2, 4:-4].astype(np.float64)
    tz = patch.tangent_z_zyx[2:-2, 4:-4].astype(np.float64)
    ts = patch.tangent_s_zyx[2:-2, 4:-4].astype(np.float64)
    assert float(np.max(np.abs(np.linalg.norm(n, axis=-1) - 1.0))) < 1e-5
    assert float(np.max(np.abs(np.sum(n * ts, axis=-1)))) < 1e-5
    assert float(np.max(np.abs(np.sum(n * tz, axis=-1)))) < 1e-5

    # On a 4.26:1 ellipse flank, the umbilicus radial ray tilts > 45 deg off the true surface normal!
    assert float(np.max(patch.obliquity_deg)) > 45.0, (
        f"Expected >45 deg flank obliquity, got max={float(np.max(patch.obliquity_deg)):.2f} deg"
    )
    # Axial tilt (dr/dz = 0.12) must produce a nonzero normal Z-component!
    assert float(np.mean(np.abs(n[..., 0]))) > 0.05


def test_recover_local_wrap_surface_from_archived_ct_wavy_multiwrap() -> None:
    """Sliding-window NCC recovers exact wrap offset rho(z, theta) amidst tightly packed wavy wraps."""
    rng = np.random.default_rng(2026)
    nz, ny, nx = 96, 220, 260
    uy, ux = 110.0, -40.0  # umbilicus to the left so wrap sits at r ~ 150..210 inside [0, nx)
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    rr = np.hypot(yy - uy, xx - ux)
    th = np.arctan2(yy - uy, xx - ux)

    # Elliptical guide r_guide(theta) + 5 concentric wavy wraps spaced 8 vx apart with distinct textures
    r_guide_fn = lambda t: 175.0 + 18.0 * np.cos(2.0 * t)
    rho_wave = lambda z, t: 6.0 * np.sin(6.0 * t) + 0.08 * (z - 48.0)

    ct_vol = np.full((nz, ny, nx), 15.0, dtype=np.float32)
    wrap_offsets = [-16.0, -8.0, 0.0, 8.0, 16.0]
    for w_i, base_off in enumerate(wrap_offsets):
        r_w = r_guide_fn(th) + rho_wave(zz, th) + base_off
        dist = rr - r_w
        # Unique per-wrap fiber/grain texture pattern so wrap #2 is identifiable like real papyrus
        phase_t = 180.0 * th * (1.0 + 0.17 * w_i) + 1.3 * w_i
        phase_z = 0.65 * zz * (1.0 + 0.13 * w_i) + 0.9 * w_i
        tex = 140.0 + 48.0 * np.sin(phase_t) * np.cos(phase_z) + 32.0 * np.cos(0.42 * phase_t - 0.51 * phase_z)
        ct_vol += (tex * np.exp(-0.5 * (dist / 1.35) ** 2)).astype(np.float32)
    ct_vol = np.clip(ct_vol + rng.normal(0.0, 4.0, size=ct_vol.shape), 0.0, 255.0).astype(np.float32)

    z_sub = np.arange(8.0, 88.0, 1.0, dtype=np.float64)
    th_sub = np.linspace(-0.28, 0.28, 120, dtype=np.float64)
    rg_sub = r_guide_fn(th_sub)
    # True surface is wrap #2 (base_off = 0.0)
    r_true = rg_sub[None, :] + rho_wave(z_sub[:, None], th_sub[None, :])

    # Sample archived Wave-5 `ct_target_2d` directly along r_true
    pts_true = np.empty((z_sub.size, th_sub.size, 3), dtype=np.float32)
    pts_true[..., 0] = z_sub[:, None]
    pts_true[..., 1] = uy + r_true * np.sin(th_sub)[None, :]
    pts_true[..., 2] = ux + r_true * np.cos(th_sub)[None, :]
    from vesuvius_lab.hotspot_zoom_harness import _build_volume_sampler

    ct_target = _build_volume_sampler(ct_vol)(pts_true)

    r_rec, ncc = recover_local_wrap_surface_from_archived_ct(
        ct_vol,
        ct_target,
        z_sub,
        th_sub,
        rg_sub,
        (uy, ux),
        rho_range_vx=(-24.0, 24.0),
        rho_step_vx=1.0,
        lateral_ds=2,
        ncc_window_ds=11,
        smooth_sigma_ds=3.0,
    )
    mae_vx = float(np.mean(np.abs(r_rec[6:-6, 6:-6] - r_true[6:-6, 6:-6])))
    assert mae_vx < 0.75, f"Wrap recovery MAE too high: {mae_vx:.3f} vx"
    assert ncc > 0.95, f"Recovered CT NCC too low: {ncc:.4f}"


def test_extract_isometric_normal_stack_readonly_and_blister_vs_flat_physics() -> None:
    """Verifies SHA-256 read-only P_3d invariance, Turn-6 hooks, and blister/fold physics separation."""
    z_grid = np.arange(16.0, 80.0, 1.0, dtype=np.float64)
    theta_grid = np.linspace(-0.15, 0.15, 96, dtype=np.float64)
    r_flat = np.full((z_grid.size, theta_grid.size), 220.0, dtype=np.float64)
    patch_flat = reparameterize_surface_isometric_arclength(
        z_grid, theta_grid, r_flat, (64.0, -160.0), scroll="PHerc1545", wrap_id=18, voxel_um=9.362
    )

    # Build read-only SparseRibbonVolume P_3d and CT
    p3d = SparseRibbonVolume(brick_size=64, edge_floor=0.05, store_dtype=np.float32)
    ct_sparse = SparseRibbonVolume(brick_size=64, edge_floor=0.05, store_dtype=np.uint8)
    block_p = np.linspace(0.0, 0.8, 128 * 128 * 128, dtype=np.float32).reshape(128, 128, 128)
    block_c = np.full((128, 128, 128), 160, dtype=np.uint8)
    p3d.add_crop((0, 0, 0), block_p)
    p3d.finalize(free_accumulators=True).freeze()
    ct_sparse.write_subvolume((0, 0, 0), block_c)
    ct_sparse.freeze()
    sha_before = p3d.bytes_sha256()

    hook_calls: list[str] = []
    res = extract_isometric_true_normal_stack(
        patch_flat,
        ct_sparse,
        p3d_volume=p3d,
        nu_offsets_vx=np.arange(-8.0, 9.0, 1.0, dtype=np.float32),
        micro_refiner_fn=lambda ct, **kw: hook_calls.append("T6-A") or {"ok": True},
        normal_discriminator_fn=lambda p, ct, **kw: hook_calls.append("T6-B") or {"ok": True},
        epistemic_consensus_fn=lambda rs, **kw: hook_calls.append("T6-C") or {"ok": True},
        reader_stacks={"rv3": np.zeros((1, 4, 4), dtype=np.float32)},
    )
    assert res.p3d_bytes_mutated == 0
    assert p3d.bytes_sha256() == sha_before
    assert hook_calls == ["T6-A", "T6-B", "T6-C"]
    assert res.ct_normal_stack.shape == (17, patch_flat.pts_zyx.shape[0], patch_flat.pts_zyx.shape[1])

    # Baseline 3D normal-stack physics: flat orthogonal single lamina vs split delamination blister + fold
    nu = np.arange(-12.0, 13.0, 1.0, dtype=np.float32)
    hz, ws = patch_flat.pts_zyx.shape[:2]
    yy, xx = np.meshgrid(np.arange(hz, dtype=np.float32), np.arange(ws, dtype=np.float32), indexing="ij")
    ortho_weave = 25.0 * np.sin(0.9 * xx) + 25.0 * np.sin(0.9 * yy)
    ct_single = (180.0 + ortho_weave)[None, :, :] * np.exp(-0.5 * (nu[:, None, None] / 2.2) ** 2) + 15.0

    # Split delamination blister: two bright walls at nu=-4 and nu=+4 with dark internal air cleft at nu=0!
    ct_blister = (
        180.0 * np.exp(-0.5 * ((nu[:, None, None] + 4.0) / 1.3) ** 2)
        + 180.0 * np.exp(-0.5 * ((nu[:, None, None] - 4.0) / 1.3) ** 2)
        + 12.0
    )
    ct_blister = np.broadcast_to(ct_blister, (nu.size, hz, ws)).astype(np.float32)

    ink_hot = np.zeros((hz, ws), dtype=np.float32)
    ink_hot[16:48, 20:60] = 0.85

    phys_flat = compute_baseline_normal_stack_physics(ct_single.astype(np.float32), nu, patch_flat, ink_iso_2d=ink_hot)
    phys_blist = compute_baseline_normal_stack_physics(ct_blister, nu, patch_flat, ink_iso_2d=ink_hot)
    assert phys_blist["blister_split_cavity_frac"] > 0.90
    assert phys_flat["blister_split_cavity_frac"] < 0.05
    assert phys_flat["subsurface_orthogonal_fiber_score"] > 0.50


def test_targeted_hotspot_subribbon_crop_planner_and_public_sanitizer_zero_leakage() -> None:
    """Targeted 10x4.5mm hotspot crop plan stays <=2.5mm, reserved-Z legal, 100% coverage, <=18 crops."""
    voxel_um = 9.362
    vol_shape = (14000, 6000, 6000)
    safe_z = 9400
    z_grid = np.arange(float(safe_z + 120), float(safe_z + 120 + 480), 1.0, dtype=np.float64)
    theta_grid = np.linspace(-0.45, 0.45, 1070, dtype=np.float64)
    r_zt = 900.0 + 180.0 * np.cos(2.0 * theta_grid)[None, :] + 0.06 * (z_grid[:, None] - z_grid[0])
    patch = reparameterize_surface_isometric_arclength(
        z_grid, theta_grid, r_zt, (3000.0, 3000.0), scroll="PHerc1545", wrap_id=18, voxel_um=voxel_um
    )

    plan = plan_targeted_hotspot_subribbon_crops(
        patch,
        volume_shape_zyx=vol_shape,
        safe_reserved_z_start=safe_z,
        normal_pad_vx=20.0,
        crop_side=256,
        stride=192,
    )
    assert plan["all_compliant"] is True
    assert plan["crop_extent_um"] <= 2500.0
    assert plan["coverage_frac"] == 1.0
    assert 1 <= plan["n_crops"] <= 18, f"Expected <= 18 targeted hotspot crops, got {plan['n_crops']}"
    assert all(oz >= safe_z for oz, _, _ in plan["crop_origins_zyx"])

    pub = sanitize_hotspot_audit_public(
        scroll="PHerc1545",
        wrap_id=18,
        role="flat_weave_candidate",
        physics={"obliquity_deg_mean": 12.3, "blister_split_cavity_frac": 0.04},
        crop_plan=plan,
        s3_bricks_fetched=24,
        s3_stream_s=4.2,
    )
    pub_txt = json.dumps(pub)
    leak_re = re.compile(
        r"roi_origin_zyx|crop_origins_zyx|cube_origin_zyx|safe_reserved_z_start|winning_probe_z_s0|"
        r"z_start|z_end|z=\d{3,}|theta_range_rad|umbilicus_s0_yx|anchor_yx_s0|fourier_coeffs"
    )
    assert leak_re.search(pub_txt) is None, f"Coordinate leak detected in sanitized output: {pub_txt}"


def test_turn6_bilateral_ct_epidermis_midplane_tracking_zero_ink_args() -> None:
    """Bilateral CT-only H6A-3 tracks inner wall, outer wall, midplane (<0.35 vx MAE) & lamina thickness."""
    import inspect

    sig = list(inspect.signature(track_bilateral_ct_epidermis_and_midplane).parameters.keys())
    assert all(tok not in p.lower() for p in sig for tok in ("p3d", "ink", "prob", "pred"))

    hz, ws = 96, 160
    nu = np.arange(-12.0, 12.5, 0.5, dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(hz, dtype=np.float32), np.arange(ws, dtype=np.float32), indexing="ij")
    mid_true = 1.6 * np.sin(2.0 * math.pi * xx / 48.0) + 0.7 * np.cos(2.0 * math.pi * yy / 40.0)
    half_thick = 2.0  # 4.0 vx lamina spanning [mid_true - 2, mid_true + 2]
    # Smooth step-box papyrus sheet with orthogonal fibrovascular modulation inside the lamina
    d_in = (nu[:, None, None] - (mid_true[None, :, :] - half_thick)) / 0.45
    d_out = ((mid_true[None, :, :] + half_thick) - nu[:, None, None]) / 0.45
    lamina = (1.0 / (1.0 + np.exp(-d_in))) * (1.0 / (1.0 + np.exp(-d_out)))
    fibers = 1.0 + 0.14 * np.sin(0.9 * xx)[None, :, :] + 0.14 * np.sin(0.9 * yy)[None, :, :]
    ct_stack = (20.0 + 165.0 * lamina * fibers).astype(np.float32)

    out = track_bilateral_ct_epidermis_and_midplane(ct_stack, nu_offsets_vx=nu, voxel_um=9.362, d_max_vx=4.0)
    sl = (slice(8, -8), slice(8, -8))
    mae_mid = float(np.mean(np.abs(out["delta_nu_mid"][sl] - mid_true[sl])))
    mean_thick = float(np.mean(out["lamina_thickness_vx"][sl]))
    assert mae_mid < 0.35, f"Bilateral CT midplane MAE too high: {mae_mid:.3f} vx"
    assert 2.8 <= mean_thick <= 5.2, f"Unexpected lamina thickness: {mean_thick:.2f} vx"


def test_turn6_calibrated_three_reader_t6c_rogue_veto_and_unanimous_spine_cuda() -> None:
    """LS-calibrated 3-reader H6C-3 crushes raw rogue rv3=0.99 (<0.05) & keeps unanimous strokes."""
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h, w = 64, 64
    # Raw reader outputs on blank background: rv3 LS=0.50 -> 0.27, T3-2 & T3-2b LS=0.25 -> 0.14
    rv3 = torch.full((2, h, w), 0.27, dtype=torch.float32, device=dev)
    t32 = torch.full((2, h, w), 0.14, dtype=torch.float32, device=dev)
    t32b = torch.full((2, h, w), 0.14, dtype=torch.float32, device=dev)

    # Inject a rogue reader-v3 false positive (raw 0.99) where both adapters see blank (0.14)
    rv3[0, 10:18, 10:18] = 0.99

    # Inject a true unanimous 3.5 vx diagonal stroke where all 3 readers agree strongly
    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32, device=dev),
        torch.arange(w, dtype=torch.float32, device=dev),
        indexing="ij",
    )
    dist_line = torch.abs((yy - 40.0) - 0.6 * (xx - 32.0)) / math.sqrt(1.0 + 0.36)
    stroke = torch.exp(-0.5 * (dist_line / 1.5) ** 2)
    rv3[1] = torch.clamp(0.25 + 0.50 * (0.95 * stroke), 0.0, 1.0)
    t32[1] = torch.clamp(0.125 + 0.75 * (0.92 * stroke), 0.0, 1.0)
    t32b[1] = torch.clamp(0.125 + 0.75 * (0.90 * stroke), 0.0, 1.0)

    cal = calibrate_three_readers_for_t6c(rv3, t32, t32b, device=dev)
    res_eq = fuse_epistemic_multireader_consensus(cal, family_weights=[1.0 / 3.0] * 3, method="H6C-3")
    res_lead = fuse_epistemic_multireader_consensus(
        cal, family_weights={"reader_v3": 0.46, "t3_2_so2": 0.27, "t3_2b_fast": 0.27}, method="H6C-3"
    )

    rogue_eq = float(res_eq.consensus_prob[0, 10:18, 10:18].max().item())
    rogue_lead = float(res_lead.consensus_prob[0, 10:18, 10:18].max().item())
    spine_lead = float(res_lead.consensus_prob[1, 38:43, 30:35].max().item())
    dis_rogue = float(res_lead.epistemic_disagreement[0, 12:16, 12:16].mean().item())
    dis_spine = float(res_lead.epistemic_disagreement[1, 39:42, 31:34].mean().item())

    assert rogue_eq < 0.05, f"Equal-weight H6C-3 rogue veto failed: {rogue_eq:.4f}"
    assert rogue_lead < 0.05, f"rv3-lead [0.46,0.27,0.27] H6C-3 rogue veto failed: {rogue_lead:.4f}"
    assert spine_lead > 0.75, f"Unanimous stroke spine damped too hard: {spine_lead:.4f}"
    assert dis_rogue > 0.60 and dis_spine < 0.25


def test_turn6_end_to_end_t6a_sampler_to_t6b_readonly_and_d6_d7_separation() -> None:
    """End-to-end T6-A -> read-only sample_deblurred_p3d_epidermis -> T6-B (H5B-3) preserves SHA-256."""
    import hashlib
    from vesuvius_lab.turn6_operators import _build_t6b_3d_phantom

    nu = np.linspace(-8.0, 8.0, 17, dtype=np.float32)
    fx_ink = _build_t6b_3d_phantom("true_ink", voxel_um=9.362, seed=11)
    fx_d6 = _build_t6b_3d_phantom("D6_blister_dome", voxel_um=9.362, seed=12)
    fx_d7 = _build_t6b_3d_phantom("D7_fold_phase_halo", voxel_um=9.362, seed=13)

    p_in = fx_ink["p_3d"]
    sha_before = hashlib.sha256(np.ascontiguousarray(p_in).tobytes()).hexdigest()
    zero_delta = np.zeros(p_in.shape[1:], dtype=np.float32)
    p_thin, p_aligned = sample_deblurred_p3d_epidermis(
        p_in, zero_delta, nu_offsets_vx=fx_ink["nu_vx"], half_shell_vx=0.5, rel_offsets_vx=nu
    )
    _, ct_aligned = sample_deblurred_p3d_epidermis(
        fx_ink["ct_3d"], zero_delta, nu_offsets_vx=fx_ink["nu_vx"], half_shell_vx=0.5, rel_offsets_vx=nu
    )
    sha_after = hashlib.sha256(np.ascontiguousarray(p_in).tobytes()).hexdigest()
    assert sha_before == sha_after
    assert p_thin.shape == p_in.shape[1:]

    r_ink = score_normal_stack_ink_physics(
        p_aligned, ct_aligned, nu_offsets_vx=nu, sheet_curvature_inv_mm=fx_ink["kappa"], voxel_um=9.362, method="H6B-3"
    )
    r_d6 = score_normal_stack_ink_physics(
        fx_d6["p_3d"], fx_d6["ct_3d"], nu_offsets_vx=fx_d6["nu_vx"], sheet_curvature_inv_mm=fx_d6["kappa"], voxel_um=9.362, method="H6B-3"
    )
    r_d7 = score_normal_stack_ink_physics(
        fx_d7["p_3d"], fx_d7["ct_3d"], nu_offsets_vx=fx_d7["nu_vx"], sheet_curvature_inv_mm=fx_d7["kappa"], voxel_um=9.362, method="H6B-3"
    )
    assert r_ink.h5b3_score > 0.20
    assert r_d6.h5b3_score < 0.02 and r_d7.h5b3_score < 0.02
    assert r_ink.h5b3_score >= 10.0 * max(r_d6.h5b3_score, r_d7.h5b3_score, 1e-4)


def test_wave6_gate_selector_public_sanitizer_and_eight_panel_plate_smoke(tmp_path) -> None:
    """Zero-CU smoke test locking down Stage-0 promotion selector, zero-leakage sanitizer, and 8-panel plate renderer."""
    import json
    import sys
    from pathlib import Path

    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    from colab_eval_phase4_wave6_gate import select_promoted_wave6_consensus
    from colab_run_phase4_wave6_zoom import (
        _render_wave6_eight_panel_plate,
        sanitize_wave6_public_window_metrics,
    )

    # 1) Promotion selector: promotes h6c3_epistemic_rv3lead when composite rises within <= 0.0030 3D-AUC drop,
    #    and vetoes variants exceeding > 15.0 s/cube or > 0.0030 3D-AUC regression.
    metrics = {
        "fusion_v2_b20_2reader": {
            "PHerc1447": {"auc_3d_bandmax4": 0.9160, "sec_per_cube": 6.5},
            "PHerc0841": {"auc_3d_bandmax4": 0.8890, "sec_per_cube": 6.5},
        },
        "fusion_v2_b20_3reader": {
            "PHerc1447": {"auc_3d_bandmax4": 0.9165, "sec_per_cube": 16.2},  # Vetoed (> 15.0 s/c)
            "PHerc0841": {"auc_3d_bandmax4": 0.8895, "sec_per_cube": 16.0},
        },
        "h6c3_epistemic_equal": {
            "PHerc1447": {"auc_3d_bandmax4": 0.9050, "sec_per_cube": 8.0},  # Vetoed (> 0.0030 drop)
            "PHerc0841": {"auc_3d_bandmax4": 0.8800, "sec_per_cube": 8.0},
        },
        "h6c3_epistemic_rv3lead": {
            "PHerc1447": {"auc_3d_bandmax4": 0.9155, "sec_per_cube": 8.1},
            "PHerc0841": {"auc_3d_bandmax4": 0.8895, "sec_per_cube": 8.2},
        },
    }
    t5b = {
        "fusion_v2_b20_2reader": {"overall_auroc": 0.8200},
        "fusion_v2_b20_3reader": {"overall_auroc": 0.9500},
        "h6c3_epistemic_equal": {"overall_auroc": 0.9600},
        "h6c3_epistemic_rv3lead": {"overall_auroc": 0.8850},
    }
    promo = select_promoted_wave6_consensus(metrics, t5b)
    assert promo["promoted_consensus_mode"] == "h6c3_epistemic_rv3lead"
    assert promo["per_variant"]["fusion_v2_b20_3reader"]["non_regressing"] is False
    assert promo["per_variant"]["h6c3_epistemic_equal"]["non_regressing"] is False
    assert promo["per_variant"]["h6c3_epistemic_rv3lead"]["non_regressing"] is True

    # 2) Public sanitizer strips ALL raw unread coordinate keys
    raw_private = {
        "target_id": "PHerc0125_W19",
        "scroll": "PHerc0125",
        "wrap_id": 19,
        "role": "flat_weave_candidate",
        "voxel_um": 9.362,
        "crop_extent_um": 2396.7,
        "all_compliant": True,
        "safe_reserved_z_start": 9999,
        "umbilicus_s0_yx": [1234.5, 2345.6],
        "u_window_mm": [10.0, 22.0],
        "z_window_mm": [0.5, 5.5],
        "n_crops": 12,
        "crop_origins_zyx": [[10000, 1200, 2200]],
        "p3d_bytes_mutated": 0,
        "all_p3d_sha256_preserved": True,
        "ct_recovery_ncc": 0.921,
        "arclength_stretch_ratio": 1.08,
        "obliquity_deg_mean": 4.2,
        "sheet_curvature_p95_inv_mm": 0.42,
        "blister_split_cavity_frac": 0.01,
        "dipolar_fold_halo_score": 0.14,
        "t6a_mean_lamina_thickness_vx": 2.6,
        "h5b2_wave5_iso": 0.24,
        "h5b2_fusion3_thin": 0.29,
        "h5b2_h6c3_thin": 0.31,
        "h5b3_h6c3": {
            "h5b3_score": 0.28,
            "lateral_stationarity_score": 0.85,
            "normal_unimodality_score": 0.88,
            "blister_dome_penalty": 0.05,
            "fold_halo_penalty": 0.04,
            "subsurface_fiber_weave_score": 0.62,
            "normal_fwhm_vx": 2.8,
        },
        "h5b3_fusion3": {"h5b3_score": 0.22},
        "reader_stats_at_midplane": {
            "rv3_p99": 0.72,
            "rv3_frac_ge_05": 0.03,
            "adapters_p99": 0.64,
            "adapters_frac_ge_05": 0.02,
            "fusion3_p99": 0.70,
            "fusion3_frac_ge_05": 0.025,
            "h6c3_p99": 0.68,
            "h6c3_frac_ge_05": 0.02,
        },
        "epistemic_stats": {
            "mean_disagreement": 0.12,
            "artifact_veto_frac": 0.03,
        },
    }
    pub = sanitize_wave6_public_window_metrics(raw_private)
    pub_str = json.dumps(pub)
    for forbidden in ("umbilicus", "crop_origins", "u_window_mm", "z_window_mm", "safe_reserved_z_start", "9999", "1234.5"):
        assert forbidden not in pub_str, f"Forbidden coordinate token leaked: {forbidden}"

    # 3) 8-panel plate renderer produces valid PNG cleanly on synthetic arrays
    hz, ws = 64, 96
    rng = np.random.default_rng(7)
    ct_2d = rng.uniform(60.0, 180.0, size=(hz, ws)).astype(np.float32)
    p_2d = rng.uniform(0.0, 0.8, size=(hz, ws)).astype(np.float32)
    veto = np.zeros((32, 48), dtype=np.float32)
    veto[10:20, 15:30] = 0.75
    nu_d = np.linspace(-12.0, 12.0, 49, dtype=np.float32)
    ct_bscan = rng.uniform(20.0, 200.0, size=(49, ws)).astype(np.float32)
    h6_bscan = rng.uniform(0.0, 0.7, size=(49, ws)).astype(np.float32)
    out_png = tmp_path / "smoke_wave6_plate.png"
    _render_wave6_eight_panel_plate(
        target_id="PHerc0125_W19",
        scroll="PHerc0125",
        wrap_id=19,
        role="flat_weave_candidate",
        voxel_um=9.362,
        ct_mid_2d=ct_2d,
        ink_w5_iso=p_2d,
        rv3_thin=p_2d,
        adapters_thin=p_2d * 0.8,
        fusion3_thin=p_2d * 0.9,
        h6c3_thin=p_2d * 0.85,
        disagree_thin=p_2d * 0.4,
        veto_mask_2d=veto,
        ct_bscan=ct_bscan,
        h6c3_bscan=h6_bscan,
        nu_dense=nu_d,
        delta_in_row=np.full(ws, -1.5, dtype=np.float32),
        delta_mid_row=np.zeros(ws, dtype=np.float32),
        delta_out_row=np.full(ws, 1.5, dtype=np.float32),
        meta=raw_private,
        out_png=out_png,
    )
    assert out_png.is_file() and out_png.stat().st_size > 30_000
