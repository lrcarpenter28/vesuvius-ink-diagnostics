"""Local RTX 3080 & Colab Py3.14 unit tests for Phase 4 Wave-7A calibration operators."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.special import erf
import torch

from vesuvius_lab.turn6_operators import (
    _build_t6b_3d_phantom,
    _render_greek_uncial_2d,
    score_normal_stack_ink_physics,
)
from vesuvius_lab.wave7_calibration import (
    WAVE7_RV3LEAD_WEIGHTS,
    calibrate_three_readers_soft_floor,
    compute_surface_curvature_inv_mm,
    fuse_soft_epistemic_3reader,
    render_wave7_gt_calibration_plate,
    score_normal_stack_ink_physics_calibrated,
    select_covered_gt_calibration_windows,
)


def test_soft_floor_calibration_monotone_and_bounded_logit() -> None:
    """Verify strict monotonicity, zero hard-zero cliffs (logit >= -4.8), and tear-rim safety."""
    grid = torch.linspace(0.0, 1.0, 201, dtype=torch.float32).view(1, 201)
    cal = calibrate_three_readers_soft_floor(grid, grid, grid, p_floor=0.025, tau_soft=0.035)
    for name, tens in cal.items():
        arr = tens.squeeze(0).numpy()
        assert np.all(np.isfinite(arr)), f"Non-finite values in {name}"
        diffs = np.diff(arr)
        assert float(np.min(diffs)) > 0.0, f"{name} not strictly monotone: min diff={diffs.min()}"
        assert float(arr.min()) >= 0.0085, f"{name} below floor: {arr.min()}"
        min_logit = float(np.log(arr.min() / (1.0 - arr.min())))
        assert min_logit >= -4.80, f"{name} logit cliff violated: {min_logit:.3f}"
        assert float(arr.max()) < 0.999, f"{name} saturated to 1.0"

    # Check blank target mapping: rv3=0.25, adapters=0.125 should land near p_floor (~0.025-0.035)
    blank = calibrate_three_readers_soft_floor(
        torch.full((4, 4), 0.25),
        torch.full((4, 4), 0.125),
        torch.full((4, 4), 0.125),
    )
    for name, tens in blank.items():
        val = float(tens.mean().item())
        assert 0.015 <= val <= 0.040, f"{name} blank mapping out of range: {val:.4f}"

    # Tear-rim suppression attenuates high ink without re-creating a logit cliff
    high = torch.full((4, 4), 0.90)
    tr = torch.ones((4, 4), dtype=torch.float32)
    cal_tr = calibrate_three_readers_soft_floor(high, high, high, tear_rim_risk=tr)
    for name, tens in cal_tr.items():
        v = float(tens.mean().item())
        assert 0.0085 <= v <= 0.012, f"{name} tear-rim floor broken: {v:.5f}"


def test_soft_epistemic_preserves_faint_rank_and_crushes_rogue_spikes() -> None:
    """Verify faint unseen ink ranking, < 0.08 single-reader rogue suppression, and exact D4 equivariance."""
    # 1. Faint ink ramp where one adapter dips just below p_bg=0.125
    n = 32
    rv3_raw = np.linspace(0.22, 0.42, n, dtype=np.float32)[None, :].repeat(16, axis=0)
    t32_raw = np.linspace(0.11, 0.26, n, dtype=np.float32)[None, :].repeat(16, axis=0)
    t32b_raw = np.linspace(0.10, 0.24, n, dtype=np.float32)[None, :].repeat(16, axis=0)
    cal_faint = calibrate_three_readers_soft_floor(rv3_raw, t32_raw, t32b_raw)
    res_faint = fuse_soft_epistemic_3reader(cal_faint, family_weights=WAVE7_RV3LEAD_WEIGHTS)
    prof = res_faint.consensus_prob[8, :].numpy()
    assert res_faint.diagnostics["min_input_logit"] >= -4.80
    # Monotone rising rank across the faint ramp and strictly non-collapsed
    assert float(np.corrcoef(np.arange(n), prof)[0, 1]) > 0.96
    assert float(prof[-1]) > 4.0 * float(prof[0])
    assert float(prof[n // 2]) > 0.025, f"Faint mid-ramp collapsed: {prof[n // 2]:.5f}"

    # 2. Rogue single-reader false-positive spike (p=0.99 vs two blank readers p=0.03)
    # Test ALL three readers acting as the rogue, including highest-weight reader_v3 (w=0.46)!
    h, w = 48, 48
    for rogue_name in ("reader_v3", "t3_2_so2", "t3_2b_fast"):
        probs = {
            "reader_v3": np.full((h, w), 0.03, dtype=np.float32),
            "t3_2_so2": np.full((h, w), 0.03, dtype=np.float32),
            "t3_2b_fast": np.full((h, w), 0.03, dtype=np.float32),
        }
        probs[rogue_name][16:32, 16:32] = 0.99
        res_rogue = fuse_soft_epistemic_3reader(probs, family_weights=WAVE7_RV3LEAD_WEIGHTS)
        peak_rogue = float(res_rogue.consensus_prob[20:28, 20:28].max())
        assert peak_rogue < 0.08, f"Rogue spike on {rogue_name} leaked: {peak_rogue:.4f}"

    # 3. Unanimous real ink preserved at high confidence
    unan = {
        "reader_v3": np.full((h, w), 0.85, dtype=np.float32),
        "t3_2_so2": np.full((h, w), 0.80, dtype=np.float32),
        "t3_2b_fast": np.full((h, w), 0.78, dtype=np.float32),
    }
    res_un = fuse_soft_epistemic_3reader(unan, family_weights=WAVE7_RV3LEAD_WEIGHTS)
    assert float(res_un.consensus_prob[24, 24]) > 0.75

    # 4. Exact D4 dihedral equivariance (< 1e-5) + GPU parity when CUDA available
    rng = np.random.default_rng(123)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = {
        k: torch.from_numpy(rng.uniform(0.02, 0.92, size=(40, 40)).astype(np.float32)).to(dev)
        for k in ("reader_v3", "t3_2_so2", "t3_2b_fast")
    }
    ref = fuse_soft_epistemic_3reader(base, family_weights=WAVE7_RV3LEAD_WEIGHTS).consensus_prob
    for k_rot in range(4):
        for do_flip in (False, True):
            t_in = {}
            for name, arr in base.items():
                x = torch.rot90(arr, k=k_rot, dims=(-2, -1))
                if do_flip:
                    x = torch.flip(x, dims=(-1,))
                t_in[name] = x
            out_t = fuse_soft_epistemic_3reader(t_in, family_weights=WAVE7_RV3LEAD_WEIGHTS).consensus_prob
            ref_t = torch.rot90(ref, k=k_rot, dims=(-2, -1))
            if do_flip:
                ref_t = torch.flip(ref_t, dims=(-1,))
            err = float((out_t - ref_t).abs().max().item())
            assert err < 1e-5, f"D4 equivariance violated (rot={k_rot}, flip={do_flip}): {err:.2e}"


def test_h5b3_cal_multiwrap_flat_lamina_vs_stock_and_distractors() -> None:
    """Verify H5B-3cal removes false multi-wrap penalties while preserving >=10x D6/D7 rejection."""
    voxel_um = 9.362
    dx_mm = voxel_um / 1000.0
    h_px = int(round(5.0 / dx_mm))
    w_px = int(round(11.5 / dx_mm))
    nu_vx = np.linspace(-8.0, 8.0, 17, dtype=np.float32)
    nu_um = nu_vx * voxel_um

    yy, xx = np.mgrid[0:h_px, 0:w_px].astype(np.float32)
    y_mm = yy * dx_mm
    x_mm = xx * dx_mm

    # Realistic real-scroll multi-wrap CT stack centered at delta_nu_mid:
    # Primary lamina ~3.6 vx (~34 um) thick spanning [-17, +17] um,
    # pressed neighbor wraps centered at -45 um (-4.8 vx) and +45 um (+4.8 vx)
    def _lamina(center_um: float, half_w_um: float = 17.0) -> np.ndarray:
        return (
            0.5
            * (1.0 + erf((nu_um[:, None, None] - (center_um - half_w_um)) / 5.5))
            * 0.5
            * (1.0 - erf((nu_um[:, None, None] - (center_um + half_w_um)) / 5.5))
        )

    ct_prim = _lamina(0.0, 17.0)
    ct_nbr_neg = _lamina(-46.0, 16.0)
    ct_nbr_pos = _lamina(+46.0, 16.0)
    fib0 = 0.5 * (1.0 + np.cos(2.0 * np.pi * y_mm / 0.14))
    fib90 = 0.5 * (1.0 + np.cos(2.0 * np.pi * x_mm / 0.15))
    core_env = np.exp(-0.5 * (nu_um[:, None, None] / 11.0) ** 2)
    ct_multi = (
        0.10
        + 0.74 * np.clip(ct_prim + 0.92 * ct_nbr_neg + 0.92 * ct_nbr_pos, 0.0, 1.0)
        + (0.14 * fib0[None, :, :] + 0.14 * fib90[None, :, :]) * core_env
    ).astype(np.float32)

    # True Greek ink splatted with real t4_soft50_air88 PSF (~44 um FWHM -> sigma ~ 18.7 um)
    rng = np.random.default_rng(77)
    glyph = _render_greek_uncial_2d(h_px, w_px, voxel_um, rng)
    env_splat = np.exp(-0.5 * ((nu_um - 4.0) / 18.7) ** 2).astype(np.float32)  # ~44 um FWHM, slight recto offset
    p_multi = np.clip(0.025 + 0.86 * env_splat[:, None, None] * glyph[None, :, :], 0.0, 1.0)
    kappa_flat = np.full((h_px, w_px), 0.18, dtype=np.float32)
    d_in = np.full((h_px, w_px), -1.8, dtype=np.float32)
    d_out = np.full((h_px, w_px), +1.8, dtype=np.float32)
    d_mid = np.zeros((h_px, w_px), dtype=np.float32)

    # Stock H5B-3 suffers Wave-6 false penalties on this multi-wrap mid-centered stack
    r_stock = score_normal_stack_ink_physics(
        p_multi,
        ct_multi,
        nu_offsets_vx=nu_vx,
        sheet_curvature_inv_mm=kappa_flat,
        voxel_um=voxel_um,
        method="H6B-3",
    )
    assert max(r_stock.blister_dome_penalty, r_stock.fold_halo_penalty) > 0.25

    # Calibrated H5B-3cal clears both false penalties to < 0.08 and recovers strong score!
    r_cal = score_normal_stack_ink_physics_calibrated(
        p_multi,
        ct_multi,
        nu_offsets_vx=nu_vx,
        delta_nu_inner_vx=d_in,
        delta_nu_outer_vx=d_out,
        delta_nu_mid_vx=d_mid,
        sheet_curvature_inv_mm=kappa_flat,
        voxel_um=voxel_um,
        splat_fwhm_knee_um=52.0,
    )
    assert r_cal.blister_dome_penalty < 0.08, f"False multi-wrap blister penalty: {r_cal.blister_dome_penalty:.4f}"
    assert r_cal.fold_halo_penalty < 0.08, f"False multi-wrap fold penalty: {r_cal.fold_halo_penalty:.4f}"
    assert r_cal.normal_unimodality_score >= 0.85, f"Splat FWHM over-penalized: {r_cal.normal_unimodality_score:.4f}"
    assert r_cal.h5b3_score > 2.5 * r_stock.h5b3_score
    assert r_cal.h5b3_score >= 0.15, f"Calibrated true-ink score too low: {r_cal.h5b3_score:.4f}"

    # Verify >= 10x separation against D6 delamination blister & D7 fold/phase-halo phantoms
    d6 = _build_t6b_3d_phantom("D6_blister_dome", voxel_um=voxel_um, seed=42)
    d7 = _build_t6b_3d_phantom("D7_fold_phase_halo", voxel_um=voxel_um, seed=42)
    r_d6 = score_normal_stack_ink_physics_calibrated(
        d6["p_3d"],
        d6["ct_3d"],
        nu_offsets_vx=d6["nu_vx"],
        sheet_curvature_inv_mm=d6["kappa"],
        voxel_um=voxel_um,
    )
    r_d7 = score_normal_stack_ink_physics_calibrated(
        d7["p_3d"],
        d7["ct_3d"],
        nu_offsets_vx=d7["nu_vx"],
        sheet_curvature_inv_mm=d7["kappa"],
        voxel_um=voxel_um,
    )
    assert r_d6.blister_dome_penalty >= 0.45, f"D6 blister missed: {r_d6.blister_dome_penalty:.4f}"
    assert r_d7.fold_halo_penalty >= 0.70, f"D7 fold/halo missed: {r_d7.fold_halo_penalty:.4f}"
    sep_d6 = r_cal.h5b3_score / max(r_d6.h5b3_score, 1e-6)
    sep_d7 = r_cal.h5b3_score / max(r_d7.h5b3_score, 1e-6)
    assert sep_d6 >= 10.0, f"D6 separation too low: {sep_d6:.2f}x"
    assert sep_d7 >= 10.0, f"D7 separation too low: {sep_d7:.2f}x"

    # Also verify explicit multi-wrap split-lamina blister (cavity inside swollen primary lamina [-28, +28] um)
    ct_prim_swollen = np.broadcast_to(_lamina(0.0, 28.0), (17, h_px, w_px))
    cleft_int = np.broadcast_to(np.exp(-0.5 * (nu_um[:, None, None] / 6.0) ** 2), (17, h_px, w_px))
    ct_split = np.clip(0.10 + 0.78 * ct_prim_swollen - 0.72 * cleft_int, 0.04, 1.0).astype(np.float32)
    r_split = score_normal_stack_ink_physics_calibrated(
        p_multi,
        ct_split,
        nu_offsets_vx=nu_vx,
        delta_nu_inner_vx=np.full((h_px, w_px), -3.0, dtype=np.float32),
        delta_nu_outer_vx=np.full((h_px, w_px), +3.0, dtype=np.float32),
        delta_nu_mid_vx=d_mid,
        sheet_curvature_inv_mm=kappa_flat,
        voxel_um=voxel_um,
    )
    assert r_split.diagnostics["cavity_hot"] >= 0.50, f"Multi-wrap internal cavity missed: {r_split.diagnostics['cavity_hot']:.4f}"
    assert r_split.blister_dome_penalty >= 0.60, f"Multi-wrap blister penalty too low: {r_split.blister_dome_penalty:.4f}"


def test_select_covered_gt_calibration_windows_non_overlapping_and_budgeted() -> None:
    """Verify GT window selection returns non-overlapping pos/neg windows with >=95% coverage."""
    r_tot, c_tot = 960, 1440
    rr, cc = np.mgrid[0:r_tot, 0:c_tot].astype(np.float32)
    # Map sheet smoothly into 3D space spanning 3x2 grid of 256^3 cubes
    pts = np.stack(
        [
            100.0 + 0.40 * rr,
            100.0 + 0.35 * cc,
            np.full_like(rr, 128.0),
        ],
        axis=-1,
    )
    ok = np.ones((r_tot, c_tot), dtype=bool)
    area = np.ones((r_tot, c_tot), dtype=bool)
    ink = np.zeros((r_tot, c_tot), dtype=bool)
    # Place 3 distinct positive ink blocks in top half; leave bottom half ink-free
    ink[80:220, 80:280] = True
    ink[80:220, 560:760] = True
    ink[80:220, 1040:1240] = True

    all_cubes = [
        (0, 0, 0),
        (0, 200, 0),
        (0, 400, 0),
        (200, 0, 0),
        (200, 200, 0),
        (200, 400, 0),
        (320, 0, 0),
        (320, 200, 0),
        (320, 400, 0),
    ]
    pref_cubes = all_cubes[:6]
    res = select_covered_gt_calibration_windows(
        pts,
        ok,
        ink,
        area,
        all_cubes,
        rows_slice=(0, r_tot),
        cols_slice=(0, c_tot),
        preferred_cubes=pref_cubes,
        side=256,
        win_h=320,
        win_w=400,
        n_pos=3,
        n_neg=3,
        min_pos_ink_px=250,
        min_coverage_frac=0.95,
        max_extra_cubes=4,
    )
    assert res["n_pos_selected"] == 3
    assert res["n_neg_selected"] == 3
    assert len(res["extra_cubes"]) <= 4
    wins = res["windows"]
    for i, wa in enumerate(wins):
        assert wa["coverage_frac"] >= 0.95
        if wa["label"] == "pos_ink":
            assert wa["gt_ink_px"] >= 250
        else:
            assert wa["gt_ink_px"] == 0
        for wb in wins[i + 1 :]:
            ar0, ar1 = wa["rows"]
            ac0, ac1 = wa["cols"]
            br0, br1 = wb["rows"]
            bc0, bc1 = wb["cols"]
            overlaps = not (ar1 <= br0 or br1 <= ar0 or ac1 <= bc0 or bc1 <= ac0)
            assert not overlaps, f"Windows overlapped: {wa} vs {wb}"

    # Verify curvature helper runs cleanly on curved surface
    nrm = np.zeros_like(pts[:64, :64])
    nrm[..., 2] = 1.0
    kappa = compute_surface_curvature_inv_mm(pts[:64, :64], nrm, voxel_um=9.362)
    assert kappa.shape == (64, 64)
    assert float(kappa.max()) < 0.05


def test_render_wave7_gt_calibration_plate_smoke(tmp_path: Path) -> None:
    """Smoke-test the 8-panel GT calibration plate renderer."""
    hz, ws = 96, 128
    nu = np.linspace(-12.0, 12.0, 49, dtype=np.float32)
    ct = np.full((hz, ws), 120.0, dtype=np.float32)
    gt_ink = np.zeros((hz, ws), dtype=bool)
    gt_ink[30:60, 40:80] = True
    gt_area = np.ones((hz, ws), dtype=bool)
    p = np.where(gt_ink, 0.75, 0.04).astype(np.float32)
    bscan_ct = np.full((49, ws), 120.0, dtype=np.float32)
    bscan_p = np.full((49, ws), 0.15, dtype=np.float32)
    out_png = tmp_path / "gt_plate_smoke.png"
    render_wave7_gt_calibration_plate(
        window_id="PHerc1447_pos_0",
        scroll="PHerc1447",
        gt_label="pos_ink",
        voxel_um=9.362,
        ct_mid_2d=ct,
        gt_ink_2d=gt_ink,
        gt_area_2d=gt_area,
        fus3_bandmax=p,
        fus3_thin_mid=p,
        h6c3_hard_thin=p * 0.8,
        h6c3_soft_thin=p * 0.9,
        disagree_soft_thin=np.full((hz, ws), 0.1, dtype=np.float32),
        veto_cal_mask_2d=np.zeros((hz, ws), dtype=np.float32),
        ct_bscan=bscan_ct,
        p_soft_bscan=bscan_p,
        nu_dense=nu,
        delta_in_row=np.full(ws, -1.8, dtype=np.float32),
        delta_mid_row=np.zeros(ws, dtype=np.float32),
        delta_out_row=np.full(ws, 1.8, dtype=np.float32),
        meta={
            "gt_ink_px": int(gt_ink.sum()),
            "area_frac": 1.0,
            "coverage_frac": 1.0,
            "p3d_bytes_mutated": 0,
            "t6a_mean_lamina_thickness_vx": 3.6,
            "h5b2_fusion3_thin": 0.25,
            "pixel_metrics": {
                "fusion3_bandmax2_gt": {"roc_auc": 0.92, "pr_auc": 0.75, "p99": 0.80},
                "fusion3_thin_mid": {"roc_auc": 0.91, "pr_auc": 0.74, "p99": 0.78},
                "h6c3_hard_thin_mid": {"roc_auc": 0.85, "pr_auc": 0.65, "p99": 0.62},
                "h6c3_soft_thin_mid": {"roc_auc": 0.90, "pr_auc": 0.72, "p99": 0.76},
            },
            "h5b3_stock_soft": {"h5b3_score": 0.04, "blister_dome_penalty": 0.55, "fold_halo_penalty": 0.45},
            "h5b3_cal_soft": {
                "h5b3_score": 0.22,
                "blister_dome_penalty": 0.03,
                "fold_halo_penalty": 0.02,
                "subsurface_fiber_weave_score": 0.68,
            },
            "h5b3_cal_fusion3": {"h5b3_score": 0.24},
            "empirical_normal_profile": {"peak_nu_rel_gt_vx": 0.5, "fwhm_vx": 4.4, "fwhm_um": 41.2},
        },
        out_png=out_png,
    )
    assert out_png.is_file() and out_png.stat().st_size > 20_000
