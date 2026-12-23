"""Deterministic unit tests for Janko (2016) adapted papyrology features."""

from __future__ import annotations

import math

import numpy as np

from vesuvius_lab.janko_papyrology_features import (
    audit_winding_circumference_decline,
    compute_columnar_vacat_and_line_layout_features,
    compute_micro_hole_vs_ink_features,
    detect_kollesis_paired_signature,
    detect_sovrapposti_sottoposti_layer_jumps,
)


def _make_papyrus_slab(
    d_nu: int = 21,
    h_z: int = 128,
    w_u: int = 128,
    voxel_um: float = 9.362,
    seed: int = 42,
) -> np.ndarray:
    """Create a realistic flat synthetic papyrus slab with horizontal recto + vertical verso weave."""
    rng = np.random.default_rng(seed)
    zz, uu = np.meshgrid(np.arange(h_z, dtype=np.float32), np.arange(w_u, dtype=np.float32), indexing="ij")
    slab = np.full((d_nu, h_z, w_u), 18.0, dtype=np.float32)

    mid = d_nu // 2
    half_t = max(2, int(round(36.0 / voxel_um)))
    recto_wave = 14.0 * np.sin(2.0 * np.pi * zz * voxel_um / 70.0)
    verso_wave = 10.0 * np.sin(2.0 * np.pi * uu * voxel_um / 85.0)

    for nu in range(max(0, mid - half_t), min(d_nu, mid + half_t + 1)):
        if nu <= mid:
            slab[nu] = 112.0 + recto_wave
        else:
            slab[nu] = 108.0 + verso_wave

    slab += rng.normal(0.0, 2.0, size=slab.shape).astype(np.float32)
    return np.clip(slab, 0.0, 255.0).astype(np.float32)


def test_micro_hole_vs_ink_separates_pinhole_trap_and_fold_from_intact_ink() -> None:
    for voxel_um in (9.362, 8.640):
        d_nu, h_z, w_u = 35, 160, 192
        slab = _make_papyrus_slab(d_nu=d_nu, h_z=h_z, w_u=w_u, voxel_um=voxel_um, seed=7)
        mid = d_nu // 2
        half_t = max(2, int(round(36.0 / voxel_um)))
        zz, uu = np.meshgrid(np.arange(h_z, dtype=np.float32), np.arange(w_u, dtype=np.float32), indexing="ij")

        # Region A: True thin surface carbon ink on top of intact horizontal recto fibers
        ink_mask = (np.abs(zz - 45.0) <= 2.5) & (uu >= 25.0) & (uu <= 60.0)
        top_nu = max(1, mid - half_t)
        slab[top_nu - 1 : top_nu + 1, ink_mask] += 24.0

        # Region B: Janko sub-aperture micro-hole (~65 um diameter pinhole light-trap + bright CT rim)
        hole_r_px = max(2.5, 34.0 / voxel_um)
        dist_b = np.hypot(zz - 45.0, uu - 125.0)
        hole_mask = dist_b <= hole_r_px
        rim_mask = (dist_b > hole_r_px) & (dist_b <= hole_r_px + 1.5)
        slab[:, hole_mask] = 14.0  # missing parenchyma core
        slab[top_nu : top_nu + 2, rim_mask] += 30.0  # phase-contrast boundary rim

        # Region C: Steep ~45-deg smooth surface fold ramp across bottom-right quadrant (intact sheet)
        fold_mask = (zz >= 110.0) & (zz <= 145.0) & (uu >= 116.0) & (uu <= 134.0)
        for u_col in range(110, 141):
            shift = int(round((u_col - 125) * 0.90))
            c_mid = int(np.clip(mid + shift, half_t + 1, d_nu - half_t - 2))
            slab[:, 100:155, u_col] = 18.0
            slab[c_mid - half_t : c_mid + half_t + 1, 100:155, u_col] = 112.0

        # Equal raw neural ink probability across A, B, and C to verify pure physical separation
        ink_prob = np.full((h_z, w_u), 0.05, dtype=np.float32)
        ink_prob[ink_mask] = 0.80
        ink_prob[hole_mask] = 0.80
        ink_prob[fold_mask] = 0.80

        res = compute_micro_hole_vs_ink_features(slab, ink_prob_2d=ink_prob, voxel_um=voxel_um)
        assert res.input_bytes_mutated == 0
        assert res.weighted_ink_prob_2d is not None

        a_hole = float(res.micro_hole_prob[ink_mask].mean())
        b_hole = float(res.micro_hole_prob[hole_mask].mean())
        a_fold = float(res.steep_fold_shadow_prob[ink_mask].mean())
        c_fold = float(res.steep_fold_shadow_prob[fold_mask].mean())
        a_wt = float(res.ink_retention_weight[ink_mask].mean())
        b_wt = float(res.ink_retention_weight[hole_mask].mean())

        assert b_hole > 0.65, f"Expected micro-hole prob > 0.65 at {voxel_um} um, got {b_hole:.3f}"
        assert a_hole < 0.20, f"Expected intact-ink hole prob < 0.20 at {voxel_um} um, got {a_hole:.3f}"
        assert c_fold > 0.55, f"Expected steep fold prob > 0.55 at {voxel_um} um, got {c_fold:.3f}"
        assert a_fold < 0.20, f"Expected intact-ink fold prob < 0.20 at {voxel_um} um, got {a_fold:.3f}"
        assert a_wt >= 0.85, f"Expected intact-ink retention >= 0.85, got {a_wt:.3f}"
        assert b_wt <= 0.35, f"Expected micro-hole retention <= 0.35, got {b_wt:.3f}"
        assert res.sub_aperture_trap_mask[hole_mask].mean() > 0.80
        assert res.sub_aperture_trap_mask[ink_mask].mean() == 0.0


def test_sovrapposti_sottoposti_layer_jumps_and_same_height_matching() -> None:
    voxel_um = 9.362
    d_nu, h_z, w_u = 25, 128, 128
    slab = _make_papyrus_slab(d_nu=d_nu, h_z=h_z, w_u=w_u, voxel_um=voxel_um, seed=11)
    zz, uu = np.meshgrid(np.arange(h_z, dtype=np.float32), np.arange(w_u, dtype=np.float32), indexing="ij")

    # Sovrapposto patch overlying at nu=3..7 (shifted -56 um from nominal nu=12) with rotated fiber
    sov_mask = (zz >= 20) & (zz <= 48) & (uu >= 20) & (uu <= 52)
    slab[:, sov_mask] = 16.0
    rot_tex = 118.0 + 18.0 * np.sin(2.0 * np.pi * (0.7 * zz + 0.7 * uu) / 7.0)
    for nu in range(3, 8):
        slab[nu, sov_mask] = rot_tex[sov_mask]

    # Sottoposto patch exposed through gap at nu=17..21 (+56 um) matching adjacent winding at exact Z
    sot_mask = (zz >= 72) & (zz <= 104) & (uu >= 68) & (uu <= 104)
    slab[:, sot_mask] = 16.0
    rng = np.random.default_rng(123)
    adj_wrap = 105.0 + 20.0 * np.sin(2.0 * np.pi * uu / 9.0) * np.cos(2.0 * np.pi * zz / 11.0)
    adj_wrap = (adj_wrap + rng.normal(0.0, 3.0, size=adj_wrap.shape)).astype(np.float32)
    for nu in range(17, 22):
        slab[nu, sot_mask] = adj_wrap[sot_mask]

    res = detect_sovrapposti_sottoposti_layer_jumps(
        slab, voxel_um=voxel_um, jump_thresh_um=22.0, adj_wrap_2d=adj_wrap
    )
    assert res.input_bytes_mutated == 0
    assert res.sovrapposto_mask[sov_mask].mean() > 0.80
    assert res.sottoposto_mask[sot_mask].mean() > 0.80
    assert res.sovrapposto_mask[sot_mask].mean() < 0.05
    assert res.sottoposto_mask[sov_mask].mean() < 0.05
    assert res.same_height_circumference_ncc is not None
    assert res.diagonal_shifted_ncc is not None
    assert res.same_height_circumference_ncc > 0.65
    assert res.same_height_circumference_ncc > res.diagonal_shifted_ncc + 0.35


def test_kollesis_paired_precrack_vs_isolated_vertical_crack() -> None:
    # 100 um downsampled wide strip (36 mm tangential width x 12 mm axial height)
    voxel_um = 100.0
    d_nu, h_z, w_u = 16, 120, 360
    zz, uu = np.meshgrid(np.arange(h_z, dtype=np.float32), np.arange(w_u, dtype=np.float32), indexing="ij")
    horiz_fibers = 15.0 * np.sin(2.0 * np.pi * zz / 5.0)

    # Case 1: True Janko kollesis — overlap from u=110 (11 mm) to u=230 (23 mm, 12 mm overlap)
    # Upper sheet covers u=0..230 unbroken; lower sheet begins at u=110 (precursor vertical crack at 11 mm)
    # with glutinator diagonal fibers near u=230 step.
    k_slab = np.full((d_nu, h_z, w_u), 15.0, dtype=np.float32)
    k_slab[3:7, :, :230] = 115.0 + horiz_fibers[:, :230]  # upper leftward kollema
    k_slab[7:11, :, 110:] = 110.0 + horiz_fibers[:, 110:]  # lower rightward kollema
    # Precursor crack gap right at u=109..111 on lower sheet
    k_slab[7:11, :, 109:112] = 15.0
    # Diagonal glutinator fibers near the visible kollesis step (u=215..245)
    diag_tex = 28.0 * np.sin(2.0 * np.pi * (0.707 * zz + 0.707 * uu) / 4.5)
    k_slab[3:10, :, 215:245] += diag_tex[:, 215:245]

    res_k = detect_kollesis_paired_signature(k_slab, voxel_um=voxel_um)
    assert res_k.input_bytes_mutated == 0
    assert res_k.kollesis_confidence > 0.65, f"True kollesis confidence too low: {res_k}"
    assert not res_k.is_isolated_crack
    assert res_k.precursor_crack_offset_mm is not None
    assert 9.5 <= res_k.precursor_crack_offset_mm <= 14.5

    # Case 2: Isolated full-thickness vertical crack on a uniform single sheet
    c_slab = np.full((d_nu, h_z, w_u), 15.0, dtype=np.float32)
    c_slab[5:9, :, :] = 115.0 + horiz_fibers
    c_slab[:, :, 180:183] = 15.0  # full-thickness crack

    res_c = detect_kollesis_paired_signature(c_slab, voxel_um=voxel_um)
    assert res_c.input_bytes_mutated == 0
    assert res_c.is_isolated_crack
    assert res_c.kollesis_confidence < 0.25


def test_columnar_vacat_layout_and_winding_circumference_decline() -> None:
    # 100 um grid: 36 mm high x 44 mm wide (one 28 mm prose column + 16 mm vacat intercolumnium)
    voxel_um = 100.0
    h_z, w_u = 360, 440
    zz, uu = np.meshgrid(np.arange(h_z, dtype=np.float32), np.arange(w_u, dtype=np.float32), indexing="ij")

    # 5.5 mm line spacing prose column in u in [60, 300] (6..30 mm), clean vacat in u in [310, 430]
    prose = np.zeros((h_z, w_u), dtype=np.float32)
    col_band = (uu >= 60) & (uu <= 300)
    lines = 0.5 + 0.5 * np.cos(2.0 * np.pi * zz / 55.0)
    prose[col_band] = 0.75 * (lines[col_band] ** 4)
    # Finite left-margin paragraphos stroke (5 mm wide x 0.4 mm tall) at u in [35, 85]
    prose[140:144, 35:85] = 0.90

    ct_surf = np.full((h_z, w_u), 110.0, dtype=np.float32)
    res_prose = compute_columnar_vacat_and_line_layout_features(prose, ct_surface_2d=ct_surf, voxel_um=voxel_um)
    assert res_prose.input_bytes_mutated == 0
    assert res_prose.line_pitch_mm is not None
    assert 5.0 <= res_prose.line_pitch_mm <= 6.0
    assert res_prose.line_periodicity_snr > 20.0
    assert res_prose.vacat_intercolumnium_contrast > 0.75
    assert res_prose.paragraphos_vs_fiber_score > 0.50

    # Random crack clutter (no periodic lines, no vacat separation)
    rng = np.random.default_rng(99)
    clutter = rng.uniform(0.2, 0.6, size=(h_z, w_u)).astype(np.float32)
    res_clutter = compute_columnar_vacat_and_line_layout_features(clutter, ct_surface_2d=ct_surf, voxel_um=voxel_um)
    assert res_prose.line_periodicity_snr > res_clutter.line_periodicity_snr * 5.0
    assert res_prose.vacat_intercolumnium_contrast > res_clutter.vacat_intercolumnium_contrast + 0.5

    # Janko-Essler circumference decline audit: t = 0.15 mm => delta >= 2*pi*0.15 = 0.9425 mm
    valid_circs = [95.0, 94.0, 93.05, 92.05, 91.0]
    aud_ok = audit_winding_circumference_decline(valid_circs, sheet_thickness_mm=0.15, column_width_mm=60.0)
    assert aud_ok.is_monotone_valid
    assert len(aud_ok.fold_back_violation_indices) == 0
    assert abs(aud_ok.implied_thickness_mm - 0.159) < 0.02
    assert abs(aud_ok.min_theoretical_decline_mm - 2.0 * math.pi * 0.15) < 1e-6
    assert aud_ok.essler_column_phases_mm is not None and len(aud_ok.essler_column_phases_mm) == len(valid_circs)
    assert set(aud_ok.sezioni_harmonics_mm.keys()) == {2, 3, 4, 5, 6}

    # Fold-back violation (circumference increases instead of decreasing)
    bad_circs = [95.0, 94.0, 94.6, 93.5]
    aud_bad = audit_winding_circumference_decline(bad_circs, sheet_thickness_mm=0.15)
    assert not aud_bad.is_monotone_valid
    assert aud_bad.fold_back_violation_indices == (1,)
