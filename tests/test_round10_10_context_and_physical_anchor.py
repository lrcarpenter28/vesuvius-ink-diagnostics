"""Focused unit tests for Round 10.10 physical-anchor total-map consistency,
ray-continuity telemetry, synthetic surrounded-sheet switched-center controls,
deduplicated air-block lag decomposition, and revised paper-only validation design.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from vesuvius_lab.round10_5_registration import (
    load_coscientist_verifier_readonly,
    trace_buffered_target_evaluation_voxels,
)
from vesuvius_lab.round10_6_registration import (
    EXP_NS_TOY_COUNTEREXAMPLE,
    spawn_role_rngs as spawn_role_rngs_10_6,
)
from vesuvius_lab.round10_8_registration import (
    RESERVED_UNSPENT_VALIDATION_ROOT,
    make_unified_dense_ray_sampler,
    reobserve_surfaces_with_unified_ray_d0,
)
from vesuvius_lab.round10_9_registration import (
    evaluate_exp109b_repaired_geom_shadow,
)
from vesuvius_lab.round10_10_registration import (
    ADA_10_9_AUDIT_MANIFEST_JSON,
    ADA_10_9_REVIEW_MD,
    EXP_NS_10_10_UNIT_TESTS,
    R10_9_MANIFEST_JSON,
    _ray_filt_with_telemetry,
    assert_round10_10_dir_coordinate_free,
    build_paper_only_validation_design_v1010,
    check_physical_anchor_total_map_consistency,
    evaluate_exp1010_physical_anchor_shadow,
    evaluate_surrounded_context_pair_v1010,
    measure_deduplicated_air_lag_decomposition,
    spawn_role_rngs_10_10,
)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_reserved_validation_root_1070000_hard_blocked() -> None:
    with pytest.raises(ValueError, match="1070000"):
        spawn_role_rngs_10_10(EXP_NS_10_10_UNIT_TESTS, 0, root_ns=RESERVED_UNSPENT_VALIDATION_ROOT)
    with pytest.raises(ValueError, match="1070000"):
        spawn_role_rngs_10_10(RESERVED_UNSPENT_VALIDATION_ROOT, 0)
    with pytest.raises(ValueError, match="1070000"):
        spawn_role_rngs_10_10(EXP_NS_10_10_UNIT_TESTS, RESERVED_UNSPENT_VALIDATION_ROOT)
    with pytest.raises(ValueError, match="1070000"):
        spawn_role_rngs_10_10(EXP_NS_10_10_UNIT_TESTS, 0, cell_id=RESERVED_UNSPENT_VALIDATION_ROOT)


def test_exp1010_blocks_common80_var_nonzero_proposals_and_preserves_valid18() -> None:
    """Reproduces Ada's exposed world-0 `exp109b` false SUPPORT on `common80_var` at `+1pitch_x`
    and `+12.5 um`, verifies `exp1010` blocks BOTH via physical-anchor total-map consistency,
    and verifies `exp1010` preserves `valid18` SUPPORT (`+18 um`) and CONTRADICT (`-16 um`).
    """
    cv = load_coscientist_verifier_readonly()
    pitch = 8.640
    nz, n_xy, mid, dz = 12, 136, 5.5, 0.85
    rng = spawn_role_rngs_10_6(EXP_NS_TOY_COUNTEREXAMPLE, source_id=0, cell_id=0)
    a = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    b = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    c = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    e = rng["noise_1"].normal(0.0, 0.45, size=(nz, n_xy, n_xy))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)
    dv_uv = np.array([dv[1], dv[0]], dtype=np.float64)
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 0.55)))[:, None, None]
    t18 = ndi.shift(a, (18.0 / pitch) * dv, order=3, mode="reflect")
    v_c80 = math.sqrt(0.8) * c + math.sqrt(0.2) * ((1.0 - p_z) * a + p_z * b) + e
    v_v18 = (1.0 - p_z) * a + p_z * t18 + e
    sd = int(rng["surrogate_seed_int"])

    def _run_both(vol: np.ndarray, p_uv: np.ndarray):
        prop = cv.ProposalFit("A_to_B", np.eye(2), p_uv, float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
        sa = cv._build_surface_grid("A", vol, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
        sb = cv._build_surface_grid("B", vol, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
        tgt = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
        _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop)
        vs = make_unified_dense_ray_sampler(vol, vol, pitch_um=pitch)
        sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
        r9 = evaluate_exp109b_repaired_geom_shadow(vs, sa0, sb0, tgt, prop, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=99)
        r10 = evaluate_exp1010_physical_anchor_shadow(vs, sa0, sb0, tgt, prop, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=99)
        return r9, r10

    for p_uv in (np.array([pitch, 0.0]), 12.5 * dv_uv):
        r9, r10 = _run_both(v_c80, p_uv)
        assert r9["verdict"] == "SUPPORT"  # confirms exact reproduction of Ada's bug on pinned exp109b
        assert r10["verdict"] == "ABSTAIN"
        assert r10["reason"] == "ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED"
        assert r10["physical_anchor_audit"]["checked"] is True
        assert r10["physical_anchor_audit"]["consistent"] is False
        assert len(r10["width_envelope_table"]) == len(r10["profile_summary"]["w_admissible_all"])

    _, r10_sup = _run_both(v_v18, 18.0 * dv_uv)
    assert r10_sup["verdict"] == "SUPPORT"
    assert r10_sup["physical_anchor_audit"]["consistent"] is True
    assert r10_sup["physical_anchor_audit"]["odd_corr"] > 0.90

    _, r10_con = _run_both(v_v18, -16.0 * dv_uv)
    assert r10_con["verdict"] == "CONTRADICT"
    assert r10_con["physical_anchor_audit"]["consistent"] is True


def test_physical_anchor_exact_affine_inverse_and_degenerate_weak_unchecked_exits() -> None:
    """Tests exact `A_F^{-1}(G(u) - t_F)` on a tilted/rotated/sheared unmatched-grid surface,
    plus explicit blocking exits for degenerate `A_F`, noise-only zero shift, and unchecked support.
    """
    cv = load_coscientist_verifier_readonly()
    rng = spawn_role_rngs_10_10(EXP_NS_10_10_UNIT_TESTS, source_id=1)
    pitch = 8.640
    ny, nx = 96, 96
    # Build two surfaces with DIFFERENT sample pitches (`pitch` vs `1.08 * pitch`) and affine map A_F!
    ax_a = (np.arange(nx) - 0.5 * (nx - 1)) * pitch
    ay_a = (np.arange(ny) - 0.5 * (ny - 1)) * pitch
    uu_a, vv_a = np.meshgrid(ax_a, ay_a, indexing="xy")
    uv_a = np.stack([uu_a, vv_a], axis=-1)

    pitch_b = 1.08 * pitch
    ax_b = (np.arange(nx) - 0.5 * (nx - 1)) * pitch_b
    ay_b = (np.arange(ny) - 0.5 * (ny - 1)) * pitch_b
    uu_b, vv_b = np.meshgrid(ax_b, ay_b, indexing="xy")
    uv_b = np.stack([uu_b, vv_b], axis=-1)

    class _MiniSurf:
        def __init__(self, uv: np.ndarray, p_um: float, o_u: float, o_v: float):
            self.uv_coords_um = uv
            self.valid_mask = np.ones(uv.shape[:2], dtype=bool)
            self._p = p_um
            self._ou = o_u
            self._ov = o_v

        def uv_to_rc(self, q_uv: np.ndarray):
            cc = (q_uv[:, 0] - self._ou) / self._p
            rr = (q_uv[:, 1] - self._ov) / self._p
            return rr, cc

    sa = _MiniSurf(uv_a, pitch, float(ax_a[0]), float(ay_a[0]))
    sb = _MiniSurf(uv_b, pitch_b, float(ax_b[0]), float(ay_b[0]))

    # True total affine map F(u) = A_F u + t_F with 7 deg rotation, 0.05 shear, and 18 um translation
    th_rot = math.radians(7.0)
    A_true = np.array([[math.cos(th_rot), -math.sin(th_rot) + 0.05], [math.sin(th_rot), math.cos(th_rot)]], dtype=np.float64)
    t_true = np.array([15.0, -10.0], dtype=np.float64)
    A_true_inv = np.linalg.inv(A_true)

    # Physical-normal pairing G(u) = u mapped into B's unmatched grid `(rr_p, cc_p)`
    rr_p, cc_p = sb.uv_to_rc(uv_a.reshape(-1, 2))
    rr_p = rr_p.reshape(ny, nx)
    cc_p = cc_p.reshape(ny, nx)
    ok_p = (rr_p >= 1) & (rr_p <= ny - 2) & (cc_p >= 1) & (cc_p <= nx - 2)

    la = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", ny, nx, pitch, fiber_angle_rad=0.4)
    # Construct L_B(v) = L_A(F^{-1}(v)) + small noise
    q_inv_b = (uv_b.reshape(-1, 2) - t_true[None, :]) @ A_true_inv.T
    rr_q, cc_q = sa.uv_to_rc(q_inv_b)
    lb_clean = ndi.map_coordinates(la, [rr_q, cc_q], order=3, mode="reflect").reshape(ny, nx)
    la_obs = la + rng["noise_1"].normal(0.0, 0.25, size=(ny, nx))
    lb_obs = lb_clean + rng["noise_2"].normal(0.0, 0.25, size=(ny, nx))

    mask_c = (uu_a ** 2 + vv_a ** 2) <= 105.0 ** 2
    n_orig = int(np.count_nonzero(mask_c))
    # Split F = P + d where P has identity + wrong offset, and d carries the exact residual affine!
    prop = cv.ProposalFit("A_to_B", np.eye(2), np.array([5.0, 5.0]), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    uv_scale = 100.0
    uv_origin = np.array([0.0, 0.0])
    M_d = A_true - np.eye(2)
    t_d = t_true - np.array([5.0, 5.0])
    theta_ok = np.array([t_d[0], t_d[1], M_d[0, 0] * uv_scale, M_d[0, 1] * uv_scale, M_d[1, 0] * uv_scale, M_d[1, 1] * uv_scale], dtype=np.float64)

    res_ok = check_physical_anchor_total_map_consistency(
        la_obs, lb_obs, np.ones((ny, nx), dtype=bool), np.ones((ny, nx), dtype=bool),
        sa, sb, prop, (rr_p, cc_p, ok_p), mask_c, n_orig, theta_ok, uv_origin, uv_scale, bg_var_demix=0.25 ** 2,
    )
    assert res_ok["checked"] is True and res_ok["consistent"] is True
    assert res_ok["outcome"] == "CONSISTENT_PHYSICAL_ANCHOR"
    assert res_ok["odd_corr"] > 0.90 and res_ok["unexpl_frac"] < 0.15

    # 1. Degenerate/non-invertible A_F (`A_P + M_d == 0` -> det == 0)
    theta_deg = np.array([0.0, 0.0, -uv_scale, 0.0, 0.0, -uv_scale], dtype=np.float64)
    res_deg = check_physical_anchor_total_map_consistency(
        la_obs, lb_obs, np.ones((ny, nx), dtype=bool), np.ones((ny, nx), dtype=bool),
        sa, sb, prop, (rr_p, cc_p, ok_p), mask_c, n_orig, theta_deg, uv_origin, uv_scale, bg_var_demix=0.25 ** 2,
    )
    assert res_deg["checked"] is False and res_deg["consistent"] is False
    assert res_deg["outcome"] == "DEGENERATE_OR_NONINVERTIBLE_TOTAL_MAP"

    # 2. Weak/noise-only physical difference (true zero shift `L_B(G(u)) == L_A(u) + noise` -> CLOSED!)
    lb_zero = ndi.map_coordinates(la, [sa.uv_to_rc(uv_b.reshape(-1, 2))[0], sa.uv_to_rc(uv_b.reshape(-1, 2))[1]], order=3, mode="reflect").reshape(ny, nx)
    lb_zero_obs = lb_zero + rng["noise_2"].normal(0.0, 0.25, size=(ny, nx))
    res_weak = check_physical_anchor_total_map_consistency(
        la_obs, lb_zero_obs, np.ones((ny, nx), dtype=bool), np.ones((ny, nx), dtype=bool),
        sa, sb, prop, (rr_p, cc_p, ok_p), mask_c, n_orig, np.zeros(6), uv_origin, uv_scale, bg_var_demix=0.25 ** 2,
    )
    assert res_weak["checked"] is True and res_weak["consistent"] is False
    assert res_weak["outcome"] == "WEAK_OR_NOISE_ONLY_PHYSICAL_DIFFERENCE_IDENTITY_CLOSED"

    # 3. Unchecked insufficient support (`< 50%` of original eligible landmarks!)
    half_mask = mask_c & (uu_a > 10.0)
    res_insuff = check_physical_anchor_total_map_consistency(
        la_obs, lb_obs, np.ones((ny, nx), dtype=bool), np.ones((ny, nx), dtype=bool),
        sa, sb, prop, (rr_p, cc_p, ok_p), half_mask, n_orig, theta_ok, uv_origin, uv_scale, bg_var_demix=0.25 ** 2,
    )
    assert res_insuff["checked"] is False and res_insuff["consistent"] is False
    assert res_insuff["outcome"] == "UNCHECKED_INSUFFICIENT_ANCHOR_SUPPORT"


def test_ray_filt_with_telemetry_exact_loss_accounting() -> None:
    rng = spawn_role_rngs_10_10(EXP_NS_10_10_UNIT_TESTS, source_id=2)
    h, w = 64, 64
    y0 = rng["texture"].normal(100.0, 10.0, size=(h, w))
    ym = y0.copy()
    y1 = y0.copy()
    # Inject 3 distinct failure regions: trough (rows 4:14), flat/low-var (rows 22:36), inverted-corr (rows 44:58)
    ym[4:14, 4:58] = 20.0
    y1[22:36, 4:58] = 100.0
    y1[44:58, 4:58] = 200.0 - y0[44:58, 4:58]
    m_in = np.ones((h, w), dtype=bool)
    m_out, tel = _ray_filt_with_telemetry(y0, ym, y1, m_in, m_in, bg_var=4.0, bg_std=2.0, tissue_tau=50.0, track_mask=m_in)
    assert tel["n_in"] - tel["lost_trough"] - tel["lost_var_or_sdr"] - tel["lost_step_corr"] == tel["n_out"]
    assert tel["n_out"] == int(np.count_nonzero(m_out))
    assert tel["lost_trough"] > 0 and tel["lost_var_or_sdr"] > 0 and tel["lost_step_corr"] > 0


def test_synthetic_switched_center_controls_zero_overlap_and_trap_blocked() -> None:
    cv = load_coscientist_verifier_readonly()
    pitch = 8.640
    h, w = 160, 1024
    target_box = (64, 96, 496, 528)
    flank_tiles = {
        "verif_L": (64, 96, 168, 200),
        "prop_L": (64, 96, 36, 68),
        "verif_R": (64, 96, 824, 856),
        "prop_R": (64, 96, 956, 988),
    }
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    rng = spawn_role_rngs_10_10(EXP_NS_10_10_UNIT_TESTS, source_id=3)
    a_tex = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", h, w, pitch, fiber_angle_rad=0.3)
    c_sw = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", h, w, pitch, fiber_angle_rad=1.2)
    ea = rng["noise_1"].normal(0.0, 0.35, size=(h, w))
    eb = rng["noise_2"].normal(0.0, 0.35, size=(h, w))
    dy_sm = 1.0 + 0.5 * ((xx - 512.0) / 512.0)
    dx_sm = -1.0 + 0.6 * ((xx - 512.0) / 512.0)
    b_nr = ndi.map_coordinates(a_tex, [yy - dy_sm, xx - dx_sm], order=3, mode="reflect")
    cen_w = np.clip((120.0 - np.abs(xx - 512.0)) / 32.0, 0.0, 1.0)
    b_sw_unrel = (1.0 - cen_w) * b_nr + cen_w * c_sw
    b_j38 = ndi.map_coordinates(a_tex, [yy - dy_sm, xx - dx_sm - (38.0 / pitch)], order=3, mode="reflect")
    b_sw_j38 = (1.0 - cen_w) * b_nr + cen_w * b_j38
    v_all = np.ones((h, w), dtype=bool)
    sd = int(rng["surrogate_seed_int"])

    r_pos = evaluate_surrounded_context_pair_v1010(a_tex + ea, b_nr + eb, v_all, v_all, pitch, target_box, flank_tiles, surrogate_seed=sd)
    assert all(v == 0 for v in r_pos["raw_overlap_counts"].values())
    assert r_pos["context_verified_local_anchor_verdict"] == "SUPPORT"

    r_sw = evaluate_surrounded_context_pair_v1010(a_tex + ea, b_sw_unrel + eb, v_all, v_all, pitch, target_box, flank_tiles, surrogate_seed=sd)
    assert all(v == 0 for v in r_sw["raw_overlap_counts"].values())
    assert r_sw["naive_flank_only_verdict"] == "SUPPORT"  # proves the switched-center trap exists for naive interpolation
    assert r_sw["context_verified_local_anchor_verdict"] == "ABSTAIN"

    r_j38 = evaluate_surrounded_context_pair_v1010(a_tex + ea, b_sw_j38 + eb, v_all, v_all, pitch, target_box, flank_tiles, surrogate_seed=sd)
    assert all(v == 0 for v in r_j38["raw_overlap_counts"].values())
    assert r_j38["naive_flank_only_verdict"] == "SUPPORT"
    assert r_j38["context_verified_local_anchor_verdict"] == "CONTRADICT"


def test_deduplicated_air_lag_decomposition_exact_identity_and_counts() -> None:
    import run_round10_local_realct_dev_pilot as pilot_mod

    for spec, exp_uniq in zip(pilot_mod.BAND_SPECS, (21, 45)):
        exact_dir = pilot_mod.REPLAY_DIR / str(spec["exact_shards"])
        if not exact_dir.exists():
            pytest.skip(f"Local replay dir missing: {exact_dir}")
        p1 = json.loads((exact_dir / "_pass1_complete.json").read_text(encoding="utf-8"))
        _, tau = pilot_mod._estimate_band_air_reference(exact_dir, len(p1["valid_origins"]))
        res = measure_deduplicated_air_lag_decomposition(exact_dir, tau, str(spec["band_id"]))
        assert res["n_unique_physical_starts"] == exp_uniq
        assert res["n_partially_overlapping_pairs"] == 0
        assert res["all_lag_identity_max_abs_err"] < 1e-12


def test_paper_only_validation_design_v1010_exact_balance_and_unspent_root() -> None:
    d = build_paper_only_validation_design_v1010()
    assert d["reserved_seed_sequence_root"] == RESERVED_UNSPENT_VALIDATION_ROOT
    assert d["reserved_root_spent_in_10_10"] is False
    assert d["counts"] == {"n_parents": 24, "n_physical_cells": 192, "n_directed_observations": 384}
    assert len(d["excluded_arms"]) == 3
    assert d["parent_cell_schedule_24x8"][0]["cells"][0]["jump_um"] == 15.0
    for ci in range(8):
        b = d["marginal_balance_audit"][f"cell_{ci}"]
        for k, v in b.items():
            assert abs(v) < 1e-12, f"Cell {ci} marginal {k} not balanced: {v}"


def test_coordinate_free_assertion_blocks_forbidden_tokens(tmp_path: Path) -> None:
    (tmp_path / "clean.json").write_text('{"ok": true}\n', encoding="utf-8")
    assert_round10_10_dir_coordinate_free(tmp_path)
    for tok in ("s3://bucket", "valid_origins", "vol_origin_zyx", "global_zyx"):
        p = tmp_path / "bad.md"
        p.write_text(f"leaked {tok}\n", encoding="utf-8")
        with pytest.raises(AssertionError):
            assert_round10_10_dir_coordinate_free(tmp_path)
        p.unlink()


def test_historical_10_9_manifests_and_review_untouched() -> None:
    assert _sha256(ADA_10_9_AUDIT_MANIFEST_JSON) == "96df86d9dd60d7096c08aac2cd0644c73f6042f99f97261813eff5cc65e52c85"
    assert _sha256(ADA_10_9_REVIEW_MD) == "353688589ccdc2117636e48fbcc455315c2cab46cf84d6be862d6a2b33bd9c15"
    assert _sha256(R10_9_MANIFEST_JSON) == "73544635b0ce1954852b1f3b834d7169d3d681659e8682ee8bbeb47d47de0977"
