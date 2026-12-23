"""Ada Gate 1 & Gate 2 Verification Tests for Round-10 Geometry & Correspondence Fixes.

Covers every required Gate 1 & Gate 2 check in `ADA_ROUND10_POSTRETURN_REVIEW.md`:
  1. Asymmetric known-volume sampling-vs-tracing corner/weight/reconstruction parity (Python + Rust)
  2. Tilted surface with nonzero `mid_correction_vx` and missing hole/rim stencil rejection
  3. Consistent normal orientation reversal & U/V axis-swap invariance (Python + Rust)
  4. All 41 archived wraps (`PHerc0800 B04` 14 wraps incl. W12/W13 + `PHerc0813 B02` 27 wraps incl. W24/W25):
     - 0 negative normal dot products across all 5,950,354+ valid 4-neighbor interior points
     - 0.000000 vx corrected-center discrepancy
     - Live real-CT sampling-vs-tracing provenance (`corner_mismatch_count == 0`) on W12, W13, W24, W25
  5. Gate 2: true zero vs unknown registration, separate fitted/evaluated/full_grid/applied fields,
     zero `(0, 0)` fallback into B3, close failed-reg -> ambiguous_contact, unequal-shape 3D->2D
     projection grid, exact CC mask preservation, C1 effect vs C2 descriptive-only, NaN compression.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_round10_local_realct_dev_pilot as pilot  # noqa: E402
from vesuvius_lab import phase3_3d_scout as p3  # noqa: E402
from vesuvius_lab import turn10a_operators as op10a  # noqa: E402
from vesuvius_lab import turn10b_operators as op10b  # noqa: E402
from vesuvius_lab.round10_foundation import verify_rust_vs_python_parity  # noqa: E402
from vesuvius_lab.round10_integration import (  # noqa: E402
    b3_max_contributor_attribution_dual,
    bridge_10b_to_10a_component_handoff,
    classify_substrate_c1_physical_tile,
    compose_registered_neighbor_coords_uv,
    compute_component_joint_exclusivity,
    project_neighbor_to_target_physical_grid,
    reverse_track_surface_orientation,
    verify_surface_sampling_vs_tracing_provenance,
)

REPLAY_DIR = REPO_ROOT / "data/phase3_3d_scout/wave10_local_replay_private"


def _make_dense_asym_vol(shape=(48, 48, 48), seed=42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
    ct = (50.0 + 1.3 * zz + 2.7 * yy + 0.9 * xx + 35.0 * np.sin(0.25 * zz + 0.17 * yy - 0.11 * xx)).astype(np.float32)
    pr = np.clip(0.05 + 0.008 * zz + 0.011 * yy + 0.005 * xx + 0.15 * np.cos(0.3 * yy - 0.2 * xx) + rng.normal(0.0, 0.01, shape), 0.0, 1.0).astype(np.float32)
    return ct, pr


def _sample_surface_explicit(
    track_id: str,
    track_idx: int,
    pos_zyx: np.ndarray,
    nrm_zyx: np.ndarray,
    dmid: np.ndarray,
    valid2d: np.ndarray,
    ct_vol: np.ndarray,
    pr_vol: np.ndarray,
    pitch_um: float = 8.640,
) -> tuple[op10a.TrackSurface, np.ndarray]:
    h, w = valid2d.shape
    depths = np.arange(-8, 9, dtype=np.float64)
    n_len = depths.size
    n_norm = np.linalg.norm(np.where(valid2d[..., None], nrm_zyx, 0.0), axis=-1, keepdims=True)
    n_u = np.where(valid2d[..., None] & (n_norm > 1e-8), nrm_zyx / np.maximum(n_norm, 1e-12), np.nan)
    n_ok = valid2d & (n_norm[..., 0] > 1e-8) & np.isfinite(dmid)
    n_u_safe = np.where(n_ok[..., None], n_u, 0.0)
    mid = np.where(n_ok[..., None], pos_zyx + np.where(n_ok, dmid, 0.0)[..., None] * n_u_safe, np.nan)

    nz, ny, nx = ct_vol.shape
    ct_st = np.full((h, w, n_len), np.nan, dtype=np.float32)
    pr_st = np.full((h, w, n_len), np.nan, dtype=np.float32)
    m_acq = np.zeros((h, w, n_len), dtype=bool)
    m_sh = np.broadcast_to(n_ok[:, :, None], (h, w, n_len)).copy()
    m_in = np.zeros((h, w, n_len), dtype=bool)
    m_ti = np.zeros((h, w, n_len), dtype=bool)
    q_all = np.full((h, w, n_len, 3), np.nan, dtype=np.float64)

    for ki, nu in enumerate(depths):
        qk = mid + float(nu) * n_u_safe
        q_all[:, :, ki, :] = qk
        in_b = n_ok & (qk[..., 0] >= 0.0) & (qk[..., 0] <= nz - 1.0) & (qk[..., 1] >= 0.0) & (qk[..., 1] <= ny - 1.0) & (qk[..., 2] >= 0.0) & (qk[..., 2] <= nx - 1.0)
        if np.any(in_b):
            pts_f = qk[in_b]
            cv = ndi.map_coordinates(ct_vol.astype(np.float64), [pts_f[:, 0], pts_f[:, 1], pts_f[:, 2]], order=1)
            pv = ndi.map_coordinates(pr_vol.astype(np.float64), [pts_f[:, 0], pts_f[:, 1], pts_f[:, 2]], order=1)
            ct_st[:, :, ki][in_b] = cv.astype(np.float32)
            pr_st[:, :, ki][in_b] = pv.astype(np.float32)
            m_acq[:, :, ki][in_b] = True
            m_in[:, :, ki][in_b] = True
            m_ti[:, :, ki][in_b] = cv >= 60.0

    surf = op10a.TrackSurface(
        track_id=track_id,
        track_order_index=track_idx,
        pitch_um=pitch_um,
        pos_zyx=np.where(n_ok[..., None], pos_zyx, np.nan),
        mid_correction_vx=np.where(n_ok, dmid, 0.0),
        ct_stack=ct_st,
        pred_stack=pr_st,
        depth_offsets_vx=depths,
        mask_acquired=m_acq,
        mask_valid_sheet=m_sh,
        mask_valid_interp=m_in,
        mask_tissue=m_ti,
        sign_convention="explicit_inward_oriented",
        unit_normal_zyx=n_u,
        normal_valid_mask=n_ok,
    )
    return surf, q_all


def test_gate1_asymmetric_known_volume_sampling_vs_tracing_parity() -> None:
    ct, pr = _make_dense_asym_vol((52, 52, 52), seed=7)
    uu, vv = np.meshgrid(np.arange(14, dtype=np.float64), np.arange(14, dtype=np.float64), indexing="ij")
    pos = np.stack([18.0 + uu + 0.1 * vv, 24.0 + 0.15 * uu - 0.1 * vv, 18.0 + vv], axis=-1)
    # Deliberately choose normal OPPOSITE to unflipped du x dv!
    du = np.gradient(pos, axis=0)
    dv = np.gradient(pos, axis=1)
    nrm_opp = -np.cross(du, dv)
    nrm_opp /= np.linalg.norm(nrm_opp, axis=-1, keepdims=True)
    dmid = 1.75 + 0.4 * np.sin(0.3 * uu) - 0.3 * np.cos(0.25 * vv)
    valid2d = np.ones((14, 14), dtype=bool)

    surf_a, q_a = _sample_surface_explicit("trk_a", 1, pos, nrm_opp, dmid, valid2d, ct, pr)
    prov = verify_surface_sampling_vs_tracing_provenance(surf_a, q_a, ct.shape, local_dense_pred_vol=pr)
    assert prov["passed"] is True
    assert prov["corner_mismatch_count"] == 0
    assert prov["max_coord_abs_diff_vx"] == 0.0
    assert prov["max_weight_abs_diff"] == 0.0
    assert prov["max_sample_recon_abs_diff"] < 1e-6

    # Neighbor slightly offset along -nrm_opp
    surf_b, _ = _sample_surface_explicit("trk_b", 2, pos - 3.5 * nrm_opp, nrm_opp, dmid * 0.5, valid2d, ct, pr)
    mask = np.ones((14, 14), dtype=bool)
    b3_py = b3_max_contributor_attribution_dual(surf_a, surf_b, mask, ct.shape, backend="python")
    b3_rs = b3_max_contributor_attribution_dual(surf_a, surf_b, mask, ct.shape, backend="rust")
    dec_keys = ("method", "insufficient_stack_support", "abstain_no_exclusive_evidence", "p3d_immutable_verified")
    par = verify_rust_vs_python_parity(b3_py, b3_rs, decision_keys=dec_keys, rtol=1e-6, atol=1e-6)
    assert par["passed"] is True
    assert par["max_abs_diff"] == 0.0


def test_gate1_tilted_surface_nonzero_correction_and_missing_hole_stencil_rejection() -> None:
    ct, pr = _make_dense_asym_vol((56, 56, 56), seed=19)
    uu, vv = np.meshgrid(np.arange(16, dtype=np.float64), np.arange(16, dtype=np.float64), indexing="ij")
    pos = np.stack([16.0 + uu, 22.0 + 0.28 * uu + 0.19 * vv, 16.0 + vv], axis=-1)
    du = np.gradient(pos, axis=0)
    dv = np.gradient(pos, axis=1)
    nrm_opp = -np.cross(du, dv)
    nrm_opp /= np.linalg.norm(nrm_opp, axis=-1, keepdims=True)
    dmid = np.linspace(-2.75, 3.25, 256).reshape(16, 16)

    # Punch an interior hole + isolated single valid pixel (unsupported derivative stencil!)
    valid2d = np.ones((16, 16), dtype=bool)
    valid2d[5:9, 5:9] = False
    valid2d[0:3, 0:3] = False
    valid2d[1, 1] = True  # isolated pixel with zero observed neighbors!

    surf, q_all = _sample_surface_explicit("trk_tilt", 1, pos, nrm_opp, dmid, valid2d, ct, pr)
    # Without explicit normal_valid_mask, isolated pixel (1,1) MUST fail deriv stencil check!
    surf_no_nvm = op10a.TrackSurface(
        **{**surf.__dict__, "unit_normal_zyx": None, "normal_valid_mask": None}
    )
    g_auto = op10a.compute_two_tangent_geometry(surf_no_nvm)
    assert g_auto["deriv_stencil_valid_mask"][1, 1] is np.bool_(False)
    assert g_auto["degenerate_normal_mask"][1, 1] is np.bool_(True)
    assert np.all(np.isnan(g_auto["mid_pos_zyx"][1, 1]))
    assert np.all(np.isnan(g_auto["mid_pos_zyx"][6, 6]))

    # With explicit oriented normal, verify 0.00 discrepancy and contrast against opposite-normal 2|d| shift
    g_exp = op10a.compute_two_tangent_geometry(surf)
    prov = verify_surface_sampling_vs_tracing_provenance(surf, q_all, ct.shape, local_dense_pred_vol=pr)
    assert prov["passed"] is True
    assert prov["corner_mismatch_count"] == 0

    wrong_mid = pos[15, 15] - dmid[15, 15] * nrm_opp[15, 15]
    shift_err = float(np.linalg.norm(wrong_mid - g_exp["mid_pos_zyx"][15, 15]))
    assert shift_err == pytest.approx(2.0 * abs(dmid[15, 15]), abs=1e-9)
    assert shift_err > 5.0


@pytest.mark.parametrize("swap_uv", [False, True])
def test_gate1_consistent_orientation_and_uv_reversal_invariance(swap_uv: bool) -> None:
    ct, pr = _make_dense_asym_vol((56, 56, 56), seed=23)
    uu, vv = np.meshgrid(np.arange(12, dtype=np.float64), np.arange(12, dtype=np.float64), indexing="ij")
    pos_a = np.stack([18.0 + uu, 24.0 + 0.12 * uu + 0.08 * vv, 18.0 + vv], axis=-1)
    nrm_a = np.broadcast_to(np.array([0.0, -1.0, 0.0]), (12, 12, 3)).copy()
    dmid_a = 1.4 + 0.2 * np.sin(0.5 * uu)
    valid2d = np.ones((12, 12), dtype=bool)
    surf_a, _ = _sample_surface_explicit("trk_a", 1, pos_a, nrm_a, dmid_a, valid2d, ct, pr)
    surf_b, _ = _sample_surface_explicit("trk_b", 2, pos_a + np.array([0.0, 3.2, 0.0]), nrm_a, dmid_a * 0.5, valid2d, ct, pr)
    mask = np.ones((12, 12), dtype=bool)

    sa_r = reverse_track_surface_orientation(surf_a, swap_uv_axes=swap_uv)
    sb_r = reverse_track_surface_orientation(surf_b, swap_uv_axes=swap_uv)
    mask_r = mask.T if swap_uv else mask

    ga0 = op10a.compute_two_tangent_geometry(surf_a)
    gar = op10a.compute_two_tangent_geometry(sa_r)
    mid_r_cmp = np.transpose(gar["mid_pos_zyx"], (1, 0, 2)) if swap_uv else gar["mid_pos_zyx"]
    assert np.allclose(ga0["mid_pos_zyx"], mid_r_cmp, atol=1e-12)

    # Physical side flips plus <-> minus in B1-2 while distances match
    b1_0 = op10a.b1_physical_bidirectional_3d(surf_a, [surf_a, surf_b], mask)
    b1_r = op10a.b1_physical_bidirectional_3d(sa_r, [sa_r, sb_r], mask_r)
    assert b1_0["neighbor_track_ids"]["minus_side"] == b1_r["neighbor_track_ids"]["plus_side"]
    assert b1_0["neighbor_track_ids"]["plus_side"] == b1_r["neighbor_track_ids"]["minus_side"]

    # Provenance & B3-2 overlap metrics stay identical across Python and Rust!
    b3_0 = b3_max_contributor_attribution_dual(surf_a, surf_b, mask, ct.shape, backend="python")
    b3_r_py = b3_max_contributor_attribution_dual(sa_r, sb_r, mask_r, ct.shape, backend="python")
    b3_r_rs = b3_max_contributor_attribution_dual(sa_r, sb_r, mask_r, ct.shape, backend="rust")
    assert b3_0["max_contributor_overlap"] == b3_r_py["max_contributor_overlap"]
    assert b3_0["potential_stencil_overlap"] == b3_r_py["potential_stencil_overlap"]
    assert b3_0["pm8_context_stencil_overlap"] == b3_r_py["pm8_context_stencil_overlap"]
    assert b3_0["component_winning_voxels"] == b3_r_py["component_winning_voxels"]
    assert b3_0["p95_pred_a_exclusive"] == b3_r_py["p95_pred_a_exclusive"]
    assert verify_rust_vs_python_parity(b3_r_py, b3_r_rs, rtol=1e-6, atol=1e-6)["passed"] is True


def test_gate1_archived_four_tracks_w12_w13_w24_w25_and_all_41_wraps() -> None:
    specs = (
        ("PHerc0800_b04", "shards_PHerc0800_b04_exact_w10", 8.640, (12, 13)),
        ("PHerc0813_b02", "shards_PHerc0813_b02_exact_w10", 9.362, (24, 25)),
    )
    total_target_interior = 0
    for tag, shard_name, pitch_um, target_wids in specs:
        arc_p = REPLAY_DIR / f"private_surface_archive_{tag}.npz"
        with np.load(arc_p, allow_pickle=False) as d:
            wids = sorted({int(k[1:3]) for k in d.files if k.endswith("_pts_zyx")})
            for wid in wids:
                k = f"w{wid:02d}_"
                pts = d[k + "pts_zyx"].astype(np.float64)
                st = d[k + "nrm_2tan_zyx"].astype(np.float64)
                dm = d[k + "delta_mid_vx"].astype(np.float64)
                m = d[k + "obs_mid_2d"].astype(bool)
                core = m.copy()
                core[1:-1, 1:-1] &= m[2:, 1:-1] & m[:-2, 1:-1] & m[1:-1, 2:] & m[1:-1, :-2]
                core[[0, -1], :] = False
                core[:, [0, -1]] = False
                st_len = np.linalg.norm(st, axis=-1)
                core &= np.isfinite(dm) & np.all(np.isfinite(st), axis=-1) & (st_len > 1e-8)

                n_unit, n_ok = pilot._normalize_normals_f64(st, core, dm)
                mid_expected = pts + dm[..., None] * n_unit
                # Sub-test TrackSurface preserving stored nrm_2tan_zyx directly
                dummy_d = np.array([0.0], dtype=np.float64)
                ts = op10a.TrackSurface(
                    track_id=f"trk_{wid:03d}",
                    track_order_index=wid,
                    pitch_um=pitch_um,
                    pos_zyx=pts,
                    mid_correction_vx=dm,
                    ct_stack=np.full((*m.shape, 1), np.nan, dtype=np.float32),
                    pred_stack=np.full((*m.shape, 1), np.nan, dtype=np.float32),
                    depth_offsets_vx=dummy_d,
                    mask_acquired=m[:, :, None],
                    mask_valid_sheet=m[:, :, None],
                    mask_valid_interp=m[:, :, None],
                    mask_tissue=m[:, :, None],
                    unit_normal_zyx=n_unit,
                    normal_valid_mask=n_ok,
                )
                g = op10a.compute_two_tangent_geometry(ts)
                valid_c = n_ok & (~g["degenerate_normal_mask"])
                st_u = st[valid_c] / np.linalg.norm(st[valid_c], axis=-1, keepdims=True)
                dots = np.sum(g["unit_normal_zyx"][valid_c] * st_u, axis=-1)
                assert int(np.sum(dots < 0.0)) == 0
                assert float(np.min(dots)) > 0.999999
                assert float(np.median(dots)) == pytest.approx(1.0, abs=1e-12)
                mid_err = np.linalg.norm(g["mid_pos_zyx"][valid_c] - mid_expected[valid_c], axis=-1)
                assert float(np.max(mid_err)) < 1e-11
                if wid in target_wids:
                    total_target_interior += int(np.sum(valid_c))

        # Live real-CT sampling-vs-tracing corner provenance on each of W12, W13, W24, W25
        shard_dir = REPLAY_DIR / shard_name
        p1 = json.loads((shard_dir / "_pass1_complete.json").read_text(encoding="utf-8"))
        valid_origins = [tuple(int(v) for v in o) for o in p1["valid_origins"]]
        obs_vol = p3.build_observed_support_volume(valid_origins, side=256)
        ct_vol = p3.SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.uint8)
        for iv in range(min(2, len(valid_origins))):
            with np.load(shard_dir / f"v_{iv:03d}_geom.npz") as gz:
                ct_vol.write_subvolume(valid_origins[iv], gz["raw_u8"])
        ct_vol.freeze()
        p3d_vol = p3.SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float16)
        for iv in range(min(2, len(valid_origins))):
            p3d_vol.write_subvolume(valid_origins[iv], np.load(shard_dir / f"v_{iv:03d}_champ3d.npy"))
        p3d_vol.freeze()
        with np.load(arc_p, allow_pickle=False) as d:
            for wid in target_wids:
                k = f"w{wid:02d}_"
                pts_f = d[k + "pts_zyx"]
                nrm_f = d[k + "nrm_2tan_zyx"]
                dm_f = d[k + "delta_mid_vx"]
                obs_f = d[k + "obs_mid_2d"] > 0
                us, vs = np.where(obs_f)
                cu, cv = int(us[len(us) // 2]), int(vs[len(vs) // 2])
                u0, u1 = max(0, cu - 16), min(obs_f.shape[0], cu + 16)
                v0, v1 = max(0, cv - 16), min(obs_f.shape[1], cv + 16)
                p_sub = pts_f[u0:u1, v0:v1]
                o_sub = obs_f[u0:u1, v0:v1]
                org_loc = np.floor(np.min(p_sub[o_sub], axis=0) - 28.0).astype(np.int64).astype(np.float64)
                hi_loc = np.ceil(np.max(p_sub[o_sub], axis=0) + 28.0).astype(np.int64).astype(np.float64)
                vshape = tuple(int(x) for x in np.maximum(np.ceil(hi_loc - org_loc) + 4, 32))
                ts_live, q_loc = pilot._extract_local_track_surface(
                    wid=wid,
                    pts_full=pts_f,
                    nrm_full=nrm_f,
                    dmid_full=dm_f,
                    obs_full=obs_f,
                    ct2_full=d[k + "ct_mid_2d"],
                    u0=u0,
                    u1=u1,
                    v0=v0,
                    v1=v1,
                    origin_local=org_loc,
                    ct_vol=ct_vol,
                    p3d_vol=p3d_vol,
                    obs_vol=obs_vol,
                    voxel_um=pitch_um,
                    tissue_tau=80.0,
                    full_stack_17=True,
                    return_sampling_coords=True,
                )
                prov = verify_surface_sampling_vs_tracing_provenance(ts_live, q_loc, vshape)
                assert prov["passed"] is True
                assert prov["corner_mismatch_count"] == 0
                assert prov["max_coord_abs_diff_vx"] < 1e-12

    # Confirm we validated all 5.95M interior points on W12, W13, W24, W25
    assert total_target_interior == 5950354


def test_gate2_zero_vs_unknown_shift_unequal_shapes_exclusivity_and_c1_effect() -> None:
    fx = op10a.build_b1_b2_b3_b4_synthetic_fixtures(pitch_um=8.640, seed=42)
    rb = fx["registration_battery"]

    # 1. True zero translation != failed registration; separate fitted/evaluated/full_grid/applied
    r_zero = op10a.b2_ct_bidirectional_true_inverse(rb["base_ct"], rb["mask"], rb["base_ct"], rb["mask"], 8.640)
    assert r_zero["identifiable"] is True
    assert r_zero["applied_shift_uv_px"] is not None
    assert "fitted_shift_uv_px" in r_zero and "evaluated_shift_uv_px" in r_zero and "full_grid_shift_uv_px" in r_zero
    assert abs(r_zero["applied_shift_uv_px"][0]) < 0.15 and abs(r_zero["applied_shift_uv_px"][1]) < 0.15

    r_fail = op10a.b2_ct_bidirectional_true_inverse(rb["noise_a"], rb["mask"], rb["noise_b"], rb["mask"], 8.640)
    assert r_fail["identifiable"] is False
    assert r_fail["applied_shift_uv_px"] is None
    with pytest.raises(ValueError, match="cannot be None"):
        b3_max_contributor_attribution_dual(
            fx["overlooked_contact"]["target"],
            fx["overlooked_contact"]["prev"],
            fx["overlooked_contact"]["mask"],
            fx["vol_shape_zyx"],
            shift_uv_px=None,  # type: ignore[arg-type]
        )

    # 2. Failed registration + close neighbor routes B4-2 to ambiguous_contact!
    oc = fx["overlooked_contact"]
    b1_oc = op10a.b1_physical_bidirectional_3d(oc["target"], oc["all_surfaces"], oc["mask"], ct_volume_zyx=oc["ct_vol"])
    cues_oc = op10a.extract_b4_challenge_features(oc["target"], oc["mask"])
    d_fail_close = op10a.b4_multicue_nonveto_disposition(
        b1_oc, {"plus_side": None, "minus_side": r_fail}, {"plus_side": None, "minus_side": None}, cues_oc
    )
    assert d_fail_close["review_disposition"] == "ambiguous_contact"
    assert any("close_neighbor_with_failed_ct_registration" in w for w in d_fail_close["warnings"])

    # 3. Unequal-shape 3D->2D tangent projection & subpixel composition
    ct, pr = _make_dense_asym_vol((64, 64, 64), seed=31)
    uu_a, vv_a = np.meshgrid(np.arange(16, dtype=np.float64), np.arange(16, dtype=np.float64), indexing="ij")
    uu_b, vv_b = np.meshgrid(np.arange(26, dtype=np.float64), np.arange(24, dtype=np.float64), indexing="ij")
    pos_a = np.stack([20.0 + uu_a, 24.0 + np.zeros_like(uu_a), 20.0 + vv_a], axis=-1)
    pos_b = np.stack([16.5 + uu_b, 28.0 + np.zeros_like(uu_b), 17.25 + vv_b], axis=-1)
    nrm_a = np.broadcast_to(np.array([0.0, 1.0, 0.0]), pos_a.shape).copy()
    nrm_b = np.broadcast_to(np.array([0.0, 1.0, 0.0]), pos_b.shape).copy()
    sa, _ = _sample_surface_explicit("a", 1, pos_a, nrm_a, np.zeros((16, 16)), np.ones((16, 16), bool), ct, pr)
    sb, _ = _sample_surface_explicit("b", 2, pos_b, nrm_b, np.zeros((26, 24)), np.ones((26, 24), bool), ct, pr)
    proj = project_neighbor_to_target_physical_grid(sa, sb)
    assert proj["proj_valid_mask"].shape == (16, 16)
    assert bool(proj["proj_valid_mask"][8, 8]) is True
    assert proj["ub0_map"][8, 8] == pytest.approx(11.5, abs=1e-6)
    assert proj["vb0_map"][8, 8] == pytest.approx(10.75, abs=1e-6)
    ub_reg, vb_reg, reg_ok = compose_registered_neighbor_coords_uv(
        proj["ub0_map"], proj["vb0_map"], proj["proj_valid_mask"], (1.5, -0.5), sb.shape_uv
    )
    assert bool(reg_ok[8, 8]) is True
    assert ub_reg[8, 8] == pytest.approx(13.0, abs=1e-6)
    assert vb_reg[8, 8] == pytest.approx(10.25, abs=1e-6)

    # 4. Joint exclusivity with unregistered side abstains (never returns fake p95!)
    j_unreg = compute_component_joint_exclusivity(
        sa, np.ones((16, 16), bool), ct.shape, {}, has_unregistered_contact_side=True
    )
    assert j_unreg["ownership_eligible"] is False
    assert j_unreg["joint_exclusive_p95"] is None

    # 5. C1 delamination flips disposition on predefined eligible low-continuation example; C2 alone does NOT!
    b1_clean = {
        "geometry_flags": {"fold_back": False, "projection_collision": False, "track_swap": False, "surface_exit": False, "terminal_track": False, "unresolved_outer_interface": False},
        "side_metrics": {"plus_side": None, "minus_side": None},
    }
    cues_low_cont = {
        "valid": True,
        "void_adjacent": True,
        "boundary_confinement_frac": 0.65,
        "intact_continuation_ratio": 0.20,
        "display_clipping_fraction": 0.0,
        "ct_excess_over_bg": 5.0,
        "est_width_um": 80.0,
    }
    d_base = op10a.b4_multicue_nonveto_disposition(b1_clean, {"plus_side": None, "minus_side": None}, {"plus_side": None, "minus_side": None}, cues_low_cont)
    assert d_base["review_disposition"] == "supported_localization"
    d_c2_only = op10a.b4_multicue_nonveto_disposition(
        b1_clean, {"plus_side": None, "minus_side": None}, {"plus_side": None, "minus_side": None}, cues_low_cont, optional_c_pred_shape={"score": 0.5}
    )
    assert d_c2_only["c_features_used"] is False
    assert d_c2_only["c2_descriptive_attached"] is True
    assert d_c2_only["review_disposition"] == "supported_localization"

    bridged = bridge_10b_to_10a_component_handoff({"predicted_class": "cavity", "observable_cavity": True, "censoring_frac": 0.05})
    d_c1 = op10a.b4_multicue_nonveto_disposition(
        b1_clean, {"plus_side": None, "minus_side": None}, {"plus_side": None, "minus_side": None}, cues_low_cont, **bridged
    )
    assert d_c1["c_features_used"] is True
    assert d_c1["c1_substrate_active"] is True
    assert d_c1["review_disposition"] == "rim_adjacent_review"

    # 6. NaN spacing in C1 reports compression_unknown=True
    fx_c1 = op10b.build_t10c1_substrate_fixtures(seed=42, pitch_um=8.640, n_per_class=1, grid_hw=(48, 48))[0]
    fx_nan = op10b.SubstrateTileFixture(**{**fx_c1.__dict__, "inter_sheet_spacing_um": np.full_like(fx_c1.inter_sheet_spacing_um, np.nan)})
    c1_out = classify_substrate_c1_physical_tile(fx_nan, pixel_step_mm=3.0 / 48.0, method="M2")
    assert c1_out["compression_unknown"] is True
    assert c1_out["compression_ratio"] is None
