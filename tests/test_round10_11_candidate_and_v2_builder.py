"""Verification tests for committed `round10_11_candidate_arm` & `round10_11_v2_builder` (`0.00 CU`).

Covers:
  1. Cell-for-cell parity of `src/vesuvius_lab/round10_11_candidate_arm.evaluate_round10_11_candidate_x13c`
     against Gaal's frozen `Run F` table (`n11_x13c_confirmation_rows.csv`) across curved, unequal-grid,
     white & correlated noise, true-shift, oblique, static-common, and `drop2 unavailable` rows (verifying
     `x13c_oneratio` recovery too);
  2. Reserved validation root lock (`1070000` & `1080000` hard-blocked by default);
  3. Schedule-B `64`-parent full `2^6` factorial balance (`0.0` 1-, 2-, 3-way) and unique seed tuples;
  4. Exact-pitch chart layout & exact voxel phase (`0.0` and `0.5`) at both `8.640` & `9.362 um`;
  5. Full 20-cell (`Cells 0..19`) observation materialization invariants (`P1` Cell 2 at `12 um`,
     `P2` Cell 19 mild-tilt `0.5 & 1.0`, Cell 12 `24 deg` rot, Cell 17 ribbed alias, Cell 18 weak)
     and end-to-end smoke evaluation + `score_v2_schedule_stop_rules` on dev root `1069700`.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import ndimage as ndi

from vesuvius_lab import round10_5_registration as r10_5
from vesuvius_lab import round10_6_registration as r10_6
from vesuvius_lab import round10_7_registration as r10_7
from vesuvius_lab import round10_8_registration as r10_8
from vesuvius_lab import round10_10_registration as r10_10
from vesuvius_lab import round10_11_candidate_arm as cand_arm
from vesuvius_lab import round10_11_v2_builder as v2b
from vesuvius_lab import round10_registration_accel as accel

RUN_F_CSV = Path("reports/round10_10_gaal_review/round10_11_note011/n11_x13c_confirmation_rows.csv")
DEV_TEST_SMOKE_NS = 10697099  # disjoint from Gaal's 10697001..10697004


def _build_run_f_world0_fields(cv: Any, family: str = "F3_voronoi_cellular") -> dict[str, Any]:
    """Reproduce Run F World 0 (`[1069600, 10696119, 0, fam_idx]`) using only `src/`."""
    pitch = 8.640
    n_gen = 180
    nz = 24
    noise_std = 0.40
    fam_idx = ("F3_voronoi_cellular", "F4_bandpass_warped").index(family)
    ss = np.random.SeedSequence([1069600, 10696119, 0, fam_idx])
    kids = ss.spawn(8)
    rng_tex = np.random.default_rng(kids[0])
    rng_geom = np.random.default_rng(kids[1])
    rng_n1 = np.random.default_rng(kids[2])
    rng_n2 = np.random.default_rng(kids[3])
    sd = int(kids[5].generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)

    def _tex() -> np.ndarray:
        return cv._generate_2d_texture_field(
            rng_tex, family, n_gen, n_gen, pitch,
            fiber_angle_rad=float(rng_tex.uniform(0, math.pi)), contrast_scale=0.90,
        )

    a = _tex()
    ang = float(rng_geom.uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)
    c_tex, u_tex = _tex(), _tex()
    noise = {
        "white": rng_n1.normal(0.0, noise_std, size=(nz, n_gen, n_gen)),
        "correlated_sigma0p6vx": r10_7._generate_correlated_3d_noise((nz, n_gen, n_gen), sigma_vx=0.6, std=noise_std, rng=rng_n2),
    }
    return {
        "pitch": pitch,
        "surrogate_seed": sd,
        "a": a,
        "b_shift18": ndi.shift(a, (18.0 / pitch) * dv, order=3, mode="reflect"),
        "b_shift15": ndi.shift(a, (15.0 / pitch) * dv, order=3, mode="reflect"),
        "c": c_tex,
        "u": u_tex,
        "dv_rc": dv,
        "dv_uv": np.array([dv[1], dv[0]], dtype=np.float64),
        "noise": noise,
    }


def _build_run_f_vol(f: dict[str, Any], fold: float, noise_name: str, *, lower: np.ndarray, upper: np.ndarray, common=None, mix_c=0.0, mix_s=1.0, c_slope=0.0) -> np.ndarray:
    pitch = float(f["pitch"])
    n_vol = 176  # World 0 is ON_LATTICE at 8.640 um
    o = (180 - n_vol) // 2
    vz = np.arange(24, dtype=np.float64) * pitch
    z_mid = 11.5 * pitch
    vxc = (np.arange(n_vol, dtype=np.float64) * pitch) - 0.5 * (n_vol - 1) * pitch
    VX, VY = np.meshgrid(vxc, vxc)
    z_mid_2d = z_mid + float(fold) * np.exp(-0.5 * (VX / 90.0) ** 2) * np.cos(VY / 220.0)
    sig = np.empty((24, n_vol, n_vol), dtype=np.float64)
    for iz in range(24):
        zc = float(iz) - 11.5
        lo = lower[o : o + n_vol, o : o + n_vol]
        hi = upper[o : o + n_vol, o : o + n_vol]
        if common is not None:
            c_plane = common if c_slope == 0.0 else ndi.shift(common, (zc * float(c_slope) / pitch) * f["dv_rc"], order=3, mode="reflect")
            cc = c_plane[o : o + n_vol, o : o + n_vol]
            lo = float(mix_c) * cc + float(mix_s) * lo
            hi = float(mix_c) * cc + float(mix_s) * hi
        az = 1.0 / (1.0 + np.exp(-np.clip((vz[iz] - z_mid_2d) / (0.25 * pitch), -40.0, 40.0)))
        sig[iz] = (1.0 - az) * lo + az * hi
    return sig + f["noise"][noise_name][:, o : o + n_vol, o : o + n_vol]


def test_candidate_arm_reproduces_frozen_run_f_rows_cell_for_cell() -> None:
    """Verify committed `evaluate_round10_11_candidate_x13c` reproduces frozen Run F rows cell for cell."""
    assert RUN_F_CSV.exists(), f"Missing frozen Run F CSV: {RUN_F_CSV}"

    # Pick diverse World-0 rows across BOTH F3 & F4 covering SUPPORT, CONTRADICT (veto), drop2-unavailable
    # recovery (`x13c_oneratio`), oblique false-SUPPORT caught by x13c on all 3 geometries, and static-common!
    target_keys = [
        ("F3_voronoi_cellular", "pinch_fold14", "correlated_sigma0p6vx", "known_shift_15um", "A_to_B", "residual_0um"),
        ("F3_voronoi_cellular", "pinch_fold14", "correlated_sigma0p6vx", "known_shift_18um", "B_to_A", "residual_0um"),
        ("F3_voronoi_cellular", "pinch_fold14", "correlated_sigma0p6vx", "known_shift_18um", "B_to_A", "residual_15um"),
        ("F3_voronoi_cellular", "tilted_partial_overlap", "white", "known_shift_18um", "A_to_B", "residual_0um"),
        ("F3_voronoi_cellular", "tilted_partial_overlap", "white", "known_shift_18um", "A_to_B", "residual_34um"),
        ("F3_voronoi_cellular", "tilted_partial_overlap", "white", "known_shift_18um", "B_to_A", "residual_0um"),
        ("F3_voronoi_cellular", "tilted_partial_overlap", "white", "known_shift_18um", "B_to_A", "residual_34um"),
        ("F3_voronoi_cellular", "separated_dz2p50", "white", "known_shift_18um", "A_to_B", "residual_0um"),
        ("F3_voronoi_cellular", "separated_dz2p50", "white", "known_shift_18um", "B_to_A", "residual_34um"),
        ("F3_voronoi_cellular", "pinch_fold14", "white", "static_common80_amp_unrelated", "A_to_B", "offset_0um"),
        ("F4_bandpass_warped", "pinch_fold14", "correlated_sigma0p6vx", "oblique_common80_var_s2", "B_to_A", "off_span_apparent"),
        ("F4_bandpass_warped", "separated_dz2p50", "white", "oblique_common80_var_s2", "A_to_B", "off_span_apparent"),
        ("F4_bandpass_warped", "tilted_partial_overlap", "white", "oblique_common80_var_s2", "A_to_B", "off_+18"),
        ("F4_bandpass_warped", "separated_dz2p50", "correlated_sigma0p6vx", "oblique_common50_var_s0.5", "A_to_B", "off_0"),
    ]
    frozen: dict[tuple[str, ...], dict[str, str]] = {}
    with RUN_F_CSV.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["world"] == "0":
                k = (r["family"], r["geometry"], r["noise_model"], r["material"], r["direction"], r["proposal_label"])
                if k in target_keys:
                    frozen[k] = r
    assert len(frozen) == len(target_keys), f"Matched {len(frozen)}/{len(target_keys)} Run F keys"

    cv = r10_5.load_coscientist_verifier_readonly()
    fields_by_fam = {
        fam: _build_run_f_world0_fields(cv, fam)
        for fam in ("F3_voronoi_cellular", "F4_bandpass_warped")
    }

    exact_cols = (
        "exp1010_psdfb_verdict", "exp1010_psdfb_reason",
        "x11_verdict", "x11_reason",
        "x11g_verdict", "x11g_reason",
        "x13c_verdict", "x13c_reason",
        "lagc_guard_applied", "lagc_detail",
        "anchor_stage", "anchor_outcome", "anchor_consistent",
        "d_gate_um", "d_gate_vx", "gate_below_one_voxel",
        "lin_frob", "lin_bound_active", "cvq_available", "cvq_pass",
        "n_outer_stations", "w_hat", "nu_outer_means_vx",
        "lagc_u_um", "lagc_v_um", "lagc_norm_um", "lagc_corr", "lagc_pixels",
        "drop1_lagc_ratio", "drop2_lagc_ratio",
        "error_estimate_um", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um",
    )

    vol_cache: dict[tuple[str, float, str, str], np.ndarray] = {}
    n_x13c_blocked_oblique = 0
    saw_oneratio_recovered_unavail = False

    with accel.enable_round10_fast_hotpaths(backend="auto"):
        for k in target_keys:
            fam, geom, noise_name, mat, d_lbl, p_lbl = k
            f = fields_by_fam[fam]
            pitch = float(f["pitch"])
            sd = int(f["surrogate_seed"])
            dv_uv = f["dv_uv"]
            fr = frozen[k]
            fold = float(fr["fold_z_amp_um"])
            spb = float(fr["sample_pitch_b_factor"])
            vk = (fam, fold, noise_name, mat)
            if vk not in vol_cache:
                if mat == "known_shift_15um":
                    vol_cache[vk] = _build_run_f_vol(f, fold, noise_name, lower=f["a"], upper=f["b_shift15"])
                elif mat == "known_shift_18um":
                    vol_cache[vk] = _build_run_f_vol(f, fold, noise_name, lower=f["a"], upper=f["b_shift18"])
                elif mat == "static_common80_amp_unrelated":
                    vol_cache[vk] = _build_run_f_vol(f, fold, noise_name, lower=f["a"], upper=f["u"], common=f["c"], mix_c=0.8, mix_s=0.2)
                else:
                    sh = float(fr["common_variance_share"])
                    slp = float(fr["shear_um_per_vx"])
                    vol_cache[vk] = _build_run_f_vol(
                        f, fold, noise_name, lower=f["a"], upper=f["u"], common=f["c"],
                        mix_c=math.sqrt(sh), mix_s=math.sqrt(1.0 - sh), c_slope=slp,
                    )
            vol_ab = vol_cache[vk]
            rev = (d_lbl == "B_to_A")
            vol_d = np.ascontiguousarray(vol_ab[::-1]) if rev else vol_ab
            fz = -fold if rev else fold
            z_mid = 11.5 * pitch
            g_name = "asymmetric_pinch_fold" if geom == "pinch_fold14" else geom
            z_lo = lambda U, V, _fz=fz, _g=g_name, _p=pitch: z_mid + _fz * np.exp(-0.5 * (U / 90.0) ** 2) * np.cos(V / 220.0) - 0.5 * r10_6._compute_overlap_dz_profile(U, V, _g, 95.0) * _p
            z_hi = lambda U, V, _fz=fz, _g=g_name, _p=pitch: z_mid + _fz * np.exp(-0.5 * (U / 90.0) ** 2) * np.cos(V / 220.0) + 0.5 * r10_6._compute_overlap_dz_profile(U, V, _g, 95.0) * _p
            sp_src, sp_dst = (pitch * spb, pitch) if rev else (pitch, pitch * spb)
            sa = v2b.build_surface_exact_pitch(cv, "A", vol_d, pitch, sp_src, 680.0, z_lo)
            sb = v2b.build_surface_exact_pitch(cv, "B", vol_d, pitch, sp_dst, 680.0, z_hi)
            tgt = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
            vs = r10_8.make_unified_dense_ray_sampler(vol_d, vol_d, pitch_um=pitch)
            sa0, sb0, _ = r10_8.reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)

            along = float(fr["proposal_along_um"])
            sgn = -1.0 if rev else 1.0
            prop = cv.ProposalFit(d_lbl, np.eye(2), (sgn * along * dv_uv).astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
            _, ma, mb = r10_5.trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop)

            got = cand_arm.evaluate_round10_11_candidate_x13c(
                vs, sa0, sb0, tgt, prop,
                surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb,
                n_null=r10_10.FROZEN_N_NULL_10_10, noise_mode="NX", stencil_policy="x11g_decided",
            )

            for col in exact_cols:
                got_s = "" if got.get(col) is None else str(got.get(col))
                exp_s = fr[col]
                assert got_s == exp_s, f"Run F cell mismatch on {k} col={col}: got={got_s!r} != frozen={exp_s!r}"

            if mat.startswith("oblique") and got["x11g_verdict"] == "SUPPORT" and got["x13c_verdict"] == "ABSTAIN":
                n_x13c_blocked_oblique += 1
            if got["x13c_reason"] == cand_arm.REASON_LAGC_UNAVAILABLE_V1011 and got["x13c_oneratio_verdict"] == got["x11g_verdict"]:
                saw_oneratio_recovered_unavail = True

    assert n_x13c_blocked_oblique >= 3, f"Expected >=3 oblique false SUPPORTs blocked by x13c, got {n_x13c_blocked_oblique}"
    assert saw_oneratio_recovered_unavail, "Expected x13c_oneratio shadow to recover the drop2-unavailable row"


def test_v2_builder_reserved_root_lock_schedule_b_balance_and_exact_pitch() -> None:
    """Verify reserved validation roots are hard-locked, Schedule B has 0.0 balance, and charts are exact-pitch."""
    sched = v2b.build_validation_schedule_v2_schedule_b()
    assert len(sched) == 64
    bal = v2b.audit_schedule_b_balance(sched)
    assert bal["max_abs_main_effect_mean"] == 0.0
    assert bal["max_abs_two_factor_product_mean"] == 0.0
    assert bal["max_abs_three_factor_product_mean"] == 0.0
    assert bal["full_factorial_2_pow_6"] is True
    assert bal["unique_seed_tuples_verified"] == 64 * (4 + (18 + 18 + 19 + 19) * 2)

    # Verify Cell 2 moved to 12.0 um (P1) and Cell 19 mild-tilt exists (P2)
    assert v2b.CELL_BY_ID_V2[2]["jump_um"] == 12.0
    assert 19 in v2b.CELL_BY_ID_V2 and v2b.CELL_BY_ID_V2[19]["stratum"] == "DIAGNOSTIC_MILD_TILT_REAL_SHIFT"

    # Reserved roots 1070000 and 1080000 MUST be blocked in every tuple position by default
    for bad_root in (1070000, 1080000):
        with pytest.raises(ValueError, match="locked"):
            v2b.spawn_v2_world_rngs(bad_root, 1, 0, 0)
        with pytest.raises(ValueError, match="locked"):
            v2b.spawn_v2_world_rngs(1069700, bad_root, 0, 0)
        with pytest.raises(ValueError, match="locked"):
            v2b.materialize_v2_cell_observations(sched[0], "F4_bandpass_warped", 0, 8.640, root_ns=bad_root, experiment_ns=1)

    # Exact-pitch layout & voxel phase arithmetic at both pitches
    for pitch in v2b.PITCHES_UM_V2:
        coords = v2b.exact_pitch_coords(v2b.HALF_UM_V2, pitch)
        assert float(np.max(np.abs(np.diff(coords) - pitch))) < 1e-12
        for pos, n_vol in v2b.VOLUME_SIDE_V2[pitch].items():
            centre = 0.5 * (n_vol - 1) * pitch
            frac = np.mod((centre + coords) / pitch + 1e-9, 1.0) - 1e-9
            exp_phase = 0.0 if pos == "chart_samples_on_voxel_centres" else 0.5
            assert float(np.max(np.abs(frac - exp_phase))) < 1e-6


def test_v2_builder_all_20_cells_smoke_and_stop_rule_scorer() -> None:
    """Materialize every cell 0..19 on dev root 1069700, verify geometry/truth invariants, and smoke-score."""
    sched = v2b.build_validation_schedule_v2_schedule_b()
    parent0 = sched[0]

    # Verify exact observation counts & exact-pitch invariants across ALL 20 cells
    for c_meta in v2b.CELLS_V2:
        cid = int(c_meta["cell"])
        fam = "F5_periodic_ribbed" if cid == 17 else ("F6_low_snr_faint" if cid == 18 else "F4_bandpass_warped")
        obs_list = v2b.materialize_v2_cell_observations(
            parent0, fam, cid, 8.640,
            root_ns=v2b.DEV_REHEARSAL_ROOT_V1011, experiment_ns=DEV_TEST_SMOKE_NS,
        )
        assert len(obs_list) == int(c_meta["obs_per_pitch"]), f"Cell {cid}: got {len(obs_list)} != {c_meta['obs_per_pitch']}"
        # Check exact-pitch uv_to_rc == index on first obs
        o0 = obs_list[0]
        assert o0.entropy_tuple[0] == v2b.DEV_REHEARSAL_ROOT_V1011
        for sf in (o0.surface_src_d0, o0.surface_dst_d0):
            uv = np.asarray(sf.uv_coords_um, dtype=np.float64)
            n = uv.shape[0]
            rr, cc = sf.uv_to_rc(uv.reshape(-1, 2))
            ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            assert float(np.max(np.abs(np.asarray(rr) - ii.ravel()))) < 1e-9
            assert float(np.max(np.abs(np.asarray(cc) - jj.ravel()))) < 1e-9

        if cid == 12:
            assert all(o.realized_truth_class == "WRONG" for o in obs_list)
        if cid in (16, 19):
            # Gap shear pushes nominal 0-um proposal residual to dz * slope (> 0 and <= 25 um)
            true_obs = [o for o in obs_list if o.is_true_proposal]
            assert all(o.realized_truth_class == "CORRECT" and o.true_median_error_um is not None and o.true_median_error_um > 1.0 for o in true_obs)

    # Smoke-evaluate representative cells through committed candidate arm + baseline + pair-line + stop-rule scorer
    scored_rows: list[dict[str, Any]] = []
    with accel.enable_round10_fast_hotpaths(backend="auto"):
        for cid, fam in ((0, "F4_bandpass_warped"), (2, "F4_bandpass_warped"), (3, "F4_bandpass_warped"), (15, "F4_bandpass_warped"), (18, "F6_low_snr_faint"), (19, "F4_bandpass_warped")):
            obs_list = v2b.materialize_v2_cell_observations(
                parent0, fam, cid, 8.640,
                root_ns=v2b.DEV_REHEARSAL_ROOT_V1011, experiment_ns=DEV_TEST_SMOKE_NS,
            )
            for o in obs_list[:2]:
                res = cand_arm.evaluate_round10_11_candidate_x13c(
                    o.vol_sampler, o.surface_src_d0, o.surface_dst_d0, o.target_mask, o.proposal,
                    surrogate_seed=o.surrogate_seed, src_buffered_mask=o.buffered_src_mask, dst_buffered_mask=o.buffered_dst_mask,
                    n_null=9, noise_mode="NX", include_baseline_exp1010=(cid == 15), include_pair_line_shadow=(cid == 19),
                )
                scored_rows.append({
                    "parent_idx": o.parent_idx,
                    "family": o.family,
                    "cell": o.cell,
                    "pitch_um": o.pitch_um,
                    "noise_model": o.noise_model,
                    "realized_truth_class": o.realized_truth_class,
                    "is_true_proposal": o.is_true_proposal,
                    "slope_um_per_vx": o.slope_um_per_vx,
                    "tilt_direction": o.tilt_direction,
                    **res,
                })
                if cid == 15:
                    assert "baseline_exp1010_verdict" in res
                if cid == 19:
                    assert "pl_d_norm_um" in res

    summary = v2b.score_v2_schedule_stop_rules(scored_rows)
    assert summary["S1_safety"]["n_rows_scored"] == len(scored_rows)
    assert summary["cell18_weak_texture_signed_decisions"] == 0
    assert summary["shadow_x13c_oneratio"] is not None
    assert "S4_clean_execution" in summary
    assert "white_noise_by_pitch" in summary
    assert "by_cell_and_pitch" in summary
    assert "by_family_and_pitch" in summary
    assert "faint_corners_by_pitch" in summary
    assert "direction_split_by_pitch" in summary


def test_v2_builder_decision32_per_root_lock() -> None:
    """Decision 32: unlocking one reserved root keeps the other hard-locked; bool/invalid rejected."""
    import inspect

    assert "allow_reserved_validation_root" not in inspect.signature(v2b.refuse_reserved_validation_roots).parameters
    assert "allow_reserved_validation_root" not in inspect.signature(v2b.spawn_v2_world_rngs).parameters
    assert "allow_reserved_validation_root" not in inspect.signature(v2b.materialize_v2_cell_observations).parameters

    # Unlocking 1070000 permits 1070000 only; 1080000 remains locked (and vice versa).
    v2b.refuse_reserved_validation_roots(1070000, 1, 0, 0, unlocked_validation_root=1070000)
    with pytest.raises(ValueError, match="1080000"):
        v2b.refuse_reserved_validation_roots(1080000, 1, 0, 0, unlocked_validation_root=1070000)
    with pytest.raises(ValueError, match="1080000"):
        v2b.refuse_reserved_validation_roots(1070000, 1080000, 0, 0, unlocked_validation_root=1070000)

    v2b.refuse_reserved_validation_roots(1080000, 1, 0, 0, unlocked_validation_root=1080000)
    with pytest.raises(ValueError, match="1070000"):
        v2b.refuse_reserved_validation_roots(1070000, 1, 0, 0, unlocked_validation_root=1080000)

    for bad in (True, False, 1069700, 999999, "1070000"):
        with pytest.raises(ValueError, match="unlocked_validation_root"):
            v2b.refuse_reserved_validation_roots(1069700, 1, 0, 0, unlocked_validation_root=bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        v2b.spawn_v2_world_rngs(True, 1, 0, 0)  # type: ignore[arg-type]


def test_v2_builder_decision30_31_cell9_zero_overlap_and_trim_flags() -> None:
    """Decisions 30 & 31: Cell 9 displaced proposals have 0 fit-voxel overlap and carry trim flags."""
    parent0 = v2b.build_validation_schedule_v2_schedule_b()[0]
    obs9 = v2b.materialize_v2_cell_observations(
        parent0, "F3_voronoi_cellular", 9, 8.640,
        root_ns=v2b.DEV_REHEARSAL_ROOT_V1011, experiment_ns=10697005,
    )
    assert len(obs9) == 6
    assert any(o.mask_trimmed_for_fit_overlap and o.n_fit_overlap_pixels_trimmed > 0 for o in obs9)
    for o in obs9:
        fit = np.asarray(o.proposal.v_fit_ids, dtype=np.int64)
        v_buf = np.union1d(
            o.surface_src_d0.footprint.voxels_for_mask(o.buffered_src_mask),
            o.surface_dst_d0.footprint.voxels_for_mask(o.buffered_dst_mask),
        )
        assert int(np.intersect1d(fit, v_buf, assume_unique=True).size) == 0
        assert o.mask_trimmed_for_fit_overlap == (o.n_fit_overlap_pixels_trimmed > 0)


def test_v2_scorer_decision33_empty_sets_strict_types_s4_and_shadow_denominator() -> None:
    """Decision 33: empty denominators -> None, string bool/num rejected, S4 enforced, NC excluded."""
    empty_res = v2b.score_v2_schedule_stop_rules([])
    assert empty_res["S1_safety"]["met"] is None
    assert empty_res["S1_safety"]["status"] == "NOT_EVALUABLE_EMPTY_DENOMINATOR"
    assert empty_res["S2_yield"]["met"] is None
    assert empty_res["S2b_realisation"]["met"] is None
    assert empty_res["S2c_cell_15"]["met"] is None
    assert empty_res["S4_clean_execution"]["met"] is None
    assert empty_res["all_stop_rules_met"] is False

    # Strict typing rejects string booleans and non-numeric strings.
    base_row = {
        "parent_idx": 0, "family": "F3_voronoi_cellular", "cell": 15, "pitch_um": 8.64,
        "noise_model": "white", "faint_corner": "contrast_1p00_noise_0p40", "direction": "A_to_B",
        "realized_truth_class": "CORRECT", "is_true_proposal": True, "slope_um_per_vx": 0.5,
        "tilt_direction": "along", "x13c_verdict": "SUPPORT", "x13c_reason": "SUPPORTED",
        "x11g_verdict": "SUPPORT", "exp1010_psdfb_verdict": "SUPPORT", "x13c_oneratio_verdict": "SUPPORT",
        "fold_fit_exceptions_n": 0,
    }
    with pytest.raises(TypeError, match="is_true_proposal"):
        v2b.score_v2_schedule_stop_rules([{**base_row, "is_true_proposal": "False"}])
    with pytest.raises(TypeError, match="slope_um_per_vx"):
        v2b.score_v2_schedule_stop_rules([{**base_row, "slope_um_per_vx": "0.5"}])
    with pytest.raises(TypeError, match="parent_idx"):
        v2b.score_v2_schedule_stop_rules([{**base_row, "parent_idx": True}])

    # NO_CORRESPONDENCE excluded from shadow recovery denominator & S4 catches build/eval/fold failures.
    rows_sh = [
        {
            **base_row, "cell": 10, "realized_truth_class": "NO_CORRESPONDENCE",
            "x11g_verdict": "CONTRADICT", "x13c_verdict": "ABSTAIN",
            "x13c_reason": cand_arm.REASON_LAGC_UNAVAILABLE_V1011, "x13c_oneratio_verdict": "CONTRADICT",
        },
        {
            **base_row, "cell": 19, "realized_truth_class": "CORRECT",
            "x11g_verdict": "SUPPORT", "x13c_verdict": "ABSTAIN",
            "x13c_reason": cand_arm.REASON_LAGC_UNAVAILABLE_V1011, "x13c_oneratio_verdict": "SUPPORT",
        },
    ]
    res_sh = v2b.score_v2_schedule_stop_rules(rows_sh, n_slot_build_failures=1)
    assert res_sh["shadow_x13c_oneratio"]["x13c_unavailable_lost_correct_rows"] == 1
    assert res_sh["shadow_x13c_oneratio"]["recovered_by_oneratio"] == 1
    assert res_sh["shadow_x13c_oneratio"]["denominator_excludes_no_correspondence"] is True
    assert res_sh["S4_clean_execution"]["met"] is False
    assert res_sh["all_stop_rules_met"] is False


def test_round10_12_shift_on_oblique_helper() -> None:
    """Note 015 §11 helper: exact pitch, isolated tuple, reserved-root lock, exact truth classes."""
    parent0 = v2b.build_validation_schedule_v2_schedule_b()[0]
    with pytest.raises(ValueError, match="1070000"):
        v2b.materialize_shift_on_oblique_observations(
            parent0, "F4_bandpass_warped", 8.640,
            root_ns=1070000, experiment_ns=1,
            common_shares=(0.50,), oblique_slopes_um_per_vx=(1.0,), oblique_directions=("along",),
        )
    obs = v2b.materialize_shift_on_oblique_observations(
        parent0, "F4_bandpass_warped", 8.640,
        root_ns=1069600, experiment_ns=10696199,
        common_shares=(0.50,), oblique_slopes_um_per_vx=(1.0,), oblique_directions=("along", "across"),
    )
    assert len(obs) == 2 * 2 * 3  # 2 directions x 2 obs dirs x 3 proposals
    assert all(o.entropy_tuple == [1069600, 10696199, 0, 1200] for o in obs)
    assert {o.realized_truth_class for o in obs} == {"CORRECT", "WRONG"}
    for o in obs:
        if o.subcase_label.endswith("_res0"):
            assert o.is_true_proposal is True and o.true_median_error_um == 0.0 and o.realized_truth_class == "CORRECT"
        if o.subcase_label.endswith("_res34"):
            assert o.is_true_proposal is False and o.true_median_error_um == 34.0 and o.realized_truth_class == "WRONG"
        assert o.mask_trimmed_for_fit_overlap is False and o.n_fit_overlap_pixels_trimmed == 0
        for sf in (o.surface_src_d0, o.surface_dst_d0):
            uv = np.asarray(sf.uv_coords_um, dtype=np.float64)
            rr, cc = sf.uv_to_rc(uv.reshape(-1, 2))
            ii, jj = np.meshgrid(np.arange(uv.shape[0]), np.arange(uv.shape[0]), indexing="ij")
            assert float(np.max(np.abs(np.asarray(rr) - ii.ravel()))) < 1e-9
            assert float(np.max(np.abs(np.asarray(cc) - jj.ravel()))) < 1e-9
