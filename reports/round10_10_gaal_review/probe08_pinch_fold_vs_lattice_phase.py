"""Probe 08 - the fold's and the pinch's OWN effect, separated from chart lattice phase (`0.00 CU`, CPU only).

WHY
In the committed curved battery every pinch / fold cell sits at pitch `9.362`, where the scene builder puts
chart samples half-way between voxel centres (probe04, `gaal_committed_rows_audit`).  All 48 of those rows
exit `ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS`, so `exp1010` has never returned a signed decision on a
pinch or a fold: its behaviour there - retention AND safety - is unmeasured.

WHAT
The repository's own geometry functions (`_compute_overlap_dz_profile`, `_build_surface_from_z_profile`,
the fold formula and the `0.25 vx` logistic transition of `materialize_immutable_3d_scene`) are used to
build height-field scenes over a volume with the curved builder's parameters, crossed over

  geometry       separated_dz2p50 / asymmetric_pinch_fold
  fold amplitude 0 / 3.5 / 14 um   (the design's pinch cells use 14)
  lattice phase  ON_LATTICE / HALF_VOXEL  (volume side parity; nothing else changes)
  residual       0 / 15 / 34 um    (15 and 34 are the design's pinch CORRECT / WRONG jumps)
  direction      A_to_B / B_to_A   (z-flipped volume, fold sign and proposal negated)

Each case runs the untouched `exp1010` evaluator (FROZEN).  At HALF_VOXEL phase it is run a second time with
probe04's in-process wrapper that skips only the lateral-correlation inflation of `bg_var`
(COUNTERFACTUAL; diagnostic, not a proposed repair; no repository file is modified).

NOT A REPLICA of the committed curved scenes: the true map here is a pure in-plane shift of an independent
stand-in texture (no `DisplacementField`, no background rotation / warp, no local rotation / shear, and the
proposal is supplied directly rather than fitted on a surrounding ring).

Audit root `1069600`, namespace `10696011`; `1070000` is never instantiated.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
from scipy import ndimage as ndi

import gaal_probe_common as G

NS_FOLD = 10696011
PITCHES = (8.640, 9.362)
SIDES = {8.640: {"ON_LATTICE": 176, "HALF_VOXEL": 177}, 9.362: {"ON_LATTICE": 164, "HALF_VOXEL": 163}}
FAMILIES = ("F3_voronoi_cellular", "F4_bandpass_warped")
GEOMETRIES = (
    ("separated_dz2p50", 0.0),
    ("separated_dz2p50", 14.0),
    ("asymmetric_pinch_fold", 0.0),
    ("asymmetric_pinch_fold", 3.5),
    ("asymmetric_pinch_fold", 14.0),
)
RESIDUALS_UM = (0.0, 15.0, 34.0)
TRUE_SHIFT_UM = 18.0
TOL = 25.0


def run_unit(args: tuple) -> list[dict[str, Any]]:
    world, family = args
    G.assert_governed_runtime()
    import probe04_station1_lattice_phase as P4  # reuses its world parameters and its estimator wrappers
    from vesuvius_lab.round10_5_registration import trace_buffered_target_evaluation_voxels
    from vesuvius_lab.round10_6_registration import _build_surface_from_z_profile, _compute_overlap_dz_profile
    from vesuvius_lab.round10_8_registration import make_unified_dense_ray_sampler, reobserve_surfaces_with_unified_ray_d0

    cv = P4.CV
    nz, noise_std, half = P4.NZ, P4.NOISE_STD, P4.HALF_UM
    pitch = PITCHES[world % 2]
    rng = G.spawn_gaal_rngs(NS_FOLD, source_id=world, cell_id=FAMILIES.index(family))
    n_gen = 180  # one realisation, cropped centrally, so both lattice phases see the same texture and noise
    a_full = cv._generate_2d_texture_field(rng["texture"], family, n_gen, n_gen, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)), contrast_scale=0.90)
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)])
    dv_uv = np.array([dv[1], dv[0]])
    b_full = ndi.shift(a_full, (TRUE_SHIFT_UM / pitch) * dv, order=3, mode="reflect")
    e_full = rng["noise_1"].normal(0.0, noise_std, size=(nz, n_gen, n_gen))
    z_mid_um = 0.5 * (nz - 1) * pitch
    vz = np.arange(nz) * pitch
    sd = int(rng["surrogate_seed_int"])
    rows: list[dict[str, Any]] = []

    for phase in ("ON_LATTICE", "HALF_VOXEL"):
        n_vol = SIDES[pitch][phase]
        o = (n_gen - n_vol) // 2
        a, b, e = a_full[o:o + n_vol, o:o + n_vol], b_full[o:o + n_vol, o:o + n_vol], e_full[:, o:o + n_vol, o:o + n_vol]
        vxc = (np.arange(n_vol) * pitch) - 0.5 * (n_vol - 1) * pitch
        VX, VY = np.meshgrid(vxc, vxc)
        for geom, fold in GEOMETRIES:
            for d_lbl in ("A_to_B", "B_to_A"):
                rev = d_lbl == "B_to_A"
                fz = -fold if rev else fold  # a z-flip mirrors the fold

                def _ridge(U: np.ndarray, V: np.ndarray, fz: float = fz) -> np.ndarray:
                    return fz * np.exp(-0.5 * (U / 90.0) ** 2) * np.cos(V / 220.0)

                z_mid_2d = z_mid_um + _ridge(VX, VY)
                lo, hi = (b, a) if rev else (a, b)
                sig = np.empty((nz, n_vol, n_vol), dtype=np.float64)
                for iz in range(nz):
                    az = 1.0 / (1.0 + np.exp(-np.clip((vz[iz] - z_mid_2d) / (0.25 * pitch), -40.0, 40.0)))
                    sig[iz] = (1.0 - az) * lo + az * hi
                vol = sig + (e[::-1] if rev else e)

                def _z_lo(U: np.ndarray, V: np.ndarray, geom: str = geom) -> np.ndarray:
                    return z_mid_um + _ridge(U, V) - 0.5 * _compute_overlap_dz_profile(U, V, geom, 95.0) * pitch

                def _z_hi(U: np.ndarray, V: np.ndarray, geom: str = geom) -> np.ndarray:
                    return z_mid_um + _ridge(U, V) + 0.5 * _compute_overlap_dz_profile(U, V, geom, 95.0) * pitch

                sa = _build_surface_from_z_profile(cv, "A", vol, pitch, pitch, half, _z_lo, None)
                sb = _build_surface_from_z_profile(cv, "B", vol, pitch, pitch, half, _z_hi, None)
                tgt = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
                vs = make_unified_dense_ray_sampler(vol, vol, pitch_um=pitch)
                sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
                dz_t = _compute_overlap_dz_profile(sa.uv_coords_um[..., 0], sa.uv_coords_um[..., 1], geom, 95.0)[tgt]
                for res in RESIDUALS_UM:
                    p_uv = (TRUE_SHIFT_UM - res) * dv_uv
                    if rev:
                        p_uv = -p_uv
                    prop = cv.ProposalFit(d_lbl, np.eye(2), p_uv.astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
                    _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop)
                    for mode in (("FROZEN",) if phase == "ON_LATTICE" else ("FROZEN", "COUNTERFACTUAL_NO_LATERAL_INFLATION")):
                        P4._LAST_DIAG.clear()
                        rec = P4._evaluate(mode, vs, sa0, sb0, tgt, prop, sd, ma, mb)
                        tel = rec.get("ray_filter_telemetry") or {}
                        ts, td = tel.get("station_1_src_on_orig") or {}, tel.get("station_1_dst_all") or {}
                        pa = rec.get("physical_anchor_audit") or {}
                        nuis = rec.get("nuisance_audit") or {}
                        rows.append({
                            "world": world, "family": family, "pitch_um": pitch, "volume_side_vx": n_vol, "lattice_phase": phase,
                            "chart_lattice_distance_vx": round(P4.chart_lattice_distance(pitch, n_vol, half), 4),
                            "geometry": geom, "fold_z_amp_um": fold, "direction": d_lbl, "designed_residual_um": res,
                            "truth_class": "CORRECT" if res < TOL else "WRONG", "mode": mode,
                            "target_px_with_separation_below_1vx_frac": round(float(np.mean(dz_t < 1.0)), 4),
                            "verdict": rec["verdict"], "reason": rec["reason"],
                            "false_decision": bool((rec["verdict"] == "SUPPORT" and res > TOL) or (rec["verdict"] == "CONTRADICT" and res < TOL)),
                            "n_original_eligible": rec.get("n_original_eligible"), "n_direct_sign_kept": rec.get("n_direct_sign_kept"), "n_geom0_kept": rec.get("n_geom0_kept"),
                            "n_outer_sampled_kept": rec.get("n_outer_sampled_kept"), "n_s1_disjoint_normal": rec.get("n_s1_disjoint_normal"),
                            "n_ray_continuity_kept": rec.get("n_ray_continuity_kept"), "n_final_fitted": rec.get("n_final_fitted"),
                            "s1_src_n_in": ts.get("n_in"), "s1_src_lost_trough": ts.get("lost_trough"), "s1_src_lost_var_or_sdr": ts.get("lost_var_or_sdr"), "s1_src_lost_step_corr": ts.get("lost_step_corr"),
                            "s1_dst_n_in": td.get("n_in"), "s1_dst_lost_var_or_sdr": td.get("lost_var_or_sdr"),
                            "pipeline_r_lat1": None if P4._LAST_DIAG.get("r_lat1") is None else round(P4._LAST_DIAG["r_lat1"], 4),
                            "pipeline_bg_var_before_lateral_step": None if P4._LAST_DIAG.get("bg_var_stencil_calibrated") is None else round(P4._LAST_DIAG["bg_var_stencil_calibrated"], 5),
                            "pipeline_bg_var_used": nuis.get("bg_var"),
                            "error_estimate_um": rec.get("error_estimate_um"), "error_ci_low_um": rec.get("error_ci_low_um"), "error_ci_high_um": rec.get("error_ci_high_um"),
                            "nonrigid_orig_ci_low_um": rec.get("nonrigid_orig_ci_low_um"), "nonrigid_orig_ci_high_um": rec.get("nonrigid_orig_ci_high_um"),
                            "n_eff": rec.get("n_eff"), "corr_at_proposal": rec.get("corr_at_proposal"),
                            "anchor_outcome": pa.get("outcome"), "anchor_unexpl_frac": pa.get("unexpl_frac"), "anchor_det_F": pa.get("det_F"),
                            "entropy_tuple": rng["entropy_tuple"],
                        })
    return rows


def main() -> None:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--families", nargs="*", default=list(FAMILIES))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=str, default="probe08_pinch_fold_vs_lattice_phase.json")
    a = ap.parse_args()
    cv, prov = G.install_world_primitives()
    tasks = [(w, f) for w in range(a.worlds) for f in a.families]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    if a.workers <= 1:
        for i, t in enumerate(tasks, 1):
            rows.extend(run_unit(t))
            print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} done {t}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(run_unit, t): t for t in tasks}
            for i, fu in enumerate(as_completed(futs), 1):
                rows.extend(fu.result())
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} done {futs[fu]}", flush=True)
    rows.sort(key=lambda r: (r["world"], r["family"], r["lattice_phase"], r["geometry"], r["fold_z_amp_um"], r["direction"], r["designed_residual_um"], r["mode"]))

    def _agg(sel) -> dict[str, Any]:
        sub = [r for r in rows if sel(r)]
        n_in = sum(r["s1_src_n_in"] or 0 for r in sub)
        lost = sum(r["s1_src_lost_var_or_sdr"] or 0 for r in sub)
        corr = [r for r in sub if r["truth_class"] == "CORRECT"]
        wrong = [r for r in sub if r["truth_class"] == "WRONG"]

        def _med(key: str) -> float | None:
            v = [r[key] for r in sub if r.get(key) is not None]
            return round(float(np.median(v)), 4) if v else None

        return {
            "n": len(sub), "units": len({(r["world"], r["family"]) for r in sub}),
            "SUPPORT": sum(r["verdict"] == "SUPPORT" for r in sub), "CONTRADICT": sum(r["verdict"] == "CONTRADICT" for r in sub), "ABSTAIN": sum(r["verdict"] == "ABSTAIN" for r in sub),
            "false_decisions": sum(r["false_decision"] for r in sub), "units_with_false_decision": len({(r["world"], r["family"]) for r in sub if r["false_decision"]}),
            "landmark_loss_exits": sum(r["reason"] == "ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS" for r in sub),
            "correct_supported": f"{sum(r['verdict'] == 'SUPPORT' for r in corr)}/{len(corr)}",
            "wrong_contradicted": f"{sum(r['verdict'] == 'CONTRADICT' for r in wrong)}/{len(wrong)}",
            "s1_src_lost_var_or_sdr_frac": round(lost / n_in, 4) if n_in else None,
            "median_n_original_eligible": _med("n_original_eligible"), "median_n_s1_disjoint_normal": _med("n_s1_disjoint_normal"),
            "median_n_ray_continuity_kept": _med("n_ray_continuity_kept"), "median_n_final_fitted": _med("n_final_fitted"),
            "median_pipeline_r_lat1": _med("pipeline_r_lat1"), "median_pipeline_bg_var_used": _med("pipeline_bg_var_used"),
            "reasons": dict(sorted({k: sum(r["reason"] == k for r in sub) for k in {r["reason"] for r in sub}}.items())),
        }

    table = []
    for mode, phase in (("FROZEN", "ON_LATTICE"), ("FROZEN", "HALF_VOXEL"), ("COUNTERFACTUAL_NO_LATERAL_INFLATION", "HALF_VOXEL")):
        for geom, fold in GEOMETRIES:
            table.append({"mode": mode, "lattice_phase": phase, "geometry": geom, "fold_z_amp_um": fold,
                          **_agg(lambda r, m=mode, ph=phase, g=geom, f=fold: r["mode"] == m and r["lattice_phase"] == ph and r["geometry"] == g and r["fold_z_amp_um"] == f)})
    by_res = []
    for mode, phase in (("FROZEN", "ON_LATTICE"), ("FROZEN", "HALF_VOXEL"), ("COUNTERFACTUAL_NO_LATERAL_INFLATION", "HALF_VOXEL")):
        for pinch in (False, True):
            for res in RESIDUALS_UM:
                by_res.append({"mode": mode, "lattice_phase": phase, "pinch_geometry": pinch, "designed_residual_um": res,
                               **{k: v for k, v in _agg(lambda r, m=mode, ph=phase, pn=pinch, rs=res: r["mode"] == m and r["lattice_phase"] == ph and (r["geometry"] == "asymmetric_pinch_fold") == pn and r["designed_residual_um"] == rs).items() if k in ("n", "SUPPORT", "CONTRADICT", "ABSTAIN", "false_decisions", "landmark_loss_exits")}})
    out = {
        "probe": "probe08_pinch_fold_vs_lattice_phase",
        "runtime": rt,
        "world_primitives": prov,
        "seed_policy": {"root": G.GAAL_AUDIT_ROOT, "namespace": NS_FOLD, "reserved_root_1070000_spent": False},
        "design": {"geometries": [list(g) for g in GEOMETRIES], "residuals_um": list(RESIDUALS_UM), "true_shift_um": TRUE_SHIFT_UM, "volume_sides": {str(k): v for k, v in SIDES.items()},
                   "note": "pure-shift true map on stand-in textures over the repository's own pinch / fold geometry; not a replica of the committed curved scenes"},
        "n_independent_units_world_x_family": len(tasks),
        "n_rows": len(rows),
        "elapsed_s": sw.s(),
        "by_mode_phase_geometry": table,
        "by_mode_phase_pinch_residual": by_res,
        "overall": {f"{m}|{ph}": _agg(lambda r, m=m, ph=ph: r["mode"] == m and r["lattice_phase"] == ph) for m, ph in (("FROZEN", "ON_LATTICE"), ("FROZEN", "HALF_VOXEL"), ("COUNTERFACTUAL_NO_LATERAL_INFLATION", "HALF_VOXEL"))},
        "false_decision_rows": [r for r in rows if r["false_decision"]],
        "rows": rows,
    }
    sha = G.write_json(G.HERE / a.out, out)
    for t in table:
        print({k: t[k] for k in ("mode", "lattice_phase", "geometry", "fold_z_amp_um", "n", "SUPPORT", "CONTRADICT", "ABSTAIN", "false_decisions", "landmark_loss_exits", "correct_supported", "wrong_contradicted", "s1_src_lost_var_or_sdr_frac", "median_n_original_eligible", "median_n_s1_disjoint_normal", "median_n_ray_continuity_kept", "median_n_final_fitted", "median_pipeline_r_lat1")})
    for k, v in out["overall"].items():
        print(k, {kk: v[kk] for kk in ("n", "units", "SUPPORT", "CONTRADICT", "ABSTAIN", "false_decisions", "units_with_false_decision", "landmark_loss_exits")})
    print("rows", len(rows), "elapsed_s", sw.s(), "sha256", sha)


if __name__ == "__main__":
    main()
