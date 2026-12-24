"""Probe 05 - rotated / sheared correspondences and non-identity proposals (`A_P != I`); `0.00 CU`, CPU only.

GAP BEING PROBED
Every proposal in the committed FLAT battery is a pure translation (`A_P = I`), and the true maps there are
pure translations too.  The physical anchor's total-map algebra (`A_F = A_P + M_d`, `F^{-1}(G(u)) =
A_F^{-1}(G(u) - t_F)`) is therefore only ever exercised with `A_P = I` on flat rows, and with fitted
proposals on the curved rows (2 signed decisions in 96 curved dev rows).  Here the upper sheet is the
lower sheet's texture under a known affine map `u_B = M u_A + t` (rotation + shear about the chart centre,
`t = 18 um`), and the proposal's linear part is varied independently of the truth:

  exact linear part            (A_P = M)       with translation residual 0 / 16 / 34 um
  identity linear part         (A_P = I)       with the centre exactly right, or 34 um off
  mirrored linear part         (A_P = M(-rot, -shear)) with the centre exactly right
  30 deg rotation, A_P = I, centre exact: the proposal is perfect at the chart centre but the median
      error over the target disk is ~35 um, i.e. WRONG - a translation-dominated estimator would SUPPORT.

Two local maps are used: rot and shear of the SAME sign (the only kind the paper validation design
contains) and of OPPOSITE sign (never in the design).  Truth = median over the target disk of
`|P(u) - (M u + t)|`, the committed rule.  The reverse direction uses the z-flipped volume with the exact
inverse maps.  World recipe / surfaces / trace / re-observation / evaluator calls are those of the committed
flat worker (via `gaal_flat_battery_lib`).  Audit root `1069600`, namespace `10696010`; `1070000` is never
instantiated.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
from scipy import ndimage as ndi

import gaal_probe_common as G

NS_AFFINE = 10696010
TRUE_SHIFT_UM = 18.0
TOL = 25.0
MAPS = (("rot+7_shear+0.05_design_like", 7.0, 0.05), ("rot+7_shear-0.05_not_in_design", 7.0, -0.05), ("rot+30_pure", 30.0, 0.0))
# Pure-rotation sweep evaluated ONLY with `A_P = I` and the centre exactly right.  The median error over the
# r = 95 um disk is 2 sin(rot/2) * 67.2 um: 18.7 (CORRECT), then 27.9 / 30.2 / 32.5 um (WRONG).  22 deg
# (25.6 um) is deliberately left out: it is inside the chart grid-scale ambiguity of the 25 um boundary.
ROT_SWEEP_DEG = (16.0, 24.0, 26.0, 28.0)


def lin(rot_deg: float, shear: float) -> np.ndarray:
    th = math.radians(rot_deg)
    r = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=np.float64)
    return r @ np.array([[1.0, shear], [0.0, 1.0]], dtype=np.float64)


def warp_texture(a: np.ndarray, m_uv: np.ndarray, t_uv_um: np.ndarray, pitch: float) -> np.ndarray:
    """`b` such that the feature at centred chart position `u` on `a` appears at `M u + t` on `b`."""
    s = np.array([[0.0, 1.0], [1.0, 0.0]])
    m_rc = s @ m_uv @ s  # (u, v) -> (row, col)
    t_rc = np.array([t_uv_um[1], t_uv_um[0]], dtype=np.float64) / pitch
    c = 0.5 * (np.array(a.shape, dtype=np.float64) - 1.0)
    m_inv = np.linalg.inv(m_rc)
    return ndi.affine_transform(a, m_inv, offset=c - m_inv @ (c + t_rc), order=3, mode="reflect")


def _worker(args: tuple[int, str]) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    import gaal_flat_battery_lib as L

    CV = L.CV
    world, family = args
    pitch = L.PITCHES[world % 2]
    rng = G.spawn_gaal_rngs(NS_AFFINE, source_id=world, cell_id=L.FAMILIES.index(family))
    a = L._texture(rng["texture"], family, pitch)
    e = rng["noise_1"].normal(0.0, 0.45, size=(L.NZ, L.N_XY, L.N_XY))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv_uv = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
    t_true = TRUE_SHIFT_UM * dv_uv
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(L.NZ) - L.MID) / 0.55)))[:, None, None]
    n_side = int(round(2.0 * L.HALF_EXTENT_UM / pitch)) + 1
    s_grid = (2.0 * L.HALF_EXTENT_UM / (n_side - 1)) / pitch
    c_off = L.grid_centre_offset_um(pitch)
    eye = np.eye(2)
    rows: list[dict[str, Any]] = []
    sweep = tuple((f"rotsweep{r:g}_pure", r, 0.0) for r in ROT_SWEEP_DEG)
    for map_lbl, rot, shr in MAPS + sweep:
        m_true = lin(rot, shr)
        b = warp_texture(a, m_true, t_true, pitch)
        vol = (1.0 - p_z) * a + p_z * b + e
        vol_sha = hashlib.sha256(np.ascontiguousarray(vol).tobytes()).hexdigest()
        if map_lbl.startswith("rotsweep"):
            props = [("identitylin_centre_exact", eye, t_true)]
        elif rot < 20.0:
            props = [
                ("exactlin_res0", m_true, t_true),
                ("exactlin_res16", m_true, t_true - 16.0 * dv_uv),
                ("exactlin_res34", m_true, t_true - 34.0 * dv_uv),
                ("identitylin_centre_exact", eye, t_true),
                ("identitylin_res34", eye, t_true - 34.0 * dv_uv),
                ("mirrorlin_centre_exact", lin(-rot, -shr), t_true),
            ]
        else:
            props = [
                ("exactlin_res0", m_true, t_true),
                ("identitylin_centre_exact", eye, t_true),
                ("exactlin_res34", m_true, t_true - 34.0 * dv_uv),
            ]
        for p_lbl, a_p, t_p in props:
            for d_lbl in ("A_to_B", "B_to_A"):
                rev = d_lbl == "B_to_A"
                vy_d = vol[::-1].copy() if rev else vol
                if rev:
                    m_d, t_d = np.linalg.inv(m_true), -np.linalg.inv(m_true) @ t_true
                    a_pd, t_pd = np.linalg.inv(a_p), -np.linalg.inv(a_p) @ t_p
                else:
                    m_d, t_d, a_pd, t_pd = m_true, t_true, a_p, t_p
                prop_d = CV.ProposalFit(d_lbl, np.asarray(a_pd, dtype=np.float64), np.asarray(t_pd, dtype=np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
                sa = CV._build_surface_grid("A", vy_d, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID - 0.5 * L.DZ))
                sb = CV._build_surface_grid("B", vy_d, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID + 0.5 * L.DZ))
                tgt = CV._make_target_mask(sa.uv_coords_um, "disk", 95.0)
                u = sa.uv_coords_um[tgt]
                err_analytic = float(np.median(np.linalg.norm(u @ (a_pd - m_d).T + (t_pd - t_d), axis=1)))
                # what the estimator can see: chart um -> index uses the NOMINAL pitch (see gaal_grid_scale_bias)
                err_grid = float(np.median(np.linalg.norm(u @ (s_grid * a_pd - m_d).T + (s_grid * t_pd - t_d) + c_off, axis=1)))
                tt = "CORRECT" if err_analytic < TOL else "WRONG"
                _, ma, mb = L.trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop_d)
                vs = L.make_unified_dense_ray_sampler(vy_d, vy_d, pitch_um=pitch)
                sa0, sb0, _ = L.reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
                rec = L.evaluate_exp1010_physical_anchor_shadow(vs, sa0, sb0, tgt, prop_d, surrogate_seed=int(rng["surrogate_seed_int"]), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=L.FROZEN_N_NULL_10_10)
                v = rec["verdict"]
                sl = L._slim(rec)
                pa = sl.get("physical_anchor_audit") or {}
                rows.append({
                    "world": world, "family": family, "pitch_um": pitch, "true_map": map_lbl, "rot_deg": rot, "shear": shr,
                    "proposal": p_lbl, "direction": d_lbl,
                    "true_median_error_um": round(err_analytic, 4), "grid_realised_median_error_um": round(err_grid, 4),
                    "truth_class": tt, "labels_agree_across_25um": bool((err_analytic < TOL) == (err_grid < TOL)),
                    "volume_sha256": vol_sha, "entropy_tuple": rng["entropy_tuple"],
                    "verdict": v, "reason": rec["reason"],
                    "error_estimate_um": sl.get("error_estimate_um"), "error_ci_low_um": sl.get("error_ci_low_um"), "error_ci_high_um": sl.get("error_ci_high_um"),
                    "nonrigid_orig_ci_low_um": sl.get("nonrigid_orig_ci_low_um"), "nonrigid_orig_ci_high_um": sl.get("nonrigid_orig_ci_high_um"),
                    "n_original_eligible": sl.get("n_original_eligible"), "n_final_fitted": sl.get("n_final_fitted"),
                    "anchor_outcome": pa.get("outcome"), "anchor_det_F": pa.get("det_F"), "anchor_cond_F": pa.get("cond_F"),
                    "anchor_odd_corr": pa.get("odd_corr"), "anchor_unexpl_frac": pa.get("unexpl_frac"),
                    "corr_at_proposal": sl.get("corr_at_proposal"), "corr_peak": sl.get("corr_peak"),
                    "ci_covers_grid_truth": (None if sl.get("error_ci_low_um") is None else bool(sl["error_ci_low_um"] - 1e-6 <= err_grid <= sl["error_ci_high_um"] + 1e-6)),
                    "nonrigid_ci_covers_grid_truth": (None if (sl.get("nonrigid_orig_ci_low_um") is None or sl.get("nonrigid_orig_ci_high_um") is None) else bool(sl["nonrigid_orig_ci_low_um"] - 1e-6 <= err_grid <= sl["nonrigid_orig_ci_high_um"] + 1e-6)),
                    "false_decision_by_committed_rule": bool((v == "SUPPORT" and tt != "CORRECT") or (v == "CONTRADICT" and tt != "WRONG")),
                })
    return rows


def main() -> None:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--families", nargs="*", default=["F3_voronoi_cellular", "F4_bandpass_warped"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=str, default="probe05_affine_proposals.json")
    a = ap.parse_args()
    import gaal_flat_battery_lib as L

    tasks = [(w, fam) for w in range(a.worlds) for fam in a.families]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_worker, t): t for t in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            rows.extend(fu.result())
            print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} done {futs[fu]}", flush=True)
    rows.sort(key=lambda r: (r["world"], r["family"], r["true_map"], r["proposal"], r["direction"]))

    def _tab(keys: tuple[str, ...]) -> list[dict[str, Any]]:
        agg: dict[tuple, dict[str, Any]] = {}
        for r in rows:
            k = tuple(r[x] for x in keys)
            d = agg.setdefault(k, {"n": 0, "SUPPORT": 0, "CONTRADICT": 0, "ABSTAIN": 0, "false_decisions": 0, "ci_evaluable": 0, "ci_misses_grid_truth": 0, "nonrigid_ci_evaluable": 0, "nonrigid_ci_misses_grid_truth": 0, "_truth": [], "_est": []})
            d["n"] += 1
            d[r["verdict"]] += 1
            d["false_decisions"] += int(r["false_decision_by_committed_rule"])
            if r["ci_covers_grid_truth"] is not None:
                d["ci_evaluable"] += 1
                d["ci_misses_grid_truth"] += int(not r["ci_covers_grid_truth"])
            if r["nonrigid_ci_covers_grid_truth"] is not None:
                d["nonrigid_ci_evaluable"] += 1
                d["nonrigid_ci_misses_grid_truth"] += int(not r["nonrigid_ci_covers_grid_truth"])
            d["_truth"].append(r["true_median_error_um"])
            if r["error_estimate_um"] is not None:
                d["_est"].append(r["error_estimate_um"] - r["grid_realised_median_error_um"])
        out = []
        for k, v in sorted(agg.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
            tr, es = v.pop("_truth"), v.pop("_est")
            out.append(dict(zip(keys, k), **v, truth_median_error_um_range=[round(min(tr), 2), round(max(tr), 2)],
                            mean_estimate_minus_grid_truth_um=(round(float(np.mean(es)), 3) if es else None), n_with_estimate=len(es)))
        return out

    from collections import Counter

    out = {
        "probe": "probe05_affine_proposals",
        "runtime": rt,
        "world_primitives": L.PROV,
        "seed_policy": {"root": G.GAAL_AUDIT_ROOT, "namespace": NS_AFFINE, "reserved_root_1070000_spent": False},
        "true_maps": [{"label": m, "rot_deg": r, "shear": s} for m, r, s in MAPS],
        "rotation_sweep_deg_identity_proposal_centre_exact": list(ROT_SWEEP_DEG),
        "true_shift_um": TRUE_SHIFT_UM,
        "labelling_rule": "truth = median over the target disk of |P(u) - (M u + t)| vs 25 um (committed rule)",
        "standin_caveat": "ProposalFit.predict_partner_uv is the stand-in's `A u + t` in (u, v); it matches the convention assumed at round10_10_registration.py line 307 but is not parity-verified against the untouched verifier for A != I",
        "n_independent_units_world_x_family": len(tasks),
        "n_rows": len(rows),
        "elapsed_s": sw.s(),
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
        "false_decisions_by_committed_rule": sum(int(r["false_decision_by_committed_rule"]) for r in rows),
        "units_with_any_false_decision": len({(r["world"], r["family"]) for r in rows if r["false_decision_by_committed_rule"]}),
        "rows_where_analytic_and_grid_truth_disagree_across_25um": sum(int(not r["labels_agree_across_25um"]) for r in rows),
        "by_map_proposal": _tab(("true_map", "proposal")),
        "by_map_proposal_direction": _tab(("true_map", "proposal", "direction")),
        "reasons": dict(Counter(r["reason"] for r in rows)),
        "anchor_outcomes": dict(Counter(str(r["anchor_outcome"]) for r in rows)),
        "rows": rows,
    }
    sha = G.write_json(G.HERE / a.out, out)
    print("rows", len(rows), "units", len(tasks), "elapsed_s", sw.s())
    print("verdicts", out["verdicts"], "| false decisions", out["false_decisions_by_committed_rule"], "| units with false", out["units_with_any_false_decision"], "| label disagreements", out["rows_where_analytic_and_grid_truth_disagree_across_25um"])
    for r in out["by_map_proposal"]:
        print("  ", r)
    print("anchor", out["anchor_outcomes"])
    print("sha256", sha)


if __name__ == "__main__":
    main()
