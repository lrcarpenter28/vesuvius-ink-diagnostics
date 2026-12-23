"""Dev 05 - does the LINEAR-BOUND flag catch fits that cannot represent the true map? (`0.00 CU`, dev root only)

BACKGROUND
The committed fit (`_fast_constrained_affine_fit`) rescales the linear part of its correction whenever the
Frobenius norm exceeds `0.28`.  A pure rotation by `theta` away from the proposal needs a correction of norm
`2 sqrt(2) sin(theta / 2)`: `0.28` is reached at `11.4 deg`.  Beyond that the fit cannot represent the truth,
and in the first round 37 of 115 intervals missed it under `16 - 30 deg` rotations.  `exp1011_shadow`
abstains when the fit that the verdict used ended on the bound (`gaal11_shadow_repairs.py`).

WORLDS
Audit root `1069600`, NEW namespace `10696102` (`--selftest` uses `10696105`).  First-round probe-05 recipe:
the upper sheet is the lower sheet's texture under a known rotation about the chart centre plus an `18 um`
shift.  Seven rotations (`4, 8, 10, 12, 16, 24, 30 deg`), three proposals each, both directions:
  `identitylin_centre_exact`  `A_P = I`, centre exactly right: the fit must supply the whole rotation;
  `exactlin_res0`             `A_P` = the true linear part, no residual: no correction needed;
  `exactlin_res34`            `A_P` = the true linear part, `34 um` off: a translation is needed, nothing linear.
Truth = median over the target disk of `|P(u) - (M u + t)|` against `25 um` (the committed rule).

ENDPOINTS, AND WHAT WOULD COUNT AS THE FLAG FAILING (written before the namespace was drawn)
  L1 detection.   Rows that need a linear correction ABOVE the bound (`identitylin`, `theta >= 12 deg`) and
                  reach the fit: the fraction with the flag raised.  Bar: at least `0.95`.
  L2 false alarms. Rows that need a linear correction below `0.9 x` the bound (`identitylin` with
                  `theta <= 10 deg`, and every `exactlin` row) and reach the fit: the fraction with the flag
                  raised.  Bar: at most `0.05`.  Correct `exp1010` decisions lost to the flag there: reported.
  L3 what it buys. Interval coverage of the grid-realised truth with and without the flag; `exp1010` false
                  decisions on flagged rows.  No bar.

Stand-in caveat (unchanged from the first round): `ProposalFit.predict_partner_uv` is the stand-in's
`A u + t`; for `A != I` it has not been compared with the untouched verifier.  `1070000` is never instantiated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
from scipy import ndimage as ndi

import gaal11_common as C

G = C.G
RT = G.assert_governed_runtime()

TRUE_SHIFT_UM = 18.0
TOL = 25.0
ROTATIONS_DEG = (4.0, 8.0, 10.0, 12.0, 16.0, 24.0, 30.0)
CAP = 0.28
COLS = (
    "world", "family", "pitch_um", "rot_deg", "proposal", "direction", "required_lin_frob", "required_over_cap",
    "true_median_error_um", "grid_realised_median_error_um", "truth_class",
    "exp1010_verdict", "exp1010_reason", "exp1010_false_decision", "x11_verdict", "x11_reason", "x11_false_decision", "x11_decision_removed",
    "anchor_stage", "lin_frob", "lin_bound_active", "lin_bound_near", "cvq_pass",
    "error_estimate_um", "error_ci_low_um", "error_ci_high_um", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um",
    "ci_covers_grid_truth", "nonrigid_ci_covers_grid_truth", "n_original_eligible", "n_final_fitted",
    "fold_fit_exceptions_n", "evaluator_exception", "volume_sha256_16", "entropy_tuple",
)


def lin(rot_deg: float) -> np.ndarray:
    th = math.radians(rot_deg)
    return np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=np.float64)


def warp_texture(a: np.ndarray, m_uv: np.ndarray, t_uv_um: np.ndarray, pitch: float) -> np.ndarray:
    """`b` such that the feature at centred chart position `u` on `a` appears at `M u + t` on `b` (first-round probe 05)."""
    s = np.array([[0.0, 1.0], [1.0, 0.0]])
    m_rc = s @ m_uv @ s
    t_rc = np.array([t_uv_um[1], t_uv_um[0]], dtype=np.float64) / pitch
    c = 0.5 * (np.array(a.shape, dtype=np.float64) - 1.0)
    m_inv = np.linalg.inv(m_rc)
    return ndi.affine_transform(a, m_inv, offset=c - m_inv @ (c + t_rc), order=3, mode="reflect")


def _worker(args: tuple) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    import gaal11_flat_lib as F

    L, CV, X = F.L, F.CV, F.X
    ns, world, family = args
    pitch = L.PITCHES[world % 2]
    rng = C.spawn_dev_rngs(ns, source_id=world, cell_id=L.FAMILIES.index(family))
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
    sd = int(rng["surrogate_seed_int"])
    X.install_tap()
    rows: list[dict[str, Any]] = []
    for rot in ROTATIONS_DEG:
        m_true = lin(rot)
        b = warp_texture(a, m_true, t_true, pitch)
        vol = (1.0 - p_z) * a + p_z * b + e
        vol_sha = hashlib.sha256(np.ascontiguousarray(vol).tobytes()).hexdigest()
        for p_lbl, a_p, t_p in (("identitylin_centre_exact", eye, t_true), ("exactlin_res0", m_true, t_true), ("exactlin_res34", m_true, t_true - 34.0 * dv_uv)):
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
                err_grid = float(np.median(np.linalg.norm(u @ (s_grid * a_pd - m_d).T + (s_grid * t_pd - t_d) + c_off, axis=1)))
                tt = "CORRECT" if err_analytic < TOL else "WRONG"
                req = float(np.linalg.norm(m_d - a_pd))
                _, ma, mb = L.trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop_d)
                vs = L.make_unified_dense_ray_sampler(vy_d, vy_d, pitch_um=pitch)
                sa0, sb0, _ = L.reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
                ev_exc = None
                try:
                    rec, sh = X.evaluate_exp1010_with_shadow(vs, sa0, sb0, tgt, prop_d, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=L.FROZEN_N_NULL_10_10)
                except Exception as exc:  # noqa: BLE001
                    ev_exc = f"{type(exc).__name__}: {str(exc)[:200]}"
                    rec = {"verdict": "EXCEPTION", "reason": "EVALUATOR_RAISED_" + type(exc).__name__}
                    sh = {"verdict": "ABSTAIN", "reason": "ABSTAIN_EVALUATOR_EXCEPTION", "decision_removed": False, "anchor_stage_reached": False}
                    X.CAPTURE.clear()

                def _cov(lo: Any, hi: Any) -> Any:
                    return None if (lo is None or hi is None) else bool(lo - 1e-6 <= err_grid <= hi + 1e-6)

                rows.append({
                    "world": world, "family": family, "pitch_um": pitch, "rot_deg": rot, "proposal": p_lbl, "direction": d_lbl,
                    "required_lin_frob": round(req, 5), "required_over_cap": round(req / CAP, 4),
                    "true_median_error_um": round(err_analytic, 4), "grid_realised_median_error_um": round(err_grid, 4), "truth_class": tt,
                    "exp1010_verdict": rec["verdict"], "exp1010_reason": rec["reason"], "exp1010_false_decision": F.is_false_decision(rec["verdict"], tt),
                    "x11_verdict": sh["verdict"], "x11_reason": sh["reason"], "x11_false_decision": F.is_false_decision(sh["verdict"], tt), "x11_decision_removed": sh["decision_removed"],
                    "anchor_stage": sh["anchor_stage_reached"], "lin_frob": sh.get("lin_frob"), "lin_bound_active": sh.get("linear_bound_active"), "lin_bound_near": sh.get("linear_bound_near"),
                    "cvq_pass": sh.get("rule_CVQ_pass"),
                    "error_estimate_um": rec.get("error_estimate_um"), "error_ci_low_um": rec.get("error_ci_low_um"), "error_ci_high_um": rec.get("error_ci_high_um"),
                    "nonrigid_orig_ci_low_um": rec.get("nonrigid_orig_ci_low_um"), "nonrigid_orig_ci_high_um": rec.get("nonrigid_orig_ci_high_um"),
                    "ci_covers_grid_truth": _cov(rec.get("error_ci_low_um"), rec.get("error_ci_high_um")),
                    "nonrigid_ci_covers_grid_truth": _cov(rec.get("nonrigid_orig_ci_low_um"), rec.get("nonrigid_orig_ci_high_um")),
                    "n_original_eligible": rec.get("n_original_eligible"), "n_final_fitted": rec.get("n_final_fitted"),
                    "fold_fit_exceptions_n": len(sh.get("fold_fit_exceptions") or []), "evaluator_exception": ev_exc,
                    "volume_sha256_16": vol_sha[:16], "entropy_tuple": "-".join(str(x) for x in rng["entropy_tuple"]),
                })
    return rows


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fit = [r for r in rows if r["lin_frob"] is not None]  # reached the fit / anchor stage
    over = [r for r in fit if r["proposal"] == "identitylin_centre_exact" and r["rot_deg"] >= 12.0]
    under = [r for r in fit if r["required_over_cap"] < 0.9]

    def _rate(sel: list[dict[str, Any]]) -> dict[str, Any]:
        k = sum(1 for r in sel if r["lin_bound_active"])
        return {"rows_reaching_fit": len(sel), "flag_raised": k, "fraction": None if not sel else round(k / len(sel), 4)}

    def _cov(sel: list[dict[str, Any]], key: str) -> dict[str, Any]:
        ev = [r for r in sel if r[key] is not None]
        return {"intervals": len(ev), "miss_grid_truth": sum(1 for r in ev if not r[key])}

    by_rot = []
    for rot in ROTATIONS_DEG:
        for prop in ("identitylin_centre_exact", "exactlin_res0", "exactlin_res34"):
            ss = [r for r in rows if r["rot_deg"] == rot and r["proposal"] == prop]
            sf = [r for r in ss if r["lin_frob"] is not None]
            by_rot.append({
                "rot_deg": rot, "proposal": prop, "rows": len(ss), "required_over_cap": ss[0]["required_over_cap"] if ss else None,
                "truth": dict(Counter(r["truth_class"] for r in ss)),
                "reached_fit": len(sf), "flag_raised": sum(1 for r in sf if r["lin_bound_active"]),
                "median_lin_frob": None if not sf else round(float(np.median([r["lin_frob"] for r in sf])), 4),
                "exp1010": dict(Counter(r["exp1010_verdict"] for r in ss)), "exp1010_false": sum(1 for r in ss if r["exp1010_false_decision"]),
                "exp1011": dict(Counter(r["x11_verdict"] for r in ss)), "exp1011_false": sum(1 for r in ss if r["x11_false_decision"]),
                "nonrigid_ci": _cov(ss, "nonrigid_ci_covers_grid_truth"),
            })
    flagged = [r for r in fit if r["lin_bound_active"]]
    unflag = [r for r in fit if not r["lin_bound_active"]]
    removed = Counter(f"{'false' if r['exp1010_false_decision'] else 'correct'}|{r['x11_reason']}" for r in rows if r["x11_decision_removed"])
    return {
        "n_rows": len(rows),
        "n_units_world_x_family": len({(r["world"], r["family"]) for r in rows}),
        "L1_detection_required_correction_above_bound": _rate(over),
        "L2_false_alarms_required_correction_below_0p9_bound": {
            **_rate(under),
            "exp1010_correct_decisions_there": sum(1 for r in under if r["exp1010_verdict"] in ("SUPPORT", "CONTRADICT") and not r["exp1010_false_decision"]),
            "of_which_lost_to_the_flag": sum(1 for r in under if r["x11_reason"] == "ABSTAIN_FIT_ENDED_ON_LINEAR_BOUND" and r["exp1010_verdict"] in ("SUPPORT", "CONTRADICT") and not r["exp1010_false_decision"]),
        },
        "L3_interval_coverage": {
            "flagged_rows": {"nonrigid": _cov(flagged, "nonrigid_ci_covers_grid_truth"), "error_ci": _cov(flagged, "ci_covers_grid_truth")},
            "unflagged_rows": {"nonrigid": _cov(unflag, "nonrigid_ci_covers_grid_truth"), "error_ci": _cov(unflag, "ci_covers_grid_truth")},
        },
        "exp1010": {"decisions": sum(1 for r in rows if r["exp1010_verdict"] in ("SUPPORT", "CONTRADICT")), "false": sum(1 for r in rows if r["exp1010_false_decision"]),
                    "false_on_flagged_rows": sum(1 for r in flagged if r["exp1010_false_decision"]),
                    "decisions_on_flagged_rows": sum(1 for r in flagged if r["exp1010_verdict"] in ("SUPPORT", "CONTRADICT"))},
        "exp1011_shadow": {"decisions": sum(1 for r in rows if r["x11_verdict"] in ("SUPPORT", "CONTRADICT")), "false": sum(1 for r in rows if r["x11_false_decision"])},
        "decisions_removed_by_reason": dict(sorted(removed.items())),
        "by_rotation_and_proposal": by_rot,
        "exceptions": {"frozen_evaluator_raised_rows": sum(1 for r in rows if r["exp1010_verdict"] == "EXCEPTION"), "rows_with_a_fold_fit_exception": sum(1 for r in rows if (r["fold_fit_exceptions_n"] or 0) > 0)},
        "false_decision_rows_exp1010": [r for r in rows if r["exp1010_false_decision"]][:60],
        "false_decision_rows_exp1011_shadow": [r for r in rows if r["x11_false_decision"]][:60],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--families", nargs="+", default=["F3_voronoi_cellular", "F4_bandpass_warped"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    import gaal11_flat_lib as F

    ns = C.NS11_SELFTEST if a.selftest else C.NS11_ROTATION_CAP
    tasks = [(ns, w, fam) for w in range(a.worlds) for fam in a.families]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_worker, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            t = futs[fut]
            try:
                rows.extend(fut.result())
            except Exception as exc:  # noqa: BLE001
                failed.append({"unit": [t[1], t[2]], "type": type(exc).__name__, "message": str(exc)[:400]})
                print(f"[{sw.s():7.1f}s] unit FAILED {t[1:]}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                continue
            print(f"[{sw.s():7.1f}s] unit {i}/{len(tasks)} done {t[1:]}", flush=True)
    rows.sort(key=lambda r: (r["world"], r["family"], r["rot_deg"], r["proposal"], r["direction"]))
    stem = "dev05_selftest_linear_bound" if a.selftest else "dev05_linear_bound"
    csv_path = C.out_path(stem, F.PROV, "_rows.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(COLS), lineterminator="\n")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLS})
    summ = {
        "probe": "dev05_linear_bound",
        "is_selftest_not_the_preregistered_run": bool(a.selftest),
        "runtime": RT,
        "world_primitives": F.PROV,
        "seed_policy": C.seed_policy(ns, note="world = source id, family index = cell id"),
        "shadow_spec_id": F.X.SPEC["spec_id"],
        "shadow_module_sha256": G.sha256_file(C.DEV_DIR / "gaal11_shadow_repairs.py"),
        "runner_sha256": G.sha256_file(C.DEV_DIR / "dev05_linear_bound.py"),
        "linear_bound_frobenius": CAP,
        "rotation_at_which_a_pure_rotation_reaches_the_bound_deg": round(math.degrees(2.0 * math.asin(CAP / (2.0 * math.sqrt(2.0)))), 3),
        "elapsed_s": sw.s(),
        "units_failed_to_run": failed,
        "rows_csv": csv_path.name,
        "rows_csv_sha256": G.sha256_file(csv_path),
        **summarise(rows),
    }
    js_path = C.out_path(stem, F.PROV, "_summary.json")
    sha = G.write_json(js_path, summ)
    for k in ("n_rows", "n_units_world_x_family", "elapsed_s", "L1_detection_required_correction_above_bound", "L2_false_alarms_required_correction_below_0p9_bound",
              "L3_interval_coverage", "exp1010", "exp1011_shadow", "decisions_removed_by_reason", "exceptions", "units_failed_to_run"):
        print(k, summ[k])
    for ent in summ["by_rotation_and_proposal"]:
        print("   ", ent)
    print(js_path.name, "sha256", sha)
    if failed:
        raise SystemExit(2)
