"""Dev 06 - SIMPLIFIED rehearsal of the committed 24-parent x 8-cell paper design (`0.00 CU`, dev root only).

WHAT THIS IS
The schedule is read from the committed `build_paper_only_validation_design_v1010()` (family, pitch, fold
sign and cell list per parent; nothing is re-derived here).  Every cell is built with the repository's own
geometry (`_compute_overlap_dz_profile`, `_build_surface_from_z_profile`), the curved-builder parameters
(24 planes, transition `0.25` vx, voxel noise `0.40`, chart half-extent `680 um`, `r = 95 um` disk), the
committed volume side `ceil(1520 / pitch)` and, for the tilted cells, the destination chart sampled at
`1.08 x` the pitch.  Both directions.  Dev root `1069700`, namespace `10697001`.

WHAT THIS IS NOT
The committed scene builder (`materialize_immutable_3d_scene`) needs three verifier APIs that the review's
stand-in does not provide (`DisplacementField`, `mask_normalized_dog`, `bilinear_sample_and_support`), so
it cannot run in this checkout.  Here the displacement is a pure in-plane shift of `18 um`, the proposal is
supplied directly so that its residual equals the cell's `jump_um`, and there is no ring fit, no local
rotation or shear and no background warp.  The no-correspondence cell is two unrelated sheets everywhere
(the committed cell blends an unrelated core into a related surround).  The two pitches of a parent draw
separate textures (the committed design resamples one continuous parent).  So this rehearsal answers
"which cells can produce a decision at all, and what do the design's own stop and retention rules say
then"; it does NOT rehearse the intended-to-realised truth table, which depends on the ring fit.
The same rehearsal through the committed builder is NOT part of this directory: it can only be written
against the pinned verifier (it needs `root_ns` threaded through the scene builders, or an in-process patch
of `round10_6_registration.spawn_role_rngs`), and remains prerequisite P5 of the revised design.

ARMS
`exp1010` exactly as committed (noise mode `FROZEN`), and the two repaired noise estimators of
`gaal11_noise_repair.py` (`N1N2` minimal, `NX` consistent); under each, `exp1010` and `exp1011_shadow`
(cross-validated anchor + linear-bound flag).

READ-OUT (the design's own rules, written before the namespace was drawn)
  R1 stop rule: parents with any false signed decision (bar in the design: zero of 24);
  R2 retention floors: at least `0.25` of the CORRECT core observations (cells 0 and 2) SUPPORT, and at
     least `0.25` of the WRONG core observations (cell 3) CONTRADICT;
  R3 the same, split by pitch, because in the committed builder pitch decides the lattice position
     (`8.640 um` charts sit near voxel centres, `9.362 um` charts half-way between them).
`1070000` is never instantiated.  No threshold is chosen from these rows.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
from scipy import ndimage as ndi

import gaal11_common as C

G = C.G
RT = G.assert_governed_runtime()

NZ, NOISE_STD, HALF_UM, TRANS_W_VX, N_GEN = 24, 0.40, 680.0, 0.25, 180
TRUE_SHIFT_UM, TOL = 18.0, 25.0
MODES = ("FROZEN", "N1N2", "NX")
GEOM_MAP = {"separated_dz2p50_indep_ring_boundary": "separated_dz2p50"}  # the committed builder has no geometry of that name
COLS = (
    "parent", "texture_family", "cell", "stratum", "design_geometry", "built_geometry", "pitch_um", "volume_side_vx", "chart_lattice_distance_vx",
    "sample_pitch_b_factor", "fold_z_um", "intended_class", "designed_residual_um", "truth_class", "direction", "mode",
    "verdict", "reason", "false_decision", "x11_verdict", "x11_reason", "x11_false_decision",
    "n_original_eligible", "n_final_fitted", "n_ray_continuity_kept", "lost_from_original_frac", "bg_var_used", "bg_var_committed",
    "error_estimate_um", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um", "anchor_outcome", "cvq_pass", "lin_bound_active",
    "fold_fit_exceptions_n", "evaluator_exception", "entropy_tuple",
)


def _lattice_distance(pitch: float, n_vol: int) -> float:
    n_side = int(round(2.0 * HALF_UM / pitch)) + 1
    u = np.linspace(-HALF_UM, HALF_UM, n_side)
    x_vx = 0.5 * (n_vol - 1) + u[np.abs(u) <= 95.0] / pitch
    return float(np.median(np.abs(x_vx - np.round(x_vx))))


def run_parent(args: tuple) -> list[dict[str, Any]]:
    selftest, p_idx = args
    G.assert_governed_runtime()
    import gaal11_noise_repair as NR
    import gaal11_shadow_repairs as X
    import vesuvius_lab.round10_10_registration as R10
    from vesuvius_lab.round10_5_registration import trace_buffered_target_evaluation_voxels
    from vesuvius_lab.round10_6_registration import _build_surface_from_z_profile, _compute_overlap_dz_profile
    from vesuvius_lab.round10_8_registration import make_unified_dense_ray_sampler, reobserve_surfaces_with_unified_ray_d0

    cv, _ = G.install_world_primitives()
    sched = R10.build_paper_only_validation_design_v1010()["parent_cell_schedule_24x8"][p_idx]
    family = sched["texture_family"]
    n_null = R10.FROZEN_N_NULL_10_10
    X.install_tap()
    fields: dict[float, dict[str, Any]] = {}
    for pi, pitch in enumerate((8.640, 9.362)):
        rng = (C.spawn_dev_rngs(C.NS11_SELFTEST, source_id=500 + p_idx, cell_id=pi) if selftest
               else C.spawn_dev_rngs(C.NS11_REHEARSAL, source_id=p_idx, cell_id=pi, root=C.DEV_REHEARSAL_ROOT))

        def _tex(r: np.random.Generator = rng["texture"], pitch: float = pitch) -> np.ndarray:
            return cv._generate_2d_texture_field(r, family, N_GEN, N_GEN, pitch, fiber_angle_rad=float(r.uniform(0, math.pi)), contrast_scale=0.90)

        a = _tex()
        u_tex = _tex()
        ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
        dv = np.array([math.sin(ang), math.cos(ang)])
        fields[pitch] = {
            "a": a, "u": u_tex, "b_shift": ndi.shift(a, (TRUE_SHIFT_UM / pitch) * dv, order=3, mode="reflect"), "dv_uv": np.array([dv[1], dv[0]]),
            "e": rng["noise_1"].normal(0.0, NOISE_STD, size=(NZ, N_GEN, N_GEN)), "sd": int(rng["surrogate_seed_int"]), "entropy": rng["entropy_tuple"],
        }

    rows: list[dict[str, Any]] = []
    for cell in sched["cells"]:
        pitch = float(cell["pitch_um"])
        f = fields[pitch]
        n_vol = int(math.ceil(1520.0 / pitch))  # the committed volume side
        o = (N_GEN - n_vol) // 2
        crop = lambda t: t[o:o + n_vol, o:o + n_vol]  # noqa: E731
        geom = GEOM_MAP.get(cell["geometry"], cell["geometry"])
        spb = float(cell["sample_pitch_b_factor"])
        fold = float(cell["fold_z_um"])
        unrelated = cell["intended_class"] == "NO_CORRESPONDENCE"
        res = None if unrelated else float(cell["jump_um"])
        tt = "NO_CORRESPONDENCE" if unrelated else ("CORRECT" if res < TOL else "WRONG")
        for d_lbl in ("A_to_B", "B_to_A"):
            rev = d_lbl == "B_to_A"
            lo, hi = crop(f["a"]), crop(f["u"] if unrelated else f["b_shift"])
            if rev:
                lo, hi = hi, lo
            e = f["e"][:, o:o + n_vol, o:o + n_vol]
            fz = -fold if rev else fold
            z_mid_um = 0.5 * (NZ - 1) * pitch
            vz = np.arange(NZ) * pitch
            vxc = (np.arange(n_vol) * pitch) - 0.5 * (n_vol - 1) * pitch
            VX, VY = np.meshgrid(vxc, vxc)

            def _ridge(U: np.ndarray, V: np.ndarray, fz: float = fz) -> np.ndarray:
                return fz * np.exp(-0.5 * (U / 90.0) ** 2) * np.cos(V / 220.0)

            z_mid_2d = z_mid_um + _ridge(VX, VY)
            sig = np.empty((NZ, n_vol, n_vol), dtype=np.float64)
            for iz in range(NZ):
                az = 1.0 / (1.0 + np.exp(-np.clip((vz[iz] - z_mid_2d) / (TRANS_W_VX * pitch), -40.0, 40.0)))
                sig[iz] = (1.0 - az) * lo + az * hi
            vol = sig + (e[::-1] if rev else e)

            def _z_lo(U: np.ndarray, V: np.ndarray) -> np.ndarray:
                return z_mid_um + _ridge(U, V) - 0.5 * _compute_overlap_dz_profile(U, V, geom, 95.0) * pitch

            def _z_hi(U: np.ndarray, V: np.ndarray) -> np.ndarray:
                return z_mid_um + _ridge(U, V) + 0.5 * _compute_overlap_dz_profile(U, V, geom, 95.0) * pitch

            # "same acquisition" in both directions: the sheet sampled at `spb x pitch` stays the same physical sheet
            sp_src, sp_dst = (spb * pitch, pitch) if rev else (pitch, spb * pitch)
            sa = _build_surface_from_z_profile(cv, "A", vol, pitch, sp_src, HALF_UM, _z_lo, None)
            sb = _build_surface_from_z_profile(cv, "B", vol, pitch, sp_dst, HALF_UM, _z_hi, None)
            tgt = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
            vs = make_unified_dense_ray_sampler(vol, vol, pitch_um=pitch)
            sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
            sign = -1.0 if rev else 1.0
            p_uv = np.zeros(2) if unrelated else sign * (TRUE_SHIFT_UM - res) * f["dv_uv"]
            prop = cv.ProposalFit(d_lbl, np.eye(2), np.asarray(p_uv, dtype=np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
            _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop)
            for mode in MODES:
                ev_exc = None
                try:
                    (rec, sh), dg = NR.evaluate_mode(mode, X.evaluate_exp1010_with_shadow, vs, sa0, sb0, tgt, prop, surrogate_seed=f["sd"], src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
                except Exception as exc:  # noqa: BLE001
                    ev_exc = f"{type(exc).__name__}: {str(exc)[:200]}"
                    rec, sh, dg = {"verdict": "EXCEPTION", "reason": "EVALUATOR_RAISED_" + type(exc).__name__}, {"verdict": "ABSTAIN", "reason": "ABSTAIN_EVALUATOR_EXCEPTION"}, {}
                    X.CAPTURE.clear()

                def _false(v: str) -> bool:
                    if tt == "NO_CORRESPONDENCE":
                        return v in ("SUPPORT", "CONTRADICT")
                    return bool((v == "SUPPORT" and tt != "CORRECT") or (v == "CONTRADICT" and tt != "WRONG"))

                nuis = rec.get("nuisance_audit") or {}
                pa = rec.get("physical_anchor_audit") or {}
                row = {
                    "parent": p_idx, "texture_family": family, "cell": cell["cell"], "stratum": cell["stratum"], "design_geometry": cell["geometry"], "built_geometry": geom,
                    "pitch_um": pitch, "volume_side_vx": n_vol, "chart_lattice_distance_vx": round(_lattice_distance(pitch, n_vol), 5),
                    "sample_pitch_b_factor": spb, "fold_z_um": fold, "intended_class": cell["intended_class"], "designed_residual_um": res, "truth_class": tt,
                    "direction": d_lbl, "mode": mode,
                    "verdict": rec["verdict"], "reason": rec["reason"], "false_decision": _false(rec["verdict"]),
                    "x11_verdict": sh["verdict"], "x11_reason": sh["reason"], "x11_false_decision": _false(sh["verdict"]),
                    "bg_var_used": None if nuis.get("bg_var") is None else round(float(nuis["bg_var"]), 6),
                    "bg_var_committed": None if dg.get("bg_var_committed") is None else round(float(dg["bg_var_committed"]), 6),
                    "anchor_outcome": pa.get("outcome"), "cvq_pass": sh.get("rule_CVQ_pass"), "lin_bound_active": sh.get("linear_bound_active"),
                    "fold_fit_exceptions_n": len(sh.get("fold_fit_exceptions") or []), "evaluator_exception": ev_exc,
                    "entropy_tuple": "-".join(str(x) for x in f["entropy"]),
                }
                for k in ("n_original_eligible", "n_final_fitted", "n_ray_continuity_kept", "lost_from_original_frac", "error_estimate_um", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um"):
                    row[k] = rec.get(k)
                rows.append({k: row.get(k) for k in COLS})
    return rows


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    parents = sorted({r["parent"] for r in rows})
    out: dict[str, Any] = {"n_rows": len(rows), "n_parents": len(parents)}
    arms = {"exp1010": ("verdict", "false_decision"), "exp1011_shadow": ("x11_verdict", "x11_false_decision")}
    read: dict[str, Any] = {}
    for mode in MODES:
        for arm, (vk, fk) in arms.items():
            sub = [r for r in rows if r["mode"] == mode]
            bad = sorted({r["parent"] for r in sub if r[fk]})
            cc = [r for r in sub if r["cell"] in (0, 2)]
            wc = [r for r in sub if r["cell"] == 3]

            def _ret(sel: list[dict[str, Any]], want: str) -> dict[str, Any]:
                k = sum(1 for r in sel if r[vk] == want)
                return {"observations": len(sel), want: k, "fraction": None if not sel else round(k / len(sel), 4), "meets_0p25_floor": None if not sel else bool(k / len(sel) >= 0.25)}

            read[f"{mode}|{arm}"] = {
                "signed_decisions": sum(1 for r in sub if r[vk] in ("SUPPORT", "CONTRADICT")),
                "false_decisions": sum(1 for r in sub if r[fk]),
                "R1_parents_with_any_false_decision": len(bad),
                "R1_stop_rule_zero_of_24_met": bool(len(bad) == 0),
                "R2_correct_core_cells_0_2_support": _ret(cc, "SUPPORT"),
                "R2_wrong_core_cell_3_contradict": _ret(wc, "CONTRADICT"),
                "R3_by_pitch": {
                    str(p): {"correct_core_support": _ret([r for r in cc if r["pitch_um"] == p], "SUPPORT"), "wrong_core_contradict": _ret([r for r in wc if r["pitch_um"] == p], "CONTRADICT"),
                             "signed_decisions_all_cells": sum(1 for r in sub if r["pitch_um"] == p and r[vk] in ("SUPPORT", "CONTRADICT")), "rows": sum(1 for r in sub if r["pitch_um"] == p)}
                    for p in (8.640, 9.362)
                },
                "false_decision_rows": [{k: r[k] for k in ("parent", "cell", "pitch_um", "direction", "truth_class", "designed_residual_um", vk, "reason" if arm == "exp1010" else "x11_reason")} for r in sub if r[fk]][:40],
            }
    out["design_rules_read_out"] = read
    tab = []
    for cell in range(8):
        for p in (8.640, 9.362):
            for mode in MODES:
                ss = [r for r in rows if r["cell"] == cell and r["pitch_um"] == p and r["mode"] == mode]
                if not ss:
                    continue
                top = Counter(r["reason"] for r in ss).most_common(2)
                tab.append({
                    "cell": cell, "stratum": ss[0]["stratum"], "geometry": ss[0]["built_geometry"], "spb": ss[0]["sample_pitch_b_factor"], "truth": ss[0]["truth_class"], "residual_um": ss[0]["designed_residual_um"],
                    "pitch_um": p, "lattice_distance_vx": ss[0]["chart_lattice_distance_vx"], "mode": mode, "rows": len(ss),
                    "exp1010": dict(Counter(r["verdict"] for r in ss)), "exp1010_false": sum(1 for r in ss if r["false_decision"]),
                    "exp1011": dict(Counter(r["x11_verdict"] for r in ss)), "exp1011_false": sum(1 for r in ss if r["x11_false_decision"]),
                    "median_lost_from_original_frac": None if not [r for r in ss if r["lost_from_original_frac"] is not None] else round(float(np.median([r["lost_from_original_frac"] for r in ss if r["lost_from_original_frac"] is not None])), 3),
                    "top_reasons": [f"{k} x{v}" for k, v in top],
                })
    out["by_cell_pitch_mode"] = tab
    out["exceptions"] = {"evaluator_raised_rows": sum(1 for r in rows if r["verdict"] == "EXCEPTION"), "rows_with_a_fold_fit_exception": sum(1 for r in rows if (r["fold_fit_exceptions_n"] or 0) > 0)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parents", type=int, default=24)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    _, PROV = G.install_world_primitives()
    tasks = [(bool(a.selftest), p) for p in range(a.parents)]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_parent, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            t = futs[fut]
            try:
                rows.extend(fut.result())
            except Exception as exc:  # noqa: BLE001
                failed.append({"parent": t[1], "type": type(exc).__name__, "message": str(exc)[:400]})
                print(f"[{sw.s():7.1f}s] parent {t[1]} FAILED: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
                continue
            print(f"[{sw.s():7.1f}s] parent {i}/{len(tasks)} done (index {t[1]})", flush=True)
    rows.sort(key=lambda r: (r["parent"], r["cell"], r["direction"], MODES.index(r["mode"])))
    stem = "dev06_selftest_eight_cell_rehearsal" if a.selftest else "dev06_eight_cell_rehearsal_simplified"
    csv_path = C.out_path(stem, PROV, "_rows.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(COLS), lineterminator="\n")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLS})
    import gaal11_noise_repair as NR
    import gaal11_shadow_repairs as X

    summ = {
        "probe": "dev06_eight_cell_rehearsal (SIMPLIFIED: not the committed scene builder)",
        "is_selftest": bool(a.selftest),
        "runtime": RT,
        "world_primitives": PROV,
        "seed_policy": (C.seed_policy(C.NS11_SELFTEST, note="self-test: source id = 500 + parent, cell id = pitch index") if a.selftest
                        else C.seed_policy(C.NS11_REHEARSAL, root=C.DEV_REHEARSAL_ROOT, note="source id = parent, cell id = pitch index")),
        "schedule_source": "vesuvius_lab.round10_10_registration.build_paper_only_validation_design_v1010()['parent_cell_schedule_24x8']",
        "simplifications": [
            "pure in-plane shift of 18 um; proposal supplied directly with residual = the cell's jump_um",
            "no ring-fitted proposal, no local rotation or shear, no background rotation or warp",
            "no-correspondence cell: unrelated sheets everywhere",
            "the two pitches of a parent draw separate textures",
            "cells 6 and 7 name the geometry 'separated_dz2p50_indep_ring_boundary', which `_compute_overlap_dz_profile` does not implement (it raises ValueError); built here as 'separated_dz2p50'",
        ],
        "shadow_spec_id": X.SPEC["spec_id"], "noise_repair_spec_id": NR.SPEC_NOISE["spec_id"],
        "module_sha256": {n: G.sha256_file(C.DEV_DIR / n) for n in ("gaal11_shadow_repairs.py", "gaal11_noise_repair.py", "dev06_eight_cell_rehearsal.py")},
        "elapsed_s": sw.s(), "parents_failed_to_run": failed,
        "rows_csv": csv_path.name, "rows_csv_sha256": G.sha256_file(csv_path),
        **summarise(rows),
    }
    js_path = C.out_path(stem, PROV, "_summary.json")
    sha = G.write_json(js_path, summ)
    print("n_rows", summ["n_rows"], "parents", summ["n_parents"], "elapsed_s", summ["elapsed_s"], "failed", failed)
    for k, v in summ["design_rules_read_out"].items():
        vv = {kk: v[kk] for kk in ("signed_decisions", "false_decisions", "R1_parents_with_any_false_decision", "R2_correct_core_cells_0_2_support", "R2_wrong_core_cell_3_contradict")}
        print(k, vv)
        print("      by pitch", v["R3_by_pitch"])
    for ent in summ["by_cell_pitch_mode"]:
        print("   ", ent)
    print("exceptions", summ["exceptions"])
    print(js_path.name, "sha256", sha)
    if failed:
        raise SystemExit(2)
