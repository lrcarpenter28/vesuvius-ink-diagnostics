"""Round 10.11 dev, step 3: does a stencil-aware noise estimate remove the lattice-position dependence? (`0.00 CU`)

First round (probe 08): with the committed code, a chart whose samples sit on voxel centres made 354 decisions
in 480 evaluations; the same worlds sampled half-way between voxels made 8, with 448 landmark-loss exits.
Weaver confirmed the mechanism (Note 005 section 2).  This script tests the two in-process repairs of
`gaal11_noise_repair.py` on NEW entropy (namespace `10696103`, audit root `1069600`).

  --part estimator   the evaluation stops as soon as the noise estimate exists.  World x family x lattice
                     position x geometry x SIX noise models (white; three strengths of the correlation
                     shape the committed formula assumes; two anisotropic fields that violate it).  The
                     known voxel noise variance is `0.16` in every model.

  --part cross       the full pipeline.  World x family x lattice position x 2 geometries x 2 noise models
                     x 2 materials x 2 directions x 2 proposals, under
                         FROZEN   the committed pipeline,
                         N1N2     the minimal repair (identical to FROZEN on voxel columns),
                         NX       the fully consistent repair (changes on-lattice numbers too),
                     on the near-lattice and the half-voxel chart, plus a flat chart placed EXACTLY on the
                     lattice under FROZEN and N1N2.  Every evaluation also carries the cross-validated
                     anchor of step 2 (`exp1011`).

QUESTIONS, FIXED BEFORE THE RUN
  Q1  identity      on a flat chart exactly on the lattice, is N1N2 identical to FROZEN in every number?
  Q2  invariance    half-way between voxels, do N1N2 and NX decide as often as FROZEN does near the lattice?
  Q3  safety        does letting those rows through create false decisions - on the true-shift material
                    (wrong sign) or on the no-correspondence material (any decision)?  For NX the question
                    also applies near the lattice, where it lowers the floor.
  Q4  not blind     with genuinely correlated noise, does each repaired estimate still track the noise?

Materials (curved-builder parameters, as first-round probe 08):
  `known_shift18`            layer B is layer A displaced by `18 um`; proposals leave `0` or `34 um`
  `common80_amp_unrelated`   both layers are 80 % one static common field plus unrelated remainders: no
                             correspondence exists, any signed decision is false; proposals `0` and `34 um`
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

import gaal11_common as C

G = C.G

CROSS_GEOMETRIES = (("separated_dz2p50", 0.0), ("asymmetric_pinch_fold", 14.0))
EST_GEOMETRIES = (("separated_dz2p50", 0.0), ("asymmetric_pinch_fold", 0.0), ("asymmetric_pinch_fold", 14.0))
CROSS_NOISE = ("white", "correlated_sigma0p6vx")
PHASES = ("EXACT_LATTICE", "ON_LATTICE", "HALF_VOXEL")
PHASE_MODES = {"EXACT_LATTICE": ("FROZEN", "N1N2"), "ON_LATTICE": ("FROZEN", "N1N2", "NX"), "HALF_VOXEL": ("FROZEN", "N1N2", "NX")}
SHIFT_RESIDUALS_UM = (0.0, 34.0)
COMMON_OFFSETS_UM = (0.0, 34.0)
TOL = 25.0
TRUE_NOISE_VAR = 0.16

EST_COLS = (
    "world", "family", "pitch_um", "volume_side_vx", "lattice_phase", "chart_lattice_distance_vx", "geometry", "fold_z_amp_um", "noise_model",
    "true_voxel_noise_var", "true_lag1_normal", "true_lag1_lateral", "reached_estimator", "early_reason",
    "r_lat1_measured", "r_lat1_expected_from_stencils_for_white_noise", "d2_stencil_lateral_factor_white", "rho_hat", "rho_eff_after_committed_threshold",
    "bg_var_stencil_calibrated", "bg_var_committed", "bg_var_repaired_N1", "bg_var_no_threshold", "bg_var_exact_under_model", "entropy_tuple",
)
CROSS_COLS = (
    "world", "family", "pitch_um", "volume_side_vx", "lattice_phase", "chart_lattice_distance_vx", "geometry", "fold_z_amp_um", "noise_model",
    "material", "direction", "proposal_label", "designed_residual_um", "truth_class", "mode",
    "verdict", "reason", "false_decision", "x11_verdict", "x11_reason", "x11_false_decision",
    "n_original_eligible", "n_final_fitted", "n_ray_continuity_kept", "lost_from_original_frac",
    "s1_src_n_in", "s1_src_lost_trough", "s1_src_lost_var_or_sdr", "s1_src_lost_step_corr", "s1_dst_n_in", "s1_dst_lost_var_or_sdr",
    "bg_var_used", "bg_var_committed", "bg_var_stencil_calibrated", "bg_var_repaired_N1", "bg_var_exact_under_model", "r_lat1_measured", "rho_hat", "rho_eff_after_committed_threshold",
    "station1_floor_factor_src", "station1_floor_factor_dst",
    "error_estimate_um", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um", "n_eff",
    "anchor_outcome", "anchor_unexpl_frac", "cvq_available", "cvq_pass", "cvq_unexpl_frac", "lin_bound_active", "fold_fit_exceptions_n", "evaluator_exception",
    "target_px_with_separation_below_1vx_frac", "entropy_tuple",
)


def _r(v: Any, nd: int = 5) -> Any:
    return None if v is None else round(float(v), nd)


def run_unit(args: tuple) -> list[dict[str, Any]]:
    part, ns, world, family = args
    G.assert_governed_runtime()
    import gaal11_lattice_lib as LL
    import gaal11_noise_repair as NR
    import gaal11_shadow_repairs as X
    import vesuvius_lab.round10_10_registration as R10
    from vesuvius_lab.round10_5_registration import trace_buffered_target_evaluation_voxels

    cv, _ = G.install_world_primitives()
    f = LL.unit_fields(cv, ns, world, family, extra_noise=(part == "estimator"))
    pitch, sd, dv_uv = f["pitch"], f["surrogate_seed"], f["dv_uv"]
    n_null = R10.FROZEN_N_NULL_10_10
    rows: list[dict[str, Any]] = []
    X.install_tap()

    def _prop(d_lbl: str, p_uv: np.ndarray) -> Any:
        return cv.ProposalFit(d_lbl, np.eye(2), np.asarray(p_uv, dtype=np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))

    if part == "estimator":
        for phase in ("EXACT_LATTICE", "ON_LATTICE", "HALF_VOXEL"):
            for geom, fold in EST_GEOMETRIES:
                for noise in LL.NOISE_MODELS + LL.EXTRA_NOISE_MODELS:
                    sc = LL.build_scene(cv, f, phase, geom, fold, noise, "known_shift18", "A_to_B")
                    prop = _prop("A_to_B", LL.TRUE_SHIFT_UM * dv_uv)
                    _, ma, mb = trace_buffered_target_evaluation_voxels(sc["sa"], sc["sb"], sc["tgt"], prop)
                    out, dg = NR.evaluate_mode("FROZEN", R10.evaluate_exp1010_physical_anchor_shadow, sc["vs"], sc["sa0"], sc["sb0"], sc["tgt"], prop,
                                               estimator_only=True, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
                    row = {
                        "world": world, "family": family, "pitch_um": pitch, "volume_side_vx": sc["n_vol"], "lattice_phase": phase,
                        "chart_lattice_distance_vx": sc["chart_lattice_distance_vx"], "geometry": geom, "fold_z_amp_um": fold, "noise_model": noise,
                        "true_voxel_noise_var": TRUE_NOISE_VAR, "true_lag1_normal": f["noise_lag1"][noise]["normal"], "true_lag1_lateral": f["noise_lag1"][noise]["lateral"],
                        "reached_estimator": bool(out is None and "bg_var_committed" in dg), "early_reason": None if out is None else str(out.get("reason")),
                        "entropy_tuple": "-".join(str(x) for x in f["entropy_tuple"]),
                    }
                    for k in ("r_lat1_measured", "r_lat1_expected_from_stencils_for_white_noise", "d2_stencil_lateral_factor_white", "rho_hat", "rho_eff_after_committed_threshold",
                              "bg_var_stencil_calibrated", "bg_var_committed", "bg_var_repaired_N1", "bg_var_no_threshold", "bg_var_exact_under_model"):
                        row[k] = _r(dg.get(k), 6)
                    rows.append({k: row.get(k) for k in EST_COLS})
        return rows

    for phase in PHASES:
        modes = PHASE_MODES[phase]
        for geom, fold in (CROSS_GEOMETRIES[:1] if phase == "EXACT_LATTICE" else CROSS_GEOMETRIES):
            for noise in CROSS_NOISE:
                for material in ("known_shift18", "common80_amp_unrelated"):
                    for d_lbl in ("A_to_B", "B_to_A"):
                        sc = LL.build_scene(cv, f, phase, geom, fold, noise, material, d_lbl)
                        sign = -1.0 if sc["rev"] else 1.0
                        if material == "known_shift18":
                            props = [(f"residual_{int(res)}um", sign * (LL.TRUE_SHIFT_UM - res) * dv_uv, res, "CORRECT" if res < TOL else "WRONG") for res in SHIFT_RESIDUALS_UM]
                        else:
                            props = [(f"offset_{int(off)}um", sign * off * dv_uv, None, "NO_CORRESPONDENCE") for off in COMMON_OFFSETS_UM]
                        for p_lbl, p_uv, res, tt in props:
                            prop = _prop(d_lbl, p_uv)
                            _, ma, mb = trace_buffered_target_evaluation_voxels(sc["sa"], sc["sb"], sc["tgt"], prop)
                            for mode in modes:
                                ev_exc = None
                                try:
                                    (rec, sh), dg = NR.evaluate_mode(mode, X.evaluate_exp1010_with_shadow, sc["vs"], sc["sa0"], sc["sb0"], sc["tgt"], prop,
                                                                     surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
                                except Exception as exc:  # noqa: BLE001  (counted, never silently dropped)
                                    ev_exc = f"{type(exc).__name__}: {str(exc)[:200]}"
                                    rec, sh, dg = {"verdict": "EXCEPTION", "reason": "EVALUATOR_RAISED_" + type(exc).__name__}, {"verdict": "ABSTAIN", "reason": "ABSTAIN_EVALUATOR_EXCEPTION"}, {}
                                    X.CAPTURE.clear()

                                def _false(v: str) -> bool:
                                    if tt == "NO_CORRESPONDENCE":
                                        return v in ("SUPPORT", "CONTRADICT")
                                    return bool((v == "SUPPORT" and tt != "CORRECT") or (v == "CONTRADICT" and tt != "WRONG"))

                                tel = rec.get("ray_filter_telemetry") or {}
                                ts, td = tel.get("station_1_src_on_orig") or {}, tel.get("station_1_dst_all") or {}
                                pa = rec.get("physical_anchor_audit") or {}
                                nuis = rec.get("nuisance_audit") or {}
                                pq = (sh.get("loqo") or {}).get("pooled_heldout_anchor") or {}
                                facs = dg.get("station_floor_factors") or []
                                row = {
                                    "world": world, "family": family, "pitch_um": pitch, "volume_side_vx": sc["n_vol"], "lattice_phase": phase,
                                    "chart_lattice_distance_vx": sc["chart_lattice_distance_vx"], "geometry": geom, "fold_z_amp_um": fold, "noise_model": noise,
                                    "material": material, "direction": d_lbl, "proposal_label": p_lbl, "designed_residual_um": res, "truth_class": tt, "mode": mode,
                                    "verdict": rec["verdict"], "reason": rec["reason"], "false_decision": _false(rec["verdict"]),
                                    "x11_verdict": sh["verdict"], "x11_reason": sh["reason"], "x11_false_decision": _false(sh["verdict"]),
                                    "s1_src_n_in": ts.get("n_in"), "s1_src_lost_trough": ts.get("lost_trough"), "s1_src_lost_var_or_sdr": ts.get("lost_var_or_sdr"), "s1_src_lost_step_corr": ts.get("lost_step_corr"),
                                    "s1_dst_n_in": td.get("n_in"), "s1_dst_lost_var_or_sdr": td.get("lost_var_or_sdr"),
                                    "bg_var_used": _r(nuis.get("bg_var"), 6),
                                    "station1_floor_factor_src": facs[0] if len(facs) > 0 else None, "station1_floor_factor_dst": facs[1] if len(facs) > 1 else None,
                                    "anchor_outcome": pa.get("outcome"), "anchor_unexpl_frac": pa.get("unexpl_frac"),
                                    "cvq_available": sh.get("crossfit_available"), "cvq_pass": sh.get("rule_CVQ_pass"), "cvq_unexpl_frac": pq.get("unexpl_frac"),
                                    "lin_bound_active": sh.get("linear_bound_active"), "fold_fit_exceptions_n": len(sh.get("fold_fit_exceptions") or []), "evaluator_exception": ev_exc,
                                    "target_px_with_separation_below_1vx_frac": sc["target_px_with_separation_below_1vx_frac"],
                                    "entropy_tuple": "-".join(str(x) for x in f["entropy_tuple"]),
                                }
                                for k in ("bg_var_committed", "bg_var_stencil_calibrated", "bg_var_repaired_N1", "bg_var_exact_under_model", "r_lat1_measured", "rho_hat", "rho_eff_after_committed_threshold"):
                                    row[k] = _r(dg.get(k), 6)
                                for k in ("n_original_eligible", "n_final_fitted", "n_ray_continuity_kept", "lost_from_original_frac", "error_estimate_um",
                                          "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um", "n_eff"):
                                    row[k] = rec.get(k)
                                rows.append({k: row.get(k) for k in CROSS_COLS})
    return rows


def _write_csv(path: Any, cols: tuple, rows: list[dict[str, Any]]) -> str:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(cols), lineterminator="\n")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    return G.sha256_file(path)


def _med(vals: list) -> Any:
    v = [float(x) for x in vals if x is not None]
    return None if not v else round(float(np.median(v)), 5)


def summarise_estimator(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for noise in sorted({r["noise_model"] for r in rows}):
        for phase in ("EXACT_LATTICE", "ON_LATTICE", "HALF_VOXEL"):
            sel = [r for r in rows if r["noise_model"] == noise and r["lattice_phase"] == phase and r["reached_estimator"]]
            out[f"{noise}|{phase}"] = {
                "n": len(sel), "true_lag1_normal": _med([r["true_lag1_normal"] for r in sel]), "true_lag1_lateral": _med([r["true_lag1_lateral"] for r in sel]),
                "r_lat1_measured": _med([r["r_lat1_measured"] for r in sel]),
                "r_lat1_expected_for_white_noise": _med([r["r_lat1_expected_from_stencils_for_white_noise"] for r in sel]),
                "rho_hat": _med([r["rho_hat"] for r in sel]),
                "committed_over_truth": _med([r["bg_var_committed"] / TRUE_NOISE_VAR for r in sel if r["bg_var_committed"] is not None]),
                "minimal_N1_over_truth": _med([r["bg_var_repaired_N1"] / TRUE_NOISE_VAR for r in sel if r["bg_var_repaired_N1"] is not None]),
                "consistent_NX_over_truth": _med([r["bg_var_exact_under_model"] / TRUE_NOISE_VAR for r in sel if r["bg_var_exact_under_model"] is not None]),
            }
    # paired half-voxel / near-lattice ratios of the estimate: same world, family, geometry and noise realisation
    idx = {(r["world"], r["family"], r["geometry"], r["fold_z_amp_um"], r["noise_model"], r["lattice_phase"]): r for r in rows if r["reached_estimator"]}
    ratio: dict[str, Any] = {}
    for noise in sorted({r["noise_model"] for r in rows}):
        acc: dict[str, list] = {"bg_var_committed": [], "bg_var_repaired_N1": [], "bg_var_exact_under_model": []}
        for k, r_on in idx.items():
            if k[4] != noise or k[5] != "ON_LATTICE":
                continue
            r_hf = idx.get(k[:5] + ("HALF_VOXEL",))
            if r_hf is None:
                continue
            for c in acc:
                if r_on[c] and r_hf[c]:
                    acc[c].append(r_hf[c] / r_on[c])
        ratio[noise] = {"pairs": len(acc["bg_var_committed"])}
        for c, lbl in (("bg_var_committed", "committed"), ("bg_var_repaired_N1", "minimal_N1"), ("bg_var_exact_under_model", "consistent_NX")):
            ratio[noise][f"{lbl}_half_over_near_median"] = _med(acc[c])
            ratio[noise][f"{lbl}_half_over_near_range"] = None if not acc[c] else [round(min(acc[c]), 4), round(max(acc[c]), 4)]
    # identity of the minimal repair on the flat chart placed exactly on the lattice
    flat_on = [r for r in rows if r["lattice_phase"] == "EXACT_LATTICE" and r["geometry"] == "separated_dz2p50" and r["reached_estimator"]]
    ident = {"rows": len(flat_on), "rows_where_minimal_repair_differs_from_committed": sum(1 for r in flat_on if r["bg_var_repaired_N1"] != r["bg_var_committed"]),
             "max_r_lat1_expected_for_white_noise": None if not flat_on else max(float(r["r_lat1_expected_from_stencils_for_white_noise"] or 0.0) for r in flat_on)}
    return {"by_noise_and_lattice_position": out, "half_voxel_over_near_lattice_ratio_of_the_estimate": ratio, "flat_exact_lattice_identity": ident,
            "rows_not_reaching_estimator": sum(1 for r in rows if not r["reached_estimator"])}


def summarise_cross(rows: list[dict[str, Any]], n_units: int) -> dict[str, Any]:
    dec = ("SUPPORT", "CONTRADICT")

    def _cell(sel: list[dict[str, Any]]) -> dict[str, Any]:
        tr = [r for r in sel if r["truth_class"] in ("CORRECT", "WRONG")]
        nc = [r for r in sel if r["truth_class"] == "NO_CORRESPONDENCE"]
        return {
            "rows": len(sel),
            "landmark_loss_exits": sum(1 for r in sel if r["reason"] == "ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS"),
            "exp1010_decisions": sum(1 for r in sel if r["verdict"] in dec),
            "exp1010_correct_on_true_shift": sum(1 for r in tr if r["verdict"] in dec and not r["false_decision"]),
            "exp1010_false_on_true_shift": sum(1 for r in tr if r["false_decision"]),
            "exp1010_false_without_correspondence": sum(1 for r in nc if r["false_decision"]),
            "exp1011_decisions": sum(1 for r in sel if r["x11_verdict"] in dec),
            "exp1011_correct_on_true_shift": sum(1 for r in tr if r["x11_verdict"] in dec and not r["x11_false_decision"]),
            "exp1011_false_on_true_shift": sum(1 for r in tr if r["x11_false_decision"]),
            "exp1011_false_without_correspondence": sum(1 for r in nc if r["x11_false_decision"]),
            "true_shift_rows": len(tr), "no_correspondence_rows": len(nc),
            "units_with_any_exp1010_false": len({(r["world"], r["family"]) for r in sel if r["false_decision"]}),
            "units_with_any_exp1011_false": len({(r["world"], r["family"]) for r in sel if r["x11_false_decision"]}),
            "bg_var_used_median": _med([r["bg_var_used"] for r in sel]),
            "station1_floor_factor_src_median": _med([r["station1_floor_factor_src"] for r in sel]),
            "s1_src_lost_var_or_sdr_frac_median": _med([r["s1_src_lost_var_or_sdr"] / r["s1_src_n_in"] for r in sel if r["s1_src_n_in"]]),
            "evaluator_exceptions": sum(1 for r in sel if r["verdict"] == "EXCEPTION"),
        }

    tab: dict[str, Any] = {}
    for noise in CROSS_NOISE:
        for phase in PHASES:
            for mode in PHASE_MODES[phase]:
                tab[f"{noise}|{phase}|{mode}"] = _cell([r for r in rows if r["noise_model"] == noise and r["lattice_phase"] == phase and r["mode"] == mode])
    by_geom: dict[str, Any] = {}
    for geom, fold in CROSS_GEOMETRIES:
        for phase in ("ON_LATTICE", "HALF_VOXEL"):
            for mode in PHASE_MODES[phase]:
                by_geom[f"{geom}_fold{int(fold)}|{phase}|{mode}"] = _cell([r for r in rows if r["geometry"] == geom and r["lattice_phase"] == phase and r["mode"] == mode])
    by_mode: dict[str, Any] = {}
    for phase in PHASES:
        for mode in PHASE_MODES[phase]:
            by_mode[f"{phase}|{mode}"] = _cell([r for r in rows if r["lattice_phase"] == phase and r["mode"] == mode])

    key = lambda r: (r["world"], r["family"], r["geometry"], r["fold_z_amp_um"], r["noise_model"], r["material"], r["direction"], r["proposal_label"])  # noqa: E731
    idx = {(key(r), r["lattice_phase"], r["mode"]): r for r in rows}
    # Q1: identity of N1N2 and FROZEN on the flat chart placed exactly on the lattice, and how far they differ near it
    num_cols = ("bg_var_used", "error_estimate_um", "n_final_fitted", "n_ray_continuity_kept", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um",
                "s1_src_lost_var_or_sdr", "s1_dst_lost_var_or_sdr", "anchor_unexpl_frac")
    q1: dict[str, Any] = {}
    for phase in ("EXACT_LATTICE", "ON_LATTICE"):
        for geom, fold in CROSS_GEOMETRIES:
            n = diff_v = diff_num = 0
            for (k, ph, md), r in idx.items():
                if ph != phase or md != "FROZEN" or k[2] != geom:
                    continue
                r2 = idx.get((k, phase, "N1N2"))
                if r2 is None:
                    continue
                n += 1
                diff_v += int((r["verdict"], r["reason"], r["x11_verdict"], r["x11_reason"]) != (r2["verdict"], r2["reason"], r2["x11_verdict"], r2["x11_reason"]))
                diff_num += int(any(r[c] != r2[c] for c in num_cols))
            if n:
                q1[f"{phase}|{geom}_fold{int(fold)}"] = {"pairs": n, "pairs_with_a_different_verdict_or_reason": diff_v, "pairs_with_any_different_number": diff_num}
    # Q2: paired agreement with the committed verdict near the lattice
    q2: dict[str, Any] = {}
    for ph2, md in (("HALF_VOXEL", "FROZEN"), ("HALF_VOXEL", "N1N2"), ("HALF_VOXEL", "NX"), ("ON_LATTICE", "N1N2"), ("ON_LATTICE", "NX")):
        n = same = on_dec = hf_dec = both = 0
        for (k, ph, m0), r in idx.items():
            if ph != "ON_LATTICE" or m0 != "FROZEN":
                continue
            r2 = idx.get((k, ph2, md))
            if r2 is None:
                continue
            n += 1
            same += int(r["verdict"] == r2["verdict"])
            on_dec += int(r["verdict"] in dec)
            hf_dec += int(r2["verdict"] in dec)
            both += int(r["verdict"] in dec and r2["verdict"] == r["verdict"])
        q2[f"{ph2}|{md}"] = {"pairs": n, "same_verdict": same, "near_lattice_committed_decisions": on_dec, "decisions_in_this_cell": hf_dec, "same_signed_decision_in_both": both}
    return {
        "n_rows": len(rows), "n_independent_units": n_units,
        "by_position_and_mode": by_mode, "by_noise_position_mode": tab, "by_geometry": by_geom,
        "Q1_identity_of_minimal_repair": q1, "Q2_agreement_with_near_lattice_committed": q2,
        "Q3_false_decision_rows": [r for r in rows if r["false_decision"] or r["x11_false_decision"]][:200],
        "fold_fit_exceptions_total": sum(int(r["fold_fit_exceptions_n"] or 0) for r in rows),
        "evaluator_exception_rows": [r for r in rows if r["verdict"] == "EXCEPTION"][:20],
    }


def main() -> None:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("estimator", "cross"))
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--families", nargs="*", default=["F3_voronoi_cellular", "F4_bandpass_warped"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--selftest", action="store_true", help="code-path check on the SELFTEST namespace")
    a = ap.parse_args()
    import gaal11_noise_repair as NR
    import gaal11_shadow_repairs as X

    cv, prov = G.install_world_primitives()
    ns = C.NS11_SELFTEST if a.selftest else C.NS11_LATTICE_CROSS
    tasks = [(a.part, ns, w, fam) for w in range(a.worlds) for fam in a.families]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_unit, t): t for t in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                rows.extend(fu.result())
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} done {futs[fu][2:]}", flush=True)
            except Exception as exc:  # noqa: BLE001
                failed.append({"unit": [str(x) for x in futs[fu][2:]], "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} FAILED {futs[fu][2:]} {type(exc).__name__}: {str(exc)[:300]}", flush=True)
    stem = ("dev03_selftest_" if a.selftest else "dev03_lattice_") + a.part
    cols = EST_COLS if a.part == "estimator" else CROSS_COLS
    rows.sort(key=lambda r: tuple(str(r.get(k)) for k in cols[:15]))
    csv_path = C.out_path(stem, prov, "_rows.csv")
    csv_sha = _write_csv(csv_path, cols, rows)
    body = summarise_estimator(rows) if a.part == "estimator" else summarise_cross(rows, len(tasks))
    summary = {
        "script": "dev03_lattice_cross", "part": a.part, "runtime": rt, "world_primitives": prov,
        "noise_repair_spec": NR.SPEC_NOISE, "noise_repair_module_sha256": G.sha256_file(C.DEV_DIR / "gaal11_noise_repair.py"),
        "shadow_spec_id": X.SPEC["spec_id"], "shadow_module_sha256": G.sha256_file(C.DEV_DIR / "gaal11_shadow_repairs.py"),
        "is_selftest": bool(a.selftest),
        "seed_policy": C.seed_policy(ns, note="source id = world id; cell id = family index; both lattice positions of a unit share every random field"),
        "worlds": a.worlds, "families": list(a.families), "elapsed_s": sw.s(), "units_failed_to_run": failed,
        "rows_csv": csv_path.name, "rows_csv_sha256": csv_sha,
        **body,
    }
    js_path = C.out_path(stem, prov, "_summary.json")
    sha = G.write_json(js_path, summary)
    print("n_rows", len(rows), "elapsed_s", round(sw.s(), 1), "failed", failed)
    if a.part == "estimator":
        for k, v in body["by_noise_and_lattice_position"].items():
            print(k, v)
        for k, v in body["half_voxel_over_near_lattice_ratio_of_the_estimate"].items():
            print("ratio", k, v)
        print("flat_exact_lattice_identity", body["flat_exact_lattice_identity"], "not reaching estimator", body["rows_not_reaching_estimator"])
    else:
        for k, v in list(body["by_position_and_mode"].items()) + list(body["by_noise_position_mode"].items()):
            print(k, {kk: v[kk] for kk in ("rows", "landmark_loss_exits", "exp1010_decisions", "exp1010_correct_on_true_shift", "exp1010_false_on_true_shift",
                                           "exp1010_false_without_correspondence", "exp1011_decisions", "exp1011_false_on_true_shift", "exp1011_false_without_correspondence",
                                           "bg_var_used_median", "station1_floor_factor_src_median", "evaluator_exceptions")})
        print("Q1", body["Q1_identity_of_minimal_repair"])
        print("Q2", body["Q2_agreement_with_near_lattice_committed"])
        print("fold_fit_exceptions_total", body["fold_fit_exceptions_total"], "evaluator exceptions", len(body["evaluator_exception_rows"]))
    print(js_path.name, "sha256", sha)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
