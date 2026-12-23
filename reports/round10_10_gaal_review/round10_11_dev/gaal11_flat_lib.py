"""Flat-world runner for the Round 10.11 dev batteries: frozen `exp1010` and `exp1011_shadow`, paired per row.

Two world sources:

  `first_round_world(block, world, family)`  the first-round recipe and entropy, untouched
                                             (`gaal_flat_battery_lib.build_world`), for REPLAYS;
  `fresh_world(ns, world, family, stratum)`  the Block R recipe on a NEW namespace, for CONFIRMATION, with
                                             an optional `patchy` stratum that lowers landmark retention on
                                             purpose (the first-round false SUPPORTs had retention
                                             `0.54 - 0.64`).

Every row carries both verdicts.  `exp1011_shadow` can only turn a signed `exp1010` decision into ABSTAIN.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Sequence

import numpy as np
from scipy import ndimage as ndi

import gaal11_common as C

G = C.G

import gaal_flat_battery_lib as L  # noqa: E402  (first-round library, read-only)
import gaal11_shadow_repairs as X  # noqa: E402

CV, PROV = L.CV, L.PROV
ARM_1010 = "exp1010_m3_physical_anchor_shadow"
ARM_1011 = "exp1011_shadow"
FRESH_MATERIALS = ("common80_amp_unrel_w0.55", "common80_var_unrel_w0.55", "known_shift_valid18_w0.55")
STRATA = ("plain", "patchy")
# Floor calibrated on the SELFTEST namespace `10696105` only (worlds 1-4, four floors): `0.45` brings the band-pass
# family from retention `0.9 - 1.0` down to `0.65 - 0.8`; the cellular family, already marginal, mostly abstains outright.
PATCHY_ENVELOPE = {"floor": 0.45, "corr_length_um": 70.0, "steepness": 1.5}

ROW_COLS = (
    "source", "block", "stratum", "world", "family", "pitch_um", "material", "truth_class", "offset_label", "direction",
    "shear_um_per_vx", "surface_apparent_shift_um", "designed_residual_um", "true_error_um", "grid_realised_error_um",
    "exp1010_verdict", "exp1010_reason", "exp1010_false_decision",
    "x11_verdict", "x11_reason", "x11_false_decision", "x11_decision_removed",
    "error_estimate_um", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um",
    "n_original_eligible", "n_final_fitted", "n_ray_continuity_kept", "lost_from_original_frac", "n_eff", "p_out_op_null",
    "anchor_stage", "anchor_outcome", "anchor_consistent", "anchor_z_obs_odd", "anchor_odd_corr", "anchor_unexpl_frac", "anchor_direct_corr",
    "anchor_median_total_shift_um", "anchor_det_F", "anchor_n",
    "lin_frob", "lin_bound_active", "lin_bound_near",
    "cvq_available", "cvq_pass", "cvq_outcome", "cvq_z_obs_odd", "cvq_odd_corr", "cvq_unexpl_frac", "cvq_direct_corr", "cvq_median_total_shift_um",
    "cvq_n", "cvq_n_heldout_original", "cvq_fold_vs_full_max_um", "cvq_fold_lin_frob_max", "cvq_n_fits_valid",
    "cva1_pass", "cva2_pass", "cvf4_pass", "halves_n_fold_fits_valid",
    "fold_fit_exceptions_n", "fold_fit_exception_first", "evaluator_exception",
    "volume_sha256_16", "entropy_tuple", "surrogate_seed",
)


def first_round_world(block: str, world: int, family: str) -> dict[str, Any]:
    w = L.build_world(block, world, family)
    w["source"] = "first_round_replay"
    w["stratum"] = "plain"
    return w


def _patchy_envelope(rng: np.random.Generator, pitch: float) -> np.ndarray:
    """Smooth contrast envelope in `[floor, 1]`: low-contrast patches comparable in size to the target disk."""
    sig_px = float(PATCHY_ENVELOPE["corr_length_um"]) / pitch
    z = ndi.gaussian_filter(rng.normal(0.0, 1.0, size=(L.N_XY, L.N_XY)), sigma=sig_px, mode="reflect")
    z = (z - float(np.mean(z))) / max(float(np.std(z)), 1e-12)
    fl = float(PATCHY_ENVELOPE["floor"])
    return fl + (1.0 - fl) / (1.0 + np.exp(-float(PATCHY_ENVELOPE["steepness"]) * z))


def fresh_world(ns: int, world: int, family: str, stratum: str, materials: Sequence[str] = FRESH_MATERIALS) -> dict[str, Any]:
    """Block R recipe (same formulas, same offsets) on a new namespace; `patchy` multiplies every layer texture
    by one shared smooth contrast envelope (voxel noise is not modulated)."""
    assert stratum in STRATA
    pitch = L.PITCHES[world % 2]
    rng = C.spawn_dev_rngs(ns, source_id=world, cell_id=L.FAMILIES.index(family) + 10 * STRATA.index(stratum))
    a = L._texture(rng["texture"], family, pitch)
    b = L._texture(rng["texture"], family, pitch)
    c_tex = L._texture(rng["texture"], family, pitch)
    env_stats = None
    if stratum == "patchy":
        env = _patchy_envelope(rng["misc"], pitch)
        a, b, c_tex = a * env, b * env, c_tex * env
        env_stats = {"min": round(float(env.min()), 4), "median": round(float(np.median(env)), 4), "max": round(float(env.max()), 4)}
    e = rng["noise_1"].normal(0.0, 0.45, size=(L.NZ, L.N_XY, L.N_XY))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)  # (row, col)
    dv_uv = np.array([dv[1], dv[0]], dtype=np.float64)  # (u, v)
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(L.NZ) - L.MID) / 0.55)))[:, None, None]
    mix_ab = (1.0 - p_z) * a + p_z * b
    t18 = ndi.shift(a, (18.0 / pitch) * dv, order=3, mode="reflect")
    mats = {
        "common80_var_unrel_w0.55": ("NO_CORRESPONDENCE", math.sqrt(0.8) * c_tex + math.sqrt(0.2) * mix_ab + e, None),
        "common80_amp_unrel_w0.55": ("NO_CORRESPONDENCE", 0.8 * c_tex + 0.2 * mix_ab + e, None),
        "disjoint_unrelated_w0.55": ("NO_CORRESPONDENCE", mix_ab + e, None),
        "known_shift_valid18_w0.55": ("SHIFTED", (1.0 - p_z) * a + p_z * t18 + e, 18.0),
    }
    base = [("off_0", np.zeros(2)), ("off_+1pitch_x", np.array([pitch, 0.0])), ("off_-1pitch_x", np.array([-pitch, 0.0]))]
    for mag in (12.5, 18.0, 23.0, 25.0, 27.0, 34.0):
        base.append((f"off_+{mag:g}", mag * dv_uv))
        base.append((f"off_-{mag:g}", -mag * dv_uv))
    extra18 = [("off_-16", -16.0 * dv_uv), ("off_-5_res23", -5.0 * dv_uv), ("off_-7_res25", -7.0 * dv_uv), ("off_-9_res27", -9.0 * dv_uv)]
    cases: list[dict[str, Any]] = []
    for mat in materials:
        cls, vol, ts = mats[mat]
        for off_lbl, p in base + (extra18 if ts is not None else []):
            cases.append({"material": mat, "material_class": cls, "vol": vol, "offset_label": off_lbl, "prop_uv_ab": np.asarray(p, dtype=np.float64), "true_shift_ab_um": ts})
    return {
        "source": "fresh_confirmation", "block": "R11", "stratum": stratum, "world": int(world), "family": family, "pitch": float(pitch),
        "dv_uv": dv_uv, "entropy_tuple": rng["entropy_tuple"], "surrogate_seed": int(rng["surrogate_seed_int"]), "cases": cases,
        "patchy_envelope_stats": env_stats,
    }


def _truth(cs: dict[str, Any], rev: bool, p_uv: np.ndarray, dv_uv: np.ndarray, c_off: float) -> tuple[str, Any, Any]:
    tt, err_u, err_grid = cs["material_class"], None, None
    if cs["true_shift_ab_um"] is not None:
        true_shift_uv = (-cs["true_shift_ab_um"] if rev else cs["true_shift_ab_um"]) * dv_uv
        res_vec = true_shift_uv - p_uv
        err_u = round(float(np.linalg.norm(res_vec)), 6)
        err_grid = round(float(np.linalg.norm(res_vec - c_off * np.ones(2))), 6)
        if abs(err_u - L.SYNTH_TRUTH_TOL_UM) <= 1e-4:
            tt = "EXACT_BOUNDARY_25UM"
        else:
            tt = "CORRECT" if err_u < L.SYNTH_TRUTH_TOL_UM else "WRONG"
    return tt, err_u, err_grid


def is_false_decision(verdict: str, truth_class: str) -> bool:
    """The committed rule, as in the first-round library."""
    if truth_class in ("CORRECT", "WRONG"):
        return bool((verdict == "SUPPORT" and truth_class != "CORRECT") or (verdict == "CONTRADICT" and truth_class != "WRONG"))
    return bool(verdict in ("SUPPORT", "CONTRADICT"))


def evaluate_world(w: dict[str, Any], n_null: int, *, secondary: bool = False) -> list[dict[str, Any]]:
    """All cases of one world, both directions; one flat row per evaluation with both arms.

    An exception raised by the FROZEN evaluator itself is recorded as a row (`exp1010_verdict = EXCEPTION`,
    the shadow abstains) instead of ending the run, so that it can be counted and reproduced.
    """
    X.install_tap()
    pitch, dv_uv, sd = w["pitch"], w["dv_uv"], w["surrogate_seed"]
    c_off = L.grid_centre_offset_um(pitch)
    rows: list[dict[str, Any]] = []
    vol_sha: dict[int, str] = {}
    for cs in w["cases"]:
        vol = cs["vol"]
        if id(vol) not in vol_sha:
            vol_sha[id(vol)] = hashlib.sha256(np.ascontiguousarray(vol).tobytes()).hexdigest()
        for d_lbl in ("A_to_B", "B_to_A"):
            rev = d_lbl == "B_to_A"
            vy_d = vol[::-1].copy() if rev else vol
            p_uv = (-cs["prop_uv_ab"]) if rev else cs["prop_uv_ab"]
            tt, err_u, err_grid = _truth(cs, rev, p_uv, dv_uv, c_off)
            prop_d = CV.ProposalFit(d_lbl, np.eye(2), p_uv.astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
            sa = CV._build_surface_grid("A", vy_d, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID - 0.5 * L.DZ))
            sb = CV._build_surface_grid("B", vy_d, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID + 0.5 * L.DZ))
            tgt = CV._make_target_mask(sa.uv_coords_um, "disk", 95.0)
            _, ma, mb = L.trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop_d)
            vs = L.make_unified_dense_ray_sampler(vy_d, vy_d, pitch_um=pitch)
            sa0, sb0, _ = L.reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
            ev_exc = None
            try:
                rec, sh = X.evaluate_exp1010_with_shadow(vs, sa0, sb0, tgt, prop_d, secondary=secondary, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
            except Exception as exc:  # noqa: BLE001
                ev_exc = f"{type(exc).__name__}: {str(exc)[:200]}"
                rec = {"verdict": "EXCEPTION", "reason": "EVALUATOR_RAISED_" + type(exc).__name__}
                sh = {"verdict": "ABSTAIN", "reason": "ABSTAIN_EVALUATOR_EXCEPTION", "decision_removed": False, "anchor_stage_reached": False}
                X.CAPTURE.clear()
            fx = sh.get("fold_fit_exceptions") or []
            pa = rec.get("physical_anchor_audit") or {}
            lq = sh.get("loqo") or {}
            pq = lq.get("pooled_heldout_anchor") or {}
            row = {
                "source": w["source"], "block": w["block"], "stratum": w["stratum"], "world": w["world"], "family": w["family"], "pitch_um": pitch,
                "material": cs["material"], "truth_class": tt, "offset_label": cs["offset_label"], "direction": d_lbl,
                "shear_um_per_vx": cs.get("shear_um_per_vx"), "surface_apparent_shift_um": cs.get("surface_apparent_shift_um"), "designed_residual_um": cs.get("designed_residual_um"),
                "true_error_um": err_u, "grid_realised_error_um": err_grid,
                "exp1010_verdict": rec["verdict"], "exp1010_reason": rec["reason"], "exp1010_false_decision": is_false_decision(rec["verdict"], tt),
                "x11_verdict": sh["verdict"], "x11_reason": sh["reason"], "x11_false_decision": is_false_decision(sh["verdict"], tt), "x11_decision_removed": sh["decision_removed"],
                "anchor_stage": sh["anchor_stage_reached"], "anchor_outcome": pa.get("outcome"), "anchor_consistent": pa.get("consistent"),
                "anchor_z_obs_odd": pa.get("z_obs_odd"), "anchor_odd_corr": pa.get("odd_corr"), "anchor_unexpl_frac": pa.get("unexpl_frac"),
                "anchor_direct_corr": pa.get("direct_bg_afinv_corr"), "anchor_median_total_shift_um": pa.get("median_phys_total_shift_um"),
                "anchor_det_F": pa.get("det_F"), "anchor_n": pa.get("n_anchor_orig"),
                "lin_frob": sh.get("lin_frob"), "lin_bound_active": sh.get("linear_bound_active"), "lin_bound_near": sh.get("linear_bound_near"),
                "cvq_available": sh.get("crossfit_available"), "cvq_pass": sh.get("rule_CVQ_pass"), "cvq_outcome": pq.get("outcome"),
                "cvq_z_obs_odd": pq.get("z_obs_odd"), "cvq_odd_corr": pq.get("odd_corr"), "cvq_unexpl_frac": pq.get("unexpl_frac"),
                "cvq_direct_corr": pq.get("direct_bg_afinv_corr"), "cvq_median_total_shift_um": pq.get("median_phys_total_shift_um"),
                "cvq_n": pq.get("n_anchor_orig"), "cvq_n_heldout_original": lq.get("n_heldout_original"),
                "cvq_fold_vs_full_max_um": lq.get("fold_vs_full_map_disagreement_max_um"), "cvq_fold_lin_frob_max": lq.get("fold_lin_frob_max"), "cvq_n_fits_valid": lq.get("n_fits_valid"),
                "cva1_pass": sh.get("rule_CVA1_pass"), "cva2_pass": sh.get("rule_CVA2_pass"), "cvf4_pass": sh.get("rule_CVF4_pass"), "halves_n_fold_fits_valid": sh.get("n_fold_fits_valid"),
                "fold_fit_exceptions_n": len(fx), "fold_fit_exception_first": None if not fx else f"{fx[0]['where']}|{fx[0]['type']}|{fx[0]['message']}", "evaluator_exception": ev_exc,
                "volume_sha256_16": vol_sha[id(vol)][:16], "entropy_tuple": "-".join(str(x) for x in w["entropy_tuple"]), "surrogate_seed": sd,
            }
            for k in ("error_estimate_um", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um", "n_original_eligible", "n_final_fitted",
                      "n_ray_continuity_kept", "lost_from_original_frac", "n_eff", "p_out_op_null"):
                row[k] = rec.get(k)
            rows.append({k: row.get(k) for k in ROW_COLS})
    return rows


def write_rows_csv(path: Any, rows: Sequence[dict[str, Any]]) -> str:
    import csv

    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(ROW_COLS), lineterminator="\n")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in ROW_COLS})
    return G.sha256_file(path)


def _units(rows: Sequence[dict[str, Any]], pred: Any) -> int:
    return len({(r["stratum"], r["world"], r["family"]) for r in rows if pred(r)})


def _q(vals: Sequence[float]) -> Any:
    if not vals:
        return None
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(a.size), "min": round(float(a.min()), 4), "q10": round(float(np.quantile(a, 0.10)), 4), "median": round(float(np.median(a)), 4),
            "q90": round(float(np.quantile(a, 0.90)), 4), "max": round(float(a.max()), 4)}


def summarise(rows: Sequence[dict[str, Any]], n_units: int) -> dict[str, Any]:
    """Paired summary of the two arms.  Everything here is a count over the rows passed in."""
    nc = [r for r in rows if r["truth_class"] in ("NO_CORRESPONDENCE", "OBLIQUE_SAME_STRUCTURE")]
    tr = [r for r in rows if r["truth_class"] in ("CORRECT", "WRONG")]

    def _arm(vk: str, fk: str) -> dict[str, Any]:
        dec = [r for r in rows if r[vk] in ("SUPPORT", "CONTRADICT")]
        fal = [r for r in rows if r[fk]]
        ku = _units(rows, lambda r: bool(r[fk]))
        return {
            "signed_decisions": len(dec),
            "false_decisions_rows": len(fal),
            "units_with_any_false_decision": ku,
            "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(ku, n_units), 4),
            "correct_decisions_on_true_shift_rows": sum(1 for r in tr if r[vk] in ("SUPPORT", "CONTRADICT") and not r[fk]),
            "false_decisions_on_true_shift_rows": sum(1 for r in tr if r[fk]),
            "false_decisions_without_correspondence": sum(1 for r in nc if r[fk]),
        }

    a10, a11 = _arm("exp1010_verdict", "exp1010_false_decision"), _arm("x11_verdict", "x11_false_decision")
    reached_nc = [r for r in nc if r["anchor_stage"]]
    reached_tr = [r for r in tr if r["anchor_stage"]]

    def _anchor_tab(sel: Sequence[dict[str, Any]]) -> dict[str, Any]:
        ins = [r for r in sel if r["anchor_consistent"]]
        return {
            "rows_reaching_anchor": len(sel),
            "in_sample_anchor_consistent": len(ins),
            "heldout_CVQ_consistent": sum(1 for r in sel if r["cvq_pass"]),
            "heldout_CVQ_consistent_among_in_sample_consistent": sum(1 for r in ins if r["cvq_pass"]),
            "crossfit_unavailable_among_in_sample_consistent": sum(1 for r in ins if not r["cvq_available"]),
            "halves_CVA2_consistent_among_in_sample_consistent": sum(1 for r in ins if r["cva2_pass"]),
            "halves_CVF4_consistent_among_in_sample_consistent": sum(1 for r in ins if r["cvf4_pass"]),
            "in_sample_unexpl_frac": _q([float(r["anchor_unexpl_frac"]) for r in sel if r["anchor_unexpl_frac"] is not None]),
            "heldout_unexpl_frac": _q([float(r["cvq_unexpl_frac"]) for r in sel if r["cvq_unexpl_frac"] is not None]),
            "in_sample_odd_corr": _q([float(r["anchor_odd_corr"]) for r in sel if r["anchor_odd_corr"] is not None]),
            "heldout_odd_corr": _q([float(r["cvq_odd_corr"]) for r in sel if r["cvq_odd_corr"] is not None]),
        }

    removed = [r for r in rows if r["x11_decision_removed"]]
    removed_reason: dict[str, int] = {}
    for r in removed:
        k = f"{'false' if r['exp1010_false_decision'] else 'correct'}|{r['x11_reason']}"
        removed_reason[k] = removed_reason.get(k, 0) + 1
    by: dict[str, dict[str, Any]] = {}
    for key in ("family", "stratum", "pitch_um", "material"):
        tab: dict[str, dict[str, int]] = {}
        for r in rows:
            d = tab.setdefault(str(r[key]), {"rows": 0, "exp1010_decisions": 0, "exp1010_false": 0, "exp1011_decisions": 0, "exp1011_false": 0,
                                             "in_sample_anchor_consistent_without_correspondence": 0, "heldout_CVQ_consistent_without_correspondence": 0})
            d["rows"] += 1
            d["exp1010_decisions"] += int(r["exp1010_verdict"] in ("SUPPORT", "CONTRADICT"))
            d["exp1010_false"] += int(bool(r["exp1010_false_decision"]))
            d["exp1011_decisions"] += int(r["x11_verdict"] in ("SUPPORT", "CONTRADICT"))
            d["exp1011_false"] += int(bool(r["x11_false_decision"]))
            if r["truth_class"] in ("NO_CORRESPONDENCE", "OBLIQUE_SAME_STRUCTURE"):
                d["in_sample_anchor_consistent_without_correspondence"] += int(bool(r["anchor_consistent"]))
                d["heldout_CVQ_consistent_without_correspondence"] += int(bool(r["cvq_pass"]))
        by[key] = dict(sorted(tab.items()))
    lin = [r for r in rows if r["lin_bound_active"]]
    return {
        "n_rows": len(rows),
        "n_independent_units": n_units,
        "exp1010": a10,
        "exp1011_shadow": a11,
        "correct_decisions_kept_fraction": None if a10["correct_decisions_on_true_shift_rows"] == 0 else round(a11["correct_decisions_on_true_shift_rows"] / a10["correct_decisions_on_true_shift_rows"], 4),
        "decisions_removed_by_reason": dict(sorted(removed_reason.items())),
        "anchor_without_correspondence": _anchor_tab(reached_nc),
        "anchor_true_shift_rows": _anchor_tab(reached_tr),
        "linear_bound": {
            "rows_with_fit_on_bound": len(lin),
            "of_which_exp1010_signed_decisions": sum(1 for r in lin if r["exp1010_verdict"] in ("SUPPORT", "CONTRADICT")),
            "of_which_exp1010_false_decisions": sum(1 for r in lin if r["exp1010_false_decision"]),
            "rows_near_bound": sum(1 for r in rows if r["lin_bound_near"]),
        },
        "exceptions": {
            "frozen_evaluator_raised_rows": sum(1 for r in rows if r["exp1010_verdict"] == "EXCEPTION"),
            "frozen_evaluator_raised_first": next((r["evaluator_exception"] for r in rows if r["exp1010_verdict"] == "EXCEPTION"), None),
            "rows_with_a_fold_fit_exception": sum(1 for r in rows if (r.get("fold_fit_exceptions_n") or 0) > 0),
            "fold_fit_exceptions_total": sum(int(r.get("fold_fit_exceptions_n") or 0) for r in rows),
            "of_which_on_rows_where_exp1010_decided": sum(1 for r in rows if (r.get("fold_fit_exceptions_n") or 0) > 0 and r["exp1010_verdict"] in ("SUPPORT", "CONTRADICT")),
            "examples": [{k: r[k] for k in ("source", "block", "stratum", "world", "family", "material", "offset_label", "direction", "exp1010_verdict", "x11_reason", "fold_fit_exception_first")}
                         for r in rows if (r.get("fold_fit_exceptions_n") or 0) > 0][:20],
        },
        "by": by,
        "false_decision_rows_exp1010": [r for r in rows if r["exp1010_false_decision"]][:200],
        "false_decision_rows_exp1011_shadow": [r for r in rows if r["x11_false_decision"]][:200],
    }
