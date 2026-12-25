"""Run S - compact scope check of the faint family and of the weak-texture setting through the COMMITTED Round 10.11
entry point (Note 010 section 4 Task 3; Note 008 Decision 12; Note 010 Decision 20).  `0.00 CU`.

WHAT IS CALLED.  On every row, three evaluations of the same scene and proposal:
    c11     `vesuvius_lab.round10_11_registration.evaluate_exp1010_with_psd_fallback_v1011`, called as committed:
            none of my taps around the evaluator, the committed envelope in place when the call starts, the
            committed noise estimate.  This is the entry point Note 010 names.
    FROZEN  every layer of `gaal14_arm` on the committed noise estimate (`exp1010` as committed, `exp1010` with the
            committed fallback through the arm's own hook, `x11`, `x11g`, `x12`, `x13`, `x13b`, `x13c`).
    NX      the same layers under the consistent noise estimate.  `x13c` under `NX` is the candidate arm.

PART W - NEW WORLDS (audit root `1069600`, NEW namespace `10696121`, design frozen before the draw)
    The flat-world recipe of `dev14` and `dev15`: `dev15_weak_texture_probe.weak_world`, a line-by-line mirror of the
    frozen builder with two parameters, contrast and voxel noise.  In every worker the mirror is first built at the
    frozen builder's own values and must be bit-identical to it, case by case; only then is the condition built.
    Family `F6_low_snr_faint`, pitch alternating with world parity, materials `disjoint_unrelated_w0.55` and
    `known_shift_valid18_w0.55`, the Block R proposals in both directions: 68 scene rows per world and condition.

        standard_c1p00_n0p40   contrast 1.00, voxel noise 0.40   the two ends of the range Decision 12 calls
        standard_c0p90_n0p55   contrast 0.90, voxel noise 0.55   "standard contrast" for this family
        weak_c0p28_n1p00       contrast 0.28, voxel noise 1.00   the verifier benchmark's weak-texture setting

    One world carries all three conditions: the same textures and the same noise draw, scaled.  The unit of count
    is the world; the conditions are paired inside it.

PART R - REPLAY OF SEEN WORLDS (no new entropy)
    The three ribbed units of `dev14` (namespace `10696112`, worlds 2, 7 and 12) in which the committed evaluator
    stopped on its Loewner assertion, on 10 of their 90 unrelated-sheet rows.  Those are the only rows I know on
    which the committed fallback has anything to do.  The frozen `dev14` rows are the reference.

BARS (Part W; written before the draw)
    S1  the committed entry point raises on 0 rows: it returns a verdict or its named abstention.
    S2  0 units with a false decision by the candidate arm (`x13c` under `NX`), any condition.
    S3  0 rows on which the entry point and the arm's own run of `exp1010` with the committed fallback disagree
        (verdict, reason, error estimate, interval, landmark counts, null p-value), and 0 rows on which it disagrees
        with `exp1010` as committed where the committed envelope did not raise.  Note 010 claims bit-for-bit parity.
REPORTED, NO BAR
    yield by pitch at each standard condition (SUPPORT on CORRECT rows, veto on WRONG rows) for every layer, beside
    the 0.25 floor of the 64-parent design; decisions of `x11g` kept by `x13c`; interval coverage of the entry
    point; the weak condition by reason; false decisions of the entry point (descriptive, Decision 16).

SCORING.  Note 008 Decision 9: a SUPPORT of anything but a CORRECT proposal is false, a veto of a CORRECT proposal is
false, a veto on unrelated sheets is tabulated.  Rows whose residual is exactly 25 um are not scored; decisions on
them are listed.  The count under the older committed rule (any decision on unrelated sheets is false) stands beside it.

    python -B -W error::RuntimeWarning n11_faint_weak_scope_check.py --part W --selftest [--backend python --tag py]
    python -B -W error::RuntimeWarning n11_faint_weak_scope_check.py --write-freeze
    python -B -W error::RuntimeWarning n11_faint_weak_scope_check.py --part W --workers 7
    python -B -W error::RuntimeWarning n11_faint_weak_scope_check.py --part R --workers 3 [--backend python --tag py]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
N9 = HERE.parent / "round10_11_note009"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(N9))

import gaal12_arm as A  # noqa: E402  (frozen)
import gaal12_pool as P  # noqa: E402
import gaal13_lag as V2  # noqa: E402
import gaal14_arm as G14  # noqa: E402
import gaal14_lag_uv as LU  # noqa: E402

C, G = A.C, A.G
NS_SCOPE = 10696121  # new namespace under the audit root; drawn by Part W only, after the freeze
NS14_SEEN = 10696112  # dev14's namespace: replayed in Part R, never drawn anew
SELFTEST_WORLD = 1110  # on the self-test namespace
FAMILY = "F6_low_snr_faint"
FAMILY_RIBBED = "F5_periodic_ribbed"
FAMILIES_ROUND10_10 = ("F3_voronoi_cellular", "F4_bandpass_warped")
FAMILIES_DEV14 = ("F5_periodic_ribbed", "F6_low_snr_faint")
CONDITIONS = {"standard_c1p00_n0p40": (1.00, 0.40), "standard_c0p90_n0p55": (0.90, 0.55), "weak_c0p28_n1p00": (0.28, 1.00)}
STANDARD = ("standard_c1p00_n0p40", "standard_c0p90_n0p55")
WEAK = "weak_c0p28_n1p00"
N_WORLDS = 12
MAT_UNRELATED, MAT_SHIFT = "disjoint_unrelated_w0.55", "known_shift_valid18_w0.55"
MATERIALS = (MAT_UNRELATED, MAT_SHIFT)
MODES = ("FROZEN", "NX")
REPLAY_WORLDS = (2, 7, 12)
REPLAY_RAISED_ROWS_IN_DEV14 = 10
FLOOR = 0.25
EPS = 1e-9
PITCHES = (8.64, 9.362)
FREEZE = HERE / "n11_faint_weak_scope_design_freeze.json"
NOTES = HERE / "n11_faint_weak_scope_design_notes.json"
STEM = "n11_faint_weak_scope_check"
DEV14_ROWS = A.PINNED_DIR / "dev14_other_families_pinned_rows.csv"
MODULES = {Path(__file__).name: HERE, "gaal14_arm.py": HERE, "gaal14_lag_uv.py": HERE, "gaal13_lag.py": N9, "gaal12_arm.py": N9, "gaal12_pool.py": N9}
C11_COLS = ("c11_verdict", "c11_reason", "c11_exception", "c11_committed_raised_n", "c11_fallback_used_n", "c11_fallback_failed_n", "c11_last_message", "c11_error_estimate_um", "c11_ci_low_um",
            "c11_ci_high_um", "c11_n_final_fitted", "c11_p_out_op_null", "c11_n_eff", "c11_corr_at_proposal", "c11_corr_peak", "c11_n_original_eligible", "c11_lost_from_original_frac")
PARITY = (("c11_verdict", "exp1010_psdfb_verdict"), ("c11_reason", "exp1010_psdfb_reason"), ("c11_error_estimate_um", "error_estimate_um"), ("c11_ci_low_um", "nonrigid_orig_ci_low_um"),
          ("c11_ci_high_um", "nonrigid_orig_ci_high_um"), ("c11_n_final_fitted", "n_final_fitted"), ("c11_p_out_op_null", "p_out_op_null"), ("c11_n_eff", "n_eff"),
          ("c11_corr_at_proposal", "corr_at_proposal"), ("c11_corr_peak", "corr_peak"), ("c11_n_original_eligible", "n_original_eligible"), ("c11_lost_from_original_frac", "lost_from_original_frac"))
META_COLS = ("battery", "part", "world", "family", "condition", "contrast_scale", "voxel_noise_std", "texture_over_noise_variance_measured", "material", "truth_class", "offset_label", "direction",
             "true_shift_um", "true_error_um", "grid_realised_error_um", "entropy_tuple", "surrogate_seed", "volume_sha256_16", "mirror_cases_checked_bit_identical")
COLS = META_COLS + C11_COLS + G14.ARM_COLS
KEY = ("world", "family", "condition", "material", "offset_label", "direction", "noise_mode")
LAYERS = (("exp1010", "exp1010_verdict", "exp1010_reason"), ("exp1010_psdfb", "exp1010_psdfb_verdict", "exp1010_psdfb_reason"), ("x11", "x11_verdict", "x11_reason"),
          ("x11g", "x11g_verdict", "x11g_reason"), ("x13b", "x13b_verdict", "x13b_reason"), ("x13c", "x13c_verdict", "x13c_reason"))
NC, BOUNDARY = "NO_CORRESPONDENCE", "EXACT_BOUNDARY_25UM"


# ----------------------------------------------------------------------------------------------------------------
# the three evaluations of one scene
# ----------------------------------------------------------------------------------------------------------------


def committed_entry_point(vs: Any, sa0: Any, sb0: Any, tgt: Any, prop: Any, sd: int, ma: Any, mb: Any, n_null: int) -> dict[str, Any]:
    """`evaluate_exp1010_with_psd_fallback_v1011` as committed: my taps taken off, the committed envelope in place when the call starts."""
    import vesuvius_lab.round10_6_registration as R6
    import vesuvius_lab.round10_10_registration as R10
    import vesuvius_lab.round10_11_registration as R11

    A.X.remove_tap()
    assert R6.loewner_psd_upper_envelope is A._FROZEN_ENVELOPE, "the committed envelope must be in place before the entry point installs its own"
    assert R10._evaluate_m3_profile_inner_on_demixed is A.X._FROZEN_INNER and R10.check_physical_anchor_total_map_consistency is A.X._FROZEN_ANCHOR, "a tap is still installed"
    exc = None
    try:
        rec = R11.evaluate_exp1010_with_psd_fallback_v1011(vs, sa0, sb0, tgt, prop, surrogate_seed=int(sd), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=int(n_null))
    except Exception as e:  # noqa: BLE001  (counted against bar S1, never hidden)
        rec, exc = {"verdict": "EXCEPTION", "reason": "ENTRY_POINT_RAISED_" + type(e).__name__}, f"{type(e).__name__}: {str(e)[:200]}"
    assert R6.loewner_psd_upper_envelope is A._FROZEN_ENVELOPE, "the entry point did not restore the committed envelope"
    tel = rec.get("psd_envelope_fallback_telemetry") or {}
    return {
        "c11_verdict": str(rec["verdict"]), "c11_reason": str(rec["reason"]), "c11_exception": exc, "c11_committed_raised_n": tel.get("committed_raised"), "c11_fallback_used_n": tel.get("fallback_used"),
        "c11_fallback_failed_n": tel.get("fallback_failed"), "c11_last_message": None if tel.get("last_message") is None else str(tel["last_message"])[:160],
        "c11_error_estimate_um": rec.get("error_estimate_um"), "c11_ci_low_um": rec.get("nonrigid_orig_ci_low_um"), "c11_ci_high_um": rec.get("nonrigid_orig_ci_high_um"),
        "c11_n_final_fitted": rec.get("n_final_fitted"), "c11_p_out_op_null": rec.get("p_out_op_null"), "c11_n_eff": rec.get("n_eff"), "c11_corr_at_proposal": rec.get("corr_at_proposal"),
        "c11_corr_peak": rec.get("corr_peak"), "c11_n_original_eligible": rec.get("n_original_eligible"), "c11_lost_from_original_frac": rec.get("lost_from_original_frac"),
    }


def eval_world(F: Any, w: dict[str, Any], n_null: int, meta: dict[str, Any], modes: tuple, materials: tuple) -> list[dict[str, Any]]:
    """Every case of one flat world in both directions (scene code as in the frozen `gaal12_worlds.eval_flat_world`), three evaluations each."""
    L, CV = F.L, F.CV
    pitch, dv_uv, sd = w["pitch"], w["dv_uv"], w["surrogate_seed"]
    c_off = L.grid_centre_offset_um(pitch)
    spec12 = A.load_span_spec()
    rows: list[dict[str, Any]] = []
    vol_sha: dict[int, str] = {}
    for cs in w["cases"]:
        if cs["material"] not in materials:
            continue
        vol = cs["vol"]
        if id(vol) not in vol_sha:
            vol_sha[id(vol)] = hashlib.sha256(np.ascontiguousarray(vol).tobytes()).hexdigest()
        for d_lbl in ("A_to_B", "B_to_A"):
            rev = d_lbl == "B_to_A"
            vy_d = vol[::-1].copy() if rev else vol
            p_uv = (-cs["prop_uv_ab"]) if rev else cs["prop_uv_ab"]
            tt, err_u, err_grid = F._truth(cs, rev, p_uv, dv_uv, c_off)
            prop_d = CV.ProposalFit(d_lbl, np.eye(2), p_uv.astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
            sa = CV._build_surface_grid("A", vy_d, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID - 0.5 * L.DZ))
            sb = CV._build_surface_grid("B", vy_d, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID + 0.5 * L.DZ))
            tgt = CV._make_target_mask(sa.uv_coords_um, "disk", 95.0)
            _, ma, mb = L.trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop_d)
            vs = L.make_unified_dense_ray_sampler(vy_d, vy_d, pitch_um=pitch)
            sa0, sb0, _ = L.reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
            c11 = committed_entry_point(vs, sa0, sb0, tgt, prop_d, sd, ma, mb, n_null)
            base = {**meta, "world": w["world"], "family": w["family"], "material": cs["material"], "truth_class": tt, "offset_label": cs["offset_label"], "direction": d_lbl,
                    "true_shift_um": cs.get("true_shift_ab_um"), "true_error_um": err_u, "grid_realised_error_um": err_grid, "entropy_tuple": "-".join(str(x) for x in w["entropy_tuple"]),
                    "surrogate_seed": sd, "volume_sha256_16": vol_sha[id(vol)][:16], **c11}
            for mode in modes:
                arm = A.run_arm(vs, sa0, sb0, tgt, prop_d, mode=mode, noise_diag=(mode != "FROZEN"), surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb,
                                n_null=n_null, stencil_policy="x11g_decided", span_spec=spec12)
                rows.append({**base, **arm})
    return rows


def _libs() -> tuple[Any, Any]:
    """The frozen flat-world library and the frozen `dev15` mirror, imported without letting `dev15` reorder the module path."""
    import gaal11_flat_lib as F  # first: fixes which copy of the first-round library is in use

    before = list(sys.path)
    import dev15_weak_texture_probe as D15  # frozen; it inserts its own directory at the front of the path on import

    sys.path[:] = before
    assert tuple(F.L.FAMILIES) == FAMILIES_ROUND10_10 and D15.FAMILY == FAMILY and D15.CELL == 3
    return F, D15


def _unit_w(args: tuple) -> dict[str, Any]:
    ns, world, cond, selftest, backend = args
    G.assert_governed_runtime()
    A.refuse_reserved(ns, world)
    assert ns in (NS_SCOPE, int(C.NS11_SELFTEST)), "Part W draws from its own namespace or from the self-test namespace only"
    import vesuvius_lab.round10_10_registration as R10

    _, prov = G.install_world_primitives()
    assert not bool(prov.get("is_standin", True)), "the real verifier is required"
    assert LU.load_spec() is not None and V2.load_spec() is not None and A.load_span_spec() is not None, "every guard must be frozen"
    layers = G14.install(psd="committed_v1011")
    F, D15 = _libs()
    t0 = time.perf_counter()
    n_checked = D15._assert_mirror(F, ns, world)  # the mirror at (1.0, 0.45) is bit-identical to the frozen builder on this tuple
    contrast, noise = CONDITIONS[cond]
    w = D15.weak_world(F, ns, world, contrast, noise)  # drawn with the committed code, outside the accelerated block
    assert list(w["entropy_tuple"]) == [C.AUDIT_ROOT, ns, world, D15.CELL], f"unexpected entropy tuple {w['entropy_tuple']}"
    vol_u = next(cs["vol"] for cs in w["cases"] if cs["material"] == MAT_UNRELATED)
    ratio = (float(np.var(vol_u[0])) - noise * noise) / (noise * noise)  # plane 0 holds the lower sheet's texture and the noise only
    meta = {"battery": "S_faint_weak_scope", "part": "W", "condition": cond, "contrast_scale": contrast, "voxel_noise_std": noise, "texture_over_noise_variance_measured": round(ratio, 4),
            "mirror_cases_checked_bit_identical": n_checked}
    t1 = time.perf_counter()
    with G14.accelerated(backend) as resolved:
        rows = eval_world(F, w, R10.FROZEN_N_NULL_10_10, meta, MODES, MATERIALS)
    return {"rows": rows, "resolved_backend": resolved, "layers": layers, "seconds_world": round(t1 - t0, 2), "seconds_rows": round(time.perf_counter() - t1, 2)}


def _unit_r(args: tuple) -> dict[str, Any]:
    world, backend = args
    G.assert_governed_runtime()
    A.refuse_reserved(NS14_SEEN, world)
    import vesuvius_lab.round10_10_registration as R10

    _, prov = G.install_world_primitives()
    assert not bool(prov.get("is_standin", True)), "the real verifier is required"
    layers = G14.install(psd="committed_v1011")
    F, _ = _libs()
    old = F.L.FAMILIES
    F.L.FAMILIES = FAMILIES_ROUND10_10 + FAMILIES_DEV14  # this worker process only, as in dev14; the frozen file is untouched
    try:
        w = F.fresh_world(NS14_SEEN, world, FAMILY_RIBBED, "plain", materials=MATERIALS)  # the tuple dev14 drew: a replay
    finally:
        F.L.FAMILIES = old
    assert list(w["entropy_tuple"]) == [C.AUDIT_ROOT, NS14_SEEN, world, 2], f"unexpected entropy tuple {w['entropy_tuple']}"
    meta = {"battery": "S_faint_weak_scope", "part": "R", "condition": "dev14_as_drawn_c1p00_n0p45", "contrast_scale": 1.0, "voxel_noise_std": 0.45, "texture_over_noise_variance_measured": None,
            "mirror_cases_checked_bit_identical": None}
    t1 = time.perf_counter()
    with G14.accelerated(backend) as resolved:
        rows = eval_world(F, w, R10.FROZEN_N_NULL_10_10, meta, ("FROZEN",), (MAT_UNRELATED,))
    return {"rows": rows, "resolved_backend": resolved, "layers": layers, "seconds_rows": round(time.perf_counter() - t1, 2)}


# ----------------------------------------------------------------------------------------------------------------
# read-out
# ----------------------------------------------------------------------------------------------------------------


def _uk(r: dict[str, Any]) -> tuple:
    return (r["world"], r["family"])


def _same(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return bool(a == b)


def _false_new(v: str, tt: str) -> bool:
    if tt == BOUNDARY:
        return False
    return bool((v == "SUPPORT" and tt != "CORRECT") or (v == "CONTRADICT" and tt == "CORRECT"))


def _kn(k: int, n: int) -> list[Any]:
    return [k, n, None if not n else round(k / n, 4)]


def layer_block(sub: list[dict[str, Any]], vcol: str, rcol: str) -> dict[str, Any]:
    dec = [r for r in sub if r[vcol] in A.DEC]
    fs = [r for r in dec if _false_new(str(r[vcol]), str(r["truth_class"]))]
    ks = [r for r in sub if r["material"] == MAT_SHIFT]
    kd = [r for r in ks if r[vcol] in A.DEC]
    out: dict[str, Any] = {
        "rows": len(sub), "units": len({_uk(r) for r in sub}), "signed_decisions": len(dec), "false_decision_rows": len(fs), "units_with_a_false_decision": len({_uk(r) for r in fs}),
        "false_SUPPORT_rows": sum(1 for r in fs if r[vcol] == "SUPPORT"), "false_veto_of_a_CORRECT_proposal_rows": sum(1 for r in fs if r[vcol] == "CONTRADICT"),
        "vetoes_without_correspondence_tabulated": sum(1 for r in dec if r[vcol] == "CONTRADICT" and r["truth_class"] == NC),
        "decisions_on_the_exact_25um_rows_not_scored": sum(1 for r in dec if r["truth_class"] == BOUNDARY),
        "false_under_the_older_committed_rule_rows": sum(1 for r in dec if A.is_false_decision(str(r[vcol]), str(r["truth_class"]))),
        "known_shift": {"rows": len(ks), "signed_decisions": len(kd), "share_decided": None if not ks else round(len(kd) / len(ks), 4), "units_with_a_decision": len({_uk(r) for r in kd})},
        "by_pitch": {str(p): {"SUPPORT_of_a_CORRECT_proposal": _kn(sum(1 for r in ks if r["pitch_um"] == p and r["truth_class"] == "CORRECT" and r[vcol] == "SUPPORT"),
                                                                    sum(1 for r in ks if r["pitch_um"] == p and r["truth_class"] == "CORRECT")),
                              "veto_of_a_WRONG_proposal": _kn(sum(1 for r in ks if r["pitch_um"] == p and r["truth_class"] == "WRONG" and r[vcol] == "CONTRADICT"),
                                                               sum(1 for r in ks if r["pitch_um"] == p and r["truth_class"] == "WRONG")),
                              "units": len({_uk(r) for r in ks if r["pitch_um"] == p})} for p in PITCHES},
        "reasons_top": dict(Counter(str(r[rcol]) for r in sub).most_common(8)),
    }
    out["by_pitch_clears_0p25_both_ways"] = {p: bool(v["SUPPORT_of_a_CORRECT_proposal"][2] is not None and v["SUPPORT_of_a_CORRECT_proposal"][2] >= FLOOR
                                                     and v["veto_of_a_WRONG_proposal"][2] is not None and v["veto_of_a_WRONG_proposal"][2] >= FLOOR) for p, v in out["by_pitch"].items()}
    return out


def parity_block(fro: list[dict[str, Any]]) -> dict[str, Any]:
    """The committed entry point against the arm's own runs, on the committed estimate (one row per scene)."""
    diff_fb = [(r, [a for a, b in PARITY if not _same(r[a], r[b])]) for r in fro]
    diff_fb = [(r, d) for r, d in diff_fb if d]
    quiet = [r for r in fro if int(r["psd_committed_raised_n"] or 0) == 0]
    diff_cm = [r for r in quiet if not (_same(r["c11_verdict"], r["exp1010_verdict"]) and _same(r["c11_reason"], r["exp1010_reason"]))]
    return {
        "scenes": len(fro), "fields_compared": [f"{a} = {b}" for a, b in PARITY],
        "rows_differing_from_the_arm_run_with_the_committed_fallback": len(diff_fb), "fields_differing": dict(Counter(x for _, d in diff_fb for x in d)),
        "first_differing_rows": [{**{k: r[k] for k in ("world", "condition", "material", "offset_label", "direction")}, "fields": d, "entry_point": [r[a] for a in d], "arm": [r[dict(PARITY)[a]] for a in d]} for r, d in diff_fb[:10]],
        "scenes_where_the_committed_envelope_did_not_raise": len(quiet), "of_those_rows_differing_from_exp1010_as_committed": len(diff_cm),
        "entry_point_and_arm_agree_on_how_often_the_committed_envelope_raised": sum(1 for r in fro if (int(r["c11_committed_raised_n"] or 0) > 0) == (int(r["psd_committed_raised_n"] or 0) > 0)),
    }


def entry_block(fro: list[dict[str, Any]]) -> dict[str, Any]:
    out = layer_block(fro, "c11_verdict", "c11_reason")
    el = [r for r in fro if r["material"] == MAT_SHIFT and r["c11_verdict"] in A.DEC and None not in (r["c11_ci_low_um"], r["c11_ci_high_um"], r["grid_realised_error_um"])]
    miss = [r for r in el if not (float(r["c11_ci_low_um"]) - EPS <= float(r["grid_realised_error_um"]) <= float(r["c11_ci_high_um"]) + EPS)]
    out.update({
        "rows_on_which_the_entry_point_raised": sum(1 for r in fro if r["c11_exception"] is not None), "rows_on_which_the_committed_envelope_raised_inside_it": sum(1 for r in fro if int(r["c11_committed_raised_n"] or 0) > 0),
        "rows_on_which_the_fallback_was_used": sum(1 for r in fro if int(r["c11_fallback_used_n"] or 0) > 0), "rows_on_which_the_fallback_failed": sum(1 for r in fro if int(r["c11_fallback_failed_n"] or 0) > 0),
        "named_abstentions": sum(1 for r in fro if r["c11_reason"] == A.REASON_PSD),
        "interval_on_decided_known_shift_rows": {"decided_with_an_interval": len(el), "interval_contains_the_realised_residual": len(el) - len(miss), "missed": len(miss), "units_with_a_miss": len({_uk(r) for r in miss})},
    })
    return out


def summarise_w(rows: list[dict[str, Any]], n_worlds: int) -> dict[str, Any]:
    assert len({r["world"] for r in rows}) == n_worlds
    out: dict[str, Any] = {"n_rows": len(rows), "n_independent_units_worlds": n_worlds, "conditions": {}}
    for cond in [c for c in CONDITIONS if any(r["condition"] == c for r in rows)]:
        rc = [r for r in rows if r["condition"] == cond]
        fro = [r for r in rc if r["noise_mode"] == "FROZEN"]
        ent: dict[str, Any] = {
            "contrast_scale": CONDITIONS[cond][0], "voxel_noise_std": CONDITIONS[cond][1], "scenes": len(fro), "units": len({_uk(r) for r in rc}),
            "texture_over_noise_variance_measured": {"min": min(r["texture_over_noise_variance_measured"] for r in fro), "max": max(r["texture_over_noise_variance_measured"] for r in fro)},
            "mirror_bit_identical_cases_per_unit": sorted({int(r["mirror_cases_checked_bit_identical"]) for r in fro}),
            "committed_entry_point": entry_block(fro), "S3_parity": parity_block(fro), "layers": {},
        }
        for mode in MODES:
            rm = [r for r in rc if r["noise_mode"] == mode]
            ent["layers"][mode] = {name: layer_block(rm, vcol, rcol) for name, vcol, rcol in LAYERS}
            good = [r for r in rm if r["x11g_verdict"] in A.DEC and not _false_new(str(r["x11g_verdict"]), str(r["truth_class"])) and r["truth_class"] in ("CORRECT", "WRONG")]
            ent["layers"][mode]["x13c_keeps_of_the_correct_decisions_of_x11g"] = {
                "all": _kn(sum(1 for r in good if r["x13c_verdict"] == r["x11g_verdict"]), len(good)),
                **{str(p): _kn(sum(1 for r in good if r["pitch_um"] == p and r["x13c_verdict"] == r["x11g_verdict"]), sum(1 for r in good if r["pitch_um"] == p)) for p in PITCHES},
                "reasons_on_removed": dict(Counter(str(r["x13c_reason"]) for r in good if r["x13c_verdict"] != r["x11g_verdict"])),
                "x13b_and_x13c_differ_rows": sum(1 for r in rm if r["x13b_verdict"] != r["x13c_verdict"])}
            ent["layers"][mode]["landmarks"] = {"original_eligible_min_max": [min((int(r["n_original_eligible"]) for r in rm if r["n_original_eligible"] is not None), default=None),
                                                                                max((int(r["n_original_eligible"]) for r in rm if r["n_original_eligible"] is not None), default=None)],
                                                "rows_with_every_landmark_lost": sum(1 for r in rm if r["lost_from_original_frac"] is not None and float(r["lost_from_original_frac"]) >= 1.0)}
        out["conditions"][cond] = ent
    fro_all = [r for r in rows if r["noise_mode"] == "FROZEN"]
    cand = [r for r in rows if r["noise_mode"] == "NX" and _false_new(str(r["x13c_verdict"]), str(r["truth_class"]))]
    s3 = {c: v["S3_parity"] for c, v in out["conditions"].items()}
    out["bars"] = {
        "S1_entry_point_raises_on_zero_rows": {"rows_raised": sum(1 for r in fro_all if r["c11_exception"] is not None), "of": len(fro_all), "met": not any(r["c11_exception"] is not None for r in fro_all)},
        "S2_zero_units_with_a_false_decision_by_x13c_under_NX": {"units": len({_uk(r) for r in cand}), "rows": len(cand), "of_units": n_worlds, "met": not cand,
                                                                  "upper95_clopper_pearson": round(G.clopper_pearson_upper(len({_uk(r) for r in cand}), max(n_worlds, 1)), 4),
                                                                  "rows_listed": [{k: r[k] for k in ("world", "condition", "pitch_um", "material", "truth_class", "offset_label", "direction", "x13c_verdict", "true_error_um")} for r in cand[:40]]},
        "S3_entry_point_parity": {"rows_differing_from_the_arm_run_with_the_committed_fallback": sum(v["rows_differing_from_the_arm_run_with_the_committed_fallback"] for v in s3.values()),
                                  "rows_differing_from_exp1010_as_committed_where_the_envelope_did_not_raise": sum(v["of_those_rows_differing_from_exp1010_as_committed"] for v in s3.values()),
                                  "of": len(fro_all), "met": all(v["rows_differing_from_the_arm_run_with_the_committed_fallback"] == 0 and v["of_those_rows_differing_from_exp1010_as_committed"] == 0 for v in s3.values())},
    }
    out["exceptions"] = {"exp1010_as_committed_raised_rows": sum(1 for r in rows if r["exp1010_verdict"] == "EXCEPTION"), "rows_with_a_fold_fit_exception": sum(1 for r in rows if int(r["fold_fit_exceptions_n"] or 0) > 0),
                         "rows_on_which_the_committed_envelope_raised_in_the_arm": sum(1 for r in rows if int(r["psd_committed_raised_n"] or 0) > 0)}
    return out


def _num_eq(a: Any, b: str) -> bool:
    if a is None or b in (None, ""):
        return a is None and b in (None, "")
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def summarise_r(rows: list[dict[str, Any]]) -> dict[str, Any]:
    with DEV14_ROWS.open(encoding="utf-8", newline="") as fh:
        ref = {(int(r["world"]), r["material"], r["offset_label"], r["direction"]): r for r in csv.DictReader(fh) if r["family"] == FAMILY_RIBBED}
    raised_then = [k for k, r in ref.items() if r["evaluator_exception"] not in ("", None) and k[0] in REPLAY_WORLDS]
    assert len(raised_then) == REPLAY_RAISED_ROWS_IN_DEV14
    text_cols = ("exp1010_verdict", "exp1010_reason", "volume_sha256_16", "truth_class")
    num_cols = ("surrogate_seed", "n_final_fitted", "p_out_op_null", "error_estimate_um", "n_original_eligible", "n_eff", "anchor_unexpl_frac", "anchor_odd_corr")
    cmp_cols = text_cols + num_cols
    diffs: list[dict[str, Any]] = []
    for r in rows:
        k = (int(r["world"]), r["material"], r["offset_label"], r["direction"])
        # where the committed envelope raised, then or now, the numbers of the two runs come from different code paths (dev14 has none): compare the verdict and the reason only
        hard_row = ref[k]["evaluator_exception"] not in ("", None) or int(r["psd_committed_raised_n"] or 0) > 0
        d = [c for c in text_cols if str(r[c]) != ref[k][c]] + [c for c in (num_cols[:1] if hard_row else num_cols) if not _num_eq(r[c], ref[k][c])]
        if d:
            diffs.append({"key": list(k), "fields": d, "now": [r[c] for c in d], "dev14": [ref[k][c] for c in d]})
    raised_now = [r for r in rows if r["exp1010_verdict"] == "EXCEPTION"]
    keys_now = {(int(r["world"]), r["material"], r["offset_label"], r["direction"]) for r in raised_now}
    hard = [r for r in rows if int(r["psd_committed_raised_n"] or 0) > 0 or int(r["c11_committed_raised_n"] or 0) > 0]
    fro_par = parity_block(rows)
    return {
        "n_rows": len(rows), "units": len({_uk(r) for r in rows}), "reference": "dev14_other_families_pinned_rows.csv (frozen)",
        "rows_differing_from_dev14_on_the_frozen_columns": len(diffs), "columns_compared": list(cmp_cols), "first_differences": diffs[:10],
        "rows_on_which_exp1010_as_committed_raised": {"in_dev14": len(raised_then), "now": len(raised_now), "the_same_rows": bool(keys_now == set(raised_then)),
                                                      "now_only": sorted(map(list, keys_now - set(raised_then))), "dev14_only": sorted(map(list, set(raised_then) - keys_now))},
        "committed_entry_point": entry_block(rows), "S3_parity": fro_par,
        "the_rows_on_which_the_committed_envelope_raised": [{**{k: r[k] for k in ("world", "pitch_um", "offset_label", "direction", "exp1010_verdict", "c11_verdict", "c11_reason", "c11_committed_raised_n",
                                                                                  "c11_fallback_used_n", "c11_fallback_failed_n", "c11_last_message", "exp1010_psdfb_verdict", "exp1010_psdfb_reason", "psd_committed_raised_n",
                                                                                  "psd_fallback_used_n", "x11_verdict", "x11_reason", "x11g_verdict", "x13c_verdict", "anchor_consistent", "cvq_pass", "n_eff")}} for r in hard],
        "layers_committed_estimate": {name: layer_block(rows, vcol, rcol) for name, vcol, rcol in LAYERS},
    }


def write_freeze() -> None:
    assert not FREEZE.exists(), "the design is already frozen"
    assert not (HERE / f"{STEM}_partW_rows.csv").exists() and not (HERE / f"{STEM}_partW_parts").exists(), "Part W has already started"
    st = HERE / f"{STEM}_partW_selftest_summary.json"
    assert st.exists() and NOTES.exists(), "the self-test and the notes on what was seen come before the freeze"
    notes = json.loads(NOTES.read_text(encoding="utf-8"))
    doc = {
        "what": "design freeze of Run S Part W: the faint family at the two ends of its standard range and at the benchmark's weak-texture setting, through the committed Round 10.11 entry point and every arm layer",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed_policy": {**C.seed_policy(NS_SCOPE, note="source id = world id, cell id 3 (the id dev14 gave this family); namespace 10696121 is defined in this script"), "namespace_drawn_before_this_freeze": False,
                        "never_instantiated": list(A.RESERVED_ROOTS)},
        "family": FAMILY, "worlds": N_WORLDS, "conditions": {k: {"contrast_scale": v[0], "voxel_noise_std": v[1]} for k, v in CONDITIONS.items()}, "materials": list(MATERIALS),
        "scenes_per_world_and_condition": 68, "noise_modes": list(MODES), "rows": N_WORLDS * len(CONDITIONS) * 68 * len(MODES),
        "evaluations": ["c11: vesuvius_lab.round10_11_registration.evaluate_exp1010_with_psd_fallback_v1011 as committed", "FROZEN and NX: every layer of gaal14_arm; x13c under NX is the candidate arm"],
        "bars": {"S1": "the committed entry point raises on 0 rows", "S2": "0 units with a false decision by x13c under NX, any condition",
                 "S3": "0 rows on which the entry point differs from the arm's run of exp1010 with the committed fallback on the compared fields, and 0 on which it differs in verdict or reason from exp1010 as committed where the committed envelope did not raise"},
        "reported_without_a_bar": ["yield by pitch for every layer, beside the 0.25 floor of the 64-parent design", "decisions of x11g kept by x13c", "interval coverage of the entry point", "the weak condition by reason",
                                   "false decisions of the entry point (descriptive)"],
        "scoring": "Note 008 Decision 9; rows with a residual of exactly 25 um are not scored; the count under the older committed rule stands beside it",
        "the_unit_of_count": "the world; its three conditions share textures and the noise draw and are not independent of each other",
        "predictions_written_before_the_draw": notes["predictions"],
        "seen_before_freeze": {"selftest_summary_sha256": G.sha256_file(st), "what_it_showed": notes["seen_before_freeze"], "no_world_of_the_namespace_was_drawn": True},
        "span_guard_v3_spec_sha256": G.sha256_file(LU.SPEC_FILE),
        "module_sha256": A.module_digests({**MODULES, "dev15_weak_texture_probe.py": A.PINNED_DIR, "gaal11_flat_lib.py": A.DEV_DIR, "gaal11_noise_repair.py": A.DEV_DIR, "gaal11_shadow_repairs.py": A.DEV_DIR, "gaal11_common.py": A.DEV_DIR}),
    }
    print("freeze sha256", G.write_json(FREEZE, doc))


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("W", "R"), default="W")
    ap.add_argument("--worlds", type=int, default=N_WORLDS)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--tag", default="", help="suffix of the output names, for a second run of the same rows on another backend")
    ap.add_argument("--selftest", action="store_true", help="Part W on one world of the self-test namespace; not a result")
    ap.add_argument("--write-freeze", action="store_true")
    a = ap.parse_args()
    if a.write_freeze:
        write_freeze()
        return 0
    assert LU.SPEC_FILE.exists() and V2.SPEC_FILE.exists() and A.SPAN_SPEC_FILE.exists(), "every guard must be frozen first"
    _, prov = G.install_world_primitives()
    tag = f"_{a.tag}" if a.tag else ""
    if a.part == "W":
        if not a.selftest:
            assert FREEZE.exists(), "freeze the design first"
            fr = json.loads(FREEZE.read_text(encoding="utf-8"))
            assert all(fr["module_sha256"][k] == v for k, v in A.module_digests(MODULES).items()), "a module changed after the freeze"
            assert a.worlds == N_WORLDS and not a.tag, "the frozen design has 12 worlds and one run"
        ns = int(C.NS11_SELFTEST) if a.selftest else NS_SCOPE
        A.refuse_reserved(ns)
        worlds = [SELFTEST_WORLD + i for i in range(min(a.worlds, 2))] if a.selftest else list(range(a.worlds))
        tasks = [(ns, w, cond, bool(a.selftest), a.backend) for w in worlds for cond in CONDITIONS]
        stem = f"{STEM}_partW_selftest{tag}" if a.selftest else f"{STEM}_partW"
        worker, key_fn = _unit_w, (lambda t: f"w{t[1]:04d}_{t[2]}")
    else:
        ns = NS14_SEEN
        tasks = [(w, a.backend) for w in REPLAY_WORLDS]
        stem = f"{STEM}_partR{tag}"
        worker, key_fn = _unit_r, (lambda t: f"w{t[0]:04d}_F5")
    stamp = {"battery": stem, "namespace": ns, "backend": a.backend, "modules": A.module_digests(MODULES), "spec_v3": G.sha256_file(LU.SPEC_FILE)}
    parts = HERE / f"{stem}_parts"
    res, failed, ledger = P.run_units(worker, tasks, workers=a.workers, parts_dir=parts, key_fn=key_fn, stamp=stamp)
    rows = [r for k in sorted(res) for r in res[k]["rows"]]
    rows.sort(key=lambda r: tuple(str(r.get(k)) for k in KEY))
    assert len({tuple(str(r.get(k)) for k in KEY) for r in rows}) == len(rows), "the row key is not unique"
    csv_sha = A.write_rows_csv(HERE / f"{stem}_rows.csv", rows, COLS)
    body = {} if (failed or not rows) else (summarise_w(rows, len({t[1] for t in tasks})) if a.part == "W" else summarise_r(rows))
    sec = [res[k]["seconds_rows"] for k in sorted(res)]
    summary = {
        "script": STEM, "part": a.part, "is_selftest_not_the_frozen_run": bool(a.selftest), "runtime": rt, "world_primitives": prov,
        "design_freeze_sha256": G.sha256_file(FREEZE) if (a.part == "W" and not a.selftest) else None, "span_guard_v3_spec_sha256": G.sha256_file(LU.SPEC_FILE),
        "seed_policy": C.seed_policy(ns, note=("replay of tuples dev14 drew; nothing new is drawn" if a.part == "R" else "source id = world id (1110 and 1111 in the self-test), cell id 3")),
        "module_sha256": stamp["modules"], "accel_backend_requested": a.backend, "accel_backend": sorted({res[k]["resolved_backend"] for k in res}),
        "layers_installed": (res[sorted(res)[0]]["layers"] if res else None), "units_failed_to_run": failed, "ledger": ledger,
        "seconds_in_worker": {"per_task_median": None if not sec else round(float(np.median(sec)), 1), "all_tasks": round(float(sum(sec)), 1), "per_row": None if not rows else round(float(sum(sec)) / len(rows), 3),
                              "by_task": {k: res[k]["seconds_rows"] for k in sorted(res)}},
        "rows_csv": f"{stem}_rows.csv", "rows_csv_sha256": csv_sha, **body,
    }
    sha = G.write_json(HERE / f"{stem}_summary.json", summary)
    print("part", a.part, "n_rows", len(rows), "ledger", ledger, "failed", failed, "backend", summary["accel_backend"], "seconds", {k: v for k, v in summary["seconds_in_worker"].items() if k != "by_task"})
    if body and a.part == "W":
        for cond, v in body["conditions"].items():
            e = v["committed_entry_point"]
            print(cond, "ratio", v["texture_over_noise_variance_measured"], "entry point:", {k: e[k] for k in ("rows", "signed_decisions", "false_decision_rows", "units_with_a_false_decision", "known_shift", "by_pitch",
                                                                                                           "rows_on_which_the_entry_point_raised", "rows_on_which_the_fallback_was_used", "interval_on_decided_known_shift_rows")})
            print("   reasons", e["reasons_top"])
            print("   parity", {k: v["S3_parity"][k] for k in ("rows_differing_from_the_arm_run_with_the_committed_fallback", "fields_differing", "of_those_rows_differing_from_exp1010_as_committed")})
            for mode in MODES:
                for name in ("x11g", "x13c"):
                    b = v["layers"][mode][name]
                    print("   ", mode, name, {k: b[k] for k in ("signed_decisions", "false_decision_rows", "units_with_a_false_decision", "by_pitch", "by_pitch_clears_0p25_both_ways")})
                print("   ", mode, "x13c keeps", v["layers"][mode]["x13c_keeps_of_the_correct_decisions_of_x11g"], "landmarks", v["layers"][mode]["landmarks"])
        print("bars", json.dumps(body["bars"], sort_keys=True)[:1500])
        print("exceptions", body["exceptions"])
    if body and a.part == "R":
        print("differences from dev14", body["rows_differing_from_dev14_on_the_frozen_columns"], body["first_differences"][:3])
        print("raised", body["rows_on_which_exp1010_as_committed_raised"])
        e = body["committed_entry_point"]
        print("entry point", {k: e[k] for k in ("rows", "signed_decisions", "false_decision_rows", "rows_on_which_the_entry_point_raised", "rows_on_which_the_committed_envelope_raised_inside_it",
                                                 "rows_on_which_the_fallback_was_used", "rows_on_which_the_fallback_failed", "named_abstentions", "reasons_top")})
        print("parity", {k: body["S3_parity"][k] for k in ("rows_differing_from_the_arm_run_with_the_committed_fallback", "fields_differing", "of_those_rows_differing_from_exp1010_as_committed",
                                                           "entry_point_and_arm_agree_on_how_often_the_committed_envelope_raised")})
        for r in body["the_rows_on_which_the_committed_envelope_raised"]:
            print("   hard row", r)
        for name in ("exp1010", "x11", "x13c"):
            b = body["layers_committed_estimate"][name]
            print("  ", name, {k: b[k] for k in ("signed_decisions", "false_decision_rows", "vetoes_without_correspondence_tabulated", "reasons_top")})
    print(f"{stem}_summary.json sha256", sha)
    if not failed:
        P.remove_parts(parts)
    bad = bool(failed) or bool(body and a.part == "W" and not all(v["met"] for v in body["bars"].values()))
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
