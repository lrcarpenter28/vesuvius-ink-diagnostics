"""Dev 13 - CONFIRMATION, on fresh entropy, of the MIXTURE results: a real shift beside a static common field
(`0.00 CU`, dev root only, real verifier only).

WHY THIS BATTERY EXISTS
  The pinned rerun of first-round Block M (namespace `10696008`, 12 units) is the first run of that design on the
  verifier's own textures.  `exp1010` returned 3 false decisions in 1 of 12 units (true shift 40 um beside a static
  common field carrying 65 % of the variance; fit ended on its linear bound); the stand-in worlds had produced none.
  A replay of all 12 units with the repaired arm (`pinned_blockM_replay_unit.py`, pooled in
  `pinned_blockM_replay_pool.json`) removed the 3 through the linear-bound flag, and also removed 132 of the 350
  correct decisions of `exp1010` (kept 0.623; by common share 0.2 / 0.35 / 0.5 / 0.65: 0.81 / 0.54 / 0.17 / 0).
  One unit in twelve is an observation, not a rate, and the retention figures were tabulated after the rows had been
  seen.  This battery repeats the design on worlds nobody has seen, with the questions written down first.

WHAT WAS FIXED BEFORE THIS SCRIPT DREW ANY ENTROPY (`dev13_design_freeze.json`, written by `--write-freeze`)
  * the arms: frozen `exp1010` and `exp1011_shadow`, evaluated by `gaal11_flat_lib.evaluate_world`;
  * the worlds: the frozen first-round builder `probe03_mixture_battery.build_world_M`, called unchanged.  Its
    module-level namespace name is rebound, inside the worker process only, to the NEW namespace `10696111` (never
    used before); the file is untouched and the worker asserts that the entropy tuple carries the new namespace.
    Audit root `1069600`, source id = world, both verifier families of the first round, pitch alternating with
    world parity, true shifts 18 and 40 um, static common share 0.2, 0.35, 0.5, 0.65, 0.8, the six Block M
    proposals per true shift, both directions (120 rows per unit);
  * the scoring rule: `gaal11_flat_lib.is_false_decision`, the committed rule (a decision is false when its sign
    disagrees with the true residual at 25 um).

ENDPOINTS (written before the run)
  M1 replication (a prediction)  units (both families) with any false decision by `exp1010`.
                                 Prediction: at least one.  Zero is reported as "did not replicate".
  M2 the repaired arm (a bar)    units (both families) with any false decision by `exp1011_shadow`.
                                 Bar for calling the arm safe on this material: zero.
  M3 the cost (predictions)      share of the correct decisions of `exp1010` that `exp1011_shadow` keeps, pooled
                                 over all units.  Prediction (a): below 0.90, the retention bar of the anchor
                                 confirmation, which was set on a shift with no common field.  Prediction (b):
                                 between 0.50 and 0.75.  Prediction (c): the share falls as the common field
                                 grows, 0.2 above 0.35 above 0.5.
  M4 where they sit (no bar)     decisions and false decisions of `exp1010` by common share and true shift; the
                                 share of its decisions at a common share of 0.65 or more that are false; on the
                                 false decisions, the linear part of the fit against the 0.28 bound, the flag,
                                 the fitted total displacement in voxel pitches against 1.0 and 1.25, and the
                                 in-sample and held-out anchor statistics.

Neither reserved validation root is instantiated.  No threshold is chosen from these rows.

    python -B -W error::RuntimeWarning dev13_mixture_confirmation.py --selftest --families F4_bandpass_warped
    python -B -W error::RuntimeWarning dev13_mixture_confirmation.py --write-freeze
    python -B -W error::RuntimeWarning dev13_mixture_confirmation.py --worlds 16 --workers 2
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import statistics as st
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402

G = C.G

NS13_MIXTURE = 10696111  # new second-slot namespace under the audit root; never drawn before this script
SELFTEST_WORLD = 1004  # the self-test world lives on the self-test namespace at this source id
N_WORLDS = 16
FREEZE_NAME = "dev13_design_freeze.json"
FROZEN_MODULES = {
    "dev13_mixture_confirmation.py": HERE, "gaal11_flat_lib.py": DEV_DIR, "gaal11_shadow_repairs.py": DEV_DIR, "gaal11_common.py": DEV_DIR,
    "gaal_flat_battery_lib.py": C.FROZEN_DIR, "gaal_probe_common.py": C.FROZEN_DIR, "probe03_mixture_battery.py": C.FROZEN_DIR,
}
DEC = ("SUPPORT", "CONTRADICT")
GATES_VX = (1.0, 1.25)
LIN_BOUND = 0.28
RETENTION_BAR_OF_DEV02 = 0.90
POINT_PREDICTION = (0.50, 0.75)
MAT = re.compile(r"^mix_true(?P<t>[0-9.]+)_staticcommon(?P<f>[0-9.]+)$")


def _worker(args: tuple) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    import gaal11_flat_lib as F
    import probe03_mixture_battery as P3  # frozen first-round script, imported read-only for its world builder

    ns, world, family, n_null = args
    assert Path(P3.__file__).resolve().parent == C.FROZEN_DIR, "the world builder must be the frozen first-round one"
    assert ns in (NS13_MIXTURE, C.NS11_SELFTEST), "this script draws from its own namespace or from the self-test namespace only"
    old = P3.NS_MIXTURE
    P3.NS_MIXTURE = ns  # this worker process only; the frozen file is untouched
    try:
        w = P3.build_world_M("M", world, family)
    finally:
        P3.NS_MIXTURE = old
    assert list(w["entropy_tuple"])[:3] == [C.AUDIT_ROOT, ns, world], f"the builder did not draw from the intended namespace: {w['entropy_tuple']}"
    w["source"], w["stratum"], w["block"] = "fresh_confirmation", "plain", "M13"
    return F.evaluate_world(w, n_null)


def _digests() -> dict[str, str]:
    return {n: G.sha256_file(d / n) for n, d in FROZEN_MODULES.items()}


def _f(x: Any) -> Any:
    return None if x in (None, "") else float(x)


def _q(v: list[Any]) -> Any:
    v = sorted(float(x) for x in v if x is not None)
    if not v:
        return None
    return {"n": len(v), "min": round(v[0], 4), "median": round(st.median(v), 4), "max": round(v[-1], 4)}


def _strat(r: dict[str, Any]) -> tuple[str, str]:
    m = MAT.match(r["material"])
    assert m is not None, r["material"]
    return (m.group("f"), m.group("t"))


def summarise(rows: list[dict[str, Any]], n_units: int, families: list[str]) -> dict[str, Any]:
    unit = lambda r: (r["world"], r["family"])  # noqa: E731
    out: dict[str, Any] = {"n_rows": len(rows), "n_units_world_x_family": n_units}
    dec10 = [r for r in rows if r["exp1010_verdict"] in DEC]
    bad10 = [r for r in dec10 if bool(r["exp1010_false_decision"])]
    ok10 = [r for r in dec10 if not bool(r["exp1010_false_decision"])]
    dec11 = [r for r in rows if r["x11_verdict"] in DEC]
    bad11 = [r for r in dec11 if bool(r["x11_false_decision"])]
    kept = [r for r in ok10 if r["x11_verdict"] in DEC]
    gone = [r for r in ok10 if r["x11_verdict"] not in DEC]

    k1 = len({unit(r) for r in bad10})
    out["M1_replication_exp1010"] = {
        "units_with_any_false_decision": k1, "of": n_units, "false_decision_rows": len(bad10), "prediction_at_least_one_unit_met": bool(k1 >= 1),
        "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(k1, n_units), 4), "by_verdict": dict(Counter(r["exp1010_verdict"] for r in bad10)),
        "by_family": {f: len({unit(r) for r in bad10 if r["family"] == f}) for f in families}, "by_pitch": dict(Counter(str(r["pitch_um"]) for r in bad10)),
        "by_material": dict(Counter(r["material"] for r in bad10)), "rows_per_failing_unit": sorted(Counter(unit(r) for r in bad10).values())}
    k2 = len({unit(r) for r in bad11})
    out["M2_repaired_arm_on_mixtures"] = {
        "units_with_any_false_decision": k2, "of": n_units, "false_decision_rows": len(bad11), "bar_zero_met": bool(len(bad11) == 0),
        "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(k2, n_units), 4), "by_verdict": dict(Counter(r["x11_verdict"] for r in bad11)), "by_material": dict(Counter(r["material"] for r in bad11)),
        "what_the_repaired_arm_did_with_the_false_decisions_of_exp1010": dict(Counter(r["x11_reason"] if r["x11_verdict"] not in DEC else "KEPT_" + r["x11_verdict"] for r in bad10))}

    by_share: dict[str, Any] = {}
    for f in sorted({_strat(r)[0] for r in rows}, key=float):
        rr = [r for r in rows if _strat(r)[0] == f]
        o = [r for r in ok10 if _strat(r)[0] == f]
        b = [r for r in bad10 if _strat(r)[0] == f]
        k = [r for r in o if r["x11_verdict"] in DEC]
        by_share[f] = {
            "rows_evaluated": len(rr), "exp1010_decisions": len(o) + len(b), "exp1010_correct_decisions": len(o), "exp1010_false_decisions": len(b), "units_with_an_exp1010_false_decision": len({unit(r) for r in b}),
            "kept_by_the_repaired_arm": len(k), "share_kept": None if not o else round(len(k) / len(o), 4), "units_with_a_correct_decision_of_exp1010": len({unit(r) for r in o}), "units_with_one_kept": len({unit(r) for r in k}),
            "repaired_arm_false_decisions": sum(1 for r in bad11 if _strat(r)[0] == f), "removed_by_reason": dict(Counter(r["x11_reason"] for r in o if r["x11_verdict"] not in DEC)),
            "rows_with_the_linear_bound_flag": sum(1 for r in rr if bool(r["lin_bound_active"])),
            "by_true_shift_um": {t: {"exp1010_correct_decisions": sum(1 for r in o if _strat(r)[1] == t), "kept": sum(1 for r in k if _strat(r)[1] == t), "exp1010_false_decisions": sum(1 for r in b if _strat(r)[1] == t)}
                                 for t in sorted({_strat(r)[1] for r in rr}, key=float)}}
    share = None if not ok10 else round(len(kept) / len(ok10), 4)
    sh = {f: by_share[f]["share_kept"] for f in ("0.2", "0.35", "0.5") if f in by_share}
    ordered = None if any(sh.get(f) is None for f in ("0.2", "0.35", "0.5")) else bool(sh["0.2"] > sh["0.35"] > sh["0.5"])
    per_unit = []
    for u in sorted({unit(r) for r in rows}):
        o = [r for r in ok10 if unit(r) == u]
        per_unit.append({"world": u[0], "family": u[1], "exp1010_correct_decisions": len(o), "kept": sum(1 for r in o if r["x11_verdict"] in DEC),
                         "share_kept": None if not o else round(sum(1 for r in o if r["x11_verdict"] in DEC) / len(o), 4),
                         "exp1010_false_decisions": sum(1 for r in bad10 if unit(r) == u), "repaired_arm_false_decisions": sum(1 for r in bad11 if unit(r) == u)})
    out["M3_cost_of_the_repaired_arm"] = {
        "exp1010_correct_decisions": len(ok10), "kept_by_the_repaired_arm": len(kept), "share_kept": share,
        "prediction_a_below_the_dev02_bar_0p90_met": None if share is None else bool(share < RETENTION_BAR_OF_DEV02),
        "prediction_b_between_0p50_and_0p75_met": None if share is None else bool(POINT_PREDICTION[0] <= share <= POINT_PREDICTION[1]),
        "prediction_c_share_falls_with_the_common_share_met": ordered, "share_kept_by_common_share": {f: by_share[f]["share_kept"] for f in by_share},
        "removed_by_reason": dict(Counter(r["x11_reason"] for r in gone)), "per_unit_share_kept": _q([u["share_kept"] for u in per_unit]),
        "units_with_any_correct_decision_of_exp1010": len({unit(r) for r in ok10}), "units_with_any_correct_decision_kept": len({unit(r) for r in kept}),
        "by_family_and_pitch": {f"{fam}|{p}": {"exp1010_correct_decisions": sum(1 for r in ok10 if r["family"] == fam and str(r["pitch_um"]) == p), "kept": sum(1 for r in kept if r["family"] == fam and str(r["pitch_um"]) == p)}
                                for fam in families for p in sorted({str(r["pitch_um"]) for r in rows})}}

    def _anchor(sel: list[dict[str, Any]]) -> dict[str, Any]:
        return {"rows": len(sel), "in_sample_unexplained": _q([_f(r["anchor_unexpl_frac"]) for r in sel]), "in_sample_odd_corr": _q([_f(r["anchor_odd_corr"]) for r in sel]),
                "in_sample_direct_corr": _q([_f(r["anchor_direct_corr"]) for r in sel]), "held_out_unexplained": _q([_f(r["cvq_unexpl_frac"]) for r in sel]),
                "held_out_odd_corr": _q([_f(r["cvq_odd_corr"]) for r in sel]), "held_out_direct_corr": _q([_f(r["cvq_direct_corr"]) for r in sel]),
                "linear_part_frobenius": _q([_f(r["lin_frob"]) for r in sel]), "landmarks_fitted": _q([_f(r["n_final_fitted"]) for r in sel]), "p_operator_null": _q([_f(r["p_out_op_null"]) for r in sel])}

    def _holds(sel: list[dict[str, Any]], shift_col: str) -> dict[str, Any]:
        lin = [float(r["lin_frob"]) for r in sel if r["lin_frob"] is not None]
        vx = [float(r[shift_col]) / float(r["pitch_um"]) for r in sel if r[shift_col] is not None]
        return {"rows": len(sel), "linear_part_frobenius_min_max": None if not lin else [round(min(lin), 4), round(max(lin), 4)], "rows_flagged_linear_bound_active": sum(1 for r in sel if bool(r["lin_bound_active"])),
                "fitted_total_displacement_voxel_pitches_min_max": None if not vx else [round(min(vx), 3), round(max(vx), 3)], **{f"rows_below_gate_{g:g}vx": sum(1 for x in vx if x < g) for g in GATES_VX}}

    hi = [r for r in dec10 if float(_strat(r)[0]) >= 0.65 - 1e-9]
    out["M4_where_the_decisions_sit"] = {
        "by_static_common_share": by_share,
        "exp1010_decisions_at_common_share_0p65_or_more": {"decisions": len(hi), "false": sum(1 for r in hi if bool(r["exp1010_false_decision"])), "units_with_a_decision": len({unit(r) for r in hi}),
                                                            "units_with_a_false_decision": len({unit(r) for r in hi if bool(r["exp1010_false_decision"])})},
        "holds_read_against_the_false_decisions_of_exp1010": _holds(bad10, "anchor_median_total_shift_um"), "holds_read_against_the_false_decisions_of_the_repaired_arm": _holds(bad11, "cvq_median_total_shift_um"),
        "anchor_statistics": {"false_decisions_of_exp1010": _anchor(bad10), "correct_decisions_kept_by_the_repaired_arm": _anchor(kept), "correct_decisions_removed_by_the_repaired_arm": _anchor(gone)},
        "linear_bound_flag": {"rows_flagged": sum(1 for r in rows if bool(r["lin_bound_active"])), "of_rows": len(rows), "flagged_rows_that_were_correct_decisions_of_exp1010": sum(1 for r in ok10 if bool(r["lin_bound_active"])),
                              "flagged_rows_that_were_false_decisions_of_exp1010": sum(1 for r in bad10 if bool(r["lin_bound_active"]))}}
    out["per_unit"] = per_unit
    out["exceptions"] = {"frozen_evaluator_raised_rows": sum(1 for r in rows if r["evaluator_exception"] not in (None, "")), "rows_with_a_fold_fit_exception": sum(1 for r in rows if int(r["fold_fit_exceptions_n"] or 0) > 0)}
    keep = ("world", "family", "pitch_um", "material", "truth_class", "offset_label", "direction", "true_error_um", "exp1010_verdict", "x11_verdict", "x11_reason", "error_estimate_um", "anchor_unexpl_frac", "anchor_odd_corr",
            "anchor_direct_corr", "anchor_median_total_shift_um", "cvq_pass", "cvq_unexpl_frac", "cvq_odd_corr", "cvq_direct_corr", "lin_frob", "lin_bound_active", "n_final_fitted", "p_out_op_null")
    out["false_decision_rows_of_exp1010"] = [{k: r[k] for k in keep} for r in bad10][:80]
    out["false_decision_rows_of_the_repaired_arm"] = [{k: r[k] for k in keep} for r in bad11][:80]
    return out


def write_freeze() -> int:
    G.assert_governed_runtime()
    p = HERE / FREEZE_NAME
    existing = sorted(x.name for x in HERE.glob("dev13_mixture_*_rows.csv"))
    if existing or p.exists():
        print("refusing to write a freeze: a freeze or an output already exists:", existing, p.exists())
        return 2
    st_path = HERE / "dev13_selftest_mixture_pinned_summary.json"
    st_seen = None
    if st_path.exists():  # the code-path check that was run, and looked at, before this freeze: record exactly what it showed
        sj = json.loads(st_path.read_text(encoding="utf-8"))
        st_seen = {"file": st_path.name, "sha256": G.sha256_file(st_path), "seed_policy": sj["seed_policy"], "n_rows": sj["n_rows"], "units": sj["n_units_world_x_family"],
                   "M1": {k: sj["M1_replication_exp1010"][k] for k in ("units_with_any_false_decision", "false_decision_rows")}, "M2": {k: sj["M2_repaired_arm_on_mixtures"][k] for k in ("units_with_any_false_decision", "false_decision_rows")},
                   "M3": {k: sj["M3_cost_of_the_repaired_arm"][k] for k in ("exp1010_correct_decisions", "kept_by_the_repaired_arm", "share_kept", "share_kept_by_common_share")}}
    n = 2 * N_WORLDS
    body = {
        "what": "design freeze for the fresh-entropy confirmation of the mixture results (dev13), written BEFORE namespace 10696111 was drawn",
        "utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen": "this script and the six library modules it calls, byte for byte (digests below); the materials, the proposals, the families, the scoring rule and the endpoints as written in this script's docstring",
        "endpoints": {
            "M1_replication_prediction": f"units (both families, {n}) with any false decision by exp1010; prediction: at least one; zero is reported as not replicated",
            "M2_repaired_arm_bar": f"units (both families, {n}) with any false decision by exp1011_shadow; bar for calling the arm safe on this material: zero",
            "M3_cost_predictions": "share of the correct decisions of exp1010 kept by exp1011_shadow, pooled: (a) below 0.90, (b) between 0.50 and 0.75, (c) falling with the common share, 0.2 above 0.35 above 0.5",
            "M4_where_they_sit_no_bar": "decisions and false decisions by common share and true shift; share of exp1010 decisions at a common share of 0.65 or more that are false; linear part, flag, fitted displacement and anchor statistics on the false decisions; no threshold is chosen",
        },
        "expectation_stated_in_advance": (
            "on the real verifier the first-round design gave 1 of 12 units with a false decision by exp1010 (3 rows, all at a true shift of 40 um beside a common share of 0.65, fit on the linear bound). "
            f"With a true per-unit rate of 1/12 at least one of {n} units fails with probability {round(1 - (11 / 12) ** n, 2)}; with 0.03, {round(1 - 0.97 ** n, 2)}; with 0.01, {round(1 - 0.99 ** n, 2)}. "
            "The replay of the 12 units showed the repaired arm removing the 3 through the linear-bound flag and making no false decision, so I expect M2 to be met; "
            "it kept 218 of 350 correct decisions (0.623; per unit 0.05 to 1.0), which is where predictions (a), (b) and (c) of M3 come from."),
        "size_note": f"{N_WORLDS} worlds x 2 families = {n} units of 120 rows is what two spare cores allow beside the pinned rerun, not a power calculation; zero events in {n} units would bound the per-unit rate at {round(100 * G.clopper_pearson_upper(0, n), 1)} % (one-sided 95 %)",
        "seen_before_freeze": [
            "pinned rerun of first-round Block M (namespace 10696008, real verifier): exp1010 178 SUPPORT, 175 CONTRADICT, 1,087 ABSTAIN; 3 false decisions in 1 of 12 units (world 3, band-pass, 9.362 um; true 40 um, common share 0.65; SUPPORT at proposals 0 and +10, CONTRADICT at +50); the M2-veto arm made the same three",
            "replay of all 12 Block M units with exp1011_shadow and its pooled tabulation: 0 false decisions; 218 of 350 correct decisions kept (0.623); by common share 0.2 / 0.35 / 0.5 / 0.65: 147 of 182, 64 of 118, 7 of 42, 0 of 8; removed 122 by the held-out anchor and 10 by the linear-bound flag; the flag fired on 138 of 1,440 rows",
            "the stand-in run of Block M (Note 006): 121 SUPPORT, 119 CONTRADICT, no false decision in 12 units",
            "pinned results of the other batteries run so far, none of which contains this material: Blocks S, T, R, the amplification battery, the affine proposals, the lattice-phase probes, the first-round context verifier, dev02, dev05, the estimator part of dev03, dev10, dev11 and dev12",
        ],
        "selftest_seen_before_freeze": st_seen,
        "selftest_note": (f"one world, one family, on the self-test namespace 10696105 at source id {SELFTEST_WORLD}, run once to check the code path; its counts are copied above; it is not evidence and it is not one of the {n} units. "
                          "The endpoints and the three predictions of M3 were written before the self-test ran and were left as written after it was seen, although in that one unit the share kept lay above the range of prediction (b) "
                          "and the shares at 0.2 and 0.35 were tied; this sentence is the only text added to the script after the self-test"),
        "not_seen_before_freeze": "any world of namespace 10696111",
        "world_primitives": "the untouched Co-Scientist verifier only (the script refuses the stand-in)",
        "seed_policy": {"root": 1069600, "namespace": NS13_MIXTURE, "source_id": f"world 0..{N_WORLDS - 1}", "cell_id": "texture-family index", "reserved_validation_roots_spent": False},
        "run": f"dev13_mixture_confirmation.py --worlds {N_WORLDS} --workers 2: {n} units, 120 rows per unit",
        "sha256": _digests(),
    }
    sha = G.write_json(p, body)
    print(FREEZE_NAME, "written", body["utc"], "sha256", sha)
    return 0


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-freeze", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="one-world code-path check on the self-test namespace; not evidence")
    ap.add_argument("--worlds", type=int, default=N_WORLDS)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.write_freeze:
        return write_freeze()

    import gaal11_flat_lib as F
    import gaal11_shadow_repairs as X

    assert not bool(F.PROV.get("is_standin", True)), "this battery is defined on the real verifier only"
    fams = list(a.families) if a.families else list(F.L.FAMILIES)
    if a.selftest:
        ns, stem, worlds = C.NS11_SELFTEST, "dev13_selftest_mixture", [SELFTEST_WORLD]
        freeze_check = None
    else:
        ns, stem, worlds = NS13_MIXTURE, "dev13_mixture", list(range(a.worlds))
        fz_path = HERE / FREEZE_NAME
        assert fz_path.exists(), "write the design freeze first (--write-freeze)"
        fz = json.loads(fz_path.read_text(encoding="utf-8"))
        cur = _digests()
        changed = [n for n in cur if cur[n] != fz["sha256"].get(n)]
        assert not changed, f"a frozen module changed after the freeze: {changed}"
        assert a.worlds == N_WORLDS and fams == list(F.L.FAMILIES), f"the frozen design is {N_WORLDS} worlds x both families"
        freeze_check = {"freeze_file": FREEZE_NAME, "freeze_utc": fz["utc"], "freeze_sha256": G.sha256_file(fz_path), "frozen_modules_unchanged": True}
    label = C.primitives_label(F.PROV)
    csv_path = HERE / f"{stem}_{label}_rows.csv"
    js_path = HERE / f"{stem}_{label}_summary.json"
    if not a.selftest:
        assert not csv_path.exists(), "the confirmation rows already exist; this battery is run once"
    tasks = [(ns, w, fam, F.L.FROZEN_N_NULL_10_10) for w in worlds for fam in fams]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_worker, t): t for t in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                rows.extend(fu.result())
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} done {futs[fu][1:3]}", flush=True)
            except Exception as exc:  # noqa: BLE001  (keep every other unit; the run is reported as incomplete)
                failed.append({"unit": [str(x) for x in futs[fu][1:3]], "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} FAILED {futs[fu][1:3]} {type(exc).__name__}: {str(exc)[:200]}", flush=True)
    rows.sort(key=lambda r: (r["world"], r["family"], r["material"], r["offset_label"], r["direction"]))
    csv_sha = F.write_rows_csv(csv_path, rows)
    summary = {
        "script": "dev13_mixture_confirmation", "runtime": rt, "world_primitives": F.PROV, "spec": X.SPEC,
        "seed_policy": {"root": C.AUDIT_ROOT, "namespace": ns, "source_ids": [worlds[0], worlds[-1]], "selftest": bool(a.selftest), "reserved_validation_roots_spent": False,
                        "how_the_namespace_is_set": "the frozen builder's module-level namespace name is rebound in the worker process; the worker asserts the entropy tuple"},
        "design_freeze": freeze_check, "elapsed_s": sw.s(), "units_failed_to_run": failed, "rows_csv": csv_path.name, "rows_csv_sha256": csv_sha,
        "scoring_rule": "the committed rule: a decision is false when its sign disagrees with the true residual at 25 um",
        "paired_summary_frozen_function": F.summarise(rows, len(tasks)),
        **summarise(rows, len(tasks), fams),
    }
    sha = G.write_json(js_path, summary)
    for k in ("n_rows", "n_units_world_x_family", "elapsed_s", "M1_replication_exp1010", "M2_repaired_arm_on_mixtures", "M3_cost_of_the_repaired_arm", "exceptions"):
        print(k, summary[k])
    m4 = summary["M4_where_the_decisions_sit"]
    for f, v in m4["by_static_common_share"].items():
        print("  static common", f, {k: v[k] for k in v if k != "by_true_shift_um"}, v["by_true_shift_um"])
    for k in ("exp1010_decisions_at_common_share_0p65_or_more", "holds_read_against_the_false_decisions_of_exp1010", "holds_read_against_the_false_decisions_of_the_repaired_arm", "linear_bound_flag"):
        print(" ", k, m4[k])
    print("units_failed_to_run", failed)
    print(js_path.name, "sha256", sha)
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
