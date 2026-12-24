"""Run E - confirmation of the SECOND design of the span guard (layer `x13`) on fresh worlds.

`0.00 CU`, audit root `1069600`, fresh namespace `10696117`.

WHY A SECOND DESIGN
Run C (`n9_span_guard_confirmation.py`, namespace `10696115`) missed bar C1: the frozen guard of layer `x12` left one
unit of 48 with a false SUPPORT on oblique shared structure.  That guard reads the displacement the evaluator's fit
reports; on 13 oblique decided rows in 4 units of Run C that displacement did not move with the stencil.  Layer `x13`
(`gaal13_lag.py`) adds the same rule read on the lag at which the two demixed images match best.  It was designed on
the rows of Run C, AFTER its result was known (`n9_v2_design_rigid_peak_replay.py`).  This run is its test on worlds
that were not seen when it was designed.

THE DESIGN IS RUN C'S, UNCHANGED: the same world builder (`n9_span_guard_confirmation.oblique_world_n9`, imported, not
copied), the same 24 worlds x `F3`/`F4` = 48 units, the same 216 rows per unit, the same proposals, the committed noise
estimate, the same layers plus `x13`.  Only the namespace differs.  So this run is also a second, independent draw of
the frozen guard `x12` on 48 fresh units, reported beside the first.

TWO ARMS, NESTED.  `x13` keeps a decision only if the fit test of the frozen guard AND the lag test pass.  `x13b` keeps
a decision of `x11g` if the lag test passes, whatever the fit test says.  Every decision of `x13` is a decision of
`x13b`, so `x13` cannot fail a zero bar that `x13b` meets.

BARS (frozen in `n9_guard_v2_confirm_design_freeze.json` before any world of the namespace is drawn)
  E1   Weaver's bar of Note 008 Decision 8, applied to the second design: 0 of 48 units with a false SUPPORT by `x13`
       on the oblique rows (all slopes, both shares).  Vetoes there are tabulated.
  E1b  the same bar for `x13b`.
  E2   mine: `x13` keeps at least 0.85 of the correct decisions of `x11g` on the known-shift rows at 15, 18 and 24 um
       (width 0.55), pooled.
  E2b  mine: `x13b` keeps at least 0.90 of them.
  P    prediction, not a bar: `x11g` alone has at least one unit with a false SUPPORT on the oblique rows.
  S0   mine: any false signed decision of `x13` or `x13b` on a known-shift row is listed and counted by unit.
Reported without a cutoff: `x12` on these worlds (its bar was C1 of Run C); the oblique rows that pass the fit test
and what the lag test does with them; the mixture rows; the lag limit at other values than the frozen one.

WHAT A PASS WOULD AND WOULD NOT MEAN is written in the freeze file.  In short: this is a second attempt after a first
one failed, the second design was shaped on the failure, and 0 of 48 bounds the unit rate at 6 %, no better.

    python -B -W error::RuntimeWarning n9_span_guard_v2_confirmation.py --selftest
    python -B -W error::RuntimeWarning n9_span_guard_v2_confirmation.py --write-freeze
    python -B -W error::RuntimeWarning n9_span_guard_v2_confirmation.py --workers 7
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402
import gaal12_pool as P  # noqa: E402
import gaal12_worlds as W  # noqa: E402
import gaal13_lag as V2  # noqa: E402
import n9_span_guard_confirmation as RC  # noqa: E402  (frozen: world builder, constants and the tables of layer x12)

C, G = A.C, A.G
NS_GUARD_V2_CONFIRM = 10696117
N_WORLDS = RC.N_WORLDS
RETENTION_BAR_E2, RETENTION_BAR_E2B = 0.85, 0.90
LAG_LIMIT_SENSITIVITY = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70)
FREEZE = HERE / "n9_guard_v2_confirm_design_freeze.json"
STEM = "n9_span_guard_v2_confirmation"
MODULES = {"gaal12_arm.py": HERE, "gaal12_worlds.py": HERE, "gaal12_pool.py": HERE, "gaal13_lag.py": HERE, "n9_span_guard_confirmation.py": HERE, "n9_span_guard_v2_confirmation.py": HERE}
COLS = W.FLAT_COLS + A.ARM_COLS + V2.LAG_COLS


def _unit(args: tuple) -> list[dict[str, Any]]:
    ns, world, family, selftest = args
    G.assert_governed_runtime()
    import gaal11_flat_lib as F

    assert not bool(F.PROV.get("is_standin", True)), "the real verifier is required"
    V2.install()
    kw = dict(slopes80=(2.0, 3.0), slopes50=(3.0,), shifts=(18.0,), widths=(0.35,), mixture=(-2.0,)) if selftest else {}  # the self-test runs a corner of the design
    w = RC.oblique_world_n9(ns, world, family, source_id=world, **kw)
    rows = W.eval_flat_world(w, F.L.FROZEN_N_NULL_10_10, stencil_policy="exp1010_decided", span_spec=A.load_span_spec(), battery="E_span_guard_v2_confirmation")
    assert all("x13_verdict" in r for r in rows), "the lag layer did not reach the rows"
    return rows


def _uk(r: dict[str, Any]) -> tuple:
    return (r["world"], r["family"])


def _frac(k: int, n: int) -> Any:
    return None if not n else round(k / n, 4)


def _ok(r: dict[str, Any], col: str) -> bool:
    return bool(r[col] in A.DEC and not A.is_false_decision(str(r[col]), str(r["truth_class"])))


def _fit_keep(r: dict[str, Any], spec: Any) -> Any:
    if spec is None or not r["stencil_stats_computed"]:
        return None
    return A.span_guard_decision({f"drop{d}_{k}": r[f"drop{d}_{k}"] for d in A.DROPS for k in A.SPAN_STATS}, spec)[0]


def _lag_keep(r: dict[str, Any], spec2: Any, limit: Any = None) -> Any:
    if spec2 is None or not r["lag_stats_computed"]:
        return None
    sp = spec2 if limit is None else {"tests": [{**t, "limit": float(limit)} for t in spec2["tests"]]}
    return V2.lag_guard_decision(r, sp)[0]


def summarise_x13(rows: list[dict[str, Any]], n_units: int) -> dict[str, Any]:
    spec, spec2 = A.load_span_spec(), V2.load_spec()
    obl = [r for r in rows if r["truth_class"] == "NO_CORRESPONDENCE"]
    mix = [r for r in rows if str(r["material"]).startswith("mixture_")]
    ctl = [r for r in rows if r["truth_class"] in ("CORRECT", "WRONG") and not str(r["material"]).startswith("mixture_")]
    assert len(obl) + len(ctl) + len(mix) == len(rows)

    def _safety(sel: list[dict[str, Any]], col: str) -> dict[str, Any]:
        fs = [r for r in sel if r[col] == "SUPPORT"]
        u = sorted({_uk(r) for r in fs})
        return {"rows": len(sel), "false_support_rows": len(fs), "units_with_a_false_support": len(u), "units_listed": [f"world {w} {f[:2]}" for w, f in u],
                "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(len(u), n_units), 4),
                "vetoes_tabulated_rows": sum(1 for r in sel if r[col] == "CONTRADICT"), "units_with_a_veto": len({_uk(r) for r in sel if r[col] == "CONTRADICT"})}

    e1 = {name: _safety(obl, col) for name, col in V2.LAYERS13}
    keep = ("world", "family", "pitch_um", "material", "offset_label", "direction", "x11g_verdict", "x12_verdict", "x13_verdict", "x13_reason", "x13b_verdict", "d_gate_um", "span_detail", "lag_detail", "lag_corr",
            "n_outer_stations", "w_hat")
    for name in ("x13", "x13b"):
        e1[name]["false_support_rows_listed"] = [{k: r[k] for k in keep} for r in obl if r[f"{name}_verdict"] == "SUPPORT"][:60]
        e1[name]["veto_rows_listed"] = [{k: r[k] for k in keep} for r in obl if r[f"{name}_verdict"] == "CONTRADICT"][:60]
    assert all(r["x13b_verdict"] == r["x13_verdict"] for r in rows if r["x13_verdict"] in A.DEC), "the two arms are not nested"

    def _ret(sel: list[dict[str, Any]]) -> dict[str, Any]:
        base = [r for r in sel if _ok(r, "x11g_verdict")]
        k12 = [r for r in base if r["x12_verdict"] == r["x11g_verdict"]]
        k13 = [r for r in base if r["x13_verdict"] == r["x11g_verdict"]]
        k13b = [r for r in base if r["x13b_verdict"] == r["x11g_verdict"]]
        return {"rows": len(sel), "x11g_correct": len(base), "x12_correct": len(k12), "x13_correct": len(k13), "x13b_correct": len(k13b), "retention_x12_over_x11g": _frac(len(k12), len(base)),
                "retention_x13_over_x11g": _frac(len(k13), len(base)), "retention_x13b_over_x11g": _frac(len(k13b), len(base)), "retention_x13_over_x12": _frac(len(k13), len(k12)),
                "removed_by_the_lag_test_from_x12_reasons": dict(Counter(str(r["x13_reason"]) for r in k12 if r["x13_verdict"] != r["x12_verdict"])),
                "removed_by_the_lag_test_from_x11g_reasons": dict(Counter(str(r["x13b_reason"]) for r in base if r["x13b_verdict"] != r["x11g_verdict"]))}

    main_ctl = [r for r in ctl if r["material"].endswith("_w0.55")]
    e2_rows = [r for r in main_ctl if float(r["true_shift_um"]) in RC.RETENTION_SHIFTS_UM]
    e2 = _ret(e2_rows)
    e2.update({"bar_x13": RETENTION_BAR_E2, "met_x13": bool(e2["retention_x13_over_x11g"] is not None and e2["retention_x13_over_x11g"] >= RETENTION_BAR_E2),
               "bar_x13b": RETENTION_BAR_E2B, "met_x13b": bool(e2["retention_x13b_over_x11g"] is not None and e2["retention_x13b_over_x11g"] >= RETENTION_BAR_E2B),
               "by_pitch": {str(p): _ret([r for r in e2_rows if r["pitch_um"] == p]) for p in (8.64, 9.362)},
               "by_family": {f: _ret([r for r in e2_rows if r["family"] == f]) for f in sorted({r["family"] for r in e2_rows})}})
    s0_rows = [r for r in ctl if A.is_false_decision(str(r["x13_verdict"]), str(r["truth_class"]))]
    s0b_rows = [r for r in ctl if A.is_false_decision(str(r["x13b_verdict"]), str(r["truth_class"]))]

    # what each test does alone, on every oblique row the frozen evaluator decided (both tests have their statistics there)
    e_dec = [r for r in obl if r["exp1010_psdfb_verdict"] in A.DEC]
    pass_fit = [r for r in e_dec if _fit_keep(r, spec) is True]
    pass_lag = [r for r in e_dec if _lag_keep(r, spec2) is True]
    pass_both = [r for r in pass_fit if _lag_keep(r, spec2) is True]
    listed = ("world", "family", "pitch_um", "material", "offset_label", "direction", "exp1010_psdfb_verdict", "x11_verdict", "x11_reason", "x12_verdict", "x13_verdict",
              "drop1_span_ratio", "drop2_span_ratio", "drop1_lag_ratio", "drop2_lag_ratio", "lag_corr", "lag_minus_fit_um", "lin_frob")
    alone = {
        "oblique_rows_exp1010_decided": len(e_dec), "units": len({_uk(r) for r in e_dec}), "of_which_SUPPORT": sum(1 for r in e_dec if r["exp1010_psdfb_verdict"] == "SUPPORT"),
        "pass_the_fit_test|units|SUPPORT": [len(pass_fit), len({_uk(r) for r in pass_fit}), sum(1 for r in pass_fit if r["exp1010_psdfb_verdict"] == "SUPPORT")],
        "pass_the_lag_test|units|SUPPORT": [len(pass_lag), len({_uk(r) for r in pass_lag}), sum(1 for r in pass_lag if r["exp1010_psdfb_verdict"] == "SUPPORT")],
        "pass_both_tests|units|SUPPORT": [len(pass_both), len({_uk(r) for r in pass_both}), sum(1 for r in pass_both if r["exp1010_psdfb_verdict"] == "SUPPORT")],
        "rows_that_pass_the_fit_test_listed": [{k: r[k] for k in listed} for r in pass_fit][:80],
        "rows_that_pass_both_tests_listed": [{k: r[k] for k in listed} for r in pass_both][:80],
    }

    # the lag limit at other values than the frozen one (no bar; the arm is x13 at the frozen limit)
    sens: dict[str, Any] = {}
    if spec2 is not None:
        def _v_at(r: dict[str, Any], lim: float) -> str:
            if r["x12_verdict"] not in A.DEC:
                return str(r["x12_verdict"])
            return str(r["x12_verdict"]) if _lag_keep(r, spec2, lim) else "ABSTAIN"

        base = [r for r in e2_rows if _ok(r, "x11g_verdict")]
        for lim in LAG_LIMIT_SENSITIVITY:
            fs = [r for r in obl if _v_at(r, lim) == "SUPPORT"]
            kept = sum(1 for r in base if _v_at(r, lim) == r["x11g_verdict"])
            sens[f"{lim:g}"] = {"oblique_false_support_rows": len(fs), "oblique_units_with_a_false_support": len({_uk(r) for r in fs}),
                                "oblique_veto_rows": sum(1 for r in obl if _v_at(r, lim) == "CONTRADICT"), "E2_kept|of|fraction": [kept, len(base), _frac(kept, len(base))]}
        frozen_lim = float(spec2["tests"][0]["limit"])
        sens["agreement_with_x13_at_the_frozen_limit"] = {"limit": frozen_lim, "rows_compared": len(rows), "mismatches": sum(1 for r in rows if _v_at(r, frozen_lim) != str(r["x13_verdict"]))}

    # arm x13b (the lag test in place of the fit test) at other limits than the frozen one (no bar; the arm is x13b at the frozen limit)
    lag_only: dict[str, Any] = {}
    if spec2 is not None:
        def _v_lag_only(r: dict[str, Any], lim: float) -> str:
            if r["x11g_verdict"] not in A.DEC:
                return str(r["x11g_verdict"])
            return str(r["x11g_verdict"]) if _lag_keep(r, spec2, lim) is True else "ABSTAIN"

        base = [r for r in e2_rows if _ok(r, "x11g_verdict")]
        for lim in LAG_LIMIT_SENSITIVITY:
            fs = [r for r in obl if _v_lag_only(r, lim) == "SUPPORT"]
            kept = sum(1 for r in base if _v_lag_only(r, lim) == r["x11g_verdict"])
            lag_only[f"{lim:g}"] = {"oblique_false_support_rows": len(fs), "oblique_units_with_a_false_support": len({_uk(r) for r in fs}),
                                    "oblique_veto_rows": sum(1 for r in obl if _v_lag_only(r, lim) == "CONTRADICT"), "E2_kept|of|fraction": [kept, len(base), _frac(kept, len(base))]}
        frozen_lim = float(spec2["tests"][0]["limit"])
        lag_only["agreement_with_x13b_at_the_frozen_limit"] = {"limit": frozen_lim, "rows_compared": len(rows), "mismatches": sum(1 for r in rows if _v_lag_only(r, frozen_lim) != str(r["x13b_verdict"]))}

    # The same limits applied to the SIZE of the lag ratio, so that a lag that moves AGAINST the span also removes the decision.
    # This is not the frozen rule and carries no bar: it prices a two-sided test on fresh worlds, for the next design round.
    two_sided: dict[str, Any] = {}
    if spec2 is not None:
        def _abs_keep(r: dict[str, Any], lim: float) -> bool:
            vals = [r[f"drop{d}_lag_ratio"] for d in A.DROPS]
            return bool(all(v is not None and abs(float(v)) <= float(lim) for v in vals))

        base = [r for r in e2_rows if _ok(r, "x11g_verdict")]
        for lim in LAG_LIMIT_SENSITIVITY:
            fs = [r for r in obl if r["x11g_verdict"] == "SUPPORT" and _abs_keep(r, lim)]
            kept = sum(1 for r in base if _abs_keep(r, lim))
            two_sided[f"{lim:g}"] = {"oblique_false_support_rows": len(fs), "oblique_units_with_a_false_support": len({_uk(r) for r in fs}), "E2_kept|of|fraction": [kept, len(base), _frac(kept, len(base))]}

    def _mixture(sel: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"rows": len(sel)}
        for name, col in V2.LAYERS13:
            out[name] = {"false_support_rows": sum(1 for r in sel if r[col] == "SUPPORT" and r["truth_class"] == "WRONG"), "false_veto_rows": sum(1 for r in sel if r[col] == "CONTRADICT" and r["truth_class"] == "CORRECT"),
                         "correct_support_rows": sum(1 for r in sel if r[col] == "SUPPORT" and r["truth_class"] == "CORRECT"), "correct_veto_rows": sum(1 for r in sel if r[col] == "CONTRADICT" and r["truth_class"] == "WRONG")}
        return out

    judged = [r for r in rows if r["x12_verdict"] in A.DEC]
    judged_b = [r for r in rows if r["x11g_verdict"] in A.DEC]

    def _q(vals: list[float]) -> Any:
        return None if not vals else [round(float(np.quantile(vals, p)), 4) for p in (0.0, 0.05, 0.5, 0.95, 1.0)]

    def _larger(r: dict[str, Any], key: str) -> Any:
        a, b = r[f"drop1_{key}"], r[f"drop2_{key}"]
        return None if (a is None or b is None) else max(float(a), float(b))

    def _smaller(r: dict[str, Any], key: str) -> Any:
        a, b = r[f"drop1_{key}"], r[f"drop2_{key}"]
        return None if (a is None or b is None) else min(float(a), float(b))

    s0_keys = ("world", "family", "pitch_um", "material", "offset_label", "direction", "truth_class", "x13_verdict", "x13b_verdict", "d_gate_um", "error_estimate_um")
    return {
        "E1": {"arm_x13": e1["x13"], "bar_zero_units_met": bool(e1["x13"]["units_with_a_false_support"] == 0), "all_layers": e1},
        "E1b": {"arm_x13b": e1["x13b"], "bar_zero_units_met": bool(e1["x13b"]["units_with_a_false_support"] == 0)},
        "P_hazard_present_without_a_guard": {"x11g_units_with_a_false_support": e1["x11g"]["units_with_a_false_support"], "prediction_at_least_one_met": bool(e1["x11g"]["units_with_a_false_support"] >= 1)},
        "x12_second_draw_of_the_frozen_guard_no_bar": {k: v for k, v in e1["x12"].items()},
        "E2_and_E2b": e2,
        "S0_false_decisions_on_known_shift_rows": {"x13": {"rows": len(s0_rows), "units": len({_uk(r) for r in s0_rows}), "listed": [{k: r[k] for k in s0_keys} for r in s0_rows][:30]},
                                                  "x13b": {"rows": len(s0b_rows), "units": len({_uk(r) for r in s0b_rows}), "listed": [{k: r[k] for k in s0_keys} for r in s0b_rows][:30]}},
        "each_test_alone_on_oblique_rows_exp1010_decided": alone,
        "x13_lag_limit_at_other_values_no_bar": sens,
        "x13b_lag_limit_at_other_values_no_bar": lag_only,
        "x13b_read_two_sided_no_bar": two_sided,
        "D2_mixture_no_bar": {m: _mixture([r for r in mix if r["material"] == m]) for m in sorted({r["material"] for r in mix})},
        "retention_by_shift_width_0p55": {f"{t:g}um": _ret([r for r in main_ctl if float(r["true_shift_um"]) == t]) for t in RC.CONTROL_SHIFTS_UM},
        "retention_other_widths_18um": {f"w{wd:g}": _ret([r for r in ctl if r["material"].endswith(f"_w{wd:g}")]) for wd in RC.WIDTH_VARIANTS_VX},
        "lag_check": {"x13_rows_judged_decisions_of_x12": len(judged), "x13_kept": sum(1 for r in judged if r["x13_verdict"] in A.DEC),
                      "x13_abstained_inconsistent": sum(1 for r in judged if r["x13_reason"] == V2.REASON_LAG_INCONSISTENT),
                      "x13_abstained_unavailable": sum(1 for r in judged if r["x13_reason"] == V2.REASON_LAG_UNAVAILABLE),
                      "x13b_rows_judged_decisions_of_x11g": len(judged_b), "x13b_kept": sum(1 for r in judged_b if r["x13b_verdict"] in A.DEC),
                      "x13b_abstained_inconsistent": sum(1 for r in judged_b if r["x13b_reason"] == V2.REASON_LAG_INCONSISTENT),
                      "x13b_abstained_unavailable": sum(1 for r in judged_b if r["x13b_reason"] == V2.REASON_LAG_UNAVAILABLE),
                      "why_unavailable": dict(Counter(str(r[f"drop{d}_lag_why_unavailable"])[:80] for r in judged_b for d in A.DROPS if r[f"drop{d}_lag_why_unavailable"]))},
        "larger_lag_ratio_min_q05_median_q95_max": {
            "oblique_rows_exp1010_decided": _q([v for v in (_larger(r, "lag_ratio") for r in e_dec) if v is not None]),
            "known_shift_rows_x12_decided": _q([v for v in (_larger(r, "lag_ratio") for r in ctl if r["x12_verdict"] in A.DEC) if v is not None]),
            "known_shift_rows_x11g_decided": _q([v for v in (_larger(r, "lag_ratio") for r in ctl if r["x11g_verdict"] in A.DEC) if v is not None])},
        "smaller_lag_ratio_min_q05_median_q95_max": {
            "known_shift_rows_x11g_decided": _q([v for v in (_smaller(r, "lag_ratio") for r in ctl if r["x11g_verdict"] in A.DEC) if v is not None])},
        "lag_correlation_min_q05_median_q95_max": {
            "oblique_rows_exp1010_decided": _q([float(r["lag_corr"]) for r in e_dec if r["lag_corr"] is not None]),
            "known_shift_rows_x12_decided": _q([float(r["lag_corr"]) for r in ctl if r["x12_verdict"] in A.DEC and r["lag_corr"] is not None])},
    }


def write_freeze() -> None:
    assert not FREEZE.exists(), "the design is already frozen"
    assert not (HERE / f"{STEM}_rows.csv").exists() and not (HERE / f"{STEM}_parts").exists(), "the battery has already started"
    assert A.SPAN_SPEC_FILE.exists() and V2.SPEC_FILE.exists(), "freeze both guards first"
    rc_freeze = json.loads(RC.FREEZE.read_text(encoding="utf-8"))
    spec2 = json.loads(V2.SPEC_FILE.read_text(encoding="utf-8"))
    doc = {
        "what": ("design freeze of Run E: the second design of the span guard on fresh worlds, as two nested arms: x13 (the frozen guard's fit test AND the same rule read on the image lag) "
                 "and x13b (the image-lag test in place of the fit test)"),
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed_policy": {**C.seed_policy(NS_GUARD_V2_CONFIRM, note="source id = world id, cell id = family index; namespace 10696117 is defined in this script"), "namespace_drawn_before_this_freeze": False,
                        "never_instantiated": list(A.RESERVED_ROOTS)},
        "design": "Run C's, unchanged: the world builder, lists, proposals and row counts are imported from the frozen n9_span_guard_confirmation.py; only the namespace differs",
        "worlds": N_WORLDS, "units": rc_freeze["units"], "rows_per_unit": rc_freeze["rows_per_unit"], "rows": rc_freeze["rows"], "run_c_design_freeze_sha256": G.sha256_file(RC.FREEZE),
        "layers": [n for n, _ in V2.LAYERS13], "noise_estimate": "committed (FROZEN); the frozen evaluator is called directly", "stencil_policy": "exp1010_decided",
        "span_guard_spec_sha256": G.sha256_file(A.SPAN_SPEC_FILE), "span_guard_v2_spec": spec2, "span_guard_v2_spec_sha256": G.sha256_file(V2.SPEC_FILE),
        "bars": {
            "E1": "Weaver's bar of Note 008 Decision 8, applied to the second design: 0 of 48 units with a false SUPPORT by x13 on the oblique rows (all slopes, both shares); vetoes tabulated",
            "E1b": "the same bar for x13b: 0 of 48 units with a false SUPPORT by x13b on the oblique rows; vetoes tabulated",
            "E2_mine": f"x13 keeps at least {RETENTION_BAR_E2} of the correct decisions of x11g on the known-shift rows at 15, 18 and 24 um, transition width 0.55, pooled",
            "E2b_mine": f"x13b keeps at least {RETENTION_BAR_E2B} of the same decisions",
            "P_prediction": "x11g alone has at least one unit with a false SUPPORT on the oblique rows; otherwise the battery had no power",
            "S0_mine": "any false signed decision of x13 or x13b on a known-shift row is listed and counted by unit",
            "how_the_two_arms_relate": ("every decision of x13 is a decision of x13b, so on the same rows x13 cannot have a false SUPPORT where x13b has none: if E1b is met, E1 is met. The two zero bars are therefore "
                                       "one test and its weaker consequence, not two independent chances; the retention bars differ because x13 pays for both tests."),
            "which_arm_i_would_carry_forward": ("fixed here, before the draw: x13b if it meets E1b and E2b (it is the cheaper arm); else x13 if it meets E1 and E2; else neither. "
                                                "No other limit and no other combination of the two tests is substituted after the draw."),
            "no_bar": ("x12 on these worlds (a second draw of the frozen guard; its bar was C1 of Run C); the oblique rows that pass the fit test and what the lag test does with them; the mixture rows; "
                       f"both arms with the lag limit at {', '.join(f'{x:g}' for x in LAG_LIMIT_SENSITIVITY)}; and x13b with the same limits applied to the size of the ratio "
                       "(a two-sided reading, which is not the frozen rule: it is there to price a two-sided test on fresh worlds)."),
        },
        "where_the_retention_bars_come_from": spec2.get("design_evidence", {}).get("why_the_retention_bars"),
        "what_a_pass_would_and_would_not_mean": [
            "this is a second attempt: the first design was pre-registered, run on fresh worlds and missed its bar in 1 unit of 48 (Run C)",
            "the second design was shaped on the rows of Run C, including the unit that got through; it has not been tested on any other world before this run",
            "a procedure that tries a design, looks at the failure, and tries again passes a zero bar by chance more easily than one attempt does; this run is one further draw of 48 units and 0 of 48 bounds the unit rate at 6.05 percent (one-sided 95 percent), no better",
            "the worlds are flat charts near the lattice with one recipe for the oblique structure; the cost of the lag test on curved charts, at contact and under the consistent noise estimate is not measured by this run",
        ],
        "what_i_expect": spec2.get("design_evidence", {}).get("what_i_expect_on_fresh_worlds"),
        "module_sha256": A.module_digests({**MODULES, "gaal11_flat_lib.py": A.DEV_DIR, "gaal11_shadow_repairs.py": A.DEV_DIR, "gaal11_noise_repair.py": A.DEV_DIR, "gaal11_common.py": A.DEV_DIR,
                                           "gaal_flat_battery_lib.py": A.REVIEW_DIR}),
        "seen_before_freeze": ("every row of Run C (10696115), of the rehearsal (10697002), of the ribbed probe (10696116), and of the lifting battery as far as it had run; the replay of Run C's decided rows "
                               "in n9_v2_design_rigid_peak_replay; self-test worlds; no world of namespace 10696117"),
    }
    print("freeze sha256", G.write_json(FREEZE, doc))


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--selftest", action="store_true", help="two units of the self-test namespace; checks the code path, not a result")
    ap.add_argument("--write-freeze", action="store_true")
    a = ap.parse_args()
    if a.write_freeze:
        write_freeze()
        return 0
    import gaal11_flat_lib as F

    if not a.selftest:
        assert FREEZE.exists(), "freeze the design first"
        fr = json.loads(FREEZE.read_text(encoding="utf-8"))
        assert fr["span_guard_spec_sha256"] == G.sha256_file(A.SPAN_SPEC_FILE), "the frozen guard changed after the freeze"
        assert fr["span_guard_v2_spec_sha256"] == G.sha256_file(V2.SPEC_FILE), "the lag test changed after the freeze"
        assert all(fr["module_sha256"][k] == v for k, v in A.module_digests(MODULES).items()), "a module changed after the freeze"
    ns = int(C.NS11_SELFTEST) if a.selftest else NS_GUARD_V2_CONFIRM
    fams = F.L.FAMILIES
    tasks = [(ns, 1100 + w, fams[w % 2], True) for w in range(2)] if a.selftest else [(ns, w, fam, False) for w in range(N_WORLDS) for fam in fams]
    stem = f"{STEM}_selftest" if a.selftest else STEM
    stamp = {"battery": stem, "namespace": ns, "modules": A.module_digests(MODULES), "spec": G.sha256_file(A.SPAN_SPEC_FILE), "spec_v2": G.sha256_file(V2.SPEC_FILE) if V2.SPEC_FILE.exists() else None}
    parts = HERE / f"{stem}_parts"
    res, failed, ledger = P.run_units(_unit, tasks, workers=a.workers, parts_dir=parts, key_fn=lambda t: f"w{t[1]:04d}_{t[2][:2]}", stamp=stamp)
    rows = [r for k in sorted(res) for r in res[k]]
    rows.sort(key=lambda r: tuple(str(r.get(k)) for k in COLS[:14]))
    csv_sha = A.write_rows_csv(HERE / f"{stem}_rows.csv", rows, COLS)
    n_ok = len(tasks) - len(failed)
    body12 = RC.summarise(rows, n_ok) if rows else {}
    body13 = summarise_x13(rows, n_ok) if rows else {}
    summary = {
        "script": STEM, "is_selftest_not_the_frozen_run": bool(a.selftest), "runtime": rt, "world_primitives": F.PROV,
        "design_freeze_sha256": None if a.selftest else G.sha256_file(FREEZE), "span_guard_spec_sha256": stamp["spec"], "span_guard_v2_spec_sha256": stamp["spec_v2"],
        "seed_policy": C.seed_policy(ns, note="source id = world id (1100 + index in the self-test), cell id = family index"),
        "module_sha256": stamp["modules"], "units": len(tasks), "units_failed_to_run": failed, "ledger": ledger, "rows_csv": f"{stem}_rows.csv", "rows_csv_sha256": csv_sha,
        "n_rows": len(rows), "n_independent_units": n_ok,
        **body13,
        "tables_of_layer_x12_as_in_run_c": body12,
    }
    sha = G.write_json(HERE / f"{stem}_summary.json", summary)
    print("n_rows", len(rows), "units", len(tasks), "ledger", ledger, "failed", failed)
    if body13:
        print("E1 x13", {k: v for k, v in body13["E1"]["arm_x13"].items() if not k.endswith("_listed")}, "| met:", body13["E1"]["bar_zero_units_met"])
        for r in body13["E1"]["arm_x13"]["false_support_rows_listed"]:
            print("    E1 false SUPPORT", r)
        for name, v in body13["E1"]["all_layers"].items():
            print("   layer", name, {k: v[k] for k in ("false_support_rows", "units_with_a_false_support", "vetoes_tabulated_rows", "units_with_a_veto")})
        print("E1b x13b", {k: v for k, v in body13["E1b"]["arm_x13b"].items() if not k.endswith("_listed")}, "| met:", body13["E1b"]["bar_zero_units_met"])
        for r in body13["E1b"]["arm_x13b"]["false_support_rows_listed"]:
            print("    E1b false SUPPORT", r)
        print("P", body13["P_hazard_present_without_a_guard"])
        print("E2 and E2b", {k: v for k, v in body13["E2_and_E2b"].items() if k not in ("by_pitch", "by_family")})
        print("S0", {name: {k: v for k, v in d.items() if k != "listed"} for name, d in body13["S0_false_decisions_on_known_shift_rows"].items()})
        print("each test alone", {k: v for k, v in body13["each_test_alone_on_oblique_rows_exp1010_decided"].items() if not k.endswith("_listed")})
        for r in body13["each_test_alone_on_oblique_rows_exp1010_decided"]["rows_that_pass_both_tests_listed"]:
            print("    passes both tests", r)
        for k, v in body13["x13_lag_limit_at_other_values_no_bar"].items():
            print("    x13, lag limit", k, v)
        for k, v in body13["x13b_lag_limit_at_other_values_no_bar"].items():
            print("    x13b, lag limit", k, v)
        for k, v in body13["x13b_read_two_sided_no_bar"].items():
            print("    x13b read two-sided, limit", k, v)
        print("smaller lag ratio", body13["smaller_lag_ratio_min_q05_median_q95_max"])
        for k, v in body13["D2_mixture_no_bar"].items():
            print("  D2", k, v)
        print("by shift", body13["retention_by_shift_width_0p55"])
        print("other widths", body13["retention_other_widths_18um"])
        print("lag check", body13["lag_check"])
        print("larger lag ratio", body13["larger_lag_ratio_min_q05_median_q95_max"])
        print("lag correlation", body13["lag_correlation_min_q05_median_q95_max"])
        print("exceptions", body12["exceptions"])
    print(f"{stem}_summary.json sha256", sha)
    if not failed:
        P.remove_parts(parts)
    return 2 if (failed or (body12 and body12["exceptions"]["evaluator_raised_rows"])) else 0


if __name__ == "__main__":
    sys.exit(main())
