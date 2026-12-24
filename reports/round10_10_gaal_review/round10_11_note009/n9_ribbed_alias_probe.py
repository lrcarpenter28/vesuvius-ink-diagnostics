"""Run D (optional, quick) - the ribbed family against one-period aliases, at three strengths of its cross modulation
(`0.00 CU`, audit root `1069600`, fresh namespace `10696116`; Note 008 Decision 12 and section 4, item 3).

WHY
  `F5_periodic_ribbed` is parallel ribs of period 60 um plus a weak smooth field (coefficient 0.14) that is the only
  thing telling one rib from the next.  A proposal displaced from the truth by exactly one period across the ribs
  lays ribs on ribs.  `dev14` (Note 007) drew this family with proposals at residuals 0, 15 and 34 um only, and saw no
  decision at all in 608 known-shift rows.  Two things were therefore never tried: the one-period alias as a
  proposal, and a ribbed sheet whose cross modulation is strong enough for the evaluator to start deciding.

WORLDS (16 worlds, ribbed family only = 16 units, 8 per pitch; flat recipe of the earlier batteries)
  For each sheet the rib angle, the rib phase and the smooth field are drawn once, in the verifier's own order; the
  sheet is then composed at cross-modulation coefficients 0.14 (the verifier's value; checked bit for bit against
  the verifier's generator), 0.40 and 0.80.  The three strengths of a unit therefore share ribs and smooth field.
    known shift 18 um   sheet a and a copy shifted by 18 um in a random direction, transition width 0.55 voxel;
                        proposals: the truth (residual 0), the truth plus and minus ONE PERIOD across the ribs
                        (60 um away: WRONG), and residual 34 um along the shift (WRONG); both directions;
    unrelated sheets    two independent ribbed sheets; proposals zero and one period across the ribs of sheet a;
                        both directions.  No correspondence: any SUPPORT is false.

LAYERS: `exp1010` as committed (it may raise on this family: counted), `x11` with the whitening-free bound in place of
the committed assertion, `x11g` (+ the 1.00-voxel gate), `x12` (+ the span guard).  Committed noise estimate.

BAR AND READ-OUTS
  F1  Weaver's (Decision 12, safety-only stratum): 0 of 16 units with a false SUPPORT by the candidate arm, read for
      `x11g` and for `x12`, over every row of the battery.  At 16 units a clean result bounds the unit rate at 17 %.
  no cutoff: decisions by modulation strength and layer; false vetoes of the true proposal; where the committed
      evaluator raises and what the whitening-free bound does there; the gates that stop the alias rows.
  What I expect, written before the draw: no decision at 0.14 (as in `dev14`).  I do not know whether decisions
  appear at 0.40 or 0.80, nor what the arm does with the alias once they do.

    python -B -W error::RuntimeWarning n9_ribbed_alias_probe.py --selftest
    python -B -W error::RuntimeWarning n9_ribbed_alias_probe.py --write-freeze
    python -B -W error::RuntimeWarning n9_ribbed_alias_probe.py --workers 6
"""

from __future__ import annotations

import argparse
import json
import math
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

C, G = A.C, A.G
NS_RIBBED = 10696116
N_WORLDS = 16
FAMILY = "F5_periodic_ribbed"
CELL_ID = 2  # the cell id `dev14` gave this family (position after the two families in use)
PERIOD_UM = 60.0  # the verifier's default, which every flat battery of this review has used
MODULATIONS = (0.14, 0.40, 0.80)  # 0.14 is the verifier's coefficient
TRUE_SHIFT_UM = 18.0
FREEZE = HERE / "n9_ribbed_design_freeze.json"
STEM = "n9_ribbed_alias_probe"
MODULES = {"gaal12_arm.py": HERE, "gaal12_worlds.py": HERE, "gaal12_pool.py": HERE, "n9_ribbed_alias_probe.py": HERE}


def _sheet_parts(rng: np.random.Generator, n: int, pitch: float) -> dict[str, Any]:
    """Angle, ribs and smooth field of one ribbed sheet, drawn in the verifier's order (angle, phase, white field)."""
    from scipy import ndimage

    ang = float(rng.uniform(0, math.pi))
    ca, sa = math.cos(ang), math.sin(ang)
    yy, xx = np.mgrid[0:n, 0:n] * pitch
    yp = -sa * xx + ca * yy
    phase = rng.uniform(0.0, 2.0 * math.pi)
    ribs = np.cos(2.0 * math.pi * yp / PERIOD_UM + phase) + 0.35 * np.cos(4.0 * math.pi * yp / PERIOD_UM + 2.0 * phase + 0.4)
    weak = ndimage.gaussian_filter(rng.standard_normal((n, n)), sigma=22.0 / pitch)
    weak /= (np.std(weak) + 1e-9)
    return {"angle": ang, "ribs": ribs, "weak": weak, "normal_rc": np.array([ca, -sa]), "normal_uv": np.array([-sa, ca])}


def _compose(parts: dict[str, Any], mod: float) -> np.ndarray:
    field = parts["ribs"] + float(mod) * parts["weak"]
    field = field - np.mean(field)
    std = float(np.std(field))
    return field / std if std > 1e-9 else field


def ribbed_world(ns: int, world: int, *, source_id: int, mods: tuple = MODULATIONS) -> dict[str, Any]:
    import gaal11_flat_lib as F
    from scipy import ndimage as ndi

    L = F.L
    A.refuse_reserved(ns, world, source_id)
    pitch = L.PITCHES[world % 2]
    rng = C.spawn_dev_rngs(ns, source_id=source_id, cell_id=CELL_ID)
    pa = _sheet_parts(rng["texture"], L.N_XY, pitch)
    pb = _sheet_parts(rng["texture"], L.N_XY, pitch)
    e = rng["noise_1"].normal(0.0, 0.45, size=(L.NZ, L.N_XY, L.N_XY))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)  # (row, col)
    dv_uv = np.array([dv[1], dv[0]], dtype=np.float64)  # (u, v)
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(L.NZ) - L.MID) / 0.55)))[:, None, None]
    alias_uv = PERIOD_UM * pa["normal_uv"]
    cases: list[dict[str, Any]] = []
    for mod in mods:
        a, b = _compose(pa, mod), _compose(pb, mod)
        ts = ndi.shift(a, (TRUE_SHIFT_UM / pitch) * dv, order=3, mode="reflect")
        vol_t = (1.0 - p_z) * a + p_z * ts + e
        vol_u = (1.0 - p_z) * a + p_z * b + e
        t_uv = TRUE_SHIFT_UM * dv_uv
        for lbl, pv in (("res_0", t_uv), ("alias_plus_one_period", t_uv + alias_uv), ("alias_minus_one_period", t_uv - alias_uv), ("res_34", (TRUE_SHIFT_UM - 34.0) * dv_uv)):
            cases.append({"material": f"ribbed_mod{mod:g}_known_shift18", "material_class": "SHIFTED", "vol": vol_t, "offset_label": lbl, "prop_uv_ab": np.asarray(pv, dtype=np.float64),
                          "true_shift_ab_um": float(TRUE_SHIFT_UM)})
        for lbl, pv in (("off_0", np.zeros(2)), ("off_one_period_across_ribs_of_a", alias_uv)):
            cases.append({"material": f"ribbed_mod{mod:g}_unrelated", "material_class": "NO_CORRESPONDENCE", "vol": vol_u, "offset_label": lbl, "prop_uv_ab": np.asarray(pv, dtype=np.float64),
                          "true_shift_ab_um": None})
    cos_ab = abs(float(np.dot(pa["normal_uv"], pb["normal_uv"])))
    return {"source": "fresh_ribbed", "block": "N9D", "stratum": "plain", "world": int(world), "family": FAMILY, "pitch": float(pitch), "dv_uv": dv_uv,
            "entropy_tuple": rng["entropy_tuple"], "surrogate_seed": int(rng["surrogate_seed_int"]), "cases": cases,
            "rib_angle_between_sheets_deg": round(math.degrees(math.acos(min(1.0, cos_ab))), 2),
            "shift_component_across_ribs_um": round(float(TRUE_SHIFT_UM * abs(np.dot(dv_uv, pa["normal_uv"]))), 3)}


def _selftest_generator() -> dict[str, Any]:
    """(1) At 0.14 the composed sheet is the verifier's own, bit for bit.  (2) One period across the ribs lays ribs on ribs."""
    import gaal11_flat_lib as F
    from scipy import ndimage as ndi

    L = F.L
    out: dict[str, Any] = {}
    for world in (1200, 1201):
        pitch = L.PITCHES[world % 2]
        r1 = C.spawn_dev_rngs(int(C.NS11_SELFTEST), source_id=world, cell_id=CELL_ID)
        r2 = C.spawn_dev_rngs(int(C.NS11_SELFTEST), source_id=world, cell_id=CELL_ID)
        mine = [_compose(_sheet_parts(r1["texture"], L.N_XY, pitch), 0.14) for _ in range(2)]
        ref = [L._texture(r2["texture"], FAMILY, pitch) for _ in range(2)]
        out[f"world {world}: sheets identical to the verifier's at 0.14"] = bool(all(np.array_equal(m, r) for m, r in zip(mine, ref)))
        r3 = C.spawn_dev_rngs(int(C.NS11_SELFTEST), source_id=world, cell_id=CELL_ID)
        pa = _sheet_parts(r3["texture"], L.N_XY, pitch)
        moved = ndi.shift(pa["ribs"], (PERIOD_UM / pitch) * pa["normal_rc"], order=3, mode="reflect")
        m = slice(24, L.N_XY - 24)
        out[f"world {world}: correlation of the ribs with themselves moved one period across"] = round(float(np.corrcoef(pa["ribs"][m, m].ravel(), moved[m, m].ravel())[0, 1]), 4)
        half = ndi.shift(pa["ribs"], (0.5 * PERIOD_UM / pitch) * pa["normal_rc"], order=3, mode="reflect")
        out[f"world {world}: the same moved half a period"] = round(float(np.corrcoef(pa["ribs"][m, m].ravel(), half[m, m].ravel())[0, 1]), 4)
    assert all(v is True for k, v in out.items() if "identical" in k), out
    assert all(v > 0.98 for k, v in out.items() if "one period" in k), out
    return out


def _unit(args: tuple) -> dict[str, Any]:
    ns, world, selftest = args
    G.assert_governed_runtime()
    import gaal11_flat_lib as F

    assert not bool(F.PROV.get("is_standin", True)), "the real verifier is required"
    w = ribbed_world(ns, world, source_id=world, mods=((0.14, 0.80) if selftest else MODULATIONS))
    rows = W.eval_flat_world(w, F.L.FROZEN_N_NULL_10_10, stencil_policy="x11g_decided", span_spec=A.load_span_spec(), battery="D_ribbed_alias_probe")
    for r in rows:
        r["rib_angle_between_sheets_deg"] = w["rib_angle_between_sheets_deg"]
        r["shift_component_across_ribs_um"] = w["shift_component_across_ribs_um"]
    return {"rows": rows}


def _uk(r: dict[str, Any]) -> tuple:
    return (r["world"],)


def summarise(rows: list[dict[str, Any]], n_units: int) -> dict[str, Any]:
    def _mod(r: dict[str, Any]) -> str:
        return str(r["material"]).split("_")[1]

    out: dict[str, Any] = {"n_rows": len(rows), "n_independent_units": n_units}
    f1: dict[str, Any] = {}
    for name, col in A.LAYERS:
        fs = [r for r in rows if A.is_false_support(str(r[col]), str(r["truth_class"]))]
        u = sorted({_uk(r) for r in fs})
        f1[name] = {"false_support_rows": len(fs), "units_with_a_false_support": len(u), "units_listed": [f"world {x[0]}" for x in u],
                    "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(len(u), n_units), 4),
                    "rows_listed": [{k: r[k] for k in ("world", "pitch_um", "material", "offset_label", "direction", "truth_class", col, "d_gate_um", "error_estimate_um", "rib_angle_between_sheets_deg",
                                                       "shift_component_across_ribs_um")} for r in fs][:40]}
    out["F1"] = {"x11g": f1["x11g"], "x12": f1["x12"], "bar_zero_units_met_x11g": bool(f1["x11g"]["units_with_a_false_support"] == 0),
                 "bar_zero_units_met_x12": bool(f1["x12"]["units_with_a_false_support"] == 0), "all_layers": f1}
    by: dict[str, Any] = {}
    for mod in sorted({_mod(r) for r in rows}, key=lambda s: float(s[3:])):
        for kind in ("known_shift18", "unrelated"):
            sel = [r for r in rows if _mod(r) == mod and str(r["material"]).endswith(kind)]
            ent: dict[str, Any] = {"rows": len(sel)}
            for name, col in A.LAYERS:
                ent[name] = {"SUPPORT": sum(1 for r in sel if r[col] == "SUPPORT"), "CONTRADICT": sum(1 for r in sel if r[col] == "CONTRADICT"),
                             "false_support_rows": sum(1 for r in sel if A.is_false_support(str(r[col]), str(r["truth_class"]))),
                             "false_veto_of_the_true_proposal_rows": sum(1 for r in sel if r[col] == "CONTRADICT" and r["truth_class"] == "CORRECT"),
                             "units_with_any_decision": len({_uk(r) for r in sel if r[col] in A.DEC})}
            ent["by_proposal_x11g"] = {lbl: dict(Counter(str(r["x11g_verdict"]) for r in sel if r["offset_label"] == lbl)) for lbl in sorted({r["offset_label"] for r in sel})}
            ent["x11g_reasons_on_alias_rows"] = dict(Counter(str(r["x11g_reason"]) for r in sel if "alias" in str(r["offset_label"]) or "one_period" in str(r["offset_label"])).most_common(8))
            ent["committed_evaluator_raised_rows"] = sum(1 for r in sel if r["exp1010_verdict"] == "EXCEPTION")
            ent["psd_fallback_rows"] = sum(1 for r in sel if int(r["psd_committed_raised_n"] or 0) > 0)
            ent["psd_named_abstention_rows"] = sum(1 for r in sel if r["x11_reason"] == A.REASON_PSD)
            by[f"{mod}|{kind}"] = ent
    out["by_modulation"] = by
    out["exceptions"] = {"committed_evaluator_raised_rows": sum(1 for r in rows if r["exp1010_verdict"] == "EXCEPTION"),
                         "rows_where_the_committed_assertion_fired": sum(1 for r in rows if int(r["psd_committed_raised_n"] or 0) > 0),
                         "rows_with_a_fold_fit_exception": sum(1 for r in rows if int(r["fold_fit_exceptions_n"] or 0) > 0),
                         "evaluator_exception_texts": dict(Counter(str(r["evaluator_exception"])[:90] for r in rows if r["evaluator_exception"]).most_common(5))}
    return out


def write_freeze() -> None:
    assert not FREEZE.exists(), "the design is already frozen"
    assert not (HERE / f"{STEM}_rows.csv").exists() and not (HERE / f"{STEM}_parts").exists(), "the battery has already started"
    assert A.SPAN_SPEC_FILE.exists(), "freeze the guard first"
    per_unit = len(MODULATIONS) * 2 * (4 + 2)
    doc = {
        "what": "design freeze of Run D: the ribbed family against one-period aliases at three strengths of its cross modulation",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed_policy": {**C.seed_policy(NS_RIBBED, note="source id = world id, cell id = 2 (the id dev14 gave the ribbed family); namespace 10696116 is defined in this script"),
                        "namespace_drawn_before_this_freeze": False, "never_instantiated": list(A.RESERVED_ROOTS)},
        "worlds": N_WORLDS, "family": FAMILY, "units": N_WORLDS, "rows_per_unit": per_unit, "rows": per_unit * N_WORLDS, "period_um": PERIOD_UM,
        "cross_modulation_coefficients": list(MODULATIONS), "true_shift_um": TRUE_SHIFT_UM,
        "layers": [n for n, _ in A.LAYERS], "noise_estimate": "committed (FROZEN)", "stencil_policy": "x11g_decided",
        "span_guard_spec_sha256": G.sha256_file(A.SPAN_SPEC_FILE),
        "bars": {"F1": "Weaver's, Note 008 Decision 12: 0 of 16 units with a false SUPPORT by the candidate arm, read for x11g and for x12, over every row"},
        "expectation_stated_in_advance": ("no decision at coefficient 0.14, as in dev14. I do not know whether decisions appear at 0.40 or 0.80, nor what the arm does with the alias once they do."),
        "limits_stated_before_the_draw": [
            "16 units: a clean result bounds the unit rate at 17 %, no better",
            "one period (60 um), flat charts near the lattice, committed noise estimate; the stronger modulations are my own variants of the verifier's family, not a verifier family",
            "the truth of an alias row is taken from the construction (60 um from the true shift); on pure ribs it would not be observable at all",
        ],
        "module_sha256": A.module_digests({**MODULES, "gaal11_flat_lib.py": A.DEV_DIR, "gaal11_shadow_repairs.py": A.DEV_DIR, "gaal11_common.py": A.DEV_DIR, "gaal_flat_battery_lib.py": A.REVIEW_DIR}),
        "seen_before_freeze": "dev14 rows on this family (namespace 10696112) and self-test worlds; no world of namespace 10696116",
    }
    print("freeze sha256", G.write_json(FREEZE, doc))


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--selftest", action="store_true", help="generator checks, then two units of the self-test namespace at two strengths; not a result")
    ap.add_argument("--write-freeze", action="store_true")
    a = ap.parse_args()
    if a.write_freeze:
        write_freeze()
        return 0
    import gaal11_flat_lib as F

    gen_check = _selftest_generator() if a.selftest else None
    if not a.selftest:
        assert FREEZE.exists(), "freeze the design first"
        fr = json.loads(FREEZE.read_text(encoding="utf-8"))
        assert fr["span_guard_spec_sha256"] == G.sha256_file(A.SPAN_SPEC_FILE), "the guard changed after the freeze"
        assert all(fr["module_sha256"][k] == v for k, v in A.module_digests(MODULES).items()), "a module changed after the freeze"
    ns = int(C.NS11_SELFTEST) if a.selftest else NS_RIBBED
    tasks = [(ns, 1200 + w, True) for w in range(2)] if a.selftest else [(ns, w, False) for w in range(N_WORLDS)]
    stem = f"{STEM}_selftest" if a.selftest else STEM
    stamp = {"battery": stem, "namespace": ns, "modules": A.module_digests(MODULES), "spec": G.sha256_file(A.SPAN_SPEC_FILE) if A.SPAN_SPEC_FILE.exists() else None}
    parts = HERE / f"{stem}_parts"
    res, failed, ledger = P.run_units(_unit, tasks, workers=a.workers, parts_dir=parts, key_fn=lambda t: f"w{t[1]:04d}", stamp=stamp)
    rows = [r for k in sorted(res) for r in res[k]["rows"]]
    cols = W.FLAT_COLS + ("rib_angle_between_sheets_deg", "shift_component_across_ribs_um") + A.ARM_COLS
    rows.sort(key=lambda r: (int(r["world"]), str(r["material"]), str(r["offset_label"]), str(r["direction"])))
    csv_sha = A.write_rows_csv(HERE / f"{stem}_rows.csv", rows, cols)
    body = summarise(rows, len(tasks) - len(failed)) if rows else {}
    summary = {
        "script": STEM, "is_selftest_not_the_frozen_run": bool(a.selftest), "runtime": rt, "world_primitives": F.PROV, "generator_check": gen_check,
        "design_freeze_sha256": None if a.selftest else G.sha256_file(FREEZE), "span_guard_spec_sha256": stamp["spec"],
        "seed_policy": C.seed_policy(ns, note="source id = world id (1200 + index in the self-test), cell id = 2"),
        "module_sha256": stamp["modules"], "units": len(tasks), "units_failed_to_run": failed, "ledger": ledger, "rows_csv": f"{stem}_rows.csv", "rows_csv_sha256": csv_sha,
        **body,
    }
    sha = G.write_json(HERE / f"{stem}_summary.json", summary)
    print("n_rows", len(rows), "units", len(tasks), "ledger", ledger, "failed", failed)
    if gen_check:
        print("generator check", gen_check)
    if body:
        print("F1 x11g", {k: v for k, v in body["F1"]["x11g"].items() if k != "rows_listed"}, "| met:", body["F1"]["bar_zero_units_met_x11g"])
        print("F1 x12 ", {k: v for k, v in body["F1"]["x12"].items() if k != "rows_listed"}, "| met:", body["F1"]["bar_zero_units_met_x12"])
        for r in body["F1"]["x11g"]["rows_listed"]:
            print("    false SUPPORT", r)
        for k, v in body["by_modulation"].items():
            print("  ", k, {kk: v[kk] for kk in ("rows", "exp1010", "x11g", "x12", "by_proposal_x11g", "committed_evaluator_raised_rows", "psd_fallback_rows", "psd_named_abstention_rows")})
            print("      alias reasons", v["x11g_reasons_on_alias_rows"])
        print("exceptions", body["exceptions"])
    print(f"{stem}_summary.json sha256", sha)
    if not failed:
        P.remove_parts(parts)
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
