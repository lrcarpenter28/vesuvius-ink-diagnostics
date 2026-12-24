"""Dev 11 - CONFIRMATION, on fresh entropy, of the false decisions on UNRELATED sheets (`0.00 CU`, dev root only,
real verifier only).

WHY THIS BATTERY EXISTS
  The pinned rerun of first-round Block R (namespace `10696001`, 16 units) is the first run of that design on the
  verifier's own textures.  On the material `disjoint_unrelated_w0.55` - two sheets that share nothing, no common
  field at all - `exp1010` certified a displaced match and returned 11 false CONTRADICTs in 1 of 16 units (the
  band-pass family).  The pinned rerun of the amplification battery (same namespace, 32 further units) returned one
  more, in the cellular family.  The stand-in worlds had produced none on that material.  A replay of the Block R
  unit with the repaired arm removed 10 of the 11 and kept one; on the removed rows the held-out anchor statistics
  sat within a few hundredths of their thresholds.  Two units in 48 are an observation, not a rate.  This battery
  repeats the material on worlds nobody has seen.

WHAT WAS FIXED BEFORE THIS SCRIPT DREW ANY ENTROPY (`dev11_design_freeze.json`, written by `--write-freeze`)
  * the arms: frozen `exp1010` and `exp1011_shadow`, evaluated by `gaal11_flat_lib.evaluate_world`;
  * the worlds: `gaal11_flat_lib.fresh_world` called unchanged with the one material `disjoint_unrelated_w0.55`
    and stratum `plain`: audit root `1069600`, NEW namespace `10696110` (never used before), source id = world,
    both verifier families of the first round, pitch alternating with world parity, the 15 Block R proposals,
    both directions (30 rows per unit);
  * the scoring rule: the sheets share nothing, so any signed decision is false.

ENDPOINTS (written before the run)
  U1 replication (a prediction)  units (both families) with any false decision by `exp1010`.
                                 Prediction: at least one.  Zero is reported as "did not replicate".
  U2 the repaired arm (a bar)    units (both families) with any false decision by `exp1011_shadow`.
                                 Bar for calling the arm safe on unrelated sheets: zero.
  U3 margins (no bar)            on rows whose in-sample anchor passed: the held-out unexplained fraction against
                                 0.55, the held-out direct correlation against 0.30 and the held-out odd correlation
                                 against 0.55; how many rows fail the held-out anchor by less than 0.05 on every
                                 statistic they fail.  No threshold is chosen.
  U4 the two holds (no bar)      on the false decisions: the linear part of the fit against the 0.28 bound, and the
                                 fitted total displacement in voxel pitches against 1.0 and 1.25.

Neither reserved validation root is instantiated.  No threshold is chosen from these rows.

    python -B -W error::RuntimeWarning dev11_unrelated_sheets_confirmation.py --write-freeze
    python -B -W error::RuntimeWarning dev11_unrelated_sheets_confirmation.py --worlds 40 --workers 1
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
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

NS11_UNRELATED = 10696110  # new second-slot namespace under the audit root; never drawn before this script
SELFTEST_WORLD = 1002  # the self-test world lives on the self-test namespace at this source id
MATERIAL = "disjoint_unrelated_w0.55"
N_WORLDS = 40
FREEZE_NAME = "dev11_design_freeze.json"
FROZEN_MODULES = {
    "dev11_unrelated_sheets_confirmation.py": HERE, "gaal11_flat_lib.py": DEV_DIR, "gaal11_shadow_repairs.py": DEV_DIR, "gaal11_common.py": DEV_DIR,
    "gaal_flat_battery_lib.py": C.FROZEN_DIR, "gaal_probe_common.py": C.FROZEN_DIR,
}
DEC = ("SUPPORT", "CONTRADICT")
GATES_VX = (1.0, 1.25)
LIN_BOUND = 0.28
THR = {"unexpl_max": 0.55, "odd_min": 0.55, "direct_min": 0.30}  # the committed anchor thresholds, for reading margins only
NEAR = 0.05


def _worker(args: tuple) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    import gaal11_flat_lib as F

    ns, world, family, n_null = args
    return F.evaluate_world(F.fresh_world(ns, world, family, "plain", materials=(MATERIAL,)), n_null)


def _digests() -> dict[str, str]:
    return {n: G.sha256_file(d / n) for n, d in FROZEN_MODULES.items()}


def _f(x: Any) -> Any:
    return None if x in (None, "") else float(x)


def summarise(rows: list[dict[str, Any]], n_units: int, families: list[str]) -> dict[str, Any]:
    unit = lambda r: (r["world"], r["family"])  # noqa: E731
    out: dict[str, Any] = {"n_rows": len(rows), "n_units_world_x_family": n_units}
    by_family: dict[str, Any] = {}
    for fam in families:
        rr = [r for r in rows if r["family"] == fam]
        nu = len({unit(r) for r in rr})
        rec: dict[str, Any] = {"units": nu, "rows": len(rr), "rows_reaching_the_anchor": sum(1 for r in rr if bool(r["anchor_stage"])),
                               "in_sample_anchor_consistent_rows": sum(1 for r in rr if bool(r["anchor_consistent"])),
                               "units_with_in_sample_anchor_consistent": len({unit(r) for r in rr if bool(r["anchor_consistent"])}),
                               "held_out_anchor_consistent_rows": sum(1 for r in rr if bool(r["anchor_consistent"]) and bool(r["cvq_pass"])),
                               "units_with_held_out_anchor_consistent": len({unit(r) for r in rr if bool(r["anchor_consistent"]) and bool(r["cvq_pass"])})}
        for arm, vcol in (("exp1010", "exp1010_verdict"), ("exp1011_shadow", "x11_verdict")):
            bad = [r for r in rr if r[vcol] in DEC]
            ku = len({unit(r) for r in bad})
            rec[arm] = {"false_decision_rows": len(bad), "units_with_any_false_decision": ku, "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(ku, max(nu, 1)), 4),
                        "by_verdict": dict(Counter(r[vcol] for r in bad)), "by_pitch": dict(Counter(str(r["pitch_um"]) for r in bad)), "by_offset": dict(Counter(r["offset_label"] for r in bad))}
        by_family[fam] = rec
    out["by_family"] = by_family

    bad10 = [r for r in rows if r["exp1010_verdict"] in DEC]
    k1 = len({unit(r) for r in bad10})
    out["U1_replication_exp1010"] = {"units_with_any_false_decision": k1, "of": n_units, "false_decision_rows": len(bad10), "prediction_at_least_one_unit_met": bool(k1 >= 1),
                                     "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(k1, n_units), 4), "by_family": {f: by_family[f]["exp1010"]["units_with_any_false_decision"] for f in families}}
    bad11 = [r for r in rows if r["x11_verdict"] in DEC]
    k2 = len({unit(r) for r in bad11})
    out["U2_repaired_arm_on_unrelated_sheets"] = {
        "units_with_any_false_decision": k2, "of": n_units, "false_decision_rows": len(bad11), "bar_zero_met": bool(len(bad11) == 0), "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(k2, n_units), 4),
        "exp1010_units_with_any_false_decision": len({unit(r) for r in bad10}), "exp1010_false_decision_rows": len(bad10),
        "reason_given_by_the_repaired_arm_on_the_exp1010_false_rows": dict(Counter(r["x11_reason"] for r in bad10))}

    def _margins(sel: list[dict[str, Any]]) -> dict[str, Any]:
        ev = [r for r in sel if _f(r["cvq_unexpl_frac"]) is not None and _f(r["cvq_odd_corr"]) is not None and _f(r["cvq_direct_corr"]) is not None]
        passed = [r for r in ev if bool(r["cvq_pass"])]
        failed = [r for r in ev if not bool(r["cvq_pass"])]

        def _gaps(r: dict[str, Any]) -> list[float]:  # how far each FAILED statistic is from its threshold
            g = []
            if _f(r["cvq_unexpl_frac"]) > THR["unexpl_max"]:
                g.append(_f(r["cvq_unexpl_frac"]) - THR["unexpl_max"])
            if _f(r["cvq_odd_corr"]) < THR["odd_min"]:
                g.append(THR["odd_min"] - _f(r["cvq_odd_corr"]))
            if _f(r["cvq_direct_corr"]) < THR["direct_min"]:
                g.append(THR["direct_min"] - _f(r["cvq_direct_corr"]))
            return g

        worst = [max(_gaps(r)) for r in failed if _gaps(r)]
        return {"rows": len(sel), "with_held_out_statistics": len(ev), "held_out_passed": len(passed), "held_out_failed": len(failed),
                "failed_with_no_statistic_beyond_its_threshold": sum(1 for r in failed if not _gaps(r)),
                f"failed_by_less_than_{NEAR}_on_every_failed_statistic": sum(1 for w in worst if w < NEAR),
                "largest_miss_among_failed_min_median_max": None if not worst else [round(min(worst), 4), round(sorted(worst)[len(worst) // 2], 4), round(max(worst), 4)],
                "held_out_unexpl_frac_min_max": None if not ev else [round(min(_f(r["cvq_unexpl_frac"]) for r in ev), 4), round(max(_f(r["cvq_unexpl_frac"]) for r in ev), 4)],
                "held_out_direct_corr_min_max": None if not ev else [round(min(_f(r["cvq_direct_corr"]) for r in ev), 4), round(max(_f(r["cvq_direct_corr"]) for r in ev), 4)],
                "held_out_odd_corr_min_max": None if not ev else [round(min(_f(r["cvq_odd_corr"]) for r in ev), 4), round(max(_f(r["cvq_odd_corr"]) for r in ev), 4)]}

    out["U3_held_out_margins"] = {"rows_with_in_sample_anchor_consistent": _margins([r for r in rows if bool(r["anchor_consistent"])]), "false_decision_rows_of_exp1010": _margins(bad10)}

    def _holds(sel: list[dict[str, Any]], shift_col: str) -> dict[str, Any]:
        lin = [float(r["lin_frob"]) for r in sel if r["lin_frob"] is not None]
        vx = [float(r[shift_col]) / float(r["pitch_um"]) for r in sel if r[shift_col] is not None]
        return {"rows": len(sel), "linear_part_frobenius_min_max": None if not lin else [round(min(lin), 4), round(max(lin), 4)], "rows_flagged_linear_bound_active": sum(1 for r in sel if bool(r["lin_bound_active"])),
                "fitted_total_displacement_voxel_pitches_min_max": None if not vx else [round(min(vx), 3), round(max(vx), 3)], **{f"rows_below_gate_{g:g}vx": sum(1 for x in vx if x < g) for g in GATES_VX}}

    out["U4_the_two_holds_read_against_this_failure"] = {"false_decisions_of_exp1010": _holds(bad10, "anchor_median_total_shift_um"), "false_decisions_of_the_repaired_arm": _holds(bad11, "cvq_median_total_shift_um")}
    out["exceptions"] = {"frozen_evaluator_raised_rows": sum(1 for r in rows if r["evaluator_exception"] not in (None, "")), "rows_with_a_fold_fit_exception": sum(1 for r in rows if int(r["fold_fit_exceptions_n"] or 0) > 0)}
    out["false_decision_rows_of_the_repaired_arm"] = [
        {k: r[k] for k in ("world", "family", "pitch_um", "offset_label", "direction", "x11_verdict", "error_estimate_um", "anchor_unexpl_frac", "cvq_unexpl_frac", "cvq_odd_corr", "cvq_direct_corr", "cvq_median_total_shift_um", "lin_frob")}
        for r in bad11][:80]
    return out


def write_freeze() -> int:
    G.assert_governed_runtime()
    p = HERE / FREEZE_NAME
    existing = sorted(x.name for x in HERE.glob("dev11_unrelated_sheets_*_rows.csv"))
    if existing or p.exists():
        print("refusing to write a freeze: a freeze or an output already exists:", existing, p.exists())
        return 2
    st = HERE / "dev11_selftest_unrelated_sheets_pinned_summary.json"
    st_seen = None
    if st.exists():  # the code-path check that was run, and looked at, before this freeze: record exactly what it showed
        sj = json.loads(st.read_text(encoding="utf-8"))
        st_seen = {"file": st.name, "sha256": G.sha256_file(st), "seed_policy": sj["seed_policy"], "n_rows": sj["n_rows"], "units": sj["n_units_world_x_family"],
                   "by_family": {k: {kk: v[kk] for kk in ("rows_reaching_the_anchor", "in_sample_anchor_consistent_rows", "held_out_anchor_consistent_rows")} | {"exp1010_false_decision_rows": v["exp1010"]["false_decision_rows"], "exp1011_shadow_false_decision_rows": v["exp1011_shadow"]["false_decision_rows"]} for k, v in sj["by_family"].items()}}
    body = {
        "what": "design freeze for the fresh-entropy confirmation of the false decisions on unrelated sheets (dev11), written BEFORE namespace 10696110 was drawn",
        "utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen": "this script and the five library modules it calls, byte for byte (digests below); the material, the proposals, the families, the scoring rule and the endpoints as written in this script's docstring",
        "endpoints": {
            "U1_replication_prediction": f"units (both families, {2 * N_WORLDS}) with any false decision by exp1010; prediction: at least one; zero is reported as not replicated",
            "U2_repaired_arm_bar": f"units (both families, {2 * N_WORLDS}) with any false decision by exp1011_shadow; bar for calling the arm safe on unrelated sheets: zero",
            "U3_margins_no_bar": "held-out anchor statistics against their thresholds on rows whose in-sample anchor passed; rows that fail the held-out anchor by less than 0.05",
            "U4_two_holds_no_bar": "on the false decisions, the linear part of the fit against 0.28 and the fitted total displacement in voxel pitches against 1.0 and 1.25; no threshold is chosen",
        },
        "expectation_stated_in_advance": "on the real verifier the first-round designs gave 2 of 48 units with a false decision on this material (Block R 1 of 16, band-pass family; amplification battery 1 of 32, cellular family): 4.2 %, two-sided 95 % interval 0.5 % to 14 %. With a true per-unit rate of 0.042 at least one of 80 units fails with probability 0.97; with 0.01, 0.55; with 0.005, 0.33. The replay of the Block R unit kept 1 of 11 false decisions under the repaired arm, with held-out statistics close to their thresholds on the rest, so U2 is uncertain: I expect it to be missed if U1 shows three or more units.",
        "size_note": f"{N_WORLDS} worlds x 2 families = {2 * N_WORLDS} units of 30 rows is what one spare core allows beside the pinned rerun, not a power calculation; zero events in {2 * N_WORLDS} units would bound the per-unit rate at {round(100 * G.clopper_pearson_upper(0, 2 * N_WORLDS), 1)} % (one-sided 95 %)",
        "seen_before_freeze": [
            "pinned rerun of first-round Block R (namespace 10696001, real verifier): exp1010 made 11 false CONTRADICTs in 1 of 16 units, all on the unrelated-sheet material, band-pass family, pitch 8.64 um; fitted total displacement 29 to 36 um; operator-null p 0.01",
            "replay of that unit with exp1011_shadow (dev01_anchor_replay.py --block R --world-start 0 --world-stop 1 --families F4_bandpass_warped): 10 of 11 removed, 1 kept; held-out unexplained fraction 0.53 to 0.57 against 0.55",
            "pinned rerun of the amplification battery (namespace 10696001, worlds 16 to 31): one false CONTRADICT on the unrelated-sheet material, cellular family, pitch 9.362 um, fitted total displacement 46 um; not replayed with the repaired arm before this freeze",
            "pinned rerun of first-round Block S and its replay (the oblique common structure); of dev10 only its progress lines, no result",
            "the stand-in run of Block R (Note 006): no signed decision on the unrelated-sheet material",
        ],
        "selftest_seen_before_freeze": st_seen,
        "selftest_note": f"one world, one family, on the self-test namespace 10696105 at source id {SELFTEST_WORLD}, run once to check the code path; its counts are copied above; it is not evidence and it is not one of the {2 * N_WORLDS} units",
        "not_seen_before_freeze": "any world of namespace 10696110",
        "world_primitives": "the untouched Co-Scientist verifier only (the script refuses the stand-in)",
        "seed_policy": {"root": 1069600, "namespace": NS11_UNRELATED, "source_id": f"world 0..{N_WORLDS - 1}", "cell_id": "texture-family index", "reserved_validation_roots_spent": False},
        "run": f"dev11_unrelated_sheets_confirmation.py --worlds {N_WORLDS} --workers 1: {2 * N_WORLDS} units, 30 rows per unit",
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
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.write_freeze:
        return write_freeze()

    import gaal11_flat_lib as F
    import gaal11_shadow_repairs as X

    assert not bool(F.PROV.get("is_standin", True)), "this battery is defined on the real verifier only"
    fams = list(a.families) if a.families else list(F.L.FAMILIES)
    if a.selftest:
        ns, stem, worlds = C.NS11_SELFTEST, "dev11_selftest_unrelated_sheets", [SELFTEST_WORLD]
        freeze_check = None
    else:
        ns, stem, worlds = NS11_UNRELATED, "dev11_unrelated_sheets", list(range(a.worlds))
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
        "script": "dev11_unrelated_sheets_confirmation", "runtime": rt, "world_primitives": F.PROV, "spec": X.SPEC,
        "seed_policy": {"root": C.AUDIT_ROOT, "namespace": ns, "source_ids": [worlds[0], worlds[-1]], "selftest": bool(a.selftest), "reserved_validation_roots_spent": False},
        "design_freeze": freeze_check, "material": MATERIAL, "elapsed_s": sw.s(), "units_failed_to_run": failed, "rows_csv": csv_path.name, "rows_csv_sha256": csv_sha,
        "scoring_rule": "the two sheets share nothing, so any signed decision is false",
        "paired_summary_frozen_function": F.summarise(rows, len(tasks)),
        **summarise(rows, len(tasks), fams),
    }
    sha = G.write_json(js_path, summary)
    for k in ("n_rows", "n_units_world_x_family", "elapsed_s", "U1_replication_exp1010", "U2_repaired_arm_on_unrelated_sheets", "U3_held_out_margins", "U4_the_two_holds_read_against_this_failure", "exceptions"):
        print(k, summary[k])
    for fam, v in summary["by_family"].items():
        print(fam, {k: v[k] for k in v if k not in ("exp1010", "exp1011_shadow")}, "| exp1010", v["exp1010"], "| shadow", v["exp1011_shadow"])
    print("units_failed_to_run", failed)
    print(js_path.name, "sha256", sha)
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
