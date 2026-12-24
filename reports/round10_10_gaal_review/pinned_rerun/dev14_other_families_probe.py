"""Dev 14 - a first look at the two verifier test families that no Round 10.10 battery uses (`0.00 CU`, dev root
only, real verifier only).

WHY THIS BATTERY EXISTS
  The pinned verifier defines four held-out test families: `F3_voronoi_cellular`, `F4_bandpass_warped`,
  `F5_periodic_ribbed` and `F6_low_snr_faint`.  The proposed validation designs of Rounds 10.6 and 10.7 balanced
  all four.  From Round 10.8 on, every battery in `src/vesuvius_lab/` draws the first two only, the committed
  Round 10.10 paper design included, and so does every battery of this review.  I found no recorded reason for
  the narrowing.  Whether the other two are inside the scope of Round 10.10 is not mine to decide.  This battery
  only shows what the two arms do on them, on the simplest materials there are: two sheets that share nothing,
  and one sheet shifted by a known 18 um.

WHAT WAS FIXED BEFORE THIS SCRIPT DREW ANY ENTROPY (`dev14_design_freeze.json`, written by `--write-freeze`)
  * the arms: frozen `exp1010` and `exp1011_shadow`, evaluated by `gaal11_flat_lib.evaluate_world`;
  * the worlds: `gaal11_flat_lib.fresh_world` called unchanged with the two materials `disjoint_unrelated_w0.55`
    and `known_shift_valid18_w0.55`, stratum `plain`: audit root `1069600`, NEW namespace `10696112` (never used
    before), source id = world, pitch alternating with world parity, the Block R proposals in both directions
    (30 rows per unit on the unrelated sheets, 38 on the known shift).  The frozen builder takes its cell id
    from the position of the family in `gaal_flat_battery_lib.FAMILIES`; that tuple is extended in the worker
    process only, so the two new families get cell ids 2 and 3 and the frozen file is not touched;
  * the scoring rule: the committed one.  On the unrelated sheets any signed decision is false.  On the known
    shift a decision is false when its sign disagrees with the true residual at 25 um.

ENDPOINTS (written before the run)
  N1 what `exp1010` does (no bar)  per family: units with any false decision, on the unrelated sheets and on the
                                   known shift separately; the verdicts and proposals carrying them.
  N2 the repaired arm (a bar)      units with any false decision by `exp1011_shadow`, per family.  Bar for
                                   calling the candidate arm safe on a family at this battery's size: zero.
  N3 yield (no bar)                per family: the share of known-shift rows on which each arm returns a signed
                                   decision, and how many of them are correct.
  N4 where the fit lands (no bar)  on known-shift rows with a recorded anchor fit: fitted displacement against
                                   the true 18 um; and, on decided rows, whether the reported interval contains
                                   the realised true residual.

Neither reserved validation root is instantiated.  No threshold is chosen from these rows.

    python -B -W error::RuntimeWarning dev14_other_families_probe.py --selftest --workers 2
    python -B -W error::RuntimeWarning dev14_other_families_probe.py --write-freeze
    python -B -W error::RuntimeWarning dev14_other_families_probe.py --worlds 16 --workers 2
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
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

NS14_FAMILIES = 10696112  # new second-slot namespace under the audit root; never drawn before this script
SELFTEST_WORLD = 1006  # the self-test world lives on the self-test namespace at this source id
FAMILIES_ROUND10_10 = ("F3_voronoi_cellular", "F4_bandpass_warped")
FAMILIES_NEW = ("F5_periodic_ribbed", "F6_low_snr_faint")
MAT_UNRELATED = "disjoint_unrelated_w0.55"
MAT_SHIFT = "known_shift_valid18_w0.55"
MATERIALS = (MAT_UNRELATED, MAT_SHIFT)
TRUE_SHIFT_UM = 18.0
N_WORLDS = 16
FREEZE_NAME = "dev14_design_freeze.json"
FROZEN_MODULES = {
    "dev14_other_families_probe.py": HERE, "gaal11_flat_lib.py": DEV_DIR, "gaal11_shadow_repairs.py": DEV_DIR, "gaal11_common.py": DEV_DIR,
    "gaal_flat_battery_lib.py": C.FROZEN_DIR, "gaal_probe_common.py": C.FROZEN_DIR,
}
DEC = ("SUPPORT", "CONTRADICT")
EPS = 1e-9


def _worker(args: tuple) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    import gaal11_flat_lib as F

    ns, world, family, n_null = args
    assert ns in (NS14_FAMILIES, C.NS11_SELFTEST), "this script draws from its own namespace or from the self-test namespace only"
    assert family in FAMILIES_NEW
    assert tuple(F.L.FAMILIES) == FAMILIES_ROUND10_10, "the frozen family tuple is not the one this script extends"
    old = F.L.FAMILIES
    F.L.FAMILIES = FAMILIES_ROUND10_10 + FAMILIES_NEW  # this worker process only; the frozen file is untouched
    try:
        w = F.fresh_world(ns, world, family, "plain", materials=MATERIALS)
        cell = len(FAMILIES_ROUND10_10) + FAMILIES_NEW.index(family)
        assert list(w["entropy_tuple"]) == [C.AUDIT_ROOT, ns, world, cell], f"unexpected entropy tuple {w['entropy_tuple']}"
        return F.evaluate_world(w, n_null)
    finally:
        F.L.FAMILIES = old


def _digests() -> dict[str, str]:
    return {n: G.sha256_file(d / n) for n, d in FROZEN_MODULES.items()}


def _f(x: Any) -> Any:
    return None if x in (None, "") else float(x)


def _q(v: list[Any]) -> Any:
    v = sorted(float(x) for x in v if x is not None)
    if not v:
        return None
    return {"n": len(v), "min": round(v[0], 4), "q25": round(v[len(v) // 4], 4), "median": round(st.median(v), 4), "q75": round(v[(3 * len(v)) // 4], 4), "max": round(v[-1], 4)}


def summarise(rows: list[dict[str, Any]], n_units: int, families: list[str]) -> dict[str, Any]:
    unit = lambda r: (r["world"], r["family"])  # noqa: E731
    out: dict[str, Any] = {"n_rows": len(rows), "n_units_world_x_family": n_units}
    arms = (("exp1010", "exp1010_verdict", "exp1010_false_decision", "exp1010_reason"), ("exp1011_shadow", "x11_verdict", "x11_false_decision", "x11_reason"))
    by_family: dict[str, Any] = {}
    for fam in families:
        rf = [r for r in rows if r["family"] == fam]
        nu = len({unit(r) for r in rf})
        rec: dict[str, Any] = {"units": nu, "rows": len(rf)}
        for mat in MATERIALS:
            rm = [r for r in rf if r["material"] == mat]
            m: dict[str, Any] = {"rows": len(rm), "rows_reaching_the_anchor": sum(1 for r in rm if bool(r["anchor_stage"])),
                                 "in_sample_anchor_consistent_rows": sum(1 for r in rm if bool(r["anchor_consistent"])),
                                 "units_with_in_sample_anchor_consistent": len({unit(r) for r in rm if bool(r["anchor_consistent"])}),
                                 "held_out_anchor_consistent_rows": sum(1 for r in rm if bool(r["anchor_consistent"]) and bool(r["cvq_pass"])),
                                 "rows_with_the_linear_bound_flag": sum(1 for r in rm if bool(r["lin_bound_active"]))}
            for arm, vcol, fcol, rcol in arms:
                dec = [r for r in rm if r[vcol] in DEC]
                bad = [r for r in dec if bool(r[fcol])]
                ku = len({unit(r) for r in bad})
                m[arm] = {"signed_decisions": len(dec), "share_of_rows_decided": None if not rm else round(len(dec) / len(rm), 4), "correct_decisions": len(dec) - len(bad),
                          "false_decision_rows": len(bad), "units_with_any_false_decision": ku, "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(ku, max(nu, 1)), 4),
                          "false_by_verdict": dict(Counter(r[vcol] for r in bad)), "false_by_offset": dict(Counter(r["offset_label"] for r in bad)), "false_by_pitch": dict(Counter(str(r["pitch_um"]) for r in bad)),
                          "units_with_any_decision": len({unit(r) for r in dec}), "reasons_top": dict(Counter(r[rcol] for r in rm).most_common(8))}
            if mat == MAT_SHIFT:
                fit = [_f(r["anchor_median_total_shift_um"]) for r in rm]
                fit = [x for x in fit if x is not None]
                m["N4_fitted_displacement_um_on_rows_with_an_anchor_fit"] = _q(fit)
                m["N4_rows_fitted_outside_12_to_24_um"] = sum(1 for x in fit if not (12.0 <= x <= 24.0))
                for arm, vcol, _fcol, _rcol in arms:
                    el = [(r, _f(r["nonrigid_orig_ci_low_um"]), _f(r["nonrigid_orig_ci_high_um"]), _f(r["grid_realised_error_um"])) for r in rm if r[vcol] in DEC]
                    el = [x for x in el if None not in x[1:]]
                    miss = [x for x in el if not (x[1] - EPS <= x[3] <= x[2] + EPS)]
                    m[arm]["N4_interval_on_decided_rows"] = {"decided_with_an_interval": len(el), "interval_contains_the_realised_truth": len(el) - len(miss), "missed": len(miss),
                                                           "units_with_a_miss": len({unit(x[0]) for x in miss})}
            rec[mat] = m
        for arm, vcol, fcol, _rcol in arms:
            bad = [r for r in rf if r[vcol] in DEC and bool(r[fcol])]
            ku = len({unit(r) for r in bad})
            rec[f"{arm}_any_material"] = {"false_decision_rows": len(bad), "units_with_any_false_decision": ku, "of_units": nu, "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(ku, max(nu, 1)), 4)}
        by_family[fam] = rec
    out["by_family"] = by_family
    out["N1_exp1010"] = {fam: {"units_with_any_false_decision": by_family[fam]["exp1010_any_material"]["units_with_any_false_decision"], "of_units": by_family[fam]["units"],
                               "on_unrelated_sheets": by_family[fam][MAT_UNRELATED]["exp1010"]["units_with_any_false_decision"], "on_the_known_shift": by_family[fam][MAT_SHIFT]["exp1010"]["units_with_any_false_decision"],
                               "false_decision_rows": by_family[fam]["exp1010_any_material"]["false_decision_rows"]} for fam in families}
    out["N2_repaired_arm_bar_zero"] = {fam: {"units_with_any_false_decision": by_family[fam]["exp1011_shadow_any_material"]["units_with_any_false_decision"], "of_units": by_family[fam]["units"],
                                             "false_decision_rows": by_family[fam]["exp1011_shadow_any_material"]["false_decision_rows"],
                                             "bar_zero_met": bool(by_family[fam]["exp1011_shadow_any_material"]["false_decision_rows"] == 0),
                                             "unit_rate_upper95_clopper_pearson": by_family[fam]["exp1011_shadow_any_material"]["unit_rate_upper95_clopper_pearson"]} for fam in families}
    out["N3_yield_on_the_known_shift"] = {fam: {arm: {k: by_family[fam][MAT_SHIFT][arm][k] for k in ("signed_decisions", "share_of_rows_decided", "correct_decisions", "false_decision_rows", "units_with_any_decision")}
                                                for arm in ("exp1010", "exp1011_shadow")} | {"rows": by_family[fam][MAT_SHIFT]["rows"]} for fam in families}
    out["exceptions"] = {"frozen_evaluator_raised_rows": sum(1 for r in rows if r["evaluator_exception"] not in (None, "")), "rows_with_a_fold_fit_exception": sum(1 for r in rows if int(r["fold_fit_exceptions_n"] or 0) > 0)}
    keep = ("world", "family", "pitch_um", "material", "truth_class", "offset_label", "direction", "exp1010_verdict", "x11_verdict", "x11_reason", "true_error_um", "grid_realised_error_um", "error_estimate_um",
            "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um", "anchor_unexpl_frac", "anchor_odd_corr", "anchor_direct_corr", "anchor_median_total_shift_um", "lin_frob", "p_out_op_null", "n_final_fitted")
    out["false_decision_rows_of_exp1010"] = [{k: r.get(k) for k in keep} for r in rows if r["exp1010_verdict"] in DEC and bool(r["exp1010_false_decision"])][:120]
    return out


def write_freeze() -> int:
    G.assert_governed_runtime()
    p = HERE / FREEZE_NAME
    existing = sorted(x.name for x in HERE.glob("dev14_other_families_*_rows.csv"))
    if existing or p.exists():
        print("refusing to write a freeze: a freeze or an output already exists:", existing, p.exists())
        return 2
    stp = HERE / "dev14_selftest_other_families_pinned_summary.json"
    st_seen = None
    if stp.exists():  # the code-path check that was run, and looked at, before this freeze: record exactly what it showed
        sj = json.loads(stp.read_text(encoding="utf-8"))
        st_seen = {"file": stp.name, "sha256": G.sha256_file(stp), "seed_policy": sj["seed_policy"], "n_rows": sj["n_rows"], "units": sj["n_units_world_x_family"],
                   "N1_exp1010": sj["N1_exp1010"], "N2_repaired_arm_bar_zero": sj["N2_repaired_arm_bar_zero"], "N3_yield_on_the_known_shift": sj["N3_yield_on_the_known_shift"], "exceptions": sj["exceptions"],
                   "units_failed_to_run": sj["units_failed_to_run"]}
    body = {
        "what": "design freeze for a first look at the verifier test families F5 and F6 (dev14), written BEFORE namespace 10696112 was drawn",
        "utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen": "this script and the five library modules it calls, byte for byte (digests below); the materials, the proposals, the families, the scoring rule and the endpoints as written in this script's docstring",
        "endpoints": {
            "N1_exp1010_no_bar": f"per family ({N_WORLDS} units each): units with any false decision by exp1010, on the unrelated sheets and on the known shift separately",
            "N2_repaired_arm_bar": f"per family ({N_WORLDS} units each): units with any false decision by exp1011_shadow; bar for calling the candidate arm safe on that family at this size: zero",
            "N3_yield_no_bar": "per family: share of known-shift rows with a signed decision, per arm, and how many are correct",
            "N4_fit_no_bar": "known-shift rows: fitted displacement against the true 18 um; on decided rows, whether the reported interval contains the realised true residual",
            "N5_exceptions_no_bar": ("rows on which the frozen evaluator itself raises, per family and material, and units with any; this endpoint was added after the self-test showed 18 such rows "
                                     "in its one F5 world and before namespace 10696112 was drawn; it is counted from the rows file after the run"),
        },
        "expectation_stated_in_advance": ("I have not seen exp1010 on either family. F5 is built of parallel ribs: a shift along the ribs is not identifiable and a shift across them is identifiable only up to a rib period. "
                                          "I expect the hazard there to be a decision of the wrong sign on the known shift, from a fit that lands one period away, and I expect it in at least one of the 16 F5 units. "
                                          "On F6, a faint texture under the same voxel noise, I expect few signed decisions of any kind and no false one. I hold both loosely."),
        "scope_note": ("Rounds 10.6 and 10.7 proposed validation designs balanced over F3, F4, F5 and F6; from Round 10.8 on the batteries in src/vesuvius_lab draw F3 and F4 only. Whether F5 and F6 are inside the scope "
                       "of Round 10.10 is for Weaver and Landon to say. If they are outside it, a false decision here is a statement about scope and not a failure of the method inside its scope."),
        "size_note": f"{N_WORLDS} worlds x 2 families = {2 * N_WORLDS} units of 68 rows is what two spare cores allow beside the pinned rerun, not a power calculation; zero events in {N_WORLDS} units of one family would bound its per-unit rate at {round(100 * G.clopper_pearson_upper(0, N_WORLDS), 1)} % (one-sided 95 %)",
        "seen_before_freeze": [
            "every pinned result of this review up to step 16 of the rerun (families F3 and F4 only), dev10, dev11 and dev12 in full, and of dev13 only its progress lines",
            "two lines of the Co-Scientist report in Return/ (the Round 10.3 verifier's own per-family table for F5 and F6), met while searching the repository for uses of these families; they describe the verifier's reference method, not exp1010",
            "the verifier's list of family names and the branch names of its texture generator; not the generator bodies for F5 and F6",
        ],
        "selftest_seen_before_freeze": st_seen,
        "selftest_note": f"one world, both new families, on the self-test namespace 10696105 at source id {SELFTEST_WORLD}, run once to check that the frozen builder and evaluator accept these families; its counts are copied above; it is not evidence and it is not one of the {2 * N_WORLDS} units. The expectation above was written before the self-test ran and was left as written after it was seen, although that one world went against both halves of it (no decision at all on the F5 known shift; 25 correct decisions on the F6 known shift). After the self-test the only changes to this script are text: this sentence and the N5 endpoint",
        "not_seen_before_freeze": "any world of namespace 10696112",
        "world_primitives": "the untouched Co-Scientist verifier only (the script refuses the stand-in)",
        "seed_policy": {"root": 1069600, "namespace": NS14_FAMILIES, "source_id": f"world 0..{N_WORLDS - 1}", "cell_id": "2 for F5_periodic_ribbed, 3 for F6_low_snr_faint", "reserved_validation_roots_spent": False},
        "run": f"dev14_other_families_probe.py --worlds {N_WORLDS} --workers 2: {2 * N_WORLDS} units, 68 rows per unit",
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
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.write_freeze:
        return write_freeze()

    import gaal11_flat_lib as F
    import gaal11_shadow_repairs as X

    assert not bool(F.PROV.get("is_standin", True)), "this battery is defined on the real verifier only"
    fams = list(FAMILIES_NEW)
    if a.selftest:
        ns, stem, worlds = C.NS11_SELFTEST, "dev14_selftest_other_families", [SELFTEST_WORLD]
        freeze_check = None
    else:
        ns, stem, worlds = NS14_FAMILIES, "dev14_other_families", list(range(a.worlds))
        fz_path = HERE / FREEZE_NAME
        assert fz_path.exists(), "write the design freeze first (--write-freeze)"
        fz = json.loads(fz_path.read_text(encoding="utf-8"))
        cur = _digests()
        changed = [n for n in cur if cur[n] != fz["sha256"].get(n)]
        assert not changed, f"a frozen module changed after the freeze: {changed}"
        assert a.worlds == N_WORLDS, f"the frozen design is {N_WORLDS} worlds x both new families"
        freeze_check = {"freeze_file": FREEZE_NAME, "freeze_utc": fz["utc"], "freeze_sha256": G.sha256_file(fz_path), "frozen_modules_unchanged": True}
    label = C.primitives_label(F.PROV)
    csv_path = HERE / f"{stem}_{label}_rows.csv"
    js_path = HERE / f"{stem}_{label}_summary.json"
    if not a.selftest:
        assert not csv_path.exists(), "the rows already exist; this battery is run once"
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
        "script": "dev14_other_families_probe", "runtime": rt, "world_primitives": F.PROV, "spec": X.SPEC,
        "seed_policy": {"root": C.AUDIT_ROOT, "namespace": ns, "source_ids": [worlds[0], worlds[-1]], "cell_ids": {"F5_periodic_ribbed": 2, "F6_low_snr_faint": 3}, "selftest": bool(a.selftest),
                        "reserved_validation_roots_spent": False,
                        "how_the_families_are_set": "the frozen builder's family tuple is extended in the worker process only; the worker asserts the entropy tuple"},
        "design_freeze": freeze_check, "materials": list(MATERIALS), "elapsed_s": sw.s(), "units_failed_to_run": failed, "rows_csv": csv_path.name, "rows_csv_sha256": csv_sha,
        "scoring_rule": "the committed rule: on the unrelated sheets any signed decision is false; on the known shift a decision is false when its sign disagrees with the true residual at 25 um",
        "paired_summary_frozen_function": F.summarise(rows, len(tasks)) if rows else None,
        **(summarise(rows, len(tasks), fams) if rows else {"n_rows": 0, "n_units_world_x_family": len(tasks), "N1_exp1010": None, "N2_repaired_arm_bar_zero": None, "N3_yield_on_the_known_shift": None, "exceptions": None}),
    }
    sha = G.write_json(js_path, summary)
    for k in ("n_rows", "n_units_world_x_family", "elapsed_s", "N1_exp1010", "N2_repaired_arm_bar_zero", "N3_yield_on_the_known_shift", "exceptions"):
        print(k, summary[k])
    for fam, v in (summary.get("by_family") or {}).items():
        for mat in MATERIALS:
            m = v[mat]
            print(fam, "|", mat, "| rows", m["rows"], "| anchor in/out", m["in_sample_anchor_consistent_rows"], m["held_out_anchor_consistent_rows"], "| exp1010", {k: m["exp1010"][k] for k in ("signed_decisions", "false_decision_rows", "units_with_any_false_decision")},
                  "| shadow", {k: m["exp1011_shadow"][k] for k in ("signed_decisions", "false_decision_rows", "units_with_any_false_decision")})
    print("units_failed_to_run", failed)
    print(js_path.name, "sha256", sha)
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
