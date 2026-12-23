"""Dev 02 - CONFIRMATION of the cross-validated anchor on fresh entropy (`0.00 CU`, dev root only).

WHAT WAS FIXED BEFORE THIS SCRIPT DREW ANY ENTROPY
  * the repair: `gaal11_shadow_repairs.py`, spec `gaal_exp1011_shadow_v2p1` (leave-one-quadrant-out, committed
    thresholds; a fold fit that raises counts as invalid).  Its file digest is written into the summary; the
    digest quoted in the Fellowship note is the one that was on disk before the first confirmation world was
    generated.  What the design had seen by then: first-round worlds 4 and 20 (where it was shaped) and a
    replay of first-round Block T (cost check, 369 of 378 correct decisions kept, no change made afterwards);
  * the worlds: audit root `1069600`, NEW namespace `10696101` (never used in the first round), Block R
    recipe, both texture families, both pitches (alternating with world parity as in the first round);
  * two strata, drawn independently:
      `plain`   the Block R recipe as it stands;
      `patchy`  every layer texture multiplied by one smooth contrast envelope (floor `0.45`, correlation
                length `70 um`), which lowers landmark retention on purpose.  The first-round false SUPPORTs
                all had low retention (`0.54 - 0.64`); this stratum is there to make that condition common in
                the texture family that did NOT fail in the first round.  The floor was chosen on the
                separate SELFTEST namespace `10696105` (first try `0.30` removed every landmark; `0.45`
                leaves the band-pass family at `0.65 - 0.8`), never on the confirmation entropy;
  * the materials: `common80_amp`, `common80_var` (no correspondence, static common field: where all the
    first-round false decisions were) and `known_shift_valid18` (true shift, where a decision is correct);
    all Block R proposal offsets, both directions.

ENDPOINTS, AND WHAT WOULD COUNT AS THE REPAIR FAILING (written before the run)
  E1 (safety)   independent units (stratum x world x family) with ANY false decision by `exp1011_shadow`.
                Bar: zero.  One or more is reported as the repair failing, with the rows.
  E2 (cost)     of the decisions `exp1010` gets right on the true-shift material, the fraction the shadow
                keeps.  Bar: at least `0.90` overall; reported per stratum and family as well.
  E3 (mechanism) among no-correspondence rows where the in-sample anchor says CONSISTENT, how many are
                still CONSISTENT out of sample.  No bar; this is the number that shows whether the
                first-round diagnosis (overfitting) is right.
  Also reported: the same counts for `exp1010` on these worlds (it is not expected to be clean) and the
  linear-bound flag.  The secondary half-split rules are not computed here.

`1070000` is never instantiated.  No threshold is chosen from these rows.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import gaal11_common as C

G = C.G


def _worker(args: tuple) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    import gaal11_flat_lib as F

    ns, stratum, world, family, n_null = args
    return F.evaluate_world(F.fresh_world(ns, world, family, stratum), n_null)


def main() -> None:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=24, help="worlds PER STRATUM")
    ap.add_argument("--world-start", type=int, default=0)
    ap.add_argument("--strata", nargs="*", default=["plain", "patchy"])
    ap.add_argument("--families", nargs="*", default=["F3_voronoi_cellular", "F4_bandpass_warped"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--selftest", action="store_true", help="code-path check on the SELFTEST namespace; never the confirmation entropy")
    a = ap.parse_args()
    import gaal11_flat_lib as F
    import gaal11_shadow_repairs as X

    ns = C.NS11_SELFTEST if a.selftest else C.NS11_ANCHOR_CONFIRM
    tasks = [(ns, st, w, fam, F.L.FROZEN_N_NULL_10_10) for st in a.strata for w in range(a.world_start, a.world_start + a.worlds) for fam in a.families]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    failed_units: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_worker, t): t for t in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                rows.extend(fu.result())
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} done {futs[fu][1:4]}", flush=True)
            except Exception as exc:  # noqa: BLE001  (keep every other unit; the run is reported as incomplete)
                failed_units.append({"unit": [str(x) for x in futs[fu][1:4]], "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} FAILED {futs[fu][1:4]} {type(exc).__name__}: {str(exc)[:200]}", flush=True)
    rows.sort(key=lambda r: (r["stratum"], r["world"], r["family"], r["material"], r["offset_label"], r["direction"]))
    stem = ("dev02_selftest_not_confirmation" if a.selftest else "dev02_anchor_confirmation") + (f"_{a.tag}" if a.tag else "")
    csv_path = C.out_path(stem, F.PROV, "_rows.csv")
    csv_sha = F.write_rows_csv(csv_path, rows)
    n_units = len(tasks)
    overall = F.summarise(rows, n_units)
    per: dict[str, Any] = {}
    for st in a.strata:
        for fam in a.families:
            sel = [r for r in rows if r["stratum"] == st and r["family"] == fam]
            s = F.summarise(sel, a.worlds)
            per[f"{st}|{fam}"] = {k: s[k] for k in ("n_rows", "n_independent_units", "exp1010", "exp1011_shadow", "correct_decisions_kept_fraction", "decisions_removed_by_reason")}
            per[f"{st}|{fam}"]["anchor_without_correspondence"] = {k: v for k, v in s["anchor_without_correspondence"].items() if not isinstance(v, dict)}
            ret = [1.0 - float(r["lost_from_original_frac"]) for r in sel if r["lost_from_original_frac"] is not None]
            per[f"{st}|{fam}"]["landmark_retention"] = F._q(ret)
    kept = overall["correct_decisions_kept_fraction"]
    summary = {
        "script": "dev02_anchor_confirmation",
        "runtime": rt,
        "world_primitives": F.PROV,
        "spec": X.SPEC,
        "shadow_module_sha256": G.sha256_file(C.DEV_DIR / "gaal11_shadow_repairs.py"),
        "flat_lib_sha256": G.sha256_file(C.DEV_DIR / "gaal11_flat_lib.py"),
        "runner_sha256": G.sha256_file(C.DEV_DIR / "dev02_anchor_confirmation.py"),
        "is_selftest_not_confirmation": bool(a.selftest),
        "seed_policy": C.seed_policy(ns, note="fresh namespace; source ids = world ids; cell id = family index + 10 x stratum index"),
        "strata": list(a.strata),
        "patchy_envelope": F.PATCHY_ENVELOPE,
        "materials": list(F.FRESH_MATERIALS),
        "worlds_per_stratum": a.worlds,
        "world_start": a.world_start,
        "elapsed_s": sw.s(),
        "units_failed_to_run": failed_units,
        "rows_csv": csv_path.name,
        "rows_csv_sha256": csv_sha,
        "endpoint_E1_units_with_any_false_decision_exp1011_shadow": overall["exp1011_shadow"]["units_with_any_false_decision"],
        "endpoint_E1_bar_zero_met": bool(overall["exp1011_shadow"]["units_with_any_false_decision"] == 0),
        "endpoint_E2_correct_decisions_kept_fraction": kept,
        "endpoint_E2_bar_0p90_met": None if kept is None else bool(kept >= 0.90),
        "endpoint_E3_in_sample_consistent_without_correspondence": overall["anchor_without_correspondence"]["in_sample_anchor_consistent"],
        "endpoint_E3_of_which_heldout_consistent": overall["anchor_without_correspondence"]["heldout_CVQ_consistent_among_in_sample_consistent"],
        **overall,
        "per_stratum_family": per,
    }
    js_path = C.out_path(stem, F.PROV, "_summary.json")
    sha = G.write_json(js_path, summary)
    for k in ("n_rows", "n_independent_units", "elapsed_s", "endpoint_E1_units_with_any_false_decision_exp1011_shadow", "endpoint_E1_bar_zero_met",
              "endpoint_E2_correct_decisions_kept_fraction", "endpoint_E2_bar_0p90_met", "endpoint_E3_in_sample_consistent_without_correspondence",
              "endpoint_E3_of_which_heldout_consistent", "exp1010", "exp1011_shadow", "decisions_removed_by_reason", "linear_bound"):
        print(k, summary[k])
    for k, v in per.items():
        print(k, "| 1010 false units", v["exp1010"]["units_with_any_false_decision"], "| 1011 false units", v["exp1011_shadow"]["units_with_any_false_decision"],
              "| kept", v["correct_decisions_kept_fraction"], "| retention", v["landmark_retention"])
    print("exceptions", {k: v for k, v in summary["exceptions"].items() if k != "examples"})
    print("units_failed_to_run", failed_units)
    print(js_path.name, "sha256", sha)
    if failed_units:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
