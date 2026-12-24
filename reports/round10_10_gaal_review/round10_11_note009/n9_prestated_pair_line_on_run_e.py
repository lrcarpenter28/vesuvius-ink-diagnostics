"""PREDICTIONS WRITTEN BEFORE ANY ROW OF RUN E WAS READ: the station-pair lag line of section 4.6 on the worlds of Run E (`0.00 CU`).

What this is.  `n9_posthoc_station_pair_lag_trend.py` fitted, on every world of Run C,

    lag(separation) = d + s * separation

to the lags of best match of the four outer-station pairs.  On those worlds (seen, post hoc) the trend share told an oblique
shared structure from a displaced sheet, and `d`, the lag at zero separation, read about zero on the first and the labelled shift
on the second.  All of that was read after the fact.

Run E is a second, independent draw of Run C's design (namespace `10696117`).  Its worlds were drawn by the frozen battery, and
when this file was written the battery was still running: no row of it existed as a row table and I had read no part file.  So
the same reading can be made once on worlds I have not looked at, with the numbers I expect written down first.

What this is not.  It is not a guard, not an arm, and not a third design.  It builds no layer, gives no verdict and reads no row
verdict of Run E.  The freeze of Run E says that no further design follows that run, and none does: these are predictions about
a description, with no bar of Note 008 attached to them.  If they fail, the lead of sections 4.6 and 7.8 is weaker than it looks.

What it does.
  * `--write-predictions` writes the predictions file once, with the UTC time, the digests of this script and of the trend
    script, and the statement that the row table of Run E does not exist yet.  It refuses to run if that table exists, and it
    refuses to overwrite.
  * a plain run needs the predictions file and the finished row table of Run E.  It builds every world of Run E again with the
    frozen builder (no new entropy), checks every rebuilt volume against the SHA-256 prefix the battery recorded, and makes
    the reading with the functions of the trend script, imported and not copied: same planes, same pair search (5 voxels),
    same line.  The same counting code is applied to the stored entries of Run C, so the two columns are computed alike.

Counting rules, fixed here.
  * trend share above the limit 0.4 means the line is defined and its share exceeds 0.4; an undefined line is not above.
  * the lag at zero separation is `intercept_d_um` of the trend script: the line's value at zero, along the outermost lag.
    One voxel is the pitch of the unit.  An undefined line has no intercept and is counted on its own line.
  * a displaced sheet's label is the `true_shift_um` of the builder.

    python -B -W error::RuntimeWarning n9_prestated_pair_line_on_run_e.py --write-predictions
    python -B -W error::RuntimeWarning n9_prestated_pair_line_on_run_e.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402
import n9_posthoc_station_pair_lag_trend as SP  # noqa: E402  (its plane reader, pair search and line are reused unchanged)
import n9_span_guard_confirmation as RC  # noqa: E402  (frozen module: its world builder is reused, nothing is evaluated)

G = A.G
NS_RUN_E = 10696117  # the namespace of the frozen battery `n9_span_guard_v2_confirmation.py`; this script draws nothing new
STEM = "n9_prestated_pair_line_on_run_e"
ROWS_E = HERE / "n9_span_guard_v2_confirmation_rows.csv"
FREEZE_E = HERE / "n9_guard_v2_confirm_design_freeze.json"
RUN_C_JSON = HERE / "n9_posthoc_station_pair_lag_trend.json"
PRED = HERE / f"{STEM}_predictions.json"
OUT = HERE / f"{STEM}.json"
SHARE_LIMIT = 0.4
ERR_UM = 3.0

# (key, what is counted, the count on Run C (seen), the direction, the predicted bound on Run E)
PREDICTIONS = (
    ("I1a", "oblique unit-materials whose trend share is above 0.4", "575 of 576", "at_least", 565),
    ("I1b", "displaced-sheet unit-materials whose trend share is at or below 0.4", "288 of 288", "at_least", 284),
    ("I2a", "oblique unit-materials at 80 % of the variance whose lag at zero separation is one voxel or more", "0 of 480", "at_most", 3),
    ("I2b", "oblique unit-materials at 50 % of the variance whose lag at zero separation is one voxel or more", "4 of 96", "at_most", 10),
    ("I3a", "displaced-sheet unit-materials whose lag at zero separation is more than 3 um from the label", "8 of 288", "at_most", 16),
    ("I3b", "displaced-sheet unit-materials whose lag at zero separation is under one voxel", "1 of 288", "at_most", 4),
    ("I4", "mixture unit-materials whose lag at zero separation is within 3 um of the real 18 um shift (where I expect the line to fail)", "8 of 96", "at_most", 20),
)
EXPECTED_TEXT = (
    "I expect the misses of I1a at 0.5 um per voxel, where the lowest trend share on Run C was 0.403, and at half the variance. "
    "I2a and I3a are the two that matter for the lead: if more than 3 oblique unit-materials at 80 % of the variance read a lag at zero separation of one voxel or more, "
    "or more than 16 displaced ones read more than 3 um off the label, the line does not tell the two apart as cleanly on fresh worlds as it did on seen ones, and I will say so. "
    "I4 is a failure I expect: one best match per pair cannot hold two materials."
)


def reading(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """The seven counts, from entries in the format of the trend script.  Used for Run C's stored entries and for Run E's."""
    def defined(e: dict[str, Any]) -> bool:
        return bool(e["trend"].get("defined"))

    def d_um(e: dict[str, Any]) -> float:
        return float(e["trend"]["intercept_d_um"])

    obl = [e for e in entries if e["group"] == "oblique shared structure"]
    real = [e for e in entries if e["group"] == "real sheet displacement"]
    mix = [e for e in entries if e["group"].startswith("mixture")]
    o80, o50 = [e for e in obl if "common80" in e["material"]], [e for e in obl if "common50" in e["material"]]
    assert len(o80) + len(o50) == len(obl)

    def units(es: list[dict[str, Any]]) -> int:
        return len({(e["world"], e["family"]) for e in es})

    def big(es: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [e for e in es if defined(e) and abs(d_um(e)) >= float(e["pitch_um"])]

    off = [e for e in real if defined(e) and abs(d_um(e) - float(e["true_shift_um"])) > ERR_UM]
    small = [e for e in real if defined(e) and abs(d_um(e)) < float(e["pitch_um"])]
    below = [e for e in obl if not (defined(e) and float(e["trend"]["trend_share"]) > SHARE_LIMIT)]

    def lst(es: list[dict[str, Any]]) -> list[str]:
        return [f"w{e['world']} {e['family'][:2]} {e['material']} share {e['trend'].get('trend_share')} d {e['trend'].get('intercept_d_um')} um" for e in es][:40]

    return {
        "unit_materials": {"oblique": len(obl), "oblique_80": len(o80), "oblique_50": len(o50), "displaced": len(real), "mixture": len(mix)}, "units": units(entries),
        "lines_not_defined": {"oblique": sum(1 for e in obl if not defined(e)), "displaced": sum(1 for e in real if not defined(e)), "mixture": sum(1 for e in mix if not defined(e))},
        "a_pair_on_the_search_boundary": {"oblique": sum(1 for e in obl if any(p["on_search_boundary"] for p in e["pairs"])), "displaced": sum(1 for e in real if any(p["on_search_boundary"] for p in e["pairs"]))},
        "I1a": len(obl) - len(below), "I1a_misses_listed": lst(below), "I1a_units_with_a_miss": units(below),
        "I1b": sum(1 for e in real if defined(e) and float(e["trend"]["trend_share"]) <= SHARE_LIMIT),
        "I2a": len(big(o80)), "I2a_listed": lst(big(o80)), "I2a_units": units(big(o80)),
        "I2b": len(big(o50)), "I2b_listed": lst(big(o50)), "I2b_units": units(big(o50)),
        "I3a": len(off), "I3a_listed": lst(off), "I3a_units": units(off),
        "I3b": len(small), "I3b_listed": lst(small),
        "I4": sum(1 for e in mix if defined(e) and abs(d_um(e) - 18.0) <= ERR_UM),
        "abs_lag_at_zero_separation_vx__oblique_80": SP._q([abs(d_um(e)) / float(e["pitch_um"]) for e in o80 if defined(e)]),
        "abs_lag_at_zero_separation_vx__oblique_50": SP._q([abs(d_um(e)) / float(e["pitch_um"]) for e in o50 if defined(e)]),
        "lag_at_zero_separation_minus_label_um__displaced": SP._q([d_um(e) - float(e["true_shift_um"]) for e in real if defined(e)]),
        "trend_share__oblique": SP._q([float(e["trend"]["trend_share"]) for e in obl if defined(e)]),
        "trend_share__displaced": SP._q([float(e["trend"]["trend_share"]) for e in real if defined(e)]),
        "lag_at_zero_separation_um__mixture": SP._q([d_um(e) for e in mix if defined(e)]),
    }


def write_predictions() -> int:
    assert not ROWS_E.exists(), "the row table of Run E exists: these predictions can no longer be written before it"
    assert not PRED.exists(), "the predictions file exists; it is written once"
    assert not OUT.exists()
    run_c = json.loads(RUN_C_JSON.read_text(encoding="utf-8"))
    seen = reading(run_c["entries"])
    doc = {
        "what": "predictions for the station-pair lag line on the worlds of Run E, written before the row table of Run E existed and before any part file of it was read",
        "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "predictions about a description; no bar of Note 008 applies; not a guard, not an arm, not a third design",
        "row_table_of_run_e_present_when_written": ROWS_E.exists(),
        "namespace_of_run_e": NS_RUN_E, "run_e_design_freeze_sha256": G.sha256_file(FREEZE_E),
        "share_limit": SHARE_LIMIT, "error_limit_um": ERR_UM, "search_vx": SP.SEARCH_VX, "station_offsets_vx": list(SP.NU_VX), "target_disk_radius_um": SP.TARGET_RADIUS_UM,
        "predictions": [{"key": k, "counted": what, "on_run_c_seen": c, "direction": d, "bound_on_run_e": b} for k, what, c, d, b in PREDICTIONS],
        "what_i_expect_in_words": EXPECTED_TEXT,
        "the_same_counts_on_run_c_by_this_code": {k: seen[k] for k in ("unit_materials", "lines_not_defined", "I1a", "I1b", "I2a", "I2b", "I3a", "I3b", "I4")},
        "module_sha256": {p.name: G.sha256_file(p) for p in (Path(__file__).resolve(), HERE / "n9_posthoc_station_pair_lag_trend.py", HERE / "n9_span_guard_confirmation.py")},
        "run_c_trend_json_sha256": G.sha256_file(RUN_C_JSON),
    }
    sha = G.write_json(PRED, doc)
    print(json.dumps(doc, indent=1))
    print(PRED.name, "sha256", sha)
    return 0


def run() -> int:
    runtime = G.assert_governed_runtime()
    import gaal11_flat_lib as F

    L = F.L
    assert PRED.exists(), "write the predictions first"
    pred = json.loads(PRED.read_text(encoding="utf-8"))
    assert pred["row_table_of_run_e_present_when_written"] is False
    assert pred["module_sha256"][Path(__file__).name] == G.sha256_file(Path(__file__).resolve()), "this script changed after the predictions were written"
    assert pred["module_sha256"]["n9_posthoc_station_pair_lag_trend.py"] == G.sha256_file(HERE / "n9_posthoc_station_pair_lag_trend.py")
    assert ROWS_E.exists(), "Run E has not finished"
    csv.field_size_limit(2**31 - 1)
    recorded: dict[tuple, set] = {}
    with open(ROWS_E, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            recorded.setdefault((int(r["world"]), r["family"], r["material"]), set()).add(r["volume_sha256_16"])  # only the volume digests are read; no verdict column is touched
    t0 = time.time()
    entries: list[dict[str, Any]] = []
    n = L.N_XY
    c_off = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    for world in range(RC.N_WORLDS):
        for family in L.FAMILIES:
            w = RC.oblique_world_n9(NS_RUN_E, world, family, source_id=world)
            pitch = float(w["pitch"])
            mask = np.hypot((yy - c_off) * pitch, (xx - c_off) * pitch) <= SP.TARGET_RADIUS_UM
            seen: set = set()
            for case in w["cases"]:
                mat = case["material"]
                if mat in seen:
                    continue
                seen.add(mat)
                vol = case["vol"]
                sha16 = hashlib.sha256(np.ascontiguousarray(vol).tobytes()).hexdigest()[:16]
                assert recorded[(world, family, mat)] == {sha16}, ("the rebuilt volume is not the one Run E evaluated", world, family, mat)
                pairs = [SP.Pair(SP.plane(vol, L.MID - nu), SP.plane(vol, L.MID + nu), mask, pitch).best() for nu in SP.NU_VX]
                tr = SP.trend([(p["lag_u_um"], p["lag_v_um"]) for p in pairs])
                entries.append({
                    "world": world, "family": family, "pitch_um": pitch, "material": mat, "group": SP.group_of(mat), "true_shift_um": case.get("true_shift_ab_um"), "slope_um_per_vx": case.get("shear_um_per_vx"),
                    "pairs": [{"nu_vx": nu, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()}} for nu, p in zip(SP.NU_VX, pairs)],
                    "trend": {k: ([round(float(x), 4) for x in v] if isinstance(v, list) else (round(v, 4) if isinstance(v, float) else v)) for k, v in tr.items()},
                })
            print(f"[{time.time() - t0:7.1f}s] world {world:2d} {family[:2]} pitch {pitch:g}: {len(seen)} materials", flush=True)
    assert {(e["world"], e["family"], e["material"]) for e in entries} == set(recorded), "the unit-materials rebuilt are not exactly those Run E evaluated"
    fresh = reading(entries)
    seen_c = reading(json.loads(RUN_C_JSON.read_text(encoding="utf-8"))["entries"])
    verdicts = []
    for p in pred["predictions"]:
        v = fresh[p["key"]]
        held = bool(v >= p["bound_on_run_e"]) if p["direction"] == "at_least" else bool(v <= p["bound_on_run_e"])
        verdicts.append({**p, "on_run_e": v, "on_run_c_by_this_code": seen_c[p["key"]], "held": held})
    doc = {
        "what": "the station-pair lag line on the worlds of Run E, read once, against predictions written before the row table of Run E existed; a description of a lead, no bar, not a guard",
        "runtime": runtime, "namespace_already_drawn": NS_RUN_E, "predictions_file_sha256": G.sha256_file(PRED), "predictions_written_utc": pred["written_utc"],
        "rows_file_of_run_e_sha256": G.sha256_file(ROWS_E), "only_the_volume_digests_of_that_file_were_read": True, "every_rebuilt_volume_matches_the_recorded_sha256_prefix": True,
        "units": len({(e["world"], e["family"]) for e in entries}), "unit_materials": len(entries),
        "predictions_against_the_reading": verdicts, "all_held": all(v["held"] for v in verdicts),
        "run_e_fresh": fresh, "run_c_seen_by_the_same_code": seen_c, "entries": entries,
    }
    sha = G.write_json(OUT, doc)
    print(json.dumps({k: v for k, v in doc.items() if k != "entries"}, indent=1))
    print(OUT.name, "sha256", sha, f"| {time.time() - t0:.1f}s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-predictions", action="store_true")
    a = ap.parse_args()
    G.assert_governed_runtime()
    return write_predictions() if a.write_predictions else run()


if __name__ == "__main__":
    sys.exit(main())
