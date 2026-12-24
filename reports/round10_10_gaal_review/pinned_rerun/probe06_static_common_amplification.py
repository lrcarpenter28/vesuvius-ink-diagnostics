"""Probe 06 - amplification of the Block R break on MORE fresh worlds (`0.00 CU`, CPU only).

WHY
Block R (out-of-sample replication of the committed flat materials on fresh worlds 0-7) produced two false
SUPPORTs from `exp1010_m3_physical_anchor_shadow` on `common80_amp_unrel_w0.55` (unrelated sheets + static
common field) in one of 16 units, and the physical anchor reported `CONSISTENT_PHYSICAL_ANCHOR` on 64
no-correspondence rows in 5 of 16 units.  One unit is not a rate.  This probe repeats exactly the same
recipe (`gaal_flat_battery_lib.build_world("R", ...)`, unmodified) on worlds that Block R never touched
(default 8-23), restricted to the three no-correspondence materials and seven proposal offsets where a
decision can occur, so the per-unit rate can be estimated.

FIXED BEFORE RUNNING (written into this file before the first execution):
  primary count    : false decisions by the committed rule (any SUPPORT / CONTRADICT on these materials),
                     in rows and in independent units (world x texture family);
  secondary count  : rows where the anchor says CONSISTENT although no correspondence exists;
  counterfactual   : how many false decisions would survive if a signed decision additionally required the
                     REVERSE-direction evaluation of the same physical hypothesis to pass the anchor too
                     (tabulation only - the committed evaluator is not modified, and this is a candidate
                     for a development repair, not a validated rule).

Audit root `1069600`, namespace `10696001` (the Block R namespace; source ids = world ids, disjoint from
Block R's 0-7); `1070000` is never instantiated.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import gaal_probe_common as G

MATERIALS = ("common80_amp_unrel_w0.55", "common80_var_unrel_w0.55", "disjoint_unrelated_w0.55")
OFFSETS = ("off_0", "off_+1pitch_x", "off_-1pitch_x", "off_+12.5", "off_-12.5", "off_+34", "off_-34")
ARM = "exp1010_m3_physical_anchor_shadow"


def _worker(args: tuple) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    import gaal_flat_battery_lib as L

    orig = L.build_world

    def _filtered(block: str, world: int, family: str) -> dict[str, Any]:
        w = orig(block, world, family)
        w["cases"] = [c for c in w["cases"] if c["material"] in MATERIALS and c["offset_label"] in OFFSETS]
        return w

    L.build_world = _filtered  # this worker process only; the library file is untouched
    return L.run_world(args)


def main() -> None:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--world-start", type=int, default=8)
    ap.add_argument("--world-stop", type=int, default=24)
    ap.add_argument("--families", nargs="*", default=["F3_voronoi_cellular", "F4_bandpass_warped"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--prefix", type=str, default="probe06_static_common_amplification")
    a = ap.parse_args()
    assert a.world_start >= 8, "worlds 0-7 belong to Block R"
    import gaal_flat_battery_lib as L
    import probe01_flat_battery as P1

    tasks = [("R", w, fam, L.FROZEN_N_NULL_10_10, ("exp1010",)) for w in range(a.world_start, a.world_stop) for fam in a.families]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_worker, t): t for t in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            rows.extend(fu.result())
            print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} done {futs[fu][:3]}", flush=True)
    rows.sort(key=lambda r: (r["world"], r["family"], r["material"], r["offset_label"], r["direction"], r["method"]))
    flat = [P1._flat(r) for r in rows]
    csv_path = G.HERE / f"{a.prefix}_rows.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(P1.ROW_COLS), lineterminator="\n")
        wr.writeheader()
        for r in flat:
            wr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in P1.ROW_COLS})

    unit = lambda r: (r["world"], r["family"])  # noqa: E731
    false_rows = [r for r in flat if r["false_decision_by_committed_rule"]]
    fooled = [r for r in flat if r.get("anchor_outcome") == "CONSISTENT_PHYSICAL_ANCHOR"]
    pair: dict[tuple, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in flat:
        pair[(r["world"], r["family"], r["material"], r["offset_label"])][r["direction"]] = r
    surviving = []
    for r in false_rows:
        opp = pair[(r["world"], r["family"], r["material"], r["offset_label"])]["B_to_A" if r["direction"] == "A_to_B" else "A_to_B"]
        if opp.get("anchor_outcome") == "CONSISTENT_PHYSICAL_ANCHOR":
            surviving.append(r)

    def _by(rows_: list[dict[str, Any]], key: str) -> dict[str, int]:
        return dict(sorted(Counter(str(r[key]) for r in rows_).items()))

    n_units = len(tasks)
    k_units = len({unit(r) for r in false_rows})
    summary = {
        "probe": "probe06_static_common_amplification",
        "runtime": rt,
        "world_primitives": L.PROV,
        "seed_policy": {"root": G.GAAL_AUDIT_ROOT, "namespace": G.NS_OOS_REPLICATION, "source_ids": [a.world_start, a.world_stop - 1], "disjoint_from_block_R_worlds_0_7": True, "reserved_root_1070000_spent": False},
        "materials": list(MATERIALS),
        "offsets": list(OFFSETS),
        "arm": ARM,
        "n_independent_units_world_x_family": n_units,
        "n_rows": len(flat),
        "elapsed_s": sw.s(),
        "rows_csv": csv_path.name,
        "rows_csv_sha256": G.sha256_file(csv_path),
        "verdicts": _by(flat, "verdict"),
        "verdicts_by_material": {m: _by([r for r in flat if r["material"] == m], "verdict") for m in MATERIALS},
        "primary_false_decisions_rows": len(false_rows),
        "primary_units_with_any_false_decision": k_units,
        "primary_unit_rate": round(k_units / n_units, 4),
        "primary_unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(k_units, n_units), 4),
        "false_decisions_by_material_verdict": dict(sorted(Counter(f"{r['material']}|{r['verdict']}" for r in false_rows).items())),
        "false_decisions_by_family": _by(false_rows, "family"),
        "false_decisions_by_offset": _by(false_rows, "offset_label"),
        "secondary_anchor_consistent_without_correspondence_rows": len(fooled),
        "secondary_rows_that_reached_the_anchor": sum(1 for r in flat if r.get("anchor_outcome")),
        "secondary_units_with_any_anchor_consistent": len({unit(r) for r in fooled}),
        "secondary_what_stopped_them": _by(fooled, "reason"),
        "counterfactual_reverse_direction_anchor_must_also_pass": {
            "false_decisions_total": len(false_rows),
            "false_decisions_surviving": len(surviving),
            "units_with_surviving_false_decision": len({unit(r) for r in surviving}),
            "note": "tabulation only; the cost on true decisions is measured on the known-shift material in blocks R and T, not here",
        },
        "false_decision_rows": false_rows,
    }
    sha = G.write_json(G.HERE / f"{a.prefix}_summary.json", summary)
    for k in ("n_independent_units_world_x_family", "n_rows", "elapsed_s", "verdicts_by_material", "primary_false_decisions_rows", "primary_units_with_any_false_decision",
              "primary_unit_rate_upper95_clopper_pearson", "false_decisions_by_material_verdict", "false_decisions_by_family", "false_decisions_by_offset",
              "secondary_anchor_consistent_without_correspondence_rows", "secondary_rows_that_reached_the_anchor", "secondary_units_with_any_anchor_consistent",
              "secondary_what_stopped_them", "counterfactual_reverse_direction_anchor_must_also_pass"):
        print(k, summary[k])
    print("summary sha256", sha)


if __name__ == "__main__":
    main()
