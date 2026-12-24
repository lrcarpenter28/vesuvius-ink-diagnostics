"""Rib directions of the sixteen ribbed units of `dev14`, replayed from entropy already drawn (`0.00 CU`).

Why.  On unrelated ribbed sheets the anchor of `exp1010` reports a consistent displaced match on 96 rows in 4 of
16 units, and the cross-validated anchor agrees on 72 of them (`pinned_dev14_tabulation.json`).  My reading is that
these are units in which the ribs of the two sheets happen to be nearly parallel.  The rows do not hold the rib
angles, so the reading could not be checked from them.

What this does.  For each ribbed unit it rebuilds ONLY the texture stream of the tuple that `dev14` already drew,
`[1069600, 10696112, world, 2]`, with the same calls in the same order as the frozen builder
(`gaal11_flat_lib.fresh_world`: sheet a, sheet b), and records the angle each call passes to the verifier's
generator.  It checks itself: the two fields are rebuilt a second time through the frozen `_texture` function on a
second identical spawn and must be bit-identical.  It also redraws the direction of the known 18 um shift from the
geometry stream, to give the component of that shift across the ribs of sheet a.  It builds no volume, evaluates
nothing, scores nothing and draws no new entropy.

Status.  Written after the `dev14` rows existed, so it is descriptive and not pre-registered.  The check below was
written before the angles were read:

  CHECK  the 4 units with any in-sample anchor pass on unrelated sheets are the 4 units with the smallest angle
         between the rib directions of sheets a and b, and that angle is under 15 degrees in each of them.

Output: `dev14_rib_angle_replay.json`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402

G = C.G

NS14_FAMILIES = 10696112  # drawn once by dev14_other_families_probe.py; replayed here, texture and geometry streams only
FAMILY = "F5_periodic_ribbed"
CELL = 2
N_WORLDS = 16
MAT_UNRELATED = "disjoint_unrelated_w0.55"
MAT_SHIFT = "known_shift_valid18_w0.55"
ROWS = HERE / "dev14_other_families_pinned_rows.csv"
THRESHOLD_DEG = 15.0


def _truthy(v: Any) -> bool:
    return str(v).strip().lower() in ("true", "1", "1.0")


def _fold_deg(d_rad: float) -> float:
    """Angle between two undirected lines, in degrees, in [0, 90]."""
    d = abs(d_rad) % math.pi
    return math.degrees(min(d, math.pi - d))


def main() -> int:
    rt = G.assert_governed_runtime()
    import gaal11_flat_lib as F

    L, CV = F.L, F.CV
    assert not bool(F.PROV.get("is_standin", True)), "this replay is for the pinned verifier only"

    rows = [r for r in csv.DictReader(open(ROWS, newline="", encoding="utf-8")) if r["family"] == FAMILY]
    by_unit: dict[int, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_unit[int(r["world"])].append(r)
    assert sorted(by_unit) == list(range(N_WORLDS))

    units: list[dict[str, Any]] = []
    for world in range(N_WORLDS):
        pitch = L.PITCHES[world % 2]
        rng = C.spawn_dev_rngs(NS14_FAMILIES, source_id=world, cell_id=CELL)
        tuples = {r["entropy_tuple"] for r in by_unit[world]}
        assert len(tuples) == 1 and [int(x) for x in re.findall(r"\d+", tuples.pop())] == rng["entropy_tuple"], "the rows of this unit were drawn from another tuple"
        # the frozen `_texture` evaluates its angle argument first, then calls the generator on the same stream
        angles, fields = [], []
        for _ in range(2):
            ang = float(rng["texture"].uniform(0, math.pi))
            fields.append(CV._generate_2d_texture_field(rng["texture"], FAMILY, L.N_XY, L.N_XY, pitch, fiber_angle_rad=ang))
            angles.append(ang)
        check = C.spawn_dev_rngs(NS14_FAMILIES, source_id=world, cell_id=CELL)
        for f in fields:
            assert np.array_equal(f, L._texture(check["texture"], FAMILY, pitch)), "the replay does not reproduce the frozen texture call"
        shift_ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
        assert shift_ang == float(check["geometry"].uniform(0, 2.0 * math.pi))
        # ribs vary along yp = -sin(t) x + cos(t) y; the shift is 18 um along (row, col) = (sin a, cos a)
        across = abs(math.sin(shift_ang - angles[0]))

        un = [r for r in by_unit[world] if r["material"] == MAT_UNRELATED]
        sh = [r for r in by_unit[world] if r["material"] == MAT_SHIFT]
        ins = [r for r in un if _truthy(r.get("anchor_consistent", ""))]
        fit = [float(r["anchor_median_total_shift_um"]) for r in sh if r.get("anchor_median_total_shift_um") not in ("", "None", "nan", None)]
        units.append({
            "world": world, "pitch_um": pitch,
            "rib_angle_sheet_a_deg": round(math.degrees(angles[0]), 3), "rib_angle_sheet_b_deg": round(math.degrees(angles[1]), 3),
            "angle_between_the_ribs_of_a_and_b_deg": round(_fold_deg(angles[0] - angles[1]), 3),
            "unrelated_rows": len(un),
            "unrelated_rows_in_sample_anchor_passes": len(ins),
            "unrelated_rows_held_out_anchor_also_passes": sum(1 for r in ins if _truthy(r.get("cvq_pass", ""))),
            "unrelated_rows_frozen_evaluator_raised": sum(1 for r in un if r.get("exp1010_verdict") == "EXCEPTION"),
            "known_shift_component_across_the_ribs_of_a_um": round(18.0 * across, 3),
            "known_shift_fitted_total_displacement_um_median": round(st.median(fit), 3) if fit else None,
            "known_shift_fitted_total_displacement_um_min_max": [round(min(fit), 3), round(max(fit), 3)] if fit else None,
        })

    ranked = sorted(units, key=lambda u: u["angle_between_the_ribs_of_a_and_b_deg"])
    passing = [u["world"] for u in units if u["unrelated_rows_in_sample_anchor_passes"] > 0]
    smallest = [u["world"] for u in ranked[: len(passing)]]
    check_met = bool(passing) and sorted(passing) == sorted(smallest) and all(
        u["angle_between_the_ribs_of_a_and_b_deg"] < THRESHOLD_DEG for u in units if u["world"] in passing)
    out = {
        "what": "rib directions of the sixteen ribbed units of dev14, replayed from the texture and geometry streams of tuples already drawn; nothing is evaluated or scored",
        "status": "DESCRIPTIVE: written after the dev14 rows existed; the check was written before the angles were read",
        "runtime": rt, "world_primitives": F.PROV,
        "seed_policy": {"root": C.AUDIT_ROOT, "namespace": NS14_FAMILIES, "source_ids": [0, N_WORLDS - 1], "cell_id": CELL, "new_entropy_drawn": False,
                        "streams_replayed": ["texture (sheets a and b)", "geometry (shift direction)"], "self_check": "both fields bit-identical to the frozen _texture call on a second identical spawn"},
        "rows_csv": ROWS.name, "rows_csv_sha256": hashlib.sha256(ROWS.read_bytes()).hexdigest(),
        "generator_defaults_used_by_the_frozen_builder": {"period_um": 60.0, "contrast_scale": 1.0},
        "check_written_before_the_angles_were_read": {
            "text": "the units with any in-sample anchor pass on unrelated sheets are the units with the smallest angle between the rib directions of sheets a and b, and that angle is under 15 degrees in each",
            "units_with_any_in_sample_pass": sorted(passing), "units_with_the_smallest_angles": sorted(smallest), "threshold_deg": THRESHOLD_DEG, "met": check_met,
        },
        "units_sorted_by_the_angle_between_the_ribs": ranked,
    }
    op = HERE / "dev14_rib_angle_replay.json"
    op.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("world pitch  angle(a,b)  in-sample  held-out  raised | shift across ribs  fitted median [min, max]")
    for u in ranked:
        print(f"{u['world']:5d} {u['pitch_um']:5.3f} {u['angle_between_the_ribs_of_a_and_b_deg']:10.2f} {u['unrelated_rows_in_sample_anchor_passes']:10d} {u['unrelated_rows_held_out_anchor_also_passes']:9d} "
              f"{u['unrelated_rows_frozen_evaluator_raised']:7d} | {u['known_shift_component_across_the_ribs_of_a_um']:17.2f}  {u['known_shift_fitted_total_displacement_um_median']} {u['known_shift_fitted_total_displacement_um_min_max']}")
    print("check", json.dumps(out["check_written_before_the_angles_were_read"]))
    print(op.name, "sha256", hashlib.sha256(op.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
