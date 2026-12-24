"""Check of the extended arm against the design replay, on worlds already seen (`0.00 CU`, no new entropy).

The design replay ran before the arm module computed the span ratio itself.  This script re-evaluates replayed
units through the arm as it is now, WITH the frozen guard specification, and checks on every row:

  1. every column the replay wrote is reproduced (the verdicts of all earlier layers, the fitted displacements, the
     reduced-stencil statistics), so adding the ratio changed nothing else;
  2. the arm's span ratio equals the ratio the design analysis computed from the replay's columns (the analysis
     reads rounded columns, so agreement is to rounding);
  3. the guard's verdict on each judged row is the frozen rule applied to those ratios.

Units: one of part A (flat worlds of `dev10`: oblique material and a known shift, committed noise estimate) and one
of part C (contact battery of `dev03b`, half a voxel off the lattice, consistent noise estimate).

    python -B -W error::RuntimeWarning n9_arm_ratio_check.py --part A
    python -B -W error::RuntimeWarning n9_arm_ratio_check.py --part C
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402
import gaal12_worlds as W  # noqa: E402
import n9_guard_design_analysis as AN  # noqa: E402
import n9_guard_design_replay as RP  # noqa: E402

G = A.G
UNIT = {"A": (1, 1), "C": (1, 1)}  # (world, family index): the units of the replay's own smoke run
NOT_COMPARED = {"x12_verdict", "x12_reason", "span_guard_applied", "span_detail"}  # these now carry the guard's decision


def _rows_now(part: str, world: int, family: str, spec: dict[str, Any]) -> tuple[list[dict[str, Any]], tuple]:
    import gaal11_flat_lib as F

    assert not bool(F.PROV.get("is_standin", True)), "the real verifier is required"
    n_null = F.L.FROZEN_N_NULL_10_10
    if part == "A":
        import dev10_oblique_structure_confirmation as D10  # frozen; world builder only

        w = D10.oblique_world(RP.NS_DEV10, world, family, source_id=world)
        keep = {f"oblique_common80_var_s{s:g}" for s in RP.SLOPES_A} | {"known_shift_valid18_w0.55"}
        return W.eval_flat_world(w, n_null, stencil_policy="exp1010_decided", span_spec=spec, materials=keep, battery="A_dev10_oblique"), W.FLAT_COLS
    import gaal11_lattice_lib as LL

    f = LL.unit_fields(F.CV, RP.NS_DEV03B, world, family)
    return W.eval_lattice_cells(F.CV, f, RP.C_CELLS, n_null, stencil_policy="exp1010_decided", span_spec=spec, battery="C_dev03b_contact_NX"), W.LATTICE_COLS


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("A", "C"), required=True)
    a = ap.parse_args()
    import gaal11_flat_lib as F

    spec = A.load_span_spec()
    assert spec is not None, "freeze the guard first"
    limits = {int(t["drop"]): float(t["limit"]) for t in spec["tests"]}
    assert set(limits) == {1, 2} and all(t["statistic"] == "span_ratio" and t["unavailable"] == "abstain" for t in spec["tests"])
    world, fi = UNIT[a.part]
    family = F.L.FAMILIES[fi]
    t0 = time.time()
    rows, world_cols = _rows_now(a.part, world, family, spec)
    tmp = HERE / f"n9_arm_ratio_check_part{a.part}_rows.csv"
    cols = world_cols + A.ARM_COLS
    rows.sort(key=lambda r: tuple(str(r.get(k)) for k in cols[:14]))
    csv_sha = A.write_rows_csv(tmp, rows, cols)
    csv.field_size_limit(2**31 - 1)
    with tmp.open(newline="", encoding="utf-8") as fh:
        now = list(csv.DictReader(fh))
    with (HERE / f"n9_guard_design_replay_part{a.part}_rows.csv").open(newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        old_cols = list(rd.fieldnames or [])
        old = [r for r in rd if r["world"] == str(world) and r["family"] == family]
    key_cols = [c for c in world_cols if c in old_cols] + ["noise_mode"]
    old_by = {tuple(r[c] for c in key_cols): r for r in old}
    assert len(old_by) == len(old) == len(now), (len(old_by), len(old), len(now))

    mism: list[dict[str, Any]] = []
    ratio_diff_max, judged, n_ratio = 0.0, Counter(), 0
    rule_mismatch: list[dict[str, Any]] = []
    for r in now:
        o = old_by[tuple(r[c] for c in key_cols)]
        for c in old_cols:
            if c in NOT_COMPARED:
                continue
            if c.endswith("_why_unavailable") and not o[c]:
                continue  # the arm now also says why a ratio could not be formed
            if o[c] != r[c]:
                mism.append({"column": c, "replay": o[c][:80], "now": r[c][:80], "row": [r[k] for k in key_cols]})
        if o["exp1010_psdfb_verdict"] not in A.DEC:
            continue
        ra = AN.ratios_from_row(o)
        for k in (1, 2):
            mine = AN._f(r[f"drop{k}_span_ratio"])
            assert (mine is None) == (ra[k]["ratio"] is None), (k, mine, ra[k], [r[c] for c in key_cols])
            if mine is not None:
                n_ratio += 1
                ratio_diff_max = max(ratio_diff_max, abs(mine - ra[k]["ratio"]))
        if o["x11g_verdict"] in A.DEC:
            vals = [ra[k]["ratio"] for k in (1, 2)]
            if any(v is not None and v > limits[k] for k, v in zip((1, 2), vals)):
                want, why = "ABSTAIN", A.REASON_SPAN_INCONSISTENT
            elif any(v is None for v in vals):
                want, why = "ABSTAIN", A.REASON_SPAN_UNAVAILABLE
            else:
                want, why = o["x11g_verdict"], None
            judged[f"{o['truth_class']}|{o['x11g_verdict']}->{r['x12_verdict']}"] += 1
            near = any(v is not None and abs(v - limits[k]) < 2e-3 for k, v in zip((1, 2), vals))
            if (r["x12_verdict"] != want or (why is not None and r["x12_reason"] != why)) and not near:
                rule_mismatch.append({"row": [r[c] for c in key_cols], "ratios": vals, "x12": r["x12_verdict"], "reason": r["x12_reason"], "expected": want})
        else:
            assert r["x12_verdict"] == r["x11g_verdict"], "the guard touched a row the gated arm did not decide"
    out = {
        "script": "n9_arm_ratio_check", "part": a.part, "unit": [world, family], "runtime": rt, "world_primitives": F.PROV, "elapsed_s": round(time.time() - t0, 1),
        "span_guard_spec_sha256": G.sha256_file(A.SPAN_SPEC_FILE), "module_sha256": A.module_digests({"gaal12_arm.py": HERE, "gaal12_worlds.py": HERE, "n9_guard_design_analysis.py": HERE, "n9_arm_ratio_check.py": HERE}),
        "rows": len(now), "rows_csv": tmp.name, "rows_csv_sha256": csv_sha,
        "1_columns_of_the_replay_reproduced": {"columns_compared": len([c for c in old_cols if c not in NOT_COMPARED]), "mismatches": len(mism), "first": mism[:10]},
        "2_span_ratio_equals_the_analysis": {"ratios_compared": n_ratio, "largest_absolute_difference": round(ratio_diff_max, 6)},
        "3_guard_verdict_is_the_frozen_rule": {"rows_judged": int(sum(judged.values())), "transitions_truth|x11g->x12": dict(judged), "mismatches": len(rule_mismatch), "first": rule_mismatch[:10]},
    }
    out["all_three_hold"] = bool(not mism and ratio_diff_max <= 1e-3 and not rule_mismatch)
    sha = G.write_json(HERE / f"n9_arm_ratio_check_part{a.part}.json", out)
    print(json.dumps({k: out[k] for k in ("part", "unit", "rows", "elapsed_s", "1_columns_of_the_replay_reproduced", "2_span_ratio_equals_the_analysis", "3_guard_verdict_is_the_frozen_rule", "all_three_hold")}, indent=1))
    print(f"n9_arm_ratio_check_part{a.part}.json sha256", sha)
    return 0 if out["all_three_hold"] else 2


if __name__ == "__main__":
    sys.exit(main())
