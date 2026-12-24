"""Check of the lag layer (`gaal13_lag.py`) on worlds ALREADY SEEN (Run C, namespace `10696115`).  Not evidence.

Two things have to hold before layer `x13` is frozen and used on fresh worlds:

  1. Installing the layer does not change the frozen arm.  Every column the frozen arm wrote in Run C must come out
     identical, character for character, when the same scenes are evaluated again with the layer installed.
  2. The lag statistics the layer computes inside the arm are the ones the design replay computed on its own
     (`n9_v2_design_rigid_peak_replay.py`): same lags, same ratios.

Three units of Run C, two materials each, chosen to include the row that got through the frozen guard, a row that
passes the fit test and is stopped only by the held-out anchor, real shifts at both pitches, and a mixture.

    python -B -W error::RuntimeWarning n9_arm13_check.py --workers 3
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402
import gaal12_pool as P  # noqa: E402
import gaal12_worlds as W  # noqa: E402
import gaal13_lag as V2  # noqa: E402
import n9_span_guard_confirmation as RC  # noqa: E402

C, G = A.C, A.G
ROWS_C = HERE / "n9_span_guard_confirmation_rows.csv"
ROWS_REPLAY = HERE / "n9_v2_design_rigid_peak_replay_rows.csv"
STEM = "n9_arm13_check"
UNITS = (
    (20, "F3_voronoi_cellular", ("oblique_common50_var_s3", "known_shift_valid18_w0.55")),
    (13, "F3_voronoi_cellular", ("oblique_common80_var_s3", "known_shift_valid12_w0.55")),
    (2, "F4_bandpass_warped", ("oblique_common80_var_s2", "mixture_oblique50_s+2_beside_shift18")),
)
KEY = ("world", "family", "material", "offset_label", "direction")


def _unit(args: tuple) -> list[dict[str, Any]]:
    world, family, materials = args
    G.assert_governed_runtime()
    import gaal11_flat_lib as F

    assert not bool(F.PROV.get("is_standin", True)), "the real verifier is required"
    V2.install()
    w = RC.oblique_world_n9(RC.NS_GUARD_CONFIRM, world, family, source_id=world)  # a world of Run C: already drawn, nothing fresh
    return W.eval_flat_world(w, F.L.FROZEN_N_NULL_10_10, stencil_policy="exp1010_decided", span_spec=A.load_span_spec(), materials=list(materials), battery="C_span_guard_confirmation")


def _read(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(2**31 - 1)
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    runtime = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    stamp = {"script": Path(__file__).name, "modules": A.module_digests({"gaal12_arm.py": HERE, "gaal12_worlds.py": HERE, "gaal13_lag.py": HERE, Path(__file__).name: HERE}),
             "lag_spec_present": V2.SPEC_FILE.exists()}
    parts = HERE / f"{STEM}_parts"
    res, failed, ledger = P.run_units(_unit, list(UNITS), workers=a.workers, parts_dir=parts, key_fn=lambda t: f"w{t[0]:04d}_{t[1][:2]}", stamp=stamp)
    rows = [r for k in sorted(res) for r in res[k]]
    cols = W.FLAT_COLS + A.ARM_COLS + V2.LAG_COLS
    sha = A.write_rows_csv(HERE / f"{STEM}_rows.csv", rows, cols)
    mine = {tuple(r[k] for k in KEY): r for r in _read(HERE / f"{STEM}_rows.csv")}  # read back, so that both sides went through the same writer
    ref = {tuple(r[k] for k in KEY): r for r in _read(ROWS_C)}
    rep = {tuple(r[k] for k in KEY): r for r in _read(ROWS_REPLAY)} if ROWS_REPLAY.exists() else {}

    frozen_cols = W.FLAT_COLS + A.ARM_COLS
    mism: list[dict[str, Any]] = []
    for k, r in mine.items():
        for c in frozen_cols:
            if r[c] != ref[k][c]:
                mism.append({"row": list(k), "column": c, "run_c": ref[k][c], "here": r[c]})

    def _f(v: str) -> Any:
        return None if v in ("", "None") else float(v)

    pairs = (("lag_u_um", "peak_u_um"), ("lag_v_um", "peak_v_um"), ("lag_corr", "peak_corr"), ("drop1_lag_u_um", "drop1_peak_u_um"), ("drop1_lag_v_um", "drop1_peak_v_um"),
             ("drop2_lag_u_um", "drop2_peak_u_um"), ("drop2_lag_v_um", "drop2_peak_v_um"), ("drop1_lag_ratio", "drop1_peak_ratio"), ("drop2_lag_ratio", "drop2_peak_ratio"))
    # The replay forms a ratio from any two lags; the layer withholds it when a lag sits on the edge of the search window or
    # the lag at the frozen stencil is too short.  So a ratio the layer did not form must carry one of those reasons, and a
    # value the layer has and the replay lacks is a mismatch.
    lag_cmp, lag_mism, max_abs, withheld = 0, [], 0.0, []
    for k, r in mine.items():
        if k not in rep:
            assert r["lag_stats_computed"] in ("False", ""), ("a row with lag statistics that the replay does not have", k)
            continue
        for mc, rc in pairs:
            x, y = _f(r[mc]), _f(rep[k][rc])
            if x is None and y is None:
                continue
            if x is None and mc.endswith("_lag_ratio"):
                why = r[mc.replace("_lag_ratio", "_lag_why_unavailable")]
                withheld.append({"row": list(k), "column": mc, "replay": rep[k][rc], "why": why})
                if not ("edge of the search window" in why or "too short" in why):
                    lag_mism.append({"row": list(k), "column": mc, "replay": rep[k][rc], "here": r[mc], "why": why})
                continue
            lag_cmp += 1
            if x is None or y is None or abs(x - y) > 2e-3:
                lag_mism.append({"row": list(k), "column": mc, "replay": rep[k][rc], "here": r[mc]})
            else:
                max_abs = max(max_abs, abs(x - y))
    # 3. the two layers decide as the rule says: recomputed here from the ratio columns of each row, read back from the file
    spec2 = V2.load_spec()
    logic_mism: list[dict[str, Any]] = []
    if spec2 is not None:
        for k, r in mine.items():
            keep = V2.lag_guard_decision({f"drop{d}_lag_ratio": _f(r[f"drop{d}_lag_ratio"]) for d in A.DROPS}, spec2)[0]
            for layer, base in (("x13", "x12"), ("x13b", "x11g")):
                want = r[f"{base}_verdict"] if (r[f"{base}_verdict"] not in A.DEC or keep) else "ABSTAIN"
                if r[f"{layer}_verdict"] != want:
                    logic_mism.append({"row": list(k), "layer": layer, "expected": want, "here": r[f"{layer}_verdict"]})
    decided = {name: sum(1 for r in mine.values() if r[col] in A.DEC) for name, col in V2.LAYERS13}
    doc = {
        "what": "check of the lag layer on worlds already seen (Run C); not evidence", "runtime": runtime, "units": [[w, f, list(m)] for w, f, m in UNITS], "units_failed": failed, "ledger": ledger,
        "rows": len(rows), "rows_csv_sha256": sha, "module_sha256": stamp["modules"], "lag_spec_present_when_run": stamp["lag_spec_present"],
        "frozen_arm_unchanged": {"columns_compared_per_row": len(frozen_cols), "rows_compared": len(mine), "mismatches": len(mism), "first_mismatches": mism[:10]},
        "lag_statistics_equal_the_replay": {"rows_in_both": sum(1 for k in mine if k in rep), "values_compared": lag_cmp, "mismatches": len(lag_mism), "first_mismatches": lag_mism[:10],
                                            "largest_absolute_difference": round(max_abs, 6), "tolerance": 2e-3,
                                            "ratios_the_layer_withheld_and_the_replay_formed": len(withheld), "withheld_listed": withheld[:10]},
        "rows_with_lag_statistics": sum(1 for r in mine.values() if r["lag_stats_computed"] == "True"),
        "x13_equals_x12_on_every_row_when_no_lag_spec_exists": None if stamp["lag_spec_present"] else bool(all(r["x13_verdict"] == r["x12_verdict"] and r["x13b_verdict"] == r["x11g_verdict"] for r in mine.values())),
        "layers_decide_as_the_rule_says": None if spec2 is None else {"limit": float(spec2["tests"][0]["limit"]), "rows_checked": len(mine), "mismatches": len(logic_mism), "first_mismatches": logic_mism[:10]},
        "signed_decisions_by_layer_on_these_rows": decided,
        "both_hold": bool(not failed and not mism and not lag_mism and not logic_mism and lag_cmp > 0),
    }
    print(json.dumps({k: v for k, v in doc.items() if k not in ("runtime",)}, indent=1))
    print(f"{STEM}.json sha256", G.write_json(HERE / f"{STEM}.json", doc))
    if not failed:
        P.remove_parts(parts)
    return 0 if doc["both_hold"] else 1


if __name__ == "__main__":
    sys.exit(main())
