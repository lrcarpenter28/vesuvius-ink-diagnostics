"""Does the interval the evaluator reports contain the true residual?  (`0.00 CU`; reads row files and counts.)

WHY
The committed Round 10.10 summary reports the coverage of `exp1010`'s interval on its own battery: 201 of 201
decided rows and 320 of 320 eligible rows, for both the error interval and the non-rigid original-landmark
interval.  This tabulation applies the same readout to the fresh worlds of the review, stand-in and pinned,
wherever the truth is a known residual: a decision can carry the right sign and an interval that misses.

DEFINITION (the committed one, `round10_10_registration.py`, `_cov`)
A row is eligible when both interval ends are recorded and the realised true median error is known; it is
covered when low <= truth <= high.  Truth here is `grid_realised_error_um`, the realised median over the chart
grid, which is what the committed summary uses.  The designed residual is tabulated beside it.

STATUS
Descriptive, written after the rows had been seen (2026-12-23).  No rule, no threshold.  Rows within a unit
are correlated; units with any miss are counted beside rows.

INPUTS (none modified)
  first-round row files, stand-in (parent directory) and pinned (this directory): Block T, Block R, Block M
  paired row files: dev02 (stand-in and pinned), dev10, dev13 when present, the Block M replay units (pinned)

    python -B -W error::RuntimeWarning pinned_interval_coverage_tabulation.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
FROZEN_DIR = HERE.parent
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402

G = C.G
ARM = "exp1010_m3_physical_anchor_shadow"
EPS = 1e-9


def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and abs(v) != float("inf") else None


def _read(p: Path) -> list[dict[str, Any]]:
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _cov(rows: list[dict[str, Any]], lo_k: str, hi_k: str, truth_k: str, decided_k: str, unit_keys: tuple[str, ...]) -> Optional[dict[str, Any]]:
    if not rows or lo_k not in rows[0] or hi_k not in rows[0] or truth_k not in rows[0]:
        return None
    el = [(r, _f(r[lo_k]), _f(r[hi_k]), _f(r[truth_k])) for r in rows]
    el = [x for x in el if None not in x[1:]]
    dc = [x for x in el if x[0][decided_k] in ("SUPPORT", "CONTRADICT")]

    def miss(xs: list[tuple]) -> list[tuple]:
        return [x for x in xs if not (x[1] - EPS <= x[3] <= x[2] + EPS)]

    md, me = miss(dc), miss(el)
    return {
        "eligible_rows": len(el), "eligible_covered": len(el) - len(me),
        "decided_rows": len(dc), "decided_covered": len(dc) - len(md), "decided_missed": len(md),
        "decided_coverage": None if not dc else round(1.0 - len(md) / len(dc), 4),
        "units_with_a_decision": len({tuple(x[0][k] for k in unit_keys) for x in dc}),
        "units_with_a_missed_decided_interval": len({tuple(x[0][k] for k in unit_keys) for x in md}),
        "missed_low_side_truth_below_interval": int(sum(x[3] < x[1] - EPS for x in md)),
        "missed_high_side_truth_above_interval": int(sum(x[3] > x[2] + EPS for x in md)),
        "missed_by_verdict": {v: int(sum(x[0][decided_k] == v for x in md)) for v in ("SUPPORT", "CONTRADICT")},
    }


def first_round(label: str, d: Path, fname: str, only_true_shift: bool = True) -> Optional[dict[str, Any]]:
    p = d / fname
    if not p.exists():
        return None
    rows = [r for r in _read(p) if r["method"] == ARM]
    if only_true_shift:
        rows = [r for r in rows if r["truth_class"] not in ("NO_CORRESPONDENCE", "OBLIQUE_SAME_STRUCTURE")]
    uk = ("world", "family")
    return {"file": fname, "sha256": G.sha256_file(p), "true_shift_rows": len(rows),
            "error_interval_against_grid_truth": _cov(rows, "error_ci_low_um", "error_ci_high_um", "grid_realised_error_um", "verdict", uk),
            "nonrigid_interval_against_grid_truth": _cov(rows, "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um", "grid_realised_error_um", "verdict", uk),
            "nonrigid_interval_against_designed_residual": _cov(rows, "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um", "true_error_um", "verdict", uk)}


def paired(paths: list[Path], unit_keys: tuple[str, ...]) -> Optional[dict[str, Any]]:
    paths = [p for p in paths if p.exists()]
    if not paths:
        return None
    rows: list[dict[str, Any]] = []
    for p in paths:
        rows += _read(p)
    rows = [r for r in rows if r["truth_class"] not in ("NO_CORRESPONDENCE", "OBLIQUE_SAME_STRUCTURE") and _f(r.get("grid_realised_error_um")) is not None]
    kept = [r for r in rows if r["x11_verdict"] in ("SUPPORT", "CONTRADICT")]
    removed = [r for r in rows if r["exp1010_verdict"] in ("SUPPORT", "CONTRADICT") and r["x11_verdict"] not in ("SUPPORT", "CONTRADICT")]
    return {"files": {p.name: G.sha256_file(p) for p in paths} if len(paths) <= 3 else {"n_files": len(paths)}, "true_shift_rows": len(rows),
            "exp1010_nonrigid_interval_against_grid_truth": _cov(rows, "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um", "grid_realised_error_um", "exp1010_verdict", unit_keys),
            "exp1010_nonrigid_interval_against_designed_residual": _cov(rows, "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um", "true_error_um", "exp1010_verdict", unit_keys),
            "decisions_kept_by_the_repaired_arm": _cov(kept, "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um", "grid_realised_error_um", "x11_verdict", unit_keys),
            "decisions_removed_by_the_repaired_arm": _cov(removed, "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um", "grid_realised_error_um", "exp1010_verdict", unit_keys)}


def main() -> int:
    rt = G.assert_governed_runtime()
    body: dict[str, Any] = {
        "script": "pinned_interval_coverage_tabulation", "runtime": rt,
        "status": "descriptive; written after the rows were seen; no rule and no threshold; rows within a unit are correlated",
        "committed_reference": "round10_10_registration_summary.json reports for exp1010 on the committed battery: error interval 201/201 decided and 320/320 eligible; non-rigid interval the same",
        "first_round": {}, "paired": {},
    }
    for label, d in (("standin", FROZEN_DIR), ("pinned", HERE)):
        body["first_round"][label] = {
            "T_true_shifts": first_round(label, d, "probe01_blockT_rows.csv"),
            "R_true_shift_rows": first_round(label, d, "probe01_blockR_rows.csv"),
            "M_shift_beside_static_common": first_round(label, d, "probe03_blockM_rows.csv"),
        }
    uk3 = ("stratum", "world", "family")
    body["paired"] = {
        "standin|dev02_true_shift_rows": paired([DEV_DIR / "dev02_anchor_confirmation_standin_rows.csv"], uk3),
        "pinned|dev02_true_shift_rows": paired([DEV_DIR / "dev02_anchor_confirmation_pinned_rows.csv"], uk3),
        "pinned|dev10_known_shift_control": paired([HERE / "dev10_oblique_structure_pinned_rows.csv"], ("world", "family")),
        "pinned|blockM_replay": paired(sorted(HERE.glob("pinned_blockM_replay_unit_w*_rows.csv")), ("world", "family")),
        "pinned|dev13_mixture_confirmation": paired([HERE / "dev13_mixture_pinned_rows.csv"], ("world", "family")),
    }
    sha = G.write_json(HERE / "pinned_interval_coverage_tabulation.json", body)

    def line(name: str, c: Optional[dict[str, Any]]) -> None:
        if c is None:
            print(f"  {name:58s} not available")
        else:
            print(f"  {name:58s} decided {c['decided_covered']:5d} of {c['decided_rows']:5d} covered  (missed {c['decided_missed']:3d} in {c['units_with_a_missed_decided_interval']:2d} of {c['units_with_a_decision']:2d} units; "
                  f"truth below {c['missed_low_side_truth_below_interval']}, above {c['missed_high_side_truth_above_interval']})   eligible {c['eligible_covered']} of {c['eligible_rows']}")

    for label, blk in body["first_round"].items():
        print("== first round,", label)
        for k, v in blk.items():
            if v is None:
                print(f"  {k}: not available")
                continue
            line(k + " | error interval", v["error_interval_against_grid_truth"])
            line(k + " | non-rigid interval", v["nonrigid_interval_against_grid_truth"])
            line(k + " | non-rigid vs designed residual", v["nonrigid_interval_against_designed_residual"])
    print("== paired")
    for k, v in body["paired"].items():
        if v is None:
            print(f"  {k}: not available")
            continue
        line(k + " | exp1010", v["exp1010_nonrigid_interval_against_grid_truth"])
        line(k + " | exp1010 vs designed", v["exp1010_nonrigid_interval_against_designed_residual"])
        line(k + " | kept by repaired arm", v["decisions_kept_by_the_repaired_arm"])
        line(k + " | removed by repaired arm", v["decisions_removed_by_the_repaired_arm"])
    print("pinned_interval_coverage_tabulation.json sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
