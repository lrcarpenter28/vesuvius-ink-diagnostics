"""Post hoc reading: from what tilt does the lag-ratio rule abstain on a REAL shift? (`0.00 CU`; draws nothing).

Note 010, Decision 15, scores an abstention on a real match outside the yield floors when the normal is tilted by
12 degrees or more (2 um per voxel or more).  Its audit puts 4.8 to 12.1 % of adjacent-wrap pairs between 6 and 12
degrees.  This script asks, on rows that already exist, where between "no tilt" and 12 degrees the rule starts to
remove correct decisions.  It evaluates nothing and draws no random number.

1. First-order arithmetic.  A stack sheared sideways by `s` um per voxel of depth moves the lag of the image pair
   by `s * L(k)` along the tilt, `L(k)` being the span of the stencil with `k` outer stations dropped.  For a real
   shift `m`:
       tilt ALONG the shift:    lag(k) = m + s L(k)        ratio = s L / (m + s L)
       tilt ACROSS the shift:   lag(k) = (m, s L(k))       ratio = (s L)^2 / (m^2 + (s L)^2)
       tilt AGAINST the shift:  lag(k) = m - s L(k)        ratio = -s L / (m - s L): negative while s L < m, so the
                                                           one-sided rule does not act; beyond that the lag reverses
   The ratio does not depend on `k`.  At the limit `r`: along, `s = r m / ((1 - r) L)`; across,
   `s = m sqrt(r / (1 - r)) / L`.  `L` is taken over the range of spans Note 009 section 7.7 reports (7.5 to 8.8
   voxels; the measured bias of the fit there is 8.1 voxels per um per voxel).

2. The frozen rows of Probe T (Note 009; namespace `10696118`, flat worlds, one sampling grid, the committed noise
   estimate, layer x13b).  On one sampling grid x13c is x13b row for row (the regression gate of this note), so
   these rows say what x13c does there.  Only rows with the TRUE proposal are read.

3. The rows of Run P of this note, where they exist (curved exact-pitch charts, the consistent estimate, x13c).

4. Other limits (added after Run P had been read; the same caveat, doubled: the limit is one number and these rows
   have now been read to discuss it).  For every row table that holds false decisions of `x11g` (Probe T and Run E
   of Note 009, Runs F and P of this note): the smallest value of the larger ratio on a false decision.  A limit
   at or above that value would have kept that decision.  And on Probe T: how many correct decisions each limit
   would keep per tilt cell, and how many of the false ones.  Rows without both ratios are never kept.

Everything here is post hoc and descriptive.  No bar.

    python -B -W error::RuntimeWarning n11_tilt_band_reading.py [--selftest]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
N9 = HERE.parent / "round10_11_note009"
PROBE_T = N9 / "n9_tilted_normal_probe_rows.csv"
RUN_P = HERE / "n11_pair_line_probe_rows.csv"
RUN_P_SELFTEST = HERE / "n11_pair_line_probe_selftest_rows.csv"
OUT = HERE / "n11_tilt_band_reading.json"

LIMIT = 0.25
PITCHES_UM = (8.640, 9.362)
SPANS_VX = (7.5, 8.1, 8.8)
SHIFTS_UM = (12.0, 15.0, 18.0, 24.0)
SLOPES = (0.5, 1.0, 2.0, 3.0)
DEC = ("SUPPORT", "CONTRADICT")
AUDIT_QUOTED_FROM_NOTE_010 = {
    "source": "Note 010 section 1.2, row 2 (adjacent-wrap normal tilt); Weaver's audit, not recomputed here: the scan data are not in this checkout",
    "PHerc0800_B04": {"median_deg": 2.05, "p90_deg": 6.55, "p95_deg": 8.60, "share_at_6_deg_or_more": 0.1206, "share_at_12_deg_or_more": 0.0145, "share_at_18_deg_or_more": 0.0012},
    "PHerc0813_B02": {"median_deg": 1.67, "p90_deg": 4.58, "p95_deg": 5.92, "share_at_6_deg_or_more": 0.0480, "share_at_12_deg_or_more": 0.0027, "share_at_18_deg_or_more": 0.0002},
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _q(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 4)


def _deg(slope: float, pitch: float) -> float:
    return round(math.degrees(math.atan(slope / pitch)), 2)


def first_order(direction: str, slope: float, shift: float, span: float) -> float | None:
    sl = slope * span
    if direction == "along":
        return sl / (shift + sl)
    if direction == "across":
        return sl * sl / (shift * shift + sl * sl)
    if direction == "against":
        return None if abs(shift - sl) < 1e-9 else -sl / (shift - sl)
    return 0.0


def arithmetic() -> dict[str, Any]:
    r = LIMIT
    out: dict[str, Any] = {"limit": r, "spans_vx": list(SPANS_VX), "thresholds": {}, "predicted_ratio_at_span_8p1_for_a_shift_of_18um": {}}
    for m in SHIFTS_UM:
        cell: dict[str, Any] = {}
        for name, fn in (("tilt_along_the_shift", lambda L, m=m: r * m / ((1.0 - r) * L)), ("tilt_across_the_shift", lambda L, m=m: m * math.sqrt(r / (1.0 - r)) / L)):
            lo, mid, hi = fn(SPANS_VX[2]), fn(SPANS_VX[1]), fn(SPANS_VX[0])
            cell[name] = {"slope_um_per_vx_at_spans_8p8|8p1|7p5": [round(lo, 3), round(mid, 3), round(hi, 3)],
                          "degrees_by_pitch": {str(p): [_deg(lo, p), _deg(mid, p), _deg(hi, p)] for p in PITCHES_UM}}
        out["thresholds"][f"shift_{m:g}um"] = cell
    for d in ("along", "across", "against"):
        out["predicted_ratio_at_span_8p1_for_a_shift_of_18um"][d] = {f"{s:g}": (None if first_order(d, s, 18.0, 8.1) is None else round(first_order(d, s, 18.0, 8.1), 3)) for s in SLOPES}
    out["degrees_of_the_slopes"] = {f"{s:g}": {str(p): _deg(s, p) for p in PITCHES_UM} for s in SLOPES}
    return out


def _cell(rows: list[dict[str, str]], base: str, guard: str, r1: str, r2: str, direction: str, slope: float) -> dict[str, Any]:
    sup_b = [r for r in rows if r[f"{base}_verdict"] == "SUPPORT"]
    sup_g = [r for r in rows if r[f"{guard}_verdict"] == "SUPPORT"]
    big = []
    for r in sup_b:
        a, b = _f(r.get(r1)), _f(r.get(r2))
        if a is not None and b is not None:
            big.append(max(a, b))
    pred = first_order(direction, slope, 18.0, 8.1) if direction != "none" else 0.0
    return {"rows_with_the_true_proposal": len(rows), f"SUPPORT_by_{base}": len(sup_b), f"SUPPORT_by_{guard}": len(sup_g),
            f"kept_fraction_of_{base}": (round(len(sup_g) / len(sup_b), 3) if sup_b else None),
            "false_decisions_of_the_guarded_layer": sum(1 for r in rows if r[f"{guard}_verdict"] == "CONTRADICT"),
            "larger_ratio_on_the_SUPPORTs_of_the_base_layer": {"n": len(big), "q25": _q(big, 0.25), "median": _q(big, 0.5), "q75": _q(big, 0.75),
                                                              "above_the_limit": sum(1 for v in big if v > LIMIT)},
            "first_order_ratio_at_span_8p1": (None if pred is None else round(pred, 3))}


def probe_t() -> dict[str, Any]:
    with PROBE_T.open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["offset_label"] == "res_0"]
    assert rows and all(r["truth_class"] == "CORRECT" for r in rows), "the rows with the true proposal are not all CORRECT"
    out: dict[str, Any] = {"file": PROBE_T.name, "sha256": _sha(PROBE_T), "layer": "x13b on one sampling grid (x13c is the same there, row for row)", "noise_estimate": "committed", "cells": {}}
    for d in ("none", "along", "across", "against"):
        for s in ((0.0,) if d == "none" else SLOPES):
            sub = [r for r in rows if r["tilt_direction"] == d and abs(float(r["tilt_slope_um_per_vx"]) - s) < 1e-9]
            out["cells"][f"{d}|{s:g}"] = _cell(sub, "x11g", "x13b", "drop1_lag_ratio", "drop2_lag_ratio", d, s)
    return out


def run_p(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["proposal_label"] == "residual_0um" and r["material_class"] in ("TRUE_SHIFT", "TILTED_TRUE_SHIFT")]
    out: dict[str, Any] = {"file": path.name, "sha256": _sha(path), "layer": "x13c on curved exact-pitch charts", "noise_estimate": "consistent (NX)", "cells": {}, "cells_by_geometry": {}}
    keys = sorted({(r["tilt_direction"], float(r["slope_um_per_vx"] or 0.0)) for r in rows})
    for d, s in keys:
        sub = [r for r in rows if r["tilt_direction"] == d and abs(float(r["slope_um_per_vx"] or 0.0) - s) < 1e-9]
        out["cells"][f"{d}|{s:g}"] = _cell(sub, "x11g", "x13c", "drop1_lagc_ratio", "drop2_lagc_ratio", d, s)
        for g in sorted({r["geometry"] for r in sub}):
            out["cells_by_geometry"][f"{d}|{s:g}|{g}"] = _cell([r for r in sub if r["geometry"] == g], "x11g", "x13c", "drop1_lagc_ratio", "drop2_lagc_ratio", d, s)
    return out


OTHER_LIMITS = (0.25, 0.30, 0.35, 0.40, 0.50, 0.60)
RUN_E = N9 / "n9_span_guard_v2_confirmation_rows.csv"
RUN_F = HERE / "n11_x13c_confirmation_rows.csv"


def _is_false(verdict: str, truth: str) -> bool:
    """Note 008 Decision 9: a SUPPORT of anything but a CORRECT proposal, or a veto of a CORRECT one."""
    return (verdict == "SUPPORT" and truth != "CORRECT") or (verdict == "CONTRADICT" and truth == "CORRECT")


def _larger(r: dict[str, str], r1: str, r2: str) -> float | None:
    a, b = _f(r.get(r1)), _f(r.get(r2))
    return None if a is None or b is None else max(a, b)


def other_limits(run_p_path: Path) -> dict[str, Any]:
    tables = (("probe_T_note_009", PROBE_T, "drop1_lag_ratio", "drop2_lag_ratio", ("world", "family")),
              ("run_E_note_009", RUN_E, "drop1_lag_ratio", "drop2_lag_ratio", ("world", "family")),
              ("run_F_note_011", RUN_F, "drop1_lagc_ratio", "drop2_lagc_ratio", ("world", "family")),
              ("run_P_note_011", run_p_path, "drop1_lagc_ratio", "drop2_lagc_ratio", ("world", "family")))
    out: dict[str, Any] = {"limits": list(OTHER_LIMITS), "frozen_limit": LIMIT, "false_decisions_of_x11g": {}}
    lowest: list[float] = []
    for name, path, r1, r2, unit in tables:
        if not path.exists():
            out["false_decisions_of_x11g"][name] = f"{path.name} does not exist"
            continue
        with path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        fs = [r for r in rows if _is_false(r["x11g_verdict"], r["truth_class"])]
        big = sorted(v for v in (_larger(r, r1, r2) for r in fs) if v is not None)
        rec = {"file": path.name, "sha256": _sha(path), "false_decision_rows": len(fs), "units_with_one": len({tuple(r[c] for c in unit) for r in fs}),
               "rows_with_both_ratios": len(big), "smallest_larger_ratio": (round(big[0], 4) if big else None),
               "median_larger_ratio": (round(_q(big, 0.5), 4) if big else None), "largest": (round(big[-1], 4) if big else None),
               "false_decisions_each_limit_would_keep": {f"{lim:g}": sum(1 for v in big if v <= lim) for lim in OTHER_LIMITS}}
        out["false_decisions_of_x11g"][name] = rec
        if big:
            lowest.append(big[0])
    out["smallest_larger_ratio_on_any_false_decision_seen"] = (round(min(lowest), 4) if lowest else None)
    with PROBE_T.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    ok = [r for r in rows if r["x11g_verdict"] in DEC and not _is_false(r["x11g_verdict"], r["truth_class"])]
    cells: dict[str, Any] = {}
    for d, s in sorted({(r["tilt_direction"], float(r["tilt_slope_um_per_vx"])) for r in ok}):
        sub = [r for r in ok if r["tilt_direction"] == d and abs(float(r["tilt_slope_um_per_vx"]) - s) < 1e-9]
        big = [_larger(r, "drop1_lag_ratio", "drop2_lag_ratio") for r in sub]
        cells[f"{d}|{s:g}"] = {"correct_decisions_of_x11g": len(sub), "kept_at_each_limit": {f"{lim:g}": sum(1 for v in big if v is not None and v <= lim) for lim in OTHER_LIMITS}}
    out["probe_T_correct_decisions_of_x11g_kept_at_each_limit"] = cells
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="read Run P's self-test rows; not a result")
    a = ap.parse_args()
    doc: dict[str, Any] = {
        "what": "post hoc and descriptive: where between no tilt and the 12 degrees of Decision 15 the lag-ratio rule starts to abstain on a real shift; no bar; nothing drawn",
        "first_order_arithmetic": arithmetic(),
        "probe_T_of_note_009_frozen_rows": probe_t(),
        "audit_quoted": AUDIT_QUOTED_FROM_NOTE_010,
    }
    p = RUN_P_SELFTEST if a.selftest else RUN_P
    if p.exists():
        doc["run_P_of_this_note"] = run_p(p)
    else:
        doc["run_P_of_this_note"] = f"{p.name} does not exist"
    doc["other_limits_post_hoc"] = other_limits(p)
    out = OUT.with_name(OUT.stem + "_selftest.json") if a.selftest else OUT
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    ar = doc["first_order_arithmetic"]
    print("thresholds for 18 um", json.dumps(ar["thresholds"]["shift_18um"]))
    print("thresholds for 15 um", json.dumps(ar["thresholds"]["shift_15um"]))
    print("predicted ratios", json.dumps(ar["predicted_ratio_at_span_8p1_for_a_shift_of_18um"]))
    for k, v in doc["probe_T_of_note_009_frozen_rows"]["cells"].items():
        print("probe T", k, json.dumps(v))
    if isinstance(doc["run_P_of_this_note"], dict):
        for k, v in doc["run_P_of_this_note"]["cells"].items():
            print("run P", k, json.dumps(v))
    ol = doc["other_limits_post_hoc"]
    for k, v in ol["false_decisions_of_x11g"].items():
        print("false decisions of x11g", k, json.dumps(v) if isinstance(v, dict) else v)
    print("smallest larger ratio on any false decision seen", ol["smallest_larger_ratio_on_any_false_decision_seen"])
    for k, v in ol["probe_T_correct_decisions_of_x11g_kept_at_each_limit"].items():
        print("probe T at other limits", k, json.dumps(v))
    print(out.name, "sha256", _sha(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
