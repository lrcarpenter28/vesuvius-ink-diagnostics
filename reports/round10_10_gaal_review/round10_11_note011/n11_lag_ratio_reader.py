"""Note 011 - the chart-lag ratio of layer `x13c` on GENUINE shifts, read across this note's row tables (`0.00 CU`;
reads CSV files only, draws nothing, evaluates nothing).

WHY THIS READER EXISTS
  The third guard keeps a decision of `x11g` only when the lag between the two demixed surface images, read with one
  and with two outer stations dropped, shortens by no more than 0.25 of what an oblique shared structure would
  produce.  On the band-pass and cellular families the larger of the two ratios on correct decisions has a median
  near 0.03.  The self-test of the faint-family check (one world of the self-test namespace) returned 0.10 to 0.12
  at contrast 1.00 and noise 0.40 and 0.21 to 0.24 at 0.90 and 0.55: close to the limit.  This reader tabulates
  that ratio wherever a genuine shift was drawn, so the margin of the frozen limit is reported for every family
  and noise level instead of being inferred from one world.

WHEN IT WAS WRITTEN
  After the self-tests of all four batteries and BEFORE any world of the scope check's namespace was drawn; the
  confirmation battery was running.  No design freeze stamps this file, so that order rests on this sentence.
  It defines no bar.

WHAT IT REPORTS, per table and per group
  * decided rows of `x11g` on genuine-shift material, and how many `x13c` kept;
  * the larger of the two chart-lag ratios on those rows: quantiles, the share above 0.25, the share on which a
    ratio could not be formed;
  * the same per scene-direction (the median over its decided rows), because the proposals of one scene-direction
    read almost the same image pair and are not independent;
  * how many decided rows a limit of 0.15, 0.20, 0.25, 0.30, 0.40 or 0.50 would keep (rows without both ratios
    are never kept).

    python -B n11_lag_ratio_reader.py            (real tables; skips the ones that do not exist yet)
    python -B n11_lag_ratio_reader.py --selftest (the self-test tables; output named ..._selftest.json)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
LIMITS = (0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
FROZEN_LIMIT = 0.25
DEC = ("SUPPORT", "CONTRADICT")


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


def _larger(row: dict[str, str]) -> float | None:
    a, b = _f(row.get("drop1_lagc_ratio")), _f(row.get("drop2_lagc_ratio"))
    return None if (a is None or b is None) else max(a, b)


def _block(rows: list[dict[str, str]], scene_key: Callable[[dict[str, str]], tuple]) -> dict[str, Any]:
    dec = [r for r in rows if r.get("x11g_verdict") in DEC]
    big = [_larger(r) for r in dec]
    have = [v for v in big if v is not None]
    scenes: dict[tuple, list[float]] = defaultdict(list)
    for r, v in zip(dec, big):
        if v is not None:
            scenes[scene_key(r)].append(v)
    per_scene = [sorted(v)[len(v) // 2] if len(v) % 2 else 0.5 * (sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2]) for v in scenes.values()]
    return {
        "rows": len(rows), "decided_by_x11g": len(dec), "kept_by_x13c": sum(1 for r in dec if r.get("x13c_verdict") == r.get("x11g_verdict")),
        "kept_by_x13b": (sum(1 for r in dec if r.get("x13b_verdict") == r.get("x11g_verdict")) if (dec and "x13b_verdict" in dec[0]) else None),
        "decided_rows_without_both_ratios": len(dec) - len(have),
        "larger_ratio_on_decided_rows": {"n": len(have), "min": _q(have, 0.0), "q25": _q(have, 0.25), "median": _q(have, 0.5), "q75": _q(have, 0.75), "q90": _q(have, 0.9), "max": _q(have, 1.0),
                                         "share_above_the_frozen_limit": None if not have else round(sum(1 for v in have if v > FROZEN_LIMIT) / len(have), 4)},
        "per_scene_direction_median_of_its_decided_rows": {"n": len(per_scene), "q25": _q(per_scene, 0.25), "median": _q(per_scene, 0.5), "q75": _q(per_scene, 0.75), "max": _q(per_scene, 1.0),
                                                           "scene_directions_above_the_frozen_limit": sum(1 for v in per_scene if v > FROZEN_LIMIT)},
        "decided_rows_a_limit_would_keep": {f"{lim:.2f}": sum(1 for v in have if v <= lim) for lim in LIMITS},
    }


# table -> (file, genuine-shift filter, group columns, scene-direction key)
def _tables(selftest: bool) -> list[dict[str, Any]]:
    s = "_selftest" if selftest else ""
    return [
        {"label": "run_F_confirmation", "file": f"n11_x13c_confirmation{s}_rows.csv", "keep": lambda r: r["material_class"] == "TRUE_SHIFT",
         "groups": [("family",), ("noise_model",), ("geometry",), ("family", "noise_model"), ("geometry", "noise_model"), ("pitch_um",)],
         "scene": lambda r: (r["world"], r["family"], r["geometry"], r["noise_model"], r["material"], r["direction"])},
        {"label": "run_P_pair_line_true_shift", "file": f"n11_pair_line_probe{s}_rows.csv", "keep": lambda r: r["material_class"] == "TRUE_SHIFT",
         "groups": [("family",), ("geometry",)], "scene": lambda r: (r["world"], r["family"], r["geometry"], r["noise_model"], r["material"], r["direction"])},
        {"label": "run_P_pair_line_tilted_true_shift", "file": f"n11_pair_line_probe{s}_rows.csv", "keep": lambda r: r["material_class"] == "TILTED_TRUE_SHIFT",
         "groups": [("material",), ("geometry",)], "scene": lambda r: (r["world"], r["family"], r["geometry"], r["noise_model"], r["material"], r["direction"])},
        {"label": "run_P_pair_line_shift_beside_static", "file": f"n11_pair_line_probe{s}_rows.csv", "keep": lambda r: r["material_class"] == "SHIFT_BESIDE_STATIC",
         "groups": [("material",), ("geometry",)], "scene": lambda r: (r["world"], r["family"], r["geometry"], r["noise_model"], r["material"], r["direction"])},
        {"label": "run_S_faint_family", "file": f"n11_faint_weak_scope_check_partW{s}_rows.csv", "keep": lambda r: r["truth_class"] in ("CORRECT", "WRONG", "EXACT_BOUNDARY_25UM"),
         "groups": [("condition", "noise_mode"), ("condition", "noise_mode", "pitch_um")], "scene": lambda r: (r["world"], r["condition"], r["noise_mode"], r["material"], r["direction"])},
        {"label": "run_H_rehearsal_committed_builder", "file": f"n11_rehearsal_x13c_committed_builder{s}_rows.csv", "keep": lambda r: r["realized_truth_type"] in ("CORRECT", "WRONG"),
         "groups": [("noise_mode",), ("noise_mode", "sample_pitch_b_factor"), ("noise_mode", "cell")], "scene": lambda r: (r["namespace"], r["parent"], r["cell"], r["noise_mode"], r["direction"])},
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    out: dict[str, Any] = {
        "what": "the larger chart-lag ratio of layer x13c on genuine-shift material, by family, noise and geometry; descriptive, no bar",
        "is_selftest_tables": bool(a.selftest), "frozen_limit": FROZEN_LIMIT, "limits_tabulated": list(LIMITS),
        "written_after_the_selftests_and_before_any_world_of_the_scope_check_was_drawn": True, "tables": {}, "tables_not_found": [],
    }
    for t in _tables(a.selftest):
        p = HERE / t["file"]
        if not p.exists():
            out["tables_not_found"].append(t["file"])
            continue
        with p.open(encoding="utf-8", newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if t["keep"](r)]
        blk: dict[str, Any] = {"file": t["file"], "file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "all": _block(rows, t["scene"]), "by": {}}
        for g in t["groups"]:
            if not all(c in rows[0] for c in g) if rows else True:
                continue
            parts: dict[str, list[dict[str, str]]] = defaultdict(list)
            for r in rows:
                parts["|".join(str(r[c]) for c in g)].append(r)
            blk["by"]["|".join(g)] = {k: _block(v, t["scene"]) for k, v in sorted(parts.items())}
        out["tables"][t["label"]] = blk
        al = blk["all"]
        print(t["label"], "decided", al["decided_by_x11g"], "kept", al["kept_by_x13c"], "ratio", {k: al["larger_ratio_on_decided_rows"][k] for k in ("n", "median", "q90", "max", "share_above_the_frozen_limit")})
        for gname, parts_ in blk["by"].items():
            for k, v in parts_.items():
                lr = v["larger_ratio_on_decided_rows"]
                print("    ", gname, k, "| decided", v["decided_by_x11g"], "kept", v["kept_by_x13c"], "| median", lr["median"], "q90", lr["q90"], "max", lr["max"], "above", lr["share_above_the_frozen_limit"],
                      "| scenes above", v["per_scene_direction_median_of_its_decided_rows"]["scene_directions_above_the_frozen_limit"], "of", v["per_scene_direction_median_of_its_decided_rows"]["n"])
    name = "n11_lag_ratio_reader_selftest.json" if a.selftest else "n11_lag_ratio_reader.json"
    (HERE / name).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(name, "sha256", hashlib.sha256((HERE / name).read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
