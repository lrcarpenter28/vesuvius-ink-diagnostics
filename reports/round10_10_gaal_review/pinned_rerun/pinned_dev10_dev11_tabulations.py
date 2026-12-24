"""Descriptive tabulations of the two fresh-world confirmations run beside the pinned rerun (`0.00 CU`).

Reads the row files written by `dev10_oblique_structure_confirmation.py` and `dev11_unrelated_sheets_confirmation.py`
and writes `pinned_dev10_dev11_tabulations.json`. It evaluates nothing and draws nothing. Every endpoint of the two
confirmations is in their own summaries, computed by code frozen before their namespaces were drawn; what is here
was written AFTER those rows were seen and is description only: which proposals the false decisions sit on, how the
fitted displacement scales with the slope, how far the held-out anchor is from its thresholds on the rows the
repaired arm kept, and the per-unit unions under both readings.

    python -B -W error::RuntimeWarning pinned_dev10_dev11_tabulations.py
"""

from __future__ import annotations

import csv
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round10_11_dev"))

import gaal11_common as C  # noqa: E402

G = C.G
DEC = ("SUPPORT", "CONTRADICT")
# thresholds of the frozen anchor, read from the frozen spec at run time (not retyped here)


def _rows(name: str) -> list[dict[str, str]] | None:
    p = HERE / name
    if not p.exists():
        return None
    csv.field_size_limit(2**31 - 1)
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _t(x: str) -> bool:
    return x == "True"


def _f(x: str) -> float | None:
    return None if x in ("", "None") else float(x)


def _q(vals: list[float]) -> Any:
    v = sorted(x for x in vals if x is not None)
    if not v:
        return None
    return {"n": len(v), "min": round(v[0], 4), "median": round(st.median(v), 4), "max": round(v[-1], 4)}


def _unit(r: dict[str, str]) -> tuple[str, str]:
    return (r["world"], r["family"])


def _along(r: dict[str, str]) -> float:
    lbl = r["offset_label"]
    if lbl == "off_0":
        return 0.0
    if lbl == "off_surface_apparent":
        return float(r["surface_apparent_shift_um"])
    return float(lbl.replace("off_", ""))


def _false_second(r: dict[str, str], verdict: str) -> bool:
    """Same rule as the frozen confirmation script: the structure counted as correspondence at its displacement
    between the two surfaces; a decision is false when its sign disagrees with that at 25 um."""
    if verdict not in DEC:
        return False
    err = abs(float(r["surface_apparent_shift_um"]) - _along(r))
    return bool((verdict == "SUPPORT" and err >= 25.0) or (verdict == "CONTRADICT" and err < 25.0))


def _margins(rr: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "rows": len(rr),
        "in_sample": {"unexplained": _q([_f(r["anchor_unexpl_frac"]) for r in rr]), "odd_corr": _q([_f(r["anchor_odd_corr"]) for r in rr]),
                      "direct_corr": _q([_f(r["anchor_direct_corr"]) for r in rr]), "z_obs_odd": _q([_f(r["anchor_z_obs_odd"]) for r in rr]),
                      "total_shift_um": _q([_f(r["anchor_median_total_shift_um"]) for r in rr])},
        "held_out": {"unexplained": _q([_f(r["cvq_unexpl_frac"]) for r in rr]), "odd_corr": _q([_f(r["cvq_odd_corr"]) for r in rr]),
                     "direct_corr": _q([_f(r["cvq_direct_corr"]) for r in rr]), "z_obs_odd": _q([_f(r["cvq_z_obs_odd"]) for r in rr]),
                     "total_shift_um": _q([_f(r["cvq_median_total_shift_um"]) for r in rr]),
                     "fold_vs_full_map_max_um": _q([_f(r["cvq_fold_vs_full_max_um"]) for r in rr])},
        "estimate_um": _q([_f(r["error_estimate_um"]) for r in rr]),
        "landmarks_fitted": _q([_f(r["n_final_fitted"]) for r in rr]),
        "linear_part_frobenius": _q([_f(r["lin_frob"]) for r in rr]),
        "p_operator_null": _q([_f(r["p_out_op_null"]) for r in rr]),
    }


def tab_dev10(rows: list[dict[str, str]]) -> dict[str, Any]:
    obl = [r for r in rows if r["material"].startswith("oblique_")]
    ctl = [r for r in rows if not r["material"].startswith("oblique_")]
    slopes = sorted({float(r["shear_um_per_vx"]) for r in obl})
    out: dict[str, Any] = {"oblique_rows": len(obl), "control_rows": len(ctl), "units": len({_unit(r) for r in rows})}
    by: dict[str, Any] = {}
    for s in slopes:
        rr = [r for r in obl if float(r["shear_um_per_vx"]) == s]
        cell: dict[str, Any] = {"inter_surface_displacement_um": sorted({round(float(r["surface_apparent_shift_um"]), 4) for r in rr})}
        for arm, vcol in (("exp1010", "exp1010_verdict"), ("exp1011_shadow", "x11_verdict")):
            c: dict[str, Counter] = defaultdict(Counter)
            for r in rr:
                if r[vcol] in DEC:
                    c[r["offset_label"]][r[vcol]] += 1
            cell[arm + "_decisions_by_proposal"] = {k: dict(v) for k, v in sorted(c.items())}
        dec = [r for r in rr if r["exp1010_verdict"] in DEC]
        sh = [_f(r["anchor_median_total_shift_um"]) for r in dec]
        cell["fitted_total_shift_um_on_exp1010_decisions"] = _q(sh)
        if s > 0 and any(x is not None for x in sh):
            cell["median_fitted_shift_over_slope_voxels"] = round(st.median([x for x in sh if x is not None]) / s, 3)
        by[f"{s:g}"] = cell
    out["by_slope_um_per_voxel"] = by
    for arm, vcol, fcol in (("exp1010", "exp1010_verdict", "exp1010_false_decision"), ("exp1011_shadow", "x11_verdict", "x11_false_decision")):
        bad = [r for r in obl if _t(r[fcol])]
        bad2 = [r for r in obl if _false_second(r, r[vcol])]
        per_unit = defaultdict(set)
        for r in bad:
            per_unit[_unit(r)].add(r["shear_um_per_vx"])
        out[arm] = {
            "first_reading_any_decision_is_false": {"rows": len(bad), "units": len({_unit(r) for r in bad}), "by_verdict": dict(Counter(r[vcol] for r in bad)),
                                                    "units_by_family": dict(Counter(k[1] for k in per_unit)), "units_by_pitch": dict(Counter(next(r["pitch_um"] for r in bad if _unit(r) == k) for k in per_unit)),
                                                    "units_by_number_of_slopes_failing": dict(sorted(Counter(len(v) for v in per_unit.values()).items()))},
            "second_reading_structure_is_correspondence": {"rows": len(bad2), "units": len({_unit(r) for r in bad2}), "by_verdict": dict(Counter(r[vcol] for r in bad2)),
                                                           "by_slope": dict(sorted(Counter(r["shear_um_per_vx"] for r in bad2).items()))},
        }
    b10 = [r for r in obl if _t(r["exp1010_false_decision"])]
    kept = [r for r in b10 if r["x11_verdict"] in DEC]
    gone = [r for r in b10 if r["x11_verdict"] not in DEC]
    out["what_the_repaired_arm_did_with_the_false_decisions_of_exp1010"] = {
        "kept": _margins(kept), "removed": _margins(gone), "removed_by_reason": dict(Counter(r["x11_reason"] for r in gone)),
        "kept_rows_with_held_out_unexplained_within_0p05_of_the_threshold": sum(1 for r in kept if _f(r["cvq_unexpl_frac"]) is not None and _f(r["cvq_unexpl_frac"]) > THR_UNEXPL - 0.05),
        "removed_rows_with_held_out_unexplained_within_0p05_above_the_threshold": sum(1 for r in gone if _f(r["cvq_unexpl_frac"]) is not None and THR_UNEXPL < _f(r["cvq_unexpl_frac"]) <= THR_UNEXPL + 0.05),
    }
    cd = [r for r in ctl if r["exp1010_verdict"] in DEC]
    out["control_known_shift"] = {"rows": len(ctl), "exp1010_decisions": len(cd), "exp1010_false": sum(1 for r in ctl if _t(r["exp1010_false_decision"])),
                                  "shadow_decisions": sum(1 for r in ctl if r["x11_verdict"] in DEC), "shadow_false": sum(1 for r in ctl if _t(r["x11_false_decision"])),
                                  "margins_on_exp1010_decisions": _margins(cd)}
    return out


def tab_dev11(rows: list[dict[str, str]]) -> dict[str, Any]:
    out: dict[str, Any] = {"rows": len(rows), "units": len({_unit(r) for r in rows}), "materials": dict(Counter(r["material"] for r in rows))}
    for arm, vcol, fcol in (("exp1010", "exp1010_verdict", "exp1010_false_decision"), ("exp1011_shadow", "x11_verdict", "x11_false_decision")):
        bad = [r for r in rows if _t(r[fcol])]
        units = {_unit(r) for r in bad}
        fam_pitch = Counter()
        for k in units:
            fam_pitch[(k[1], next(r["pitch_um"] for r in bad if _unit(r) == k))] += 1
        all_fp = Counter()
        for k in {_unit(r) for r in rows}:
            all_fp[(k[1], next(r["pitch_um"] for r in rows if _unit(r) == k))] += 1
        out[arm] = {
            "false_decision_rows": len(bad), "units_with_any": len(units), "by_verdict": dict(Counter(r[vcol] for r in bad)),
            "by_proposal": {k: dict(v) for k, v in sorted(_nest(bad, vcol).items())},
            "by_direction": dict(Counter(r["direction"] for r in bad)),
            "units_failing_by_family_and_pitch": {f"{k[0]}|{k[1]}": f"{fam_pitch.get(k, 0)} of {all_fp[k]}" for k in sorted(all_fp)},
            "rows_per_failing_unit": dict(sorted(Counter(sum(1 for r in bad if _unit(r) == k) for k in units).items())),
            "units_with_both_directions_failing": sum(1 for k in units if len({r["direction"] for r in bad if _unit(r) == k}) == 2),
            "magnitude_of_the_proposal_um": dict(sorted(Counter(_mag(r["offset_label"]) for r in bad).items())),
        }
    b10 = [r for r in rows if _t(r["exp1010_false_decision"])]
    kept = [r for r in b10 if r["x11_verdict"] in DEC]
    gone = [r for r in b10 if r["x11_verdict"] not in DEC]
    ins = [r for r in rows if _t(r["anchor_consistent"])]
    out["in_sample_anchor_consistent_without_correspondence"] = {
        "rows": len(ins), "of_rows_reaching_the_anchor": sum(1 for r in rows if _t(r["anchor_stage"])), "units": len({_unit(r) for r in ins}),
        "held_out_also_passes": sum(1 for r in ins if _t(r["cvq_pass"])), "units_where_held_out_also_passes": len({_unit(r) for r in ins if _t(r["cvq_pass"])}),
        "exp1010_reason_on_these_rows": dict(Counter(r["exp1010_reason"] for r in ins)), "margins": _margins(ins),
    }
    out["what_the_repaired_arm_did_with_the_false_decisions_of_exp1010"] = {
        "kept": _margins(kept), "removed": _margins(gone), "removed_by_reason": dict(Counter(r["x11_reason"] for r in gone)),
        "removed_rows_with_held_out_unexplained_within_0p05_above_the_threshold": sum(1 for r in gone if _f(r["cvq_unexpl_frac"]) is not None and THR_UNEXPL < _f(r["cvq_unexpl_frac"]) <= THR_UNEXPL + 0.05),
        "removed_rows_failing_only_on_held_out_direct_corr": sum(1 for r in gone if _f(r["cvq_unexpl_frac"]) is not None and _f(r["cvq_unexpl_frac"]) <= THR_UNEXPL and _f(r["cvq_direct_corr"]) is not None and _f(r["cvq_direct_corr"]) < THR_DIRECT),
        "kept_rows_with_held_out_unexplained_within_0p05_of_the_threshold": sum(1 for r in kept if _f(r["cvq_unexpl_frac"]) is not None and _f(r["cvq_unexpl_frac"]) > THR_UNEXPL - 0.05),
    }
    pitch_vx = lambda r: float(r["pitch_um"])  # noqa: E731
    out["fitted_total_displacement_in_voxel_pitches"] = {
        "false_decisions_of_exp1010": _q([_f(r["anchor_median_total_shift_um"]) / pitch_vx(r) for r in b10 if _f(r["anchor_median_total_shift_um"]) is not None]),
        "false_decisions_of_the_repaired_arm": _q([_f(r["anchor_median_total_shift_um"]) / pitch_vx(r) for r in kept if _f(r["anchor_median_total_shift_um"]) is not None]),
    }
    return out


def _mag(lbl: str) -> str:
    if lbl == "off_0":
        return "0"
    if "pitch" in lbl:
        return "1 pitch"
    return lbl.replace("off_", "").lstrip("+-")


def _nest(rr: list[dict[str, str]], vcol: str) -> dict[str, Counter]:
    c: dict[str, Counter] = defaultdict(Counter)
    for r in rr:
        c[r["offset_label"]][r[vcol]] += 1
    return c


def main() -> int:
    rt = G.assert_governed_runtime()
    import gaal11_shadow_repairs as X

    global THR_UNEXPL, THR_DIRECT
    spec = X.SPEC
    th = _find_thresholds(spec)
    THR_UNEXPL, THR_DIRECT = th["unexplained_max"], th["direct_corr_min"]
    body: dict[str, Any] = {"script": "pinned_dev10_dev11_tabulations", "runtime": rt, "status": "descriptive; written after the rows were seen; no endpoint is defined here",
                            "anchor_thresholds_used": th}
    for key, name, fn in (("dev10_oblique_structure", "dev10_oblique_structure_pinned_rows.csv", tab_dev10), ("dev11_unrelated_sheets", "dev11_unrelated_sheets_pinned_rows.csv", tab_dev11)):
        rows = _rows(name)
        body[key] = None if rows is None else {"rows_file": name, "rows_file_sha256": G.sha256_file(HERE / name), **fn(rows)}
    sha = G.write_json(HERE / "pinned_dev10_dev11_tabulations.json", body)
    print("pinned_dev10_dev11_tabulations.json sha256", sha)
    return 0


def _find_thresholds(spec: Any) -> dict[str, float]:
    """The frozen anchor thresholds as the repaired arm's spec records them; falls back to the values of the frozen
    evaluator (0.55 unexplained, 0.30 direct correlation) only if the spec does not carry them, and says which."""
    found: dict[str, float] = {}

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                kl = str(k).lower()
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if "unexpl" in kl and "unexplained_max" not in found:
                        found["unexplained_max"] = float(v)
                    if "direct" in kl and "direct_corr_min" not in found:
                        found["direct_corr_min"] = float(v)
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)

    walk(spec)
    src = "frozen spec of the repaired arm" if len(found) == 2 else "frozen evaluator defaults (spec carries no such entry)"
    found.setdefault("unexplained_max", 0.55)
    found.setdefault("direct_corr_min", 0.30)
    return {**found, "source": src}


THR_UNEXPL, THR_DIRECT = 0.55, 0.30

if __name__ == "__main__":
    sys.exit(main())
