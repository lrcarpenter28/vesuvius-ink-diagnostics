"""Descriptive tabulation of the `dev14` rows: the two verifier families no Round 10.10 battery uses (`0.00 CU`).

Reads `dev14_other_families_pinned_rows.csv` (and, separately, the one-world self-test rows).  Draws no entropy
and imports no project code.  The endpoints N1 to N4 are scored by the frozen script in its own summary; this
file adds

  * endpoint N5 of the freeze: the rows on which the frozen evaluator itself raised, by family and material,
    the units with any, and the size of the violated tolerance (the assertion compares the smallest eigenvalue
    of a difference of two matrices with minus 1e-7 times a scale; the ratio reported here is that eigenvalue
    over the scale);
  * the reasons each arm gave, by family and material;
  * on unrelated sheets, how often the in-sample anchor and the held-out anchor called the pair consistent;
  * on the known shift, the fitted displacement against the true 18 um, by family and pitch.

Nothing here sets or scores a bar.  Written after the self-test rows were seen and before the rows of namespace
`10696112` were read.

Output: `pinned_dev14_tabulation.json`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics as st
from collections import Counter
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
RUN = HERE / "dev14_other_families_pinned_rows.csv"
SELFTEST = HERE / "dev14_selftest_other_families_pinned_rows.csv"
DEC = ("SUPPORT", "CONTRADICT")
TRUE_SHIFT_UM = 18.0
ASSERT_TOL_REL = 1e-7


def fnum(x: Any) -> Optional[float]:
    if x is None:
        return None
    s = str(x).strip()
    if s in ("", "None", "nan", "NaN"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def truthy(x: Any) -> bool:
    return str(x).strip() in ("True", "true", "1")


def q(vals: list[float]) -> Optional[dict[str, float]]:
    if not vals:
        return None
    v = sorted(vals)
    return {"n": len(v), "min": round(v[0], 3), "median": round(st.median(v), 3), "max": round(v[-1], 3)}


def tabulate(path: Path) -> dict[str, Any]:
    csv.field_size_limit(2**31 - 1)
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out: dict[str, Any] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "n_rows": len(rows)}
    units = sorted({(int(r["world"]), r["family"]) for r in rows})
    out["n_units"] = len(units)
    fams = sorted({r["family"] for r in rows})
    mats = sorted({r["material"] for r in rows})

    # ----- N5: rows on which the frozen evaluator raised -----
    n5: dict[str, Any] = {}
    for fam in fams:
        fam_units = sorted({u for u in units if u[1] == fam})
        rec: dict[str, Any] = {"units": len(fam_units), "by_material": {}}
        raised_units: set[tuple[int, str]] = set()
        for mat in mats:
            rr = [r for r in rows if r["family"] == fam and r["material"] == mat]
            ex = [r for r in rr if str(r.get("evaluator_exception") or "").strip() not in ("", "None")]
            kinds = Counter(re.sub(r"min_eig=.*", "", str(r["evaluator_exception"])).strip().rstrip(":").strip() for r in ex)
            ratios = []
            for r in ex:
                m = re.search(r"min_eig=(-?[0-9.eE+-]+), scale=([0-9.eE+-]+)", str(r["evaluator_exception"]))
                if m:
                    ratios.append(float(m.group(1)) / float(m.group(2)))
            u_any = sorted({(int(r["world"]), r["family"]) for r in ex})
            raised_units.update(u_any)
            rec["by_material"][mat] = {
                "rows": len(rr), "rows_raised": len(ex), "units_with_any": len(u_any),
                "rows_raised_per_failing_unit": sorted(Counter((int(r["world"]), r["family"]) for r in ex).values()),
                "exception_kinds": dict(kinds),
                "min_eig_over_scale": ({"n": len(ratios), "most_negative": min(ratios), "least_negative": max(ratios), "tolerance": -ASSERT_TOL_REL} if ratios else None),
                "by_direction": dict(Counter(r["direction"] for r in ex)),
                "by_pitch_um": dict(Counter(r["pitch_um"] for r in ex)),
                "repaired_arm_verdicts_on_those_rows": dict(Counter(r["x11_verdict"] for r in ex)),
            }
        rec["units_with_any_raised_row"] = len(raised_units)
        n5[fam] = rec
    out["N5_rows_on_which_the_frozen_evaluator_raised"] = n5

    # ----- reasons by family and material -----
    reasons: dict[str, Any] = {}
    for fam in fams:
        for mat in mats:
            rr = [r for r in rows if r["family"] == fam and r["material"] == mat]
            reasons[f"{fam}|{mat}"] = {
                "rows": len(rr),
                "exp1010_verdicts": dict(Counter(r["exp1010_verdict"] for r in rr)),
                "exp1010_reasons": dict(Counter(r["exp1010_reason"] for r in rr).most_common()),
                "repaired_arm_verdicts": dict(Counter(r["x11_verdict"] for r in rr)),
                "repaired_arm_reasons": dict(Counter(r["x11_reason"] for r in rr).most_common()),
                "exp1010_false_rows": sum(1 for r in rr if r["exp1010_verdict"] in DEC and truthy(r["exp1010_false_decision"])),
                "repaired_arm_false_rows": sum(1 for r in rr if r["x11_verdict"] in DEC and truthy(r["x11_false_decision"])),
            }
    out["verdicts_and_reasons"] = reasons

    # ----- the anchor on unrelated sheets -----
    anchor: dict[str, Any] = {}
    for fam in fams:
        rr = [r for r in rows if r["family"] == fam and r["material"].startswith("disjoint_unrelated")]
        ev = [r for r in rr if str(r.get("anchor_consistent") or "").strip() in ("True", "False")]
        ins = [r for r in ev if truthy(r["anchor_consistent"])]
        both = [r for r in ins if truthy(r.get("cvq_pass"))]
        anchor[fam] = {
            "rows": len(rr), "rows_where_the_anchor_was_evaluated": len(ev),
            "in_sample_anchor_consistent": len(ins), "units_with_any": len({(r["world"], r["family"]) for r in ins}),
            "held_out_anchor_also_passes": len(both), "units_with_any_held_out_pass": len({(r["world"], r["family"]) for r in both}),
            "in_sample_unexplained_fraction_on_those_rows": q([v for v in (fnum(r["anchor_unexpl_frac"]) for r in ins) if v is not None]),
            "fitted_total_shift_um_on_those_rows": q([v for v in (fnum(r["anchor_median_total_shift_um"]) for r in ins) if v is not None]),
            "exp1010_reasons_on_those_rows": dict(Counter(r["exp1010_reason"] for r in ins).most_common()),
        }
    out["anchor_on_unrelated_sheets"] = anchor

    # ----- the known shift -----
    shift: dict[str, Any] = {}
    for fam in fams:
        for pitch in sorted({r["pitch_um"] for r in rows}):
            rr = [r for r in rows if r["family"] == fam and r["material"].startswith("known_shift") and r["pitch_um"] == pitch]
            if not rr:
                continue
            fit = [v for v in (fnum(r["anchor_median_total_shift_um"]) for r in rr) if v is not None]
            dec = [r for r in rr if r["exp1010_verdict"] in DEC]
            dec_x = [r for r in rr if r["x11_verdict"] in DEC]
            shift[f"{fam}|{pitch}"] = {
                "rows": len(rr), "units": len({r["world"] for r in rr}),
                "fitted_total_shift_um": q(fit),
                "rows_fitted_outside_12_to_24_um": sum(1 for v in fit if not (12.0 <= v <= 24.0)),
                "exp1010_decisions": len(dec), "exp1010_false": sum(1 for r in dec if truthy(r["exp1010_false_decision"])),
                "exp1010_units_with_any_decision": len({r["world"] for r in dec}),
                "repaired_arm_decisions": len(dec_x), "repaired_arm_false": sum(1 for r in dec_x if truthy(r["x11_false_decision"])),
                "exp1010_reasons": dict(Counter(r["exp1010_reason"] for r in rr).most_common(6)),
            }
    out["known_shift_by_family_and_pitch"] = shift
    return out


def exceptions_elsewhere() -> dict[str, Any]:
    """How often the frozen evaluator raised in the paired rows files of this rerun that draw the cellular and the
    band-pass family (every `*_pinned_rows.csv` with an `evaluator_exception` column, here and in the dev directory,
    self-tests, dev14 and dev15 left out: those two draw the ribbed and the faint family).  The column holds the
    message of an exception raised by the frozen evaluator."""
    files = sorted(set(HERE.glob("*_pinned_rows.csv")) | set((HERE.parent / "round10_11_dev").glob("*_pinned_rows.csv")) | set(HERE.glob("pinned_blockM_replay_unit_*_rows.csv")))
    per_file: dict[str, Any] = {}
    n_rows = n_raised = n_fold = 0
    fams: Counter[str] = Counter()
    for f in files:
        if "dev14" in f.name or "dev15" in f.name or "selftest" in f.name:
            continue
        with open(f, newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            if "evaluator_exception" not in (rd.fieldnames or []):
                continue
            n = raised = fold = 0
            for r in rd:
                n += 1
                fams[r.get("family") or r.get("texture_family") or "?"] += 1  # the rehearsal rows name the column `texture_family`
                raised += (r.get("evaluator_exception") or "") not in ("", "None", "nan")
                fold += (fnum(r.get("fold_fit_exceptions_n")) or 0.0) > 0
        per_file[f.name] = {"rows": n, "frozen_evaluator_raised": raised, "rows_with_a_fold_fit_exception": fold}
        n_rows += n; n_raised += raised; n_fold += fold
    return {"files": len(per_file), "rows": n_rows, "families": dict(fams), "frozen_evaluator_raised": n_raised, "rows_with_a_fold_fit_exception": n_fold, "per_file": per_file}


def main() -> None:
    out: dict[str, Any] = {
        "what": "descriptive tabulation of the dev14 rows; scores no bar; N1 to N4 are in the frozen script's own summary",
        "true_shift_um": TRUE_SHIFT_UM,
    }
    if RUN.exists():
        out["run_namespace_10696112"] = tabulate(RUN)
    else:
        out["run_namespace_10696112"] = {"status": "rows file not present when this was written"}
    if SELFTEST.exists():
        out["selftest_not_evidence"] = tabulate(SELFTEST)
    out["frozen_evaluator_exceptions_in_the_other_paired_rows_files"] = exceptions_elsewhere()
    op = HERE / "pinned_dev14_tabulation.json"
    op.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    for key in ("run_namespace_10696112", "selftest_not_evidence"):
        t = out.get(key) or {}
        if "N5_rows_on_which_the_frozen_evaluator_raised" not in t:
            print(key, t.get("status"))
            continue
        print("==", key, "rows", t["n_rows"], "units", t["n_units"])
        for fam, rec in t["N5_rows_on_which_the_frozen_evaluator_raised"].items():
            print("  N5", fam, "units with any raised row:", rec["units_with_any_raised_row"], "of", rec["units"],
                  {m: (v["rows_raised"], v["rows"], v["units_with_any"]) for m, v in rec["by_material"].items()})
        for fam, rec in t["anchor_on_unrelated_sheets"].items():
            print("  anchor", fam, "in-sample", rec["in_sample_anchor_consistent"], "of", rec["rows_where_the_anchor_was_evaluated"], "evaluated; units", rec["units_with_any"],
                  "| held-out also", rec["held_out_anchor_also_passes"])
        for k, rec in t["known_shift_by_family_and_pitch"].items():
            print("  shift", k, "rows", rec["rows"], "fit", rec["fitted_total_shift_um"], "outside 12-24:", rec["rows_fitted_outside_12_to_24_um"],
                  "| exp1010 dec", rec["exp1010_decisions"], "false", rec["exp1010_false"], "| repaired dec", rec["repaired_arm_decisions"], "false", rec["repaired_arm_false"])
    e = out["frozen_evaluator_exceptions_in_the_other_paired_rows_files"]
    print("other paired rows files:", e["files"], "files,", e["rows"], "rows,", e["families"], "| frozen evaluator raised", e["frozen_evaluator_raised"], "| rows with a fold-fit exception", e["rows_with_a_fold_fit_exception"])
    print(op.name, "sha256", hashlib.sha256(op.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
