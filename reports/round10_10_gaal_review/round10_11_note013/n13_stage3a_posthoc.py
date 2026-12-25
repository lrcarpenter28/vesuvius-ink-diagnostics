"""Note 013, Stage 3a: descriptive tables read AFTER the run (`0.00 CU`).  Post hoc: nothing here is a bar.

Reads the row table the frozen run wrote (or, with `--selftest`, the self-test table: a check that this reader
runs, not evidence).  Draws nothing, builds no world, evaluates no rule.  It was written while the stage was
running and before any of its rows had been read; what it tabulates was chosen then:

  A  exceptions the arm caught inside a held-out fold fit and turned into an abstention, and evaluator messages;
  B  every false decision of every layer, with the label's distance from the tolerance;
  C  cell 15 (a real 18 um shift beside a static share of 0.35): the gate displacement and where decisions are lost;
  D  cells 0, 2 and 3: the fractions of the stop rule by each of the six schedule factors (the fraction is balanced,
     so each level holds 8 parents), by family, and by the size of the labelled error;
  E  the same fractions parent by parent;
  F  where each layer gives up a correct decision of the layer before it, by noise model.

    python -B -W error::RuntimeWarning n13_stage3a_posthoc.py [--selftest]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import n13_stage3a as S  # noqa: E402

TOL = 25.0
CHAIN = ("exp1010_psdfb_verdict", "x11_verdict", "x11g_verdict", "x13c_verdict")


def fr(k: int, n: int) -> list[Any]:
    return [int(k), int(n), None if n == 0 else round(k / n, 4)]


def q5(v: Sequence[float]) -> Optional[list[float]]:
    a = np.asarray([x for x in v if x is not None], dtype=np.float64)
    return None if a.size == 0 else [round(float(x), 3) for x in np.percentile(a, [0, 25, 50, 75, 100])]


def right(verdict: Any, truth: str) -> bool:
    return (verdict == "SUPPORT" and truth == "CORRECT") or (verdict == "CONTRADICT" and truth == "WRONG")


def near(a: Any, b: float) -> bool:
    return a is not None and abs(float(a) - float(b)) < 1e-9


def ident(r: dict[str, Any]) -> dict[str, Any]:
    e = r.get("true_median_error_um")
    return {"parent_idx": r["parent_idx"], "family": r["family"], "cell": r["cell"], "pitch_um": r["pitch_um"], "direction": r["direction"], "obs_index_in_slot": r["obs_index_in_slot"], "subcase_label": r["subcase_label"],
            "noise_model": r["noise_model"], "lattice_position": r["lattice_position"], "faint_corner": r["faint_corner"], "realized_truth_class": r["realized_truth_class"], "true_median_error_um": e,
            "label_distance_from_the_tolerance_um": None if e is None else round(float(e) - TOL, 3), "entropy_tuple": r["entropy_tuple"], "volume_sha256_16": r["volume_sha256_16"], "obs_digest": r["obs_digest"],
            "verdicts": {c: r[c] for c in S.LAYERS}, "x13c_reason": r["x13c_reason"], "x13c_oneratio_reason": r.get("x13c_oneratio_reason"), "error_estimate_um": r.get("error_estimate_um"),
            "interval_um": [r.get("error_ci_low_um"), r.get("error_ci_high_um")], "d_gate_vx": r.get("d_gate_vx"), "corr_at_proposal": r.get("corr_at_proposal"), "corr_peak": r.get("corr_peak"), "p_out_op_null": r.get("p_out_op_null")}


def s2(rows: Sequence[dict[str, Any]], pred: Callable[[dict[str, Any]], bool], col: str = "x13c_verdict") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in S.PITCHES:
        g = [r for r in rows if r["family"] in S.POSITIVE and near(r["pitch_um"], p) and pred(r)]
        sup = [r for r in g if r["cell"] in (0, 2) and r["realized_truth_class"] == "CORRECT"]
        vet = [r for r in g if r["cell"] == 3 and r["realized_truth_class"] == "WRONG"]
        out[str(p)] = {"cells0and2_support": fr(sum(1 for r in sup if r[col] == "SUPPORT"), len(sup)), "cell3_veto": fr(sum(1 for r in vet if r[col] == "CONTRADICT"), len(vet))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    stem = f"{S.STEM}_selftest" if a.selftest else S.STEM
    rows = S.read_table(HERE / f"{stem}_rows.csv", HERE / f"{stem}_rows_schema.json")
    out: dict[str, Any] = {"what": "Note 013, Stage 3a: descriptive tables read after the run. Post hoc: no number here is a bar, and none was predicted." + (" SELF-TEST TABLE: a check that the reader runs, not evidence." if a.selftest else ""),
                           "written_utc": S.utc(), "rows": len(rows), "rows_sha256": S.file_sha(HERE / f"{stem}_rows.csv"), "script_sha256": S.file_sha(HERE / "n13_stage3a_posthoc.py")}

    # A: exceptions caught inside the arm
    ff = [r for r in rows if (r.get("fold_fit_exceptions_n") or 0) > 0]
    ev = [r for r in rows if r.get("evaluator_exception") not in (None, "", "None")]
    out["A_exceptions_caught_inside_the_arm"] = {
        "rows_with_a_fold_fit_exception": len(ff), "fold_fit_exceptions_total": int(sum(r["fold_fit_exceptions_n"] for r in ff)),
        "first_exception_by_kind": dict(Counter(str(r.get("fold_fit_exception_first"))[:90] for r in ff).most_common(12)),
        "by_family_and_cell": dict(Counter(f"{r['family'][:2]}|cell{r['cell']:02d}" for r in ff).most_common(20)),
        "verdict_of_the_reference_on_those_rows": dict(Counter(str(r["exp1010_psdfb_verdict"]) for r in ff)), "verdict_of_x11g_on_those_rows": dict(Counter(str(r["x11g_verdict"]) for r in ff)),
        "reasons_of_x11g_on_those_rows": dict(Counter(str(r["x11g_reason"]) for r in ff).most_common(8)),
        "rows_with_an_evaluator_message": len(ev), "evaluator_message_by_kind": dict(Counter(str(r.get("evaluator_exception"))[:90] for r in ev).most_common(12)),
        "rows_where_the_evaluation_raised": int(sum(1 for r in rows if r.get("evaluation_raised") not in (None, "", "None", False))),
    }

    # B: every false decision of every layer
    b: dict[str, Any] = {}
    for col in S.LAYERS:
        f = [r for r in rows if S.is_false(r[col], r["realized_truth_class"])]
        b[col] = {"false_rows": len(f), "parents": sorted({r["parent_idx"] for r in f}), "by_cell": dict(Counter(f"cell{r['cell']:02d}" for r in f)), "by_truth_class": dict(Counter(r["realized_truth_class"] for r in f)),
                  "with_a_label_within_5um_of_the_tolerance": int(sum(1 for r in f if r.get("true_median_error_um") is not None and abs(float(r["true_median_error_um"]) - TOL) <= 5.0)),
                  "rows": [ident(r) for r in f[:60]]}
    out["B_false_decisions_by_layer"] = b

    # C: cell 15
    c15 = [r for r in rows if r["cell"] == 15 and r["family"] in S.POSITIVE and r["is_true_proposal"] and r["realized_truth_class"] == "CORRECT"]
    c: dict[str, Any] = {"rows": len(c15)}
    for name, pred in (("all", lambda r: True), ("white", lambda r: r["noise_model"] == S.WHITE), ("correlated", lambda r: r["noise_model"] == S.CORR)):
        for p in S.PITCHES:
            g = [r for r in c15 if pred(r) and near(r["pitch_um"], p)]
            c[f"{name}|{p}"] = {"rows": len(g), "gate_displacement_vx_min_q1_median_q3_max": q5([r.get("d_gate_vx") for r in g]), "under_one_voxel": fr(sum(1 for r in g if r.get("gate_below_one_voxel") is True), len(g)),
                                "support_by_layer": {col: fr(sum(1 for r in g if r[col] == "SUPPORT"), len(g)) for col in S.LAYERS},
                                "reasons_of_x13c_where_the_reference_supports": dict(Counter(r["x13c_reason"] for r in g if r["exp1010_psdfb_verdict"] == "SUPPORT").most_common(8))}
    c["by_family"] = {fam[:2]: {"rows": len([r for r in c15 if r["family"] == fam]), "under_one_voxel": fr(sum(1 for r in c15 if r["family"] == fam and r.get("gate_below_one_voxel") is True), len([r for r in c15 if r["family"] == fam])),
                                "support_by_layer": {col: fr(sum(1 for r in c15 if r["family"] == fam and r[col] == "SUPPORT"), len([r for r in c15 if r["family"] == fam])) for col in S.LAYERS}} for fam in S.POSITIVE}
    w15 = [r for r in rows if r["cell"] == 15 and r["family"] in S.POSITIVE and not r["is_true_proposal"]]
    c["wrong_proposal_34um"] = {"rows": len(w15), "veto_by_layer": {col: fr(sum(1 for r in w15 if r[col] == "CONTRADICT"), len(w15)) for col in S.LAYERS}, "support_by_layer": {col: fr(sum(1 for r in w15 if r[col] == "SUPPORT"), len(w15)) for col in S.LAYERS}}
    out["C_cell_15"] = c

    # D: the fractions of the stop rule by factor, family and labelled error
    d: dict[str, Any] = {"by_factor": {}}
    for fac in S.FACTORS:
        levels = sorted({str(r[fac]) for r in rows})
        d["by_factor"][fac] = {lv: {"parents": sorted({r["parent_idx"] for r in rows if str(r[fac]) == lv}), **s2(rows, lambda r, lv=lv, fac=fac: str(r[fac]) == lv)} for lv in levels}
    d["by_family"] = {fam[:2]: s2(rows, lambda r, fam=fam: r["family"] == fam) for fam in S.POSITIVE}
    d["by_family_and_noise"] = {f"{fam[:2]}|{nm[:5]}": s2(rows, lambda r, fam=fam, nm=nm: r["family"] == fam and r["noise_model"] == nm) for fam in S.POSITIVE for nm in (S.WHITE, S.CORR)}
    d["by_direction"] = {dr: s2(rows, lambda r, dr=dr: r["direction"] == dr) for dr in sorted({r["direction"] for r in rows})}
    d["by_layer"] = {col: s2(rows, lambda r: True, col) for col in S.LAYERS}
    bins = ((0.0, 12.0), (12.0, 16.0), (16.0, 20.0), (20.0, 25.0))
    sup = [r for r in rows if r["family"] in S.POSITIVE and r["cell"] in (0, 2) and r["realized_truth_class"] == "CORRECT"]
    d["support_on_cells_0_and_2_by_labelled_error_um"] = {f"{lo:g}_to_{hi:g}": {col: fr(sum(1 for r in sup if lo <= float(r["true_median_error_um"]) < hi + (1e-9 if hi == 25.0 else 0.0) and r[col] == "SUPPORT"),
                                                                              sum(1 for r in sup if lo <= float(r["true_median_error_um"]) < hi + (1e-9 if hi == 25.0 else 0.0))) for col in ("exp1010_psdfb_verdict", "x11g_verdict", "x13c_verdict")} for lo, hi in bins}
    vbins = ((25.0, 30.0), (30.0, 35.0), (35.0, 40.0), (40.0, 1e9))
    vet = [r for r in rows if r["family"] in S.POSITIVE and r["cell"] == 3 and r["realized_truth_class"] == "WRONG"]
    d["veto_on_cell_3_by_labelled_error_um"] = {f"{lo:g}_to_{'more' if hi > 1e8 else format(hi, 'g')}": {col: fr(sum(1 for r in vet if lo < float(r["true_median_error_um"]) <= hi and r[col] == "CONTRADICT"), sum(1 for r in vet if lo < float(r["true_median_error_um"]) <= hi))
                                                                                                    for col in ("exp1010_psdfb_verdict", "x11g_verdict", "x13c_verdict")} for lo, hi in vbins}
    d["labelled_error_um_min_q1_median_q3_max"] = {f"cell{cc}|{p}": q5([r["true_median_error_um"] for r in rows if r["family"] in S.POSITIVE and r["cell"] == cc and near(r["pitch_um"], p) and r["true_median_error_um"] is not None]) for cc in (0, 2, 3) for p in S.PITCHES}
    d["reasons_of_x13c_on_cells_0_and_2_realised_correct_by_noise"] = {nm[:5]: dict(Counter(r["x13c_reason"] for r in sup if r["noise_model"] == nm).most_common(10)) for nm in (S.WHITE, S.CORR)}
    d["reasons_of_x13c_on_cell_3_realised_wrong_by_noise"] = {nm[:5]: dict(Counter(r["x13c_reason"] for r in vet if r["noise_model"] == nm).most_common(10)) for nm in (S.WHITE, S.CORR)}
    out["D_stop_rule_fractions_split"] = d

    # E: parent by parent
    e: dict[str, Any] = {}
    for par in sorted({r["parent_idx"] for r in rows}):
        g = [r for r in rows if r["parent_idx"] == par]
        e[str(par)] = {"levels": {fac: g[0][fac] for fac in S.FACTORS}, **s2(g, lambda r: True), "signed_by_x13c": int(sum(1 for r in g if r["x13c_verdict"] in S.DECIDED)), "rows": len(g)}
    out["E_by_parent"] = e

    # F: where each layer gives up a correct decision of the layer before it
    f: dict[str, Any] = {}
    for nm in (S.WHITE, S.CORR):
        g = [r for r in rows if r["noise_model"] == nm]
        steps: dict[str, Any] = {}
        for prev, nxt in zip(CHAIN[:-1], CHAIN[1:]):
            had = [r for r in g if right(r[prev], r["realized_truth_class"])]
            lost = [r for r in had if r[nxt] not in S.DECIDED]
            steps[f"{prev}->{nxt}"] = {"correct_decisions_before": len(had), "given_up": len(lost), "share": None if not had else round(len(lost) / len(had), 4),
                                       "reasons": dict(Counter(r[nxt.replace("_verdict", "_reason")] for r in lost).most_common(6)), "by_cell": dict(Counter(f"cell{r['cell']:02d}" for r in lost).most_common(8))}
        f[nm[:5]] = {"rows": len(g), "correct_decisions_by_layer": {col: int(sum(1 for r in g if right(r[col], r["realized_truth_class"]))) for col in S.LAYERS}, "steps": steps}
    out["F_decisions_given_up_layer_by_layer"] = f

    name = f"{S.STEM}_posthoc{'_selftest' if a.selftest else ''}.json"
    (HERE / name).write_text(json.dumps(out, indent=1, default=S._default) + "\n", encoding="utf-8")
    print("A", json.dumps({k: v for k, v in out["A_exceptions_caught_inside_the_arm"].items() if not isinstance(v, dict)}))
    print("B", json.dumps({k: v["false_rows"] for k, v in b.items()}))
    print("C", json.dumps({k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("rows", "under_one_voxel") if kk in v}) for k, v in c.items() if "|" in k}))
    print("D by factor", json.dumps(d["by_factor"])[:1600])
    print("written", name, "| sha256", S.file_sha(HERE / name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
