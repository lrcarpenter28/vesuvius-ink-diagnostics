"""Note 017, step 2, after the reading of the third run of the audit: where else the covariance acts.  POST HOC.

Two of the six expectations for the run under the covariance of the law of the noise failed (Y2 in its split by noise
model, and Y4).  Both rested on the assumption that `_joint_multistation_pair_cov` enters the reference at the profile
statistics and nowhere else.  It does not.  The evaluator also divides the odd residual of every width `w` of its
profile grid by that covariance, keeps as admissible every width whose chi-square is within a tolerance of the best one,
a tolerance that does not move with the covariance, and later asks every admissible width for a fit of its own: one
alternative that cannot be excluded withholds the decision, and the bounds are the envelope over all of them
(`round10_10_registration.py`, lines 768 to 790 and 909 to 1018).

This script tabulates, from rows that are already on disk:

  1. the span of the admissible widths of each observation (`w_hi` minus `w_lo`, in voxels) under the three
     covariances, by noise model and lattice position;
  2. for the counts of the two failed expectations and for the rows the reference signs, the change between the
     counterfactual and the law of the noise, split into the part that goes through the profile statistics (the row is
     stopped there under one covariance and not under the other) and the part among rows that pass them under both;
     and for the second part, whether the span under the law of the noise is narrower, equal or wider, and with which
     reason the row was refused;
  3. the same split between the covariance as committed and the law of the noise.

Written after every reading of this note, the reading of the third run included.  It builds nothing and draws nothing:
it reads the committed rows of Notes 013 and 015, the rows of the audit's run under the counterfactual and the rows of
its run under the law of the noise (seen worlds of 1069700|10697005).  No bar, no expectation written before it, and
nothing is selected by it.  0.00 CU.

    python -B -W error::RuntimeWarning n17_d43_oracle_width.py
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import n17_d43_audit as A  # noqa: E402

STEM = A.STEM
OUT = HERE / "n17_d43_oracle_width.json"
THREE = ("as_committed", "counterfactual", "law_of_the_noise")
NOISES = (("white", "white"), ("correlated", "correlated_gaussian_sigma_0p6_vx"))
ON_CENTRES = "chart_samples_on_voxel_centres"
REF = "exp1010_psdfb"
# the four ways the main call of the evaluator ends at the profile statistics (`round10_10_registration.py`, lines 813 to 834)
GATE_REASONS = ("ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE", "ABSTAIN_PROFILE_COMMON_SIGNAL_ODD_COLLAPSE",
                "ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER", "ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE")
# the two ways it withholds a decision over the admissible widths (lines 1017 and 1058 of the same file)
WIDTH_REASONS = ("ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED", "ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE")
COUNTS = (("Y2", "the reference's false SUPPORTs on cell 14"), ("Y4", "SUPPORT of a CORRECT proposal by x13c, cells 2, 3, 10, 16, 19"), ("all_rows", "rows signed by the reference"))
EPS = 1e-9


def span(r: dict[str, Any]) -> float:
    return round(float(r["w_hi"]) - float(r["w_lo"]), 6)


def med(v: Sequence[float]) -> Any:
    return None if not v else round(float(statistics.median(v)), 4)


def mean(v: Sequence[float]) -> Any:
    return None if not v else round(float(sum(v)) / len(v), 4)


def three_way(d: Sequence[float]) -> list[int]:
    """[narrower, equal, wider] of a list of differences (law of the noise minus the other)."""
    return [sum(1 for x in d if x < -EPS), sum(1 for x in d if abs(x) <= EPS), sum(1 for x in d if x > EPS)]


def main() -> None:
    import n13_stage3a as S

    assert A.EVEN_REASON in GATE_REASONS and A.ODD_REASON in GATE_REASONS
    oa = json.loads((HERE / f"{STEM}_oracle_analysis.json").read_text(encoding="utf-8"))
    cols = ["parent_idx", "family", "cell", "pitch_um", "obs_index_in_slot", "lattice_position", "noise_model", "direction", "realized_truth_class", "obs_digest", "w_hat", "w_lo", "w_hi",
            f"{REF}_verdict", f"{REF}_reason", "x13c_verdict", "x13c_reason"]
    old = {A.key_of_row(r): r for r in A.read_committed(cols, sorted(A.PARENTS))}
    cfs = {A.key_of_row(r): r for r in S.read_table(HERE / f"{STEM}_rows.csv", HERE / f"{STEM}_rows_schema.json") if int(r["parent_idx"]) in A.PARENTS}
    orc = {A.key_of_row(r): r for r in S.read_table(HERE / f"{STEM}_oracle_rows.csv", HERE / f"{STEM}_oracle_rows_schema.json") if int(r["parent_idx"]) in A.PARENTS}
    keys = sorted(orc)
    assert len(keys) == 8256 and set(keys) == set(cfs) and all(k in old for k in keys)
    assert all(old[k]["obs_digest"] == cfs[k]["obs_digest"] == orc[k]["obs_digest"] for k in keys)
    sets = dict(zip(THREE, (old, cfs, orc)))
    assert all(rows[k]["w_lo"] is not None and rows[k]["w_hi"] is not None for rows in sets.values() for k in keys)

    # ---- 1. the span of the admissible widths, by noise model and lattice position
    strata: dict[str, Any] = {}
    for nname, noise in NOISES:
        for lat_name, on in (("on_centres", True), ("half_way", False)):
            ks = [k for k in keys if old[k]["noise_model"] == noise and (old[k]["lattice_position"] == ON_CENTRES) == on]
            w = {t: [span(sets[t][k]) for k in ks] for t in THREE}
            strata[f"{nname} noise, {lat_name.replace('_', ' ')}"] = {
                "rows": len(ks), "median_span_vx": {t: med(w[t]) for t in THREE}, "mean_span_vx": {t: mean(w[t]) for t in THREE},
                "law_of_the_noise_against_the_counterfactual_[narrower,equal,wider]": three_way([b - a for a, b in zip(w["counterfactual"], w["law_of_the_noise"])]),
                "law_of_the_noise_against_as_committed_[narrower,equal,wider]": three_way([b - a for a, b in zip(w["as_committed"], w["law_of_the_noise"])]),
            }
    all_span = {t: [sum(v[f"law_of_the_noise_against_{t}_[narrower,equal,wider]"][i] for v in strata.values()) for i in range(3)] for t in ("the_counterfactual", "as_committed")}

    # ---- 2 and 3. counts under a first covariance and under the law of the noise, split by where the change comes from
    def at_gate(r: dict[str, Any]) -> bool:
        return r[f"{REF}_reason"] in GATE_REASONS

    def decompose(ks: Sequence[Any], has: Callable[[dict[str, Any]], bool], reason_col: str, first: dict[Any, dict[str, Any]]) -> dict[str, Any]:
        """The change of a count from a first covariance (the counterfactual, or the covariance as committed) to the law of the noise."""
        n_a, n_b = sum(1 for k in ks if has(first[k])), sum(1 for k in ks if has(orc[k]))
        past = [k for k in ks if not at_gate(first[k]) and not at_gate(orc[k])]
        g_a = [k for k in ks if at_gate(first[k]) and not at_gate(orc[k])]     # stopped at the profile statistics under the first covariance only
        g_b = [k for k in ks if at_gate(orc[k]) and not at_gate(first[k])]     # stopped there under the law of the noise only
        g_both = [k for k in ks if at_gate(first[k]) and at_gate(orc[k])]
        gained = [k for k in past if has(orc[k]) and not has(first[k])]
        lost = [k for k in past if has(first[k]) and not has(orc[k])]
        gate_gain, gate_loss = sum(1 for k in g_a if has(orc[k])), sum(1 for k in g_b if has(first[k]))
        stray = sum(1 for k in g_a if has(first[k])) + sum(1 for k in g_b if has(orc[k])) + sum(1 for k in g_both if has(first[k]) or has(orc[k]))
        d = {k: span(orc[k]) - span(first[k]) for k in past}
        equal = [k for k in past if abs(d[k]) <= EPS]
        lost_reasons = Counter(str(orc[k][reason_col]) for k in lost)
        return {
            "rows": len(ks),
            "counted_[first, law of the noise]": [n_a, n_b], "change": n_b - n_a,
            "through_the_profile_statistics_[gained, lost]": [gate_gain, gate_loss],
            "past_the_profile_statistics_under_both_[gained, lost]": [len(gained), len(lost)],
            "the_four_add_up_to_the_change": bool(gate_gain - gate_loss + len(gained) - len(lost) == n_b - n_a),
            "counted_rows_that_are_stopped_at_the_profile_statistics": stray,
            "rows_stopped_at_the_profile_statistics_[first only, law of the noise only, both]": [len(g_a), len(g_b), len(g_both)],
            "rows_past_the_profile_statistics_under_both": len(past),
            "of_them_span_under_the_law_of_the_noise_[narrower,equal,wider]": three_way([d[k] for k in past]),
            "gained_by_span_[narrower,equal,wider]": three_way([d[k] for k in gained]),
            "lost_by_span_[narrower,equal,wider]": three_way([d[k] for k in lost]),
            "changed_among_rows_of_equal_span": sum(1 for k in equal if has(first[k]) != has(orc[k])),
            "lost_with_one_of_the_two_reasons_of_the_admissible_widths": sum(n for r, n in lost_reasons.items() if r in WIDTH_REASONS),
            "reasons_under_the_law_of_the_noise_of_the_rows_lost": dict(sorted(lost_reasons.items(), key=lambda kv: (-kv[1], kv[0]))),
            "reasons_under_the_first_of_the_rows_gained": dict(sorted(Counter(str(first[k][reason_col]) for k in gained).items(), key=lambda kv: (-kv[1], kv[0]))),
        }

    is14 = lambda k: int(old[k]["cell"]) == 14  # noqa: E731
    correct = lambda k: old[k]["realized_truth_class"] == "CORRECT"  # noqa: E731
    scope = {"Y2": is14, "Y4": lambda k: (not is14(k)) and correct(k), "all_rows": lambda k: True}
    has = {"Y2": lambda r: r[f"{REF}_verdict"] == "SUPPORT", "Y4": lambda r: r["x13c_verdict"] == "SUPPORT", "all_rows": lambda r: r[f"{REF}_verdict"] in ("SUPPORT", "CONTRADICT")}
    reason_col = {"Y2": f"{REF}_reason", "Y4": "x13c_reason", "all_rows": f"{REF}_reason"}

    def three_counts(first: dict[Any, dict[str, Any]]) -> dict[str, Any]:
        c: dict[str, Any] = {}
        for tag, what in COUNTS:
            c[tag] = {"what": what}
            for nname, noise in NOISES:
                c[tag][nname] = decompose([k for k in keys if scope[tag](k) and old[k]["noise_model"] == noise], has[tag], reason_col[tag], first)
        return c

    def both_noises(c: dict[str, Any], tag: str, key: str, i: int | None = None) -> int:
        return sum((c[tag][n][key] if i is None else c[tag][n][key][i]) for n, _ in NOISES)

    def summary(c: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for tag, _ in COUNTS:
            out[tag] = {
                "counted_[first, law of the noise]": [both_noises(c, tag, "counted_[first, law of the noise]", i) for i in (0, 1)],
                "through_the_profile_statistics_[gained, lost]": [both_noises(c, tag, "through_the_profile_statistics_[gained, lost]", i) for i in (0, 1)],
                "past_the_profile_statistics_under_both_[gained, lost]": [both_noises(c, tag, "past_the_profile_statistics_under_both_[gained, lost]", i) for i in (0, 1)],
                "rows_past_the_profile_statistics_under_both": both_noises(c, tag, "rows_past_the_profile_statistics_under_both"),
                "of_them_span_under_the_law_of_the_noise_[narrower,equal,wider]": [both_noises(c, tag, "of_them_span_under_the_law_of_the_noise_[narrower,equal,wider]", i) for i in range(3)],
                "gained_by_span_[narrower,equal,wider]": [both_noises(c, tag, "gained_by_span_[narrower,equal,wider]", i) for i in range(3)],
                "lost_by_span_[narrower,equal,wider]": [both_noises(c, tag, "lost_by_span_[narrower,equal,wider]", i) for i in range(3)],
                "changed_among_rows_of_equal_span": both_noises(c, tag, "changed_among_rows_of_equal_span"),
                "lost_with_one_of_the_two_reasons_of_the_admissible_widths": both_noises(c, tag, "lost_with_one_of_the_two_reasons_of_the_admissible_widths"),
            }
        return out

    counts_cf, counts_old = three_counts(cfs), three_counts(old)
    for c in (counts_cf, counts_old):
        assert all(c[tag][n]["the_four_add_up_to_the_change"] and c[tag][n]["counted_rows_that_are_stopped_at_the_profile_statistics"] == 0 for tag, _ in COUNTS for n, _ in NOISES)
    sum_cf, sum_old = summary(counts_cf), summary(counts_old)

    # the counts agree with the reading of the run
    y1, y2, y4 = oa["Y1"], oa["Y2"], oa["Y4"]
    agree = {"Y2_[as committed, counterfactual, law of the noise]": [sum_old["Y2"]["counted_[first, law of the noise]"][0]] + sum_cf["Y2"]["counted_[first, law of the noise]"],
             "Y2_in_the_reading": [y2["total_as_committed"], y2["total_under_the_counterfactual"], y2["total"]],
             "Y4_[as committed, counterfactual, law of the noise]": [sum_old["Y4"]["counted_[first, law of the noise]"][0]] + sum_cf["Y4"]["counted_[first, law of the noise]"],
             "Y4_in_the_reading": [y4["x13c_support_of_correct_as_committed"], y4["x13c_support_of_correct_under_the_counterfactual"], y4["x13c_support_of_correct"]],
             "signed_by_the_reference_under_the_law_of_the_noise": sum_cf["all_rows"]["counted_[first, law of the noise]"][1], "signed_in_the_reading": sum(y1["signed_by_combination"])}
    assert agree["Y2_[as committed, counterfactual, law of the noise]"] == agree["Y2_in_the_reading"] and agree["Y4_[as committed, counterfactual, law of the noise]"] == agree["Y4_in_the_reading"], agree
    assert agree["signed_by_the_reference_under_the_law_of_the_noise"] == agree["signed_in_the_reading"], agree

    doc = {"what": "Note 017, step 2, POST HOC, after the reading of the third run of the audit: the span of the admissible widths of the profile (`w_hi` minus `w_lo`, voxels) of each observation under three covariances, and the "
                   "change of three counts from the counterfactual, and from the covariance as committed, to the law of the noise, split into the part through the profile statistics and the part among rows that pass them under both. "
                   "Seen worlds of 1069700|10697005 only (the 16 parents of Stage 3a, cells 2, 3, 10, 14, 16, 19); nothing is built or drawn. No bar, no expectation written before it. 0.00 CU.",
           "what_i_had_seen": "every reading of this note, the reading of the third run included (its expectations Y2 and Y4 had failed)",
           "observations": len(keys), "three_covariances": list(THREE), "reasons_counted_as_the_profile_statistics": list(GATE_REASONS), "the_two_reasons_of_the_admissible_widths": list(WIDTH_REASONS),
           "where_the_evaluator_uses_the_covariance_again": "`round10_10_registration.py` lines 768 to 790 (the chi-square of every width of the profile grid is formed with the inverse of the odd covariance; the tolerance `tol_chi2` does not depend "
                                                            "on it; `w_adm_all` is every width within the tolerance) and lines 909 to 1018 (every admissible width other than the best is given a fit of its own; one that cannot be excluded "
                                                            "withholds the decision, and the bounds are the envelope over all of them)",
           "span_of_the_admissible_widths_by_noise_model_and_lattice_position": strata,
           "span_under_the_law_of_the_noise_against_each_other_covariance_all_rows_[narrower,equal,wider]": all_span,
           "from_the_counterfactual_to_the_law_of_the_noise": {"both_noise_models": sum_cf, "by_noise_model": counts_cf},
           "from_as_committed_to_the_law_of_the_noise": {"both_noise_models": sum_old, "by_noise_model": counts_old},
           "the_counts_agree_with_the_reading_of_the_run": agree,
           "reading_of_the_third_run_written_utc": oa["written_utc"],
           "inputs": {n: A.file_sha(HERE / n) for n in (f"{STEM}_rows.csv", f"{STEM}_oracle_rows.csv", f"{STEM}_oracle_analysis.json")},
           "audit_script_sha256": A.file_sha(HERE / "n17_d43_audit.py"), "script_sha256": A.file_sha(Path(__file__)), "written_utc": A.utc()}
    A.write_json(OUT, doc)
    print(json.dumps({"agree": agree, "all_span": all_span, "from_the_counterfactual": sum_cf, "from_as_committed": sum_old}, indent=1))


if __name__ == "__main__":
    main()
