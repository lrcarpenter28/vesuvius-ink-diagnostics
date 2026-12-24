"""Writes `n9_span_guard_v2_spec.json`: the frozen parameters of the LAG test, the second design of the span guard.

SECOND DESIGN, AFTER A FAILED FIRST ONE.  The first design (`n9_span_guard_spec.json`, layer `x12`) was frozen, run on
fresh worlds (Run C, namespace `10696115`) and missed its bar in one unit of 48.  It reads the displacement that the
evaluator's FIT reports.  On 13 oblique decided rows in 4 units of Run C that displacement did not move when outer
stations were dropped.  The pair of demixed images the evaluator registers did still show the oblique structure on
the rows I looked at: the lag at which the two images match best moved with the span.

THE TEST (`gaal13_lag.py`).  For a signed decision:

    lag(k)        the lateral lag at which the demixed image of side A matches the demixed image of side B best inside
                  the target disk, at the frozen stencil and with one and two outer stations fewer.  A search over
                  whole voxels within `search_vx` voxels of zero, then a continuous refinement.  No fitted map and no
                  proposal enter it.
    along_rel_k   ((lag - lag(k)) . lag) / |lag|^2
    pred_k        1 - L(k) / L, the frozen arm's own number for that row
    lag_ratio_k   along_rel_k / pred_k

The decision is kept only if both lag ratios can be formed and neither exceeds the limit.  A ratio is not formed when
the frozen arm formed no span prediction, when a lag lies on the edge of the search window, when the lag at the
frozen stencil is shorter than `min_lag_um`, or when the two stencils have nearly the same predicted span.  A decision
that cannot be checked is not kept.  The test is one-sided, like the first one, and can only remove decisions.

TWO LAYERS USE IT, WITH ONE LIMIT:
    x13   = `x12` AND the lag test  (the fit test of the first design and the lag test must both pass);
    x13b  = `x11g` AND the lag test (the lag test in place of the fit test).

The limit and everything said about it below come from rows ALREADY SEEN: the decided rows of Run C, replayed by
`n9_v2_design_rigid_peak_replay.py` and tabulated by `n9_v2_design_analysis.py`.  The test on worlds not seen is
`n9_span_guard_v2_confirmation.py` (Run E, namespace `10696117`).

    python -B -W error::RuntimeWarning n9_write_span_v2_spec.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402
import gaal13_lag as V2  # noqa: E402

G = A.G

# ---- the choice, made after reading n9_v2_design_analysis.json and before any world of namespace 10696117 was drawn ----
LIMIT_LAG_RATIO = 0.25  # one limit for both reduced runs and both layers
WHY_THIS_LIMIT = (
    "Read from the rows of Run C (48 units; the 2,010 rows the frozen evaluator decided, replayed). The oblique rows have 173 distinct lags with both ratios formed, in 32 units; the larger of the two "
    "lag ratios is at least 0.369 on all of them (the lowest values: 0.369, 0.387, 0.504, 0.535, 0.536, 0.538), and 0.538 to 1.469 on the 13 rows that pass the fit test of the first design. On the correct "
    "decisions of x11g on real shifts its 95th percentile is 0.23 and its 99th 0.40. No oblique row passes the lag test at any tabulated limit up to 0.35. Of 0.25, 0.30 and 0.35 I froze the lowest: "
    "a false SUPPORT costs more than an abstention; the two lowest oblique values come from one unit, so the lower edge of that distribution is known from one unit only; and 0.25 is the limit of the first "
    "design, so the second design adds no newly tuned number. The price on these rows, against 0.30, is 6 of the 729 correct decisions of bar C2 (713 kept against 719)."
)
WHY_THE_RETENTION_BARS = (
    "Both bars were written into the battery script before the replay had finished and before the limit was chosen. They are read over the same rows as bar C2 of Run C "
    "(correct signed decisions of x11g on known shifts of 15, 18 and 24 um at width 0.55). "
    "E2b, layer x13b: at least 0.90, the bar C2 set for the first design, unchanged. On the rows of Run C the lag test alone keeps 713 of 729 (0.978) at the frozen limit. "
    "E2, layer x13: at least 0.85. x13 can keep no more than x12 keeps, and x12 kept 678 of 729 (0.930) on Run C, its one fresh draw; on the same rows x12 and the lag test together keep 664 (0.911). "
    "The bar leaves room for a shortfall of about six points between seen and fresh worlds, which is what the first design showed (0.989 on seen worlds, 0.930 on fresh ones)."
)
WHAT_I_EXPECT_ON_FRESH_WORLDS = (
    "Written before any world of namespace 10696117 was drawn. I expect both zero bars to be met, and I do not think either is safe. "
    "E1b (x13b): missed if some fresh unit has an oblique row that x11g SUPPORTs and whose two lag ratios are both at or under 0.25. On Run C the lowest value among 173 distinct oblique lags is 0.369 and "
    "the lowest on a row x11g decided is 0.590, but the lower tail is one unit deep. I put the chance of a miss near one in ten. "
    "E1 (x13): needs the same and also both fit ratios at or under 0.25; the fit test passed 13 of 536 oblique decided rows on Run C. I put the chance of a miss near one in twenty. "
    "x12 alone, on this second draw of the first design, I expect to leave about one unit with a false SUPPORT again, and possibly none or two. "
    "Retention: x13b 0.95 to 0.98, x13 0.88 to 0.93. Prediction P (x11g alone has at least one unit with a false SUPPORT): met, about 17 units of 48 as on Run C. "
    "On the mixture rows (an oblique structure beside a real shift) I expect the lag test to remove nearly every correct decision: on Run C it keeps 4 of 66. That is a cost and has no bar. "
    "If a zero bar is missed, the lag statistic has an oblique lower tail under the limit, and I would not look for a third limit: no further design iteration follows this run in Note 009."
)
# The criterion for going to a fresh confirmation at all.  I wrote it down when 8 of the replay's 48 units had finished
# and I had read those 8; the other 40 units were not read before it was fixed.
CRITERION_WRITTEN_BEFORE_THE_FULL_REPLAY_WAS_READ = (
    "Go to a confirmation on fresh worlds only if, at some limit on the lag ratio and on the rows of Run C: (i) every oblique row the frozen evaluator decided fails the lag test or the fit test, "
    "and in particular every row that passes the fit test fails the lag test; (ii) the lag test keeps at least about 0.97 of the correct decisions that x12 keeps on the rows of bar C2. "
    "If no limit satisfies both, run no confirmation and report the lag statistic as a lead."
)
# What was decided later than that criterion, and on how much of the replay.
DECIDED_AFTER_THE_CRITERION = (
    "The criterion above speaks of the lag test added to the fit test (layer x13). The second layer, x13b (the lag test in place of the fit test), was added to the design when 27 of the replay's 48 units had "
    "been read: on those units no oblique row passed the lag test alone at a limit of 0.35 or below, and the lag test alone kept more of the real decisions than the fit test did. "
    "The limit itself was chosen after all 48 units had been read. All of this is design work on rows already seen."
)
# --------------------------------------------------------------------------------------------------------------------------

K_ALONE = "oblique rows passing the lag test alone | units | SUPPORT"
K_BOTH = "oblique rows passing BOTH tests, no held-out anchor | units | SUPPORT"
K_LEFT = "oblique decisions left in the arm (x12 and lag) | units | SUPPORT"
K_LEFT_B = "oblique decisions left with the lag test in place of the fit test (x11g and lag) | units | SUPPORT"
K_C2 = "C2 rows: x11g correct | kept by x12 | kept by x12 and lag | retention over x11g"
K_C2_ALONE = "lag test alone on C2 rows (no fit test): kept of x11g | fraction"


def main() -> int:
    G.assert_governed_runtime()
    assert LIMIT_LAG_RATIO is not None and WHY_THIS_LIMIT and WHY_THE_RETENTION_BARS and WHAT_I_EXPECT_ON_FRESH_WORLDS, "choose the limit and write the reasons first"
    assert not V2.SPEC_FILE.exists(), "the lag test is already frozen"
    for stem in ("n9_span_guard_v2_confirmation",):
        assert not (HERE / f"{stem}_rows.csv").exists() and not (HERE / f"{stem}_parts").exists(), f"{stem} has already started"
    ana_p, rep_rows, rep_sum = HERE / "n9_v2_design_analysis.json", HERE / "n9_v2_design_rigid_peak_replay_rows.csv", HERE / "n9_v2_design_rigid_peak_replay_summary.json"
    ana = json.loads(ana_p.read_text(encoding="utf-8"))
    rep = json.loads(rep_sum.read_text(encoding="utf-8"))
    assert ana["replay_rows_sha256"] == G.sha256_file(rep_rows) == rep["rows_csv_sha256"], "the analysis was not made from the replay rows on disk"
    assert not rep["units_failed"], "the replay did not finish cleanly"
    assert float(ana["fit_limit_frozen"]) == float(A.load_span_spec()["tests"][0]["limit"])
    t = float(LIMIT_LAG_RATIO)
    blind = ana["blind_spot_rows_listed"]
    blind_lowest = min(max(r["lag_ratios"]) for r in blind if None not in r["lag_ratios"])

    def _criterion(lim: float) -> dict[str, Any]:
        e = ana["by_lag_limit"][f"{lim:g}"]
        c2 = e[K_C2]
        out = {
            "i_no_oblique_decided_row_passes_both_tests": bool(e[K_BOTH][0] == 0),
            "i_every_row_that_passes_the_fit_test_fails_the_lag_test": bool(all((None in r["lag_ratios"]) or max(r["lag_ratios"]) > lim for r in blind)),
            "ii_lag_test_keeps_of_the_C2_decisions_x12_keeps": [c2[2], c2[1], round(c2[2] / c2[1], 4)],
            "ii_met_at_0p97": bool(c2[2] / c2[1] >= 0.97),
        }
        out["all_met"] = bool(out["i_no_oblique_decided_row_passes_both_tests"] and out["i_every_row_that_passes_the_fit_test_fails_the_lag_test"] and out["ii_met_at_0p97"])
        return out

    by_limit = {k: _criterion(float(k)) for k in ana["by_lag_limit"]}
    met_at = [k for k, v in by_limit.items() if v["all_met"]]
    assert met_at, f"the criterion written before the full replay was read is met at no tabulated limit: {by_limit}"
    at = ana["by_lag_limit"][f"{t:g}"]
    criterion = by_limit[f"{t:g}"]
    # part (i) is the safety half and must hold at the frozen limit itself; part (ii) is a cost and is reported as it is
    assert criterion["i_no_oblique_decided_row_passes_both_tests"] and criterion["i_every_row_that_passes_the_fit_test_fails_the_lag_test"], f"part (i) of the criterion is not met at the frozen limit: {criterion}"
    assert at[K_ALONE][0] == 0 and at[K_LEFT_B][0] == 0, "an oblique row of Run C passes the lag test alone at this limit: layer x13b would not have been clean on the rows it was designed on"
    doc = {
        "what": ("frozen parameters of the lag test: the second design of the span guard, used by two layers with one limit: x13 (the frozen guard x12 AND the same rule read on the image lag) "
                 "and x13b (the lag test in place of the fit test, on the decisions of x11g); a shadow, nothing in src/ changes"),
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "second_design_after_a_failed_first": "the first design was frozen, run on fresh worlds (Run C) and missed its zero bar in 1 unit of 48; this one was shaped on the rows of that run",
        "applies_to": "x13: every signed decision of x12; x13b: every signed decision of x11g; SUPPORT and CONTRADICT alike; it can only turn a decision into an abstention",
        "tests": [{"drop": 1, "statistic": "lag_ratio", "limit": t, "unavailable": "abstain"}, {"drop": 2, "statistic": "lag_ratio", "limit": t, "unavailable": "abstain"}],
        "search_vx": int(V2.SEARCH_VX), "margin_vx": int(V2.MARGIN_VX), "min_pixels": int(V2.MIN_PIXELS), "min_lag_um": float(V2.MIN_LAG_UM), "pf_min": float(A.PF_MIN),
        "statistic_definition": {
            "lag_k": ("the lag (u, v) that maximises the normalised correlation of the demixed image of side A with the demixed image of side B displaced by that lag, over the pixels of the target disk that are valid "
                      "on both sides (B's valid region eroded by two pixels); whole-voxel search within search_vx voxels of zero, then Nelder-Mead with cubic interpolation; "
                      "k = 0 is the frozen stencil, k = 1, 2 the evaluator run with one and two outer stations fewer (the frozen arm's own reduced runs)"),
            "along_rel_k": "((lag - lag(k)) . lag) / |lag|^2",
            "pred_k": "1 - L(k) / L, the number the frozen arm records for the row (gaal12_arm.span_prediction: recorded station depths, each run's own fitted width)",
            "lag_ratio_k": ("along_rel_k / pred_k; not formed when the frozen arm formed no span prediction, when |pred_k| is below pf_min, when a lag lies on the edge of the search window, "
                            "when the lag at the frozen stencil is shorter than min_lag_um, or when a run produced no image pair"),
        },
        "rule": "keep the decision only if both lag ratios are formed and neither exceeds the limit; otherwise abstain",
        "one_sided": "only a ratio ABOVE the limit removes a decision; a lag that moves against the span is not tested",
        "reasons": {"inconsistent": V2.REASON_LAG_INCONSISTENT, "unavailable": V2.REASON_LAG_UNAVAILABLE},
        "why_this_limit": WHY_THIS_LIMIT,
        "design_evidence": {
            "all_of_it_is_from_rows_already_seen": True,
            "criterion_written_before_the_full_replay_was_read": CRITERION_WRITTEN_BEFORE_THE_FULL_REPLAY_WAS_READ,
            "decided_after_the_criterion": DECIDED_AFTER_THE_CRITERION,
            "criterion_met_at_the_tabulated_limits": met_at,
            "criterion_at_every_tabulated_limit": by_limit,
            "criterion_at_the_frozen_limit": criterion,
            "analysis_file": ana_p.name, "analysis_sha256": G.sha256_file(ana_p), "replay_rows_csv_sha256": G.sha256_file(rep_rows), "replay_summary_sha256": G.sha256_file(rep_sum),
            "run_c_rows_csv_sha256": ana["run_c_rows_sha256"], "rows_replayed": ana["rows"], "oblique_rows": ana["oblique_rows"], "known_shift_rows": ana["known_shift_rows"], "mixture_rows": ana["mixture_rows"],
            "at_the_frozen_limit": at,
            "x13_on_seen_rows_at_the_frozen_limit": {"oblique_decisions_left|units|SUPPORT": at[K_LEFT], "C2_x11g_correct|kept_by_x12|kept_by_x13|retention_over_x11g": at[K_C2]},
            "x13b_on_seen_rows_at_the_frozen_limit": {"oblique_decisions_left|units|SUPPORT": at[K_LEFT_B], "oblique_rows_passing_the_lag_test_before_the_heldout_anchor|units|SUPPORT": at[K_ALONE],
                                                      "C2_kept_of_x11g_correct|fraction": at[K_C2_ALONE]},
            "lowest_larger_lag_ratio_on_a_row_that_passes_the_fit_test": blind_lowest,
            "rows_that_pass_the_fit_test": blind,
            "distinct_oblique_lags": ana["distinct_oblique_lags"],
            "larger_lag_ratio_by_group": {k: {"rows": v["rows"], "units": v["units"], "both_formed": v["both_lag_ratios_formed"], "larger_lag_ratio": v["larger_lag_ratio"]} for k, v in ana["groups"].items()},
            "lowest_oblique_rows": ana["lowest_larger_lag_ratio_on_oblique_rows_listed"],
            "highest_real_shift_rows": ana["highest_larger_lag_ratio_on_known_shift_x12_decisions_listed"],
            "lag_ratio_not_formed": {"on_x12_decisions": ana["lag_ratio_not_formed_on_x12_decisions"], "on_x11g_decisions": ana["lag_ratio_not_formed_on_x11g_decisions"]},
            "every_limit_tabulated": {k: {kk: vv for kk, vv in v.items() if kk.startswith("oblique") or kk.startswith("distinct") or kk.startswith("C2") or kk.startswith("lag test alone") or kk.startswith("two-sided") or kk.startswith("mixture")}
                                      for k, v in ana["by_lag_limit"].items()},
            "why_the_retention_bars": WHY_THE_RETENTION_BARS,
            "what_i_expect_on_fresh_worlds": WHAT_I_EXPECT_ON_FRESH_WORLDS,
        },
        "first_design_spec_sha256": G.sha256_file(A.SPAN_SPEC_FILE),
        "module_sha256": A.module_digests({"gaal12_arm.py": HERE, "gaal13_lag.py": HERE, "n9_v2_design_rigid_peak_replay.py": HERE, "n9_v2_design_analysis.py": HERE, "n9_write_span_v2_spec.py": HERE}),
    }
    print("lag test spec sha256", G.write_json(V2.SPEC_FILE, doc))
    print(json.dumps({k: doc[k] for k in ("tests", "search_vx", "min_pixels", "min_lag_um", "pf_min", "why_this_limit")}, indent=1))
    print("criterion met at the tabulated limits:", met_at)
    print("criterion at the frozen limit:", criterion)
    print("at the frozen limit:", at)
    return 0


if __name__ == "__main__":
    sys.exit(main())
