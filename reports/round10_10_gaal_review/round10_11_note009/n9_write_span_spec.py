"""Writes `n9_span_guard_spec.json`: the frozen specification of the outer-station span-consistency guard.

The guard is a shadow (in-process) addition to the candidate arm; nothing in `src/` changes.  It is applied to every
signed decision of the gated arm `x11g` and can only turn a decision into an abstention.

THE TEST.  For a decided row the untouched evaluator is run twice more, with ONE and with TWO outer stations fewer
(the configuration name is rebound inside the process, as in `dev12`; two operator-null draws, because only the fit
is read).  With `m` the anchor's median displacement vector at the frozen stencil and `m(k)` the same with `k`
stations fewer,

    along_rel_k  = ((m - m(k)) . m) / |m|^2      the fraction by which the fitted displacement changes with the stencil
    pred_k       = 1 - L(k) / L                  the same fraction for a displacement proportional to the stencil's span
    span_ratio_k = along_rel_k / pred_k

`L = sum_i c_i * 2 nu_i` is the span over which the demixing stencil extrapolates (`c = X (X'X)^-1 [1, 0]`,
`X = [1, p_i]`, `p_i = 1 / (1 + exp(nu_i / w))`, `nu_i` the frozen run's recorded half-separations of its outer
stations, truncated to the stations the reduced run keeps, and `w` the transition width each run fitted itself).
The row is kept only if both ratios exist and neither exceeds the limit.  It abstains when a reduced run gives no
displacement, when fewer than two outer stations would remain, or when the two stencils have nearly the same
predicted span (`|pred_k|` below `pf_min`): a decision that cannot be checked is not kept.

WHY A RATIO.  A real displacement between two sheets does not depend on how far out the stations reach, so the ratio
is near zero.  A structure shared by both sheets that drifts sideways along the normal gives an apparent
displacement proportional to the span, so the ratio is near one, whatever the slope.  The reduced runs re-fit the
transition width and often choose another value than the frozen run; the span depends on the width, and without
the division the change of the fitted displacement on oblique material ranges from -0.06 to +0.25 of it.

ONE-SIDED ON PURPOSE.  Only a ratio ABOVE the limit removes a decision.  A displacement that moves against the span
is not tested (see the mixture diagnostic of the confirmation battery).

The limit and the evidence for it come from worlds already seen (`n9_guard_design_replay.py`,
`n9_guard_design_analysis.py`).  The confirmation on fresh worlds is `n9_span_guard_confirmation.py`.

    python -B -W error::RuntimeWarning n9_write_span_spec.py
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

G = A.G

# ---- the choice, made after reading n9_guard_design_analysis.json and before any fresh world was drawn ----
LIMIT_SPAN_RATIO = 0.25  # one limit for both reduced runs
WHY_THIS_LIMIT = (
    "On the worlds already seen the larger of the two span ratios is at least 0.413 on every one of the 87 oblique rows that the frozen evaluator decided and for which both ratios exist "
    "(at least 0.683 on the 14 of them that the gated arm SUPPORTed); the other 11 decided oblique rows have a ratio that cannot be formed, and abstain. "
    "On correct decisions for real shifts in flat worlds it is at most 0.263 on the dev10 control (142 rows), and its 95th and 99th percentiles on Block T are 0.224 and 0.296 (443 rows, shifts of 9 to 24 um). "
    "A limit of 0.25 and a limit of 0.30 both remove every oblique decided row. I take the lower one: a false SUPPORT costs more than an abstention, and the oblique sample is small (18 units), "
    "so its lowest value is a poor estimate of its tail. The price on the seen worlds: the guard keeps 141 of 142 correct decisions on the dev10 control, 406 of 416 on Block T at 12 um and above, "
    "24 of 27 below 12 um, and 313 of 376 on the contact battery under the consistent noise estimate, where correlated noise widens the ratio (153 of 194 on the pinch fold)."
)
# ------------------------------------------------------------------------------------------------------------


def main() -> int:
    G.assert_governed_runtime()
    assert LIMIT_SPAN_RATIO is not None and WHY_THIS_LIMIT, "choose the limit first"
    assert not A.SPAN_SPEC_FILE.exists(), "the guard is already frozen"
    for stem in ("n9_span_guard_confirmation", "n9_lifting_bar", "n9_rehearsal_committed_builder", "n9_ribbed_alias_probe"):
        assert not (HERE / f"{stem}_rows.csv").exists() and not (HERE / f"{stem}_parts").exists(), f"{stem} has already started"
    ana_p = HERE / "n9_guard_design_analysis.json"
    ana = json.loads(ana_p.read_text(encoding="utf-8"))
    assert ana["source"] == "replay" and float(ana["pf_min"]) == float(A.PF_MIN), "the analysis must be the replay's, with the arm's pf_min"
    parts: dict[str, Any] = {}
    for part in ("A", "B", "C"):
        sp = HERE / f"n9_guard_design_replay_part{part}_summary.json"
        d = json.loads(sp.read_text(encoding="utf-8"))
        assert d["smoke"] is False and d["frozen_stencil_reproduces_the_replayed_battery"]["mismatches"] == 0 and not d["units_failed_to_run"], f"replay part {part} is not clean"
        parts[part] = {"summary_sha256": G.sha256_file(sp), "rows_csv_sha256": d["rows_csv_sha256"], "namespace_replayed": d["seed_policy"]["namespace"], "units": d["units"], "n_rows": d["n_rows"],
                       "frozen_stencil_reproduces_the_replayed_battery": d["frozen_stencil_reproduces_the_replayed_battery"], "rows_decided_by_exp1010": d["rows_decided_by_exp1010"],
                       "of_which_reduced_stencil_available": d["of_which_reduced_stencil_available"], "module_sha256_when_the_replay_ran": d["module_sha256"]}
    t = float(LIMIT_SPAN_RATIO)
    rule = f"ratio1<={t} & ratio2<={t} (both needed)"
    row = next((r for r in ana["candidate_rules"] if r["rule"] == rule), None)
    assert row is not None, f"the analysis has no row for {rule}"
    g = ana["groups"]

    def _q(name: str, key: str) -> Any:
        return (g.get(name) or {}).get(key)

    def _three(name: str) -> dict[str, Any]:
        return {"rows": _q(name, "rows"), "units": _q(name, "units"), "ratio_one_station_fewer": _q(name, "drop1_ratio"), "ratio_two_stations_fewer": _q(name, "drop2_ratio"),
                "larger_of_the_two_where_both_formed": _q(name, "larger_of_the_two_ratios_where_both_formed"),
                "ratio_not_formed_rows_one|two": [_q(name, "drop1_ratio_not_formed"), _q(name, "drop2_ratio_not_formed")]}

    doc = {
        "what": "frozen specification of the outer-station span-consistency guard (a shadow addition to the candidate arm; nothing in src/ changes)",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "applies_to": "every signed decision of the gated arm x11g, SUPPORT and CONTRADICT alike; it can only turn a decision into an abstention",
        "tests": [{"drop": 1, "statistic": "span_ratio", "limit": t, "unavailable": "abstain"}, {"drop": 2, "statistic": "span_ratio", "limit": t, "unavailable": "abstain"}],
        "pf_min": float(A.PF_MIN),
        "statistic_definition": {
            "along_rel_k": "((m - m(k)) . m) / |m|^2, with m the anchor's median displacement vector (median over its landmarks of F_inverse(G(u)) - u, per component) at the frozen stencil and m(k) the same with k outer stations fewer",
            "pred_k": "1 - L(k) / L, with L = sum_i c_i * 2 nu_i, c = X (X'X)^-1 [1, 0], X = [1, p_i], p_i = 1 / (1 + exp(nu_i / w)); nu_i are the frozen run's recorded half-separations of its outer stations (the first n - k of them for the reduced run) and w is the transition width each run fitted itself",
            "span_ratio_k": "along_rel_k / pred_k; not formed when |pred_k| is below pf_min, when a reduced run gives no displacement, or when fewer than two outer stations would remain",
            "approximation": "the evaluator averages the logistic over its sampling stencil; the plain logistic at the mean station depth used here is computable from the recorded outputs alone and is approximate",
        },
        "rule": "keep the decision only if both span ratios are formed and neither exceeds the limit; otherwise abstain",
        "one_sided": "only a ratio ABOVE the limit removes a decision (the fitted displacement moves with the span); a displacement that moves against the span is not tested",
        "reduced_runs": {"how": "the untouched evaluator with m3_max_extra_outer_stations lowered by one and by two, by rebinding the configuration name inside the process", "operator_null_draws": int(A.N_NULL_REDUCED),
                         "why_two_draws": "only the fit of a reduced run is read, never its verdict", "noise_estimate": "the same as the row's own run (committed or consistent)"},
        "reasons": {"inconsistent": A.REASON_SPAN_INCONSISTENT, "unavailable": A.REASON_SPAN_UNAVAILABLE},
        "why_this_limit": WHY_THIS_LIMIT,
        "design_evidence": {
            "all_of_it_is_from_worlds_already_seen": True,
            "analysis_file": ana_p.name, "analysis_sha256": G.sha256_file(ana_p), "replay_parts": parts,
            "span_ratio_on_oblique_material": {"false_SUPPORTs_of_exp1010": _three("oblique|exp1010 SUPPORT"), "vetoes_of_exp1010": _three("oblique|exp1010 CONTRADICT"),
                                               "false_SUPPORTs_of_x11g": _three("oblique|x11g SUPPORT"), **{f"slope_{s}": _three(f"oblique slope {s}|exp1010 decided") for s in (1, 2, 3, 4)}},
            "span_ratio_on_real_shifts": {"flat_dev10_control_18um": _three("known 18 um flat (dev10 control)|exp1010 correct"), "flat_blockT_all_shifts": _three("Block T all|exp1010 correct"),
                                          "contact_battery_18um_half_voxel_NX": _three("contact battery known 18 um half-voxel NX|exp1010 correct")},
            "lowest_oblique_rows": ana.get("lowest_oblique_rows_by_larger_ratio"), "highest_real_shift_rows": ana.get("highest_real_shift_rows_by_larger_ratio"),
            "this_rule_on_seen_worlds": row,
            "retention_on_seen_worlds": {k: v for k, v in row.items() if k.startswith("retention_")},
        },
        "module_sha256": A.module_digests({"gaal12_arm.py": HERE, "n9_guard_design_replay.py": HERE, "n9_guard_design_analysis.py": HERE, "n9_write_span_spec.py": HERE}),
        "note_on_the_arm_module": ("the replay ran with the arm module as it was before the span ratio was added to it (digest in replay_parts); the ratio in the analysis is computed from "
                                   "columns the replay wrote, with the same two functions the arm now uses"),
    }
    print("span guard spec sha256", G.write_json(A.SPAN_SPEC_FILE, doc))
    print(json.dumps({k: doc[k] for k in ("tests", "pf_min", "why_this_limit")}, indent=1))
    print("this rule on seen worlds:", row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
