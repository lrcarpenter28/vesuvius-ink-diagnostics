"""Write `n11_span_guard_v3_spec.json`: the frozen parameters of layer `x13c` (third design of the span guard).

Run ONCE, before the equal-grid regression and before the layer has been run on any world.  It refuses to overwrite.

    python -B -W error::RuntimeWarning n11_write_span_guard_v3_spec.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "round10_11_note009"))

import gaal12_arm as A  # noqa: E402
import gaal13_lag as V2  # noqa: E402
import gaal14_lag_uv as LU  # noqa: E402

G = A.G


def main() -> int:
    G.assert_governed_runtime()
    if LU.SPEC_FILE.exists():
        print("the specification exists and is frozen; not overwritten:", LU.SPEC_FILE.name, G.sha256_file(LU.SPEC_FILE))
        return 1
    v2 = V2.load_spec()
    assert v2 is not None
    limit = float(v2["tests"][0]["limit"])
    assert all(float(t["limit"]) == limit for t in v2["tests"]) and limit == 0.25
    spec = {
        "what": ("frozen parameters of the chart-lag test, the third design of the span guard (layer x13c): the lag test of the second design (x13b) with the lag measured in the "
                 "physical coordinates of the two charts instead of array indices; a shadow, nothing in src/ changes"),
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "asked_for_by": "Note 010, Decision 14 (the hold of Decision 8 stays until this layer passes an equal-grid regression and a fresh confirmation battery)",
        "third_design_after": ("the first design (x12, a test on the fitted displacement) missed its zero bar in 1 unit of 48 (Run C); the second (x13b, the same rule on the lag of the "
                               "image pair, compared by array index) met its bars on equal grids (Run E) and failed closed on 26 of 41 decisions where the two charts are sampled "
                               "differently (rehearsal cells 2 and 3, Note 009)"),
        "written_before": ("the equal-grid regression and any run of this layer on a world. Before it, the two peak finders were compared on made-up arrays only (no battery namespace): "
                           "on one equal grid they agreed to the last digit; on one pair of made-up textures laid out like the committed 1.08 charts the chart-coordinate lag was within "
                           "0.3 um of the displacement put in, the array-index lag was (-35.9, -38.0) um for a displacement of (13.8, 11.6) um without touching the edge of its window, "
                           "and locating side B by the nominal pitch added 1.2 um to each component"),
        "applies_to": "every signed decision of the gated arm x11g, SUPPORT and CONTRADICT alike; it can only turn a decision into an abstention",
        "noise_estimate": "not a parameter of this test: the layer reads the image pairs of whatever run of the arm it is installed on. Note 010 (Decision 16) makes NX the candidate arm's estimator.",
        "tests": [{"drop": d, "statistic": "lagc_ratio", "limit": limit, "unavailable": "abstain"} for d in A.DROPS],
        "search_vx": LU.SEARCH_VX, "margin_vx": LU.MARGIN_VX, "min_pixels": LU.MIN_PIXELS, "min_lag_um": LU.MIN_LAG_UM, "pf_min": A.PF_MIN,
        "regular_tol_um": LU.REGULAR_TOL_UM, "snap_tol_samples": LU.SNAP_TOL_SAMPLES,
        "frame": {
            "definition": ("each chart's realised frame: u = u0 + column * step, v = v0 + row * step, with u0, v0 and step read from the chart's own coordinate array and checked against "
                           "every sample of it (largest deviation at most regular_tol_um; equal steps along both axes). A pixel of side A at chart coordinate p is compared with side B "
                           "at chart coordinate p + lag, located in B's array through B's realised frame."),
            "a_chart_that_is_not_a_regular_square_grid": "the lag is not formed; the arm abstains (check unavailable)",
            "why_not_the_nominal_pitch": ("SampledSurface.uv_to_rc divides by the nominal sample pitch. The committed builders lay their charts out with linspace, whose spacing is not the "
                                          "nominal pitch, so that conversion misplaces the chart centre: by 0.48 and 2.13 um on the flat battery's charts and by 1.2 to 2.5 um on the committed "
                                          "builder's (Note 007; Note 010 Decision 17). The same offset would enter every lag of a row. The rule divides the change of the lag by the lag, and "
                                          "a constant offset along the drift lowers that ratio for a structure that drifts with depth: the unsafe direction. On a chart laid out at its exact "
                                          "pitch, which Decision 17 requires of new builders, the two conversions are identical."),
        },
        "statistic_definition": {
            "lag_k": ("the lag (u, v), in um of the realised frame, that maximises the normalised correlation of the demixed image of side A with the demixed image of side B read at the "
                      "chart coordinate displaced by that lag, over the pixels of the target disk that are valid on both sides (B's valid region eroded by two samples, B read with a "
                      "cubic spline); search over whole steps of A's grid within search_vx steps of zero, then Nelder-Mead; k = 0 is the frozen stencil, k = 1, 2 the evaluator run "
                      "with one and two outer stations fewer (the frozen arm's own reduced runs)"),
            "along_rel_k": "((lag - lag(k)) . lag) / |lag|^2",
            "pred_k": "1 - L(k) / L, the number the frozen arm records for the row (gaal12_arm.span_prediction: recorded station depths, each run's own fitted width)",
            "lagc_ratio_k": ("along_rel_k / pred_k; not formed when the frozen arm formed no span prediction, when |pred_k| is below pf_min, when a lag lies on the edge of the search "
                             "window, when the lag at the frozen stencil is shorter than min_lag_um, when a chart is not a regular square grid, or when a run produced no image pair"),
        },
        "rule": "keep the decision only if both ratios are formed and neither exceeds the limit; otherwise abstain",
        "one_sided": "only a ratio ABOVE the limit removes a decision; a lag that moves against the span is not tested",
        "reasons": {"inconsistent": LU.REASON_LAGC_INCONSISTENT, "unavailable": LU.REASON_LAGC_UNAVAILABLE},
        "carried_over_unchanged_from_the_second_design": {
            "from": "n9_span_guard_v2_spec.json", "sha256": G.sha256_file(V2.SPEC_FILE),
            "items": ["the rule and its one-sidedness", "the limit 0.25 on both ratios", "search_vx, margin_vx, min_pixels, min_lag_um, pf_min", "the span prediction", "the optimiser and its tolerances",
                      "the two-sample erosion of B's valid region", "the layer it is applied to (the decisions of x11g)"],
        },
        "new_in_this_design": ["where side B is read (chart coordinates instead of array indices)", "the unit of the lag (um of the realised frame; the second design wrote steps times the voxel pitch)",
                               "side B is interpolated at the target pixels only, not shifted as a whole image", "a chart that is not a regular square grid leaves the test unavailable"],
        "no_number_was_tuned": "no row of any battery was read to set a number of this design; every threshold is the second design's",
        "what_this_design_does_not_claim": ("that the limit 0.25, read from equal-grid flat worlds, is the right limit on curved and unequally sampled charts. That is what the confirmation "
                                            "battery is for; its bars are frozen in the battery's own design freeze before its namespace is drawn."),
        "gates_before_any_fresh_namespace": ("n11_x13c_equal_grid_regression.py on all 48 units of Run E: 0 rows whose verdict or reason differs from x13b's; largest unrounded lag difference "
                                             "at most 1e-3 um in the unit of x13b"),
        "module": "gaal14_lag_uv.py", "module_sha256": G.sha256_file(HERE / "gaal14_lag_uv.py"),
    }
    print("n11_span_guard_v3_spec.json sha256", G.write_json(LU.SPEC_FILE, spec))
    assert LU.load_spec() is not None
    return 0


if __name__ == "__main__":
    sys.exit(main())
