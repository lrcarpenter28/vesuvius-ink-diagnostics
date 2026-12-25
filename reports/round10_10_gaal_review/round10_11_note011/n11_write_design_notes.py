"""Writes the design-notes file of one battery of Note 011: my predictions, copied verbatim from the register that was
written before anything ran, and what the rows ALREADY SEEN showed before the freeze (`0.00 CU`; draws nothing).

    python -B n11_write_design_notes.py --battery F      (F, H, P or S; refuses to overwrite)

The text under `SEEN` is written by hand from the logs of the regression, the two replays and the self-tests.  The
numbers that can be checked against a summary file are checked here before the file is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REGISTER = HERE / "n11_predictions_written_first.json"
BLOCK = {"F": "run_F_x13c_confirmation", "H": "run_H_rehearsal_committed_builder", "P": "run_P_pair_line_probe", "S": "run_S_faint_and_weak_texture"}
OUT = {"F": "n11_x13c_confirm_design_notes.json", "H": "n11_rehearsal_x13c_design_notes.json", "P": "n11_pair_line_probe_design_notes.json", "S": "n11_faint_weak_scope_design_notes.json"}


def _j(name: str) -> Any:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def _sha(name: str) -> str:
    return hashlib.sha256((HERE / name).read_bytes()).hexdigest()


def common_seen() -> dict[str, Any]:
    reg, pa, pb = _j("n11_x13c_equal_grid_regression.json"), _j("n11_seen_worlds_parity_and_x13c_partA.json"), _j("n11_seen_worlds_parity_and_x13c_partB.json")
    assert reg["GATE_passed"] is True and reg["R0_frozen_columns_against_the_frozen_table"]["cells_that_differ"] == 0 and reg["R1_verdicts"]["rows_whose_verdict_differs"] == 0
    assert reg["R0_frozen_columns_against_the_frozen_table"]["cells_compared"] == 1441152 and reg["R2_unrounded_lags"]["rows_exactly_equal"] == 2206
    fa, fb = pa["frozen_columns_against_the_frozen_table"], pb["frozen_columns_against_the_frozen_table"]
    assert fa["cells_that_differ"] == 0 and fb["cells_that_differ"] == 0 and fa["cells_compared"] == 190848 and fb["cells_compared"] == 117504
    assert pa["x13c_against_x13b_on_equal_grids"]["x13c_verdict_differs_from_x13b"] == 0 and pb["x13c_against_x13b_on_equal_grids"]["x13c_verdict_differs_from_x13b"] == 0
    return {
        "equal_grid_regression_run_E": ("48 units, 10,368 rows: 0 of 1,441,152 frozen cells differ under the accelerator; x13c returns the verdict of x13b on every row; the unrounded lag is exactly equal on all "
                                        "2,206 rows that have one. Gate passed."),
        "replay_of_run_B_24_parents": ("0 of 117,504 frozen cells differ (FROZEN and NX, committed builder, accelerator, committed covariance fallback). Under NX on the unequal-grid cells x13c keeps 18 of 19 "
                                       "(cell 2) and 18 of 22 (cell 3) decisions of x11g, where x13b kept 6 and 7. Over both modes x13c keeps 181 of 199 and x13b 146; all 18 it removes are correct decisions "
                                       "of x11g (10 with the check unavailable, 8 with an inconsistent ratio). On the equal-grid cells the two layers agree on every row."),
        "replay_of_run_A_7_worlds": ("0 of 190,848 frozen cells differ (NX, curved lattice scenes, accelerator). x13c returns the verdict of x13b on every row and keeps 735 of 746 correct decisions of x11g; "
                                     "the 11 it removes are correct decisions (7 with an inconsistent ratio, 4 unavailable)."),
        "all_of_these_rows_were_drawn_and_reported_in_note_009": True,
    }


def seen_f() -> dict[str, Any]:
    st = _j("n11_x13c_confirmation_selftest_summary.json")
    cmp_ = [r for r in _j("n11_backend_parity.json")["records"] if r["label"] == "runF_selftest_rust_vs_python"][0]
    assert st["is_selftest_not_the_frozen_run"] and st["n_rows"] == 108 and st["F3_retention"]["pooled_kept|of|fraction"][:2] == [28, 29]
    assert st["F1_oblique_rows"]["by_layer"]["x11g"]["signed_decisions"] == 0 and st["F1_oblique_rows"]["by_layer"]["exp1010"]["false_support_rows"] == 3
    assert cmp_["cells_differing"] == 0 and cmp_["cells_compared"] == 18792 and cmp_["files_byte_identical"] is True
    return {
        **common_seen(),
        "self_test_two_units_of_the_self_test_namespace": {
            "what_it_ran": "worlds 1100 (band-pass, 8.640 um, on the lattice) and 1103 (cellular, 9.362 um, half a voxel off): white noise, slope 2 at share 0.8, the 18 um shift, the static rows; 108 rows",
            "builder": ("with nothing moving the volume is the frozen library's bit for bit in the A_to_B orientation and to 1e-14 reversed; the surface function is the committed one on its own layout; "
                        "every chart is at exact pitch"),
            "raw_lag_between_the_two_surfaces_on_noiseless_volumes": ("0.2 to 0.4 um from the 18 um label on the separated geometry with the 1.08 chart; 1.4 to 2.8 um SHORT of it on the pinch and tilted "
                                                                      "geometries, where the sheets come within a voxel and each surface sample mixes both textures"),
            "oblique_rows": ("36 rows. x11g made no signed decision on them, so the corner says nothing about the power of F1. exp1010 made 3 false SUPPORTs in 2 units (extrapolated and fixed proposals); "
                             "all three were removed by the held-out anchor of x11, not by a span test. Most of the other rows abstain at the profile stage or with an interval across the tolerance."),
            "static_rows": "exp1010 2 false SUPPORTs in 1 unit; x11 1; x11g and every guarded layer 0 (the gate removed the one of x11)",
            "retention": "x13c kept 28 of 29 correct decisions of x11g (the one removed: no span prediction); x13b kept 17 of 29 (5 of 11 and 4 of 10 on the two unequal-grid geometries)",
            "floors_on_the_tilted_geometry": "two WRONG rows per pitch: at 8.640 um x11g vetoed 2 of 2, at 9.362 um 0 of 2; SUPPORT on CORRECT: x13c 3 of 4 and 4 of 4",
            "seconds_per_row_in_a_worker": st["seconds_in_worker"]["per_row"],
        },
        "self_test_rows_on_two_backends": "the same 108 rows in pure Python: 0 of 18,792 cells differ and the two tables are byte-identical; 4.55 s per row against 2.78 s",
        "what_changed_after_the_self_test": ("One tolerance of the builder self-test, nothing of the design. The first self-test run stopped before any unit: I had asked the peak finder to return the drift of "
                                             "the shared texture between two planes to within 0.25 um, and on the cellular unit it returned 0.47 um (0.05 voxel, 2.6 % of the 18 um drift). An independent "
                                             "reading with a quintic spline put the drift within 0.35 um of nominal on that unit and within 0.15 um on the band-pass unit. The check now asks for 5 % of the "
                                             "expected drift and records the figures. No bar, material, proposal, constant or counting rule was changed."),
        "what_i_expect_differently_now": ("Having seen the corner, I think my prediction that x11g alone fails in 15 to 35 of 48 units may be too high: on these 24-plane scenes the held-out anchor already "
                                          "stopped the three false SUPPORTs of exp1010. The prediction stays as written in the register."),
    }


def seen_h() -> dict[str, Any]:
    st = _j("n11_rehearsal_x13c_committed_builder_selftest_summary.json")
    assert st["is_selftest_not_the_frozen_run"] and st["n_rows"] == 32 and st["seed_audit"]["forbidden_values_found_in_any_position"] == 0
    assert st["seed_audit"]["world_tuples_n"] == 9 and st["seed_audit"]["seed_sequences_constructed_in_all_workers"] == 575
    return {
        **common_seen(),
        "self_test_one_parent_of_the_self_test_namespace": {
            "what_it_ran": "schedule parent 1 on the audit root's self-test namespace, 32 rows (8 cells, both directions, FROZEN and NX)",
            "seeds": "9 world tuples, all beginning with the root; 575 SeedSequences built in the worker; no forbidden value in any position",
            "realisation": "cell 2 (intended CORRECT) realised WRONG in both directions; cells 0 and 3 realised as intended (4 of 6 planned core observations)",
            "decisions": "5 vetoes by x11g under each noise estimate, all correct; under NX x13c kept 5 of 5 and x13b 4 of 5; on cells 2 and 3 x13c 2 of 2, x13b 1 of 2",
            "nominal_frame": ("locating sheet B through the nominal pitch moved the lag by 2.45 to 2.47 um on the EQUAL-grid cells and by 1.65 to 2.51 um on cells 2 and 3; it changed no decision on the 5 rows. "
                              "My prediction said under 0.2 um on equal grids: that part has already failed on this one parent (the committed chart's step is 1.0026 times its nominal pitch, "
                              "which is 1.76 um per axis at the chart centre)."),
            "seconds_per_parent": 96.7,
        },
        "self_test_rows_on_two_backends": "not run for this battery: it calls the frozen worker of Run B, whose rows the replay above reproduced cell for cell under the accelerator",
        "what_changed_after_the_self_test": "nothing",
    }


def seen_p() -> dict[str, Any]:
    st = _j("n11_pair_line_probe_selftest_summary.json")
    recs = [r for r in _j("n11_backend_parity.json")["records"] if r["label"] == "runP_selftest_rust_vs_python"]
    assert recs and recs[0]["cells_differing"] == 0, "run the two-backend comparison of the self-test rows first"
    assert st["is_selftest_not_the_frozen_run"] and st["n_rows"] == 108
    return {
        **common_seen(),
        "self_test_reading_on_noiseless_volumes_unit_1100": {
            "separated_geometry_1p08_chart": ("the line returns what the builder put in: intercept within 0.09 um of the 18 um shift with a gradient of 0.002 um per voxel; on the oblique material an "
                                              "intercept of 0.5 to 0.7 um with a gradient of 2.02 against 2; on the tilted real shift the intercept within 0.13 um and the gradient within 0.02; "
                                              "with half the variance static an intercept of 8.6 to 9.1 um"),
            "pinch_and_tilted_geometries": ("stations along the normals: intercept within 0.3 to 1.0 um of the shift (oblique: 0.9 to 1.3 um from zero), gradient error up to 0.40 um per voxel; "
                                            "stations along the depth axis: intercept within 0.07 to 0.86 um, gradient error up to 0.12. The builder shears along the depth axis, so the second reading "
                                            "matches it by construction"),
        },
        "self_test_two_units_with_noise": {
            "what_it_ran": "worlds 1100 and 1103: white noise, slope 2, half-static mixture; 60 scene-directions, 108 rows",
            "line": ("defined on every scene-direction. Q1 12 of 12 within 3 um; Q2 12 of 12 under one voxel and 12 of 12 with a trend share above 0.4; Q3 24 of 24 within 5 um and 24 of 24 at one voxel or more; "
                     "Q4 0 of 12 within 3 um of the shift, median along the shift 9.3 um, 5 of 12 under one voxel"),
            "evaluator_beside_it": ("true shift: x11g 18 decisions, x13c kept 18, x13b 10; oblique: no decision by x11g; tilted real shift: x11g 7 decisions (1 SUPPORT of a CORRECT proposal, 6 vetoes of WRONG ones), "
                                    "x13c removed all 7 with ratios 0.35 to 0.84; half-static: x11g 10 SUPPORTs of CORRECT proposals, x13c kept 7"),
            "seconds_per_row_in_a_worker": st["seconds_in_worker"]["per_row"],
        },
        "self_test_rows_on_two_backends": f"the same 108 rows in pure Python: 0 of {recs[0]['cells_compared']:,} cells differ",
        "what_changed_after_the_self_test": "nothing",
    }


def seen_s() -> dict[str, Any]:
    st = _j("n11_faint_weak_scope_check_partW_selftest_summary.json")
    recs = [r for r in _j("n11_backend_parity.json")["records"] if r["label"] == "runS_partW_selftest_rust_vs_python"]
    assert recs and recs[0]["cells_differing"] == 0 and recs[0]["cells_compared"] == 75480 and recs[0]["files_byte_identical"] is True
    c = st["conditions"]
    assert st["is_selftest_not_the_frozen_run"] and all(v["met"] for v in st["bars"].values())
    assert c["standard_c1p00_n0p40"]["committed_entry_point"]["signed_decisions"] == 27 and c["standard_c0p90_n0p55"]["committed_entry_point"]["signed_decisions"] == 25
    assert c["weak_c0p28_n1p00"]["committed_entry_point"]["signed_decisions"] == 0 and c["weak_c0p28_n1p00"]["committed_entry_point"]["reasons_top"] == {"ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS": 68}
    assert c["standard_c0p90_n0p55"]["layers"]["FROZEN"]["x13c_keeps_of_the_correct_decisions_of_x11g"]["all"][:2] == [13, 25]
    assert c["standard_c0p90_n0p55"]["layers"]["NX"]["x13c_keeps_of_the_correct_decisions_of_x11g"]["all"][:2] == [25, 25]
    assert c["standard_c1p00_n0p40"]["layers"]["NX"]["x13c_keeps_of_the_correct_decisions_of_x11g"]["all"][:2] == [27, 27]
    return {
        **common_seen(),
        "self_test_one_world_of_the_self_test_namespace": {
            "what_it_ran": "world 1110 (8.640 um) of the faint family in the three conditions, both noise estimates: 408 rows (68 per condition and estimate)",
            "texture_over_noise_variance_measured": {k: v["texture_over_noise_variance_measured"] for k, v in c.items()},
            "committed_entry_point": ("raised on 0 of 204 rows and returned exp1010's row on every one (S1 and S3 met in the corner). At contrast 1.00 and noise 0.40: 27 signed decisions on the 38 known-shift "
                                      "rows (SUPPORT 15 of 20 CORRECT proposals, veto 12 of 16 WRONG ones), none false, every interval containing the realised residual. At 0.90 and 0.55: 25 decisions "
                                      "(13 of 20 and 12 of 16), none false, every interval containing the residual. At 0.28 and 1.00: all 68 rows abstain for landmark loss. "
                                      "The 30 rows on unrelated sheets abstain in both standard conditions (anchor: static common unexplained)."),
            "candidate_arm_x13c_under_NX": "kept 27 of 27 and 25 of 25 correct decisions of x11g; no false decision (S2 met in the corner)",
            "the_chart_lag_ratio_is_close_to_its_limit_on_this_family": (
                "On F3 and F4 the larger ratio on correct decisions had a median of 0.025 (self-test of the confirmation battery). On this faint world it is 0.10 to 0.12 at contrast 1.00 and noise 0.40, and "
                "0.21 to 0.24 at 0.90 and 0.55 under NX, against the limit of 0.25. Under the committed noise estimate the same world gave 0.33 to 0.67 in one direction, and x13c removed 12 of the 25 "
                "correct decisions there (one scene-direction, all its proposals). The lag between the two demixed images shortens by 2 to 6 % when outer stations are dropped; the two sheets of this "
                "library blend over about half a voxel at the interface, so the inner stations carry both textures and pull the peak toward zero lag."),
            "seconds_per_row_in_a_worker": st["seconds_in_worker"]["per_row"],
        },
        "self_test_rows_on_two_backends": "the same 408 rows in pure Python: 0 of 75,480 cells differ and the two tables are byte-identical",
        "what_changed_after_the_self_test": "nothing: no bar, condition, constant or counting rule; the limit of 0.25 stays as frozen in the third guard's specification",
        "what_i_expect_differently_now": ("My register says x13c under NX keeps at least 0.85 of x11g's correct decisions in both standard conditions. After this one world I expect it to hold at 1.00 and 0.40 "
                                          "and to FAIL at 0.90 and 0.55, where a ratio that sits at 0.21 to 0.24 on the first world should cross 0.25 on a good share of the twelve; retention there could "
                                          "be near one half. Whether the floor of 0.25 per pitch survives that is what the run measures. The prediction stays as written in the register."),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--battery", choices=tuple(BLOCK), required=True)
    a = ap.parse_args()
    out = HERE / OUT[a.battery]
    assert not out.exists(), "the notes of this battery are already written"
    register = json.loads(REGISTER.read_text(encoding="utf-8"))
    seen = {"F": seen_f, "H": seen_h, "P": seen_p, "S": seen_s}[a.battery]()
    doc = {
        "what": f"design notes of battery {a.battery} of Note 011: predictions copied from the register, and what the rows already seen showed, written before the design freeze",
        "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "predictions_source": {"file": REGISTER.name, "sha256": _sha(REGISTER.name), "written_utc": register["written_utc"], "block": BLOCK[a.battery], "how_sure": register["how_sure"]},
        "predictions": register[BLOCK[a.battery]],
        "seen_before_freeze": seen,
    }
    out.write_text(json.dumps(doc, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    print(out.name, "sha256", _sha(out.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
