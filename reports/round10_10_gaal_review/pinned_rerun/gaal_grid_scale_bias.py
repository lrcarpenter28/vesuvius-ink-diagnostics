"""Grid-scale bias in the committed flat battery, shown from committed rows alone (`0.00 CU`; no verifier).

MECHANISM
The flat worlds lay their charts out as `linspace(-480, +480, n_side)` with
`n_side = round(960 / pitch) + 1`, so the REALISED chart spacing is `960 / (n_side - 1)`:
`8.6486 um` at nominal `8.640` and `9.3204 um` at nominal `9.362`.  The estimators convert chart um to
grid index with the NOMINAL `sample_pitch_um` and the chart origin (`-480`), e.g.
`round10_8_registration.py` lines 962 and 1217.  The two disagree by a fixed scale, which at the chart
centre (where the target sits) is a constant offset of `480 * (realised / nominal - 1)` um per axis:
`+0.48 um` at `8.640` and `-2.13 um` at `9.362` (`0.68` / `3.02 um` along the diagonal).

PREDICTION (made before looking): on the known-shift material the committed estimate should equal
`|residual - offset * (1, 1)|`, i.e. estimate-minus-truth should be a fixed vector projected on the
residual direction, with opposite sign and ~4.4x larger magnitude at pitch `9.362`.

This script tests that prediction on the committed CSV and counts the committed rows whose analytic
truth label sits on the other side of `25 um` from the residual the estimator can actually see.
The world angle per parent is re-derived from the committed development entropy `[1060000, 10601, j, 0]`
(read-only replication of an already-spent stream; nothing new is drawn; `1070000` is untouched).
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from typing import Any

import numpy as np

import gaal_probe_common as G

RT = G.assert_governed_runtime()

from vesuvius_lab.round10_6_registration import EXP_NS_TOY_COUNTEREXAMPLE, spawn_role_rngs  # noqa: E402

CSV_PATH = G.REPO_ROOT / "reports/round10_10_registration/round10_10_proposal_crossed_rows.csv"
HALF = 480.0
TOL = 25.0


def centre_offset(pitch: float) -> dict[str, float]:
    n_side = int(round(2.0 * HALF / pitch)) + 1
    sp_act = 2.0 * HALF / (n_side - 1)
    off = HALF * (sp_act / pitch - 1.0)
    return {"n_side": n_side, "realised_spacing_um": sp_act, "nominal_pitch_um": pitch, "scale": sp_act / pitch, "per_axis_centre_offset_um": off, "diagonal_offset_um": abs(off) * math.sqrt(2.0)}


def main() -> None:
    with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["block"] == "F1010_flat_proposal_crossed" and r["material"] == "known_shift_valid18_w0.55" and r["method"] == "exp1010_m3_physical_anchor_shadow"]
    ang = {}
    for j in range(8):
        ang[j] = float(spawn_role_rngs(EXP_NS_TOY_COUNTEREXAMPLE, source_id=j, cell_id=0)["geometry"].uniform(0, 2.0 * math.pi))

    per_pitch: dict[str, Any] = {}
    relabel_rows: list[dict[str, Any]] = []
    for pitch_s in ("8.64", "9.362"):
        pitch = float(pitch_s)
        geo = centre_offset(pitch)
        off = geo["per_axis_centre_offset_um"]
        X, Y, zero_est = [], [], []
        n_rows = 0
        for r in rows:
            if r["pitch_um"] != pitch_s:
                continue
            n_rows += 1
            j = int(r["parent_source_id"].split("_")[-1])
            dv_uv = np.array([math.cos(ang[j]), math.sin(ang[j])])
            rev = r["direction"] == "B_to_A"
            o = float(r["proposal_signed_um"])
            p_uv = np.array([o, 0.0]) if "pitch_x" in r["offset_label"] else o * dv_uv
            if rev:
                p_uv = -p_uv
            res = (-18.0 if rev else 18.0) * dv_uv - p_uv
            t = float(r["true_median_error_um"])
            assert abs(float(np.linalg.norm(res)) - t) < 1e-3, "analytic truth must be reproduced exactly"
            realised = float(np.linalg.norm(res - off * np.ones(2)))
            lab_a = "EXACT" if abs(t - TOL) <= 1e-4 else ("CORRECT" if t < TOL else "WRONG")
            lab_r = "CORRECT" if realised < TOL else "WRONG"
            est = float(r["error_estimate_um"]) if r["error_estimate_um"] != "" else None
            if lab_a != lab_r:
                relabel_rows.append({"case_id": r["case_id"], "pitch_um": pitch, "analytic_true_error_um": t, "analytic_label": lab_a, "grid_realised_error_um": round(realised, 3), "grid_realised_label": lab_r, "verdict": r["verdict"], "estimate_um": est})
            if est is None:
                continue
            if t < 1e-6:
                zero_est.append(est)
            if t >= 12.0:
                X.append(res / np.linalg.norm(res))
                Y.append(est - t)
        Xa, Ya = np.array(X), np.array(Y)
        coef, *_ = np.linalg.lstsq(Xa, Ya, rcond=None)
        pred = Xa @ coef
        r2 = 1.0 - float(np.sum((Ya - pred) ** 2)) / float(np.sum((Ya - Ya.mean()) ** 2))
        # same rows scored against the prediction with NO free parameter
        pred0 = Xa @ (-off * np.ones(2))
        r2_fixed = 1.0 - float(np.sum((Ya - pred0) ** 2)) / float(np.sum((Ya - Ya.mean()) ** 2))
        per_pitch[pitch_s] = {
            **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in geo.items()},
            "n_rows_material": n_rows,
            "n_rows_in_regression_true_error_ge_12um": int(len(Ya)),
            "predicted_bias_vector_uv_um": [round(-off, 4), round(-off, 4)],
            "fitted_bias_vector_uv_um": [round(float(coef[0]), 4), round(float(coef[1]), 4)],
            "fitted_bias_magnitude_um": round(float(np.linalg.norm(coef)), 4),
            "r_squared_free_fit": round(r2, 4),
            "r_squared_zero_parameter_prediction": round(r2_fixed, 4),
            "residual_sd_after_fit_um": round(float(np.std(Ya - pred)), 4),
            "raw_sd_of_estimate_minus_truth_um": round(float(np.std(Ya)), 4),
            "raw_range_of_estimate_minus_truth_um": [round(float(Ya.min()), 3), round(float(Ya.max()), 3)],
            "mean_estimate_when_true_error_is_zero_um": round(float(np.mean(zero_est)), 4) if zero_est else None,
            "n_estimates_when_true_error_is_zero": len(zero_est),
        }
    out = {
        "probe": "gaal_grid_scale_bias",
        "runtime": RT,
        "seed_policy": "read-only replication of committed development entropy [1060000, 10601, j, 0] (geometry role); no new draws; 1070000 untouched",
        "source_rows": "reports/round10_10_registration/round10_10_proposal_crossed_rows.csv (exp1010 arm, known_shift_valid18_w0.55)",
        "per_pitch": per_pitch,
        "rows_whose_analytic_label_differs_from_grid_realised_label": {
            "n": len(relabel_rows),
            "by_verdict": dict(Counter(r["verdict"] for r in relabel_rows)),
            "by_analytic_to_realised": dict(Counter(f"{r['analytic_label']}->{r['grid_realised_label']}" for r in relabel_rows)),
            "signed_decisions_among_them": [r for r in relabel_rows if r["verdict"] != "ABSTAIN"],
            "rows": relabel_rows,
        },
        "worst_case_offset_for_any_chart": "per-axis offset is |2H - p * round(2H / p)| / 2 <= p / 4, i.e. up to 2.16 um (8.640) or 2.34 um (9.362) per axis, 3.1-3.3 um diagonal, depending only on half-extent H and pitch p",
        "real_ct_exposure": "none expected: the Real-CT charts are built with origin (0, 0) and spacing equal to sample_pitch_um, so the index conversion is exact there; the bias is a property of the synthetic chart builder only",
    }
    sha = G.write_json(G.HERE / "gaal_grid_scale_bias.json", out)
    for k, v in per_pitch.items():
        print(k, v)
    print("relabelled rows:", out["rows_whose_analytic_label_differs_from_grid_realised_label"]["n"], out["rows_whose_analytic_label_differs_from_grid_realised_label"]["by_verdict"], out["rows_whose_analytic_label_differs_from_grid_realised_label"]["by_analytic_to_realised"])
    print("signed decisions among relabelled:", out["rows_whose_analytic_label_differs_from_grid_realised_label"]["signed_decisions_among_them"])
    print("sha256", sha)


if __name__ == "__main__":
    main()
