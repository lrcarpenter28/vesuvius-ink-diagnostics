"""Dev 10 - CONFIRMATION, on fresh entropy, of the false decisions on a common structure inclined to the sheet normal
(`0.00 CU`, dev root only, real verifier only).

WHY THIS BATTERY EXISTS
  The pinned rerun of first-round Block S (namespace `10696002`, 12 units) is the first run of that design on the
  verifier's own textures.  `exp1010` made 12 false decisions in 3 of 12 units, all on the material
  `oblique_common80_var_s3`: unrelated sheets over a common field that drifts sideways by 3 um for every voxel
  travelled along the normal.  The stand-in worlds had produced none.  A replay of the same worlds with the repaired
  arm (`dev01_anchor_replay.py --block S`) kept 11 of the 12.  Three units is an observation, not a rate, and one
  slope is not a profile.  This battery repeats the design on worlds nobody has seen and adds the slopes in between.

WHAT WAS FIXED BEFORE THIS SCRIPT DREW ANY ENTROPY (`dev10_design_freeze.json`, written by `--write-freeze`)
  * the arms: frozen `exp1010` and `exp1011_shadow` (spec in `gaal11_shadow_repairs.py`), evaluated by
    `gaal11_flat_lib.evaluate_world`, byte for byte as in the dev batteries of Note 006;
  * the worlds: audit root `1069600`, NEW namespace `10696109` (never used before), source id = world,
    cell id = texture-family index; both verifier families of the first round; pitch alternates with world parity;
  * the oblique material: the Block S formula unchanged,
        sqrt(0.8) * C(z) + sqrt(0.2) * mix(A, B) + noise,   C(z) = the common field shifted by slope * (z - mid),
    at slopes 0, 1, 2, 3, 4, 5 and 6 um per voxel; proposals at offset 0, at the structure's own displacement between
    the two surfaces, and at +/-18 and +/-34 um along the drift direction; both directions;
  * a positive control on the same worlds: the Block R known-shift material (true shift 18 um) at three proposals;
  * the scoring rule: the two sheets of the oblique material share no texture of their own, so any signed decision
    on it is false (the rule of first-round Block S).  A second reading is reported beside it and decides nothing:
    if the common structure is counted as correspondence at its displacement between the two surfaces
    (`0.85 voxel x slope`), a decision is false when its sign disagrees with that displacement at 25 um.

ENDPOINTS (written before the run)
  O1 replication (a prediction)  units (world x family) with any false decision by `exp1010` at slope 3.
                                 Prediction: at least one.  Zero is reported as "did not replicate".
  O2 the repaired arm (a bar)    units with any false decision by `exp1011_shadow` on the oblique material, all slopes.
                                 Bar for calling the arm safe on this material: zero.  Prediction: missed.
  O3 profile (no bar)            the same counts per slope for both arms; anchor passes in sample and held out.
  O4 positive control (a bar)    wrong-sign decisions on the known-shift material: zero for both arms.
  O5 the two holds (no bar)      on the false decisions: the linear part of the fit against the 0.28 bound, and the
                                 fitted total displacement in voxel pitches against 1.0 and 1.25.  No threshold is chosen.

Neither reserved validation root is instantiated.  No threshold is chosen from these rows.

    python -B -W error::RuntimeWarning dev10_oblique_structure_confirmation.py --write-freeze
    python -B -W error::RuntimeWarning dev10_oblique_structure_confirmation.py --worlds 16 --workers 1
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402

G = C.G

NS10_OBLIQUE = 10696109  # new second-slot namespace under the audit root; never drawn before this script
SELFTEST_SOURCE_BASE = 1000  # self-test worlds live on the self-test namespace at source ids 1000 + world
SLOPES_UM_PER_VX = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
CONTROL_OFFSETS_UM = (("off_+18", 18.0), ("off_0", 0.0), ("off_-16", -16.0))
FREEZE_NAME = "dev10_design_freeze.json"
FROZEN_MODULES = {
    "dev10_oblique_structure_confirmation.py": HERE, "gaal11_flat_lib.py": DEV_DIR, "gaal11_shadow_repairs.py": DEV_DIR, "gaal11_common.py": DEV_DIR,
    "gaal_flat_battery_lib.py": C.FROZEN_DIR, "gaal_probe_common.py": C.FROZEN_DIR,
}
DEC = ("SUPPORT", "CONTRADICT")
GATES_VX = (1.0, 1.25)
LIN_BOUND = 0.28


def oblique_world(ns: int, world: int, family: str, *, source_id: int) -> dict[str, Any]:
    """Block S recipe (same formula, same offsets) on a new namespace, plus the Block R known-shift control."""
    import gaal11_flat_lib as F
    from scipy import ndimage as ndi

    L = F.L
    pitch = L.PITCHES[world % 2]
    rng = C.spawn_dev_rngs(ns, source_id=source_id, cell_id=L.FAMILIES.index(family))
    a = L._texture(rng["texture"], family, pitch)
    b = L._texture(rng["texture"], family, pitch)
    c_tex = L._texture(rng["texture"], family, pitch)
    e = rng["noise_1"].normal(0.0, 0.45, size=(L.NZ, L.N_XY, L.N_XY))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)  # (row, col)
    dv_uv = np.array([dv[1], dv[0]], dtype=np.float64)  # (u, v)
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(L.NZ) - L.MID) / 0.55)))[:, None, None]
    mix_ab = (1.0 - p_z) * a + p_z * b
    zc = np.arange(L.NZ, dtype=np.float64) - L.MID
    cases: list[dict[str, Any]] = []
    for s in SLOPES_UM_PER_VX:
        c_sh = np.stack([ndi.shift(c_tex, (zc[k] * s / pitch) * dv, order=3, mode="reflect") for k in range(L.NZ)], axis=0)
        surf_shift = L.DZ * s  # displacement of the common structure between the two surfaces
        vol = math.sqrt(0.8) * c_sh + math.sqrt(0.2) * mix_ab + e
        offs = [("off_0", np.zeros(2))]
        if s > 0:
            offs.append(("off_surface_apparent", surf_shift * dv_uv))
        for mag in (18.0, 34.0):
            offs.append((f"off_+{mag:g}", mag * dv_uv))
            offs.append((f"off_-{mag:g}", -mag * dv_uv))
        for off_lbl, p in offs:
            cases.append({"material": f"oblique_common80_var_s{s:g}", "material_class": "NO_CORRESPONDENCE", "vol": vol, "offset_label": off_lbl,
                          "prop_uv_ab": np.asarray(p, dtype=np.float64), "true_shift_ab_um": None, "shear_um_per_vx": float(s), "surface_apparent_shift_um": float(surf_shift)})
    t18 = ndi.shift(a, (18.0 / pitch) * dv, order=3, mode="reflect")
    vol18 = (1.0 - p_z) * a + p_z * t18 + e
    for off_lbl, mag in CONTROL_OFFSETS_UM:
        cases.append({"material": "known_shift_valid18_w0.55", "material_class": "SHIFTED", "vol": vol18, "offset_label": off_lbl,
                      "prop_uv_ab": np.asarray(mag * dv_uv, dtype=np.float64), "true_shift_ab_um": 18.0})
    return {"source": "fresh_confirmation", "block": "S11", "stratum": "plain", "world": int(world), "family": family, "pitch": float(pitch), "dv_uv": dv_uv,
            "entropy_tuple": rng["entropy_tuple"], "surrogate_seed": int(rng["surrogate_seed_int"]), "cases": cases}


def _worker(args: tuple) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    import gaal11_flat_lib as F

    ns, world, family, source_id, n_null = args
    return F.evaluate_world(oblique_world(ns, world, family, source_id=source_id), n_null)


def _digests() -> dict[str, str]:
    return {n: G.sha256_file(d / n) for n, d in FROZEN_MODULES.items()}


def _proposal_along_drift_um(r: dict[str, Any]) -> float:
    lbl = r["offset_label"]
    if lbl == "off_0":
        return 0.0
    if lbl == "off_surface_apparent":
        return float(r["surface_apparent_shift_um"])
    return float(lbl.replace("off_", ""))


def _false_second_reading(r: dict[str, Any], verdict: str) -> bool:
    """The common structure counted as correspondence at its displacement between the two surfaces."""
    if verdict not in DEC:
        return False
    sign = -1.0 if r["direction"] == "B_to_A" else 1.0  # the replay reverses the proposal with the direction; the residual magnitude is the same
    err = abs(sign * float(r["surface_apparent_shift_um"]) - sign * _proposal_along_drift_um(r))
    return bool((verdict == "SUPPORT" and err >= 25.0) or (verdict == "CONTRADICT" and err < 25.0))


def summarise(rows: list[dict[str, Any]], n_units: int) -> dict[str, Any]:
    unit = lambda r: (r["world"], r["family"])  # noqa: E731
    obl = [r for r in rows if str(r["material"]).startswith("oblique_")]
    ctl = [r for r in rows if not str(r["material"]).startswith("oblique_")]
    out: dict[str, Any] = {"n_rows": len(rows), "n_units_world_x_family": n_units, "oblique_rows": len(obl), "control_rows": len(ctl)}
    per_slope: dict[str, Any] = {}
    for s in SLOPES_UM_PER_VX:
        rr = [r for r in obl if float(r["shear_um_per_vx"]) == s]
        rec: dict[str, Any] = {"rows": len(rr), "displacement_between_the_two_surfaces_um": round(0.85 * s, 3),
                               "displacement_between_planes_3p5_to_9p5_voxels_apart_um": [round(s * d, 1) for d in (3.5, 5.5, 7.5, 9.5)],
                               "rows_reaching_the_anchor": sum(1 for r in rr if bool(r["anchor_stage"])), "in_sample_anchor_consistent": sum(1 for r in rr if bool(r["anchor_consistent"])),
                               "held_out_anchor_consistent": sum(1 for r in rr if bool(r["anchor_consistent"]) and bool(r["cvq_pass"])),
                               "units_with_in_sample_anchor_consistent": len({unit(r) for r in rr if bool(r["anchor_consistent"])})}
        for arm, vcol in (("exp1010", "exp1010_verdict"), ("exp1011_shadow", "x11_verdict")):
            bad = [r for r in rr if r[vcol] in DEC]
            bad2 = [r for r in rr if _false_second_reading(r, r[vcol])]
            ts = sorted(float(r["anchor_median_total_shift_um"]) for r in bad if r["anchor_median_total_shift_um"] is not None)
            rec[arm] = {"false_decision_rows": len(bad), "units_with_any_false_decision": len({unit(r) for r in bad}), "by_verdict": dict(Counter(r[vcol] for r in bad)),
                        "by_offset": dict(Counter(r["offset_label"] for r in bad)), "by_pitch": dict(Counter(str(r["pitch_um"]) for r in bad)), "by_family": dict(Counter(r["family"] for r in bad)),
                        "second_reading_false_decision_rows": len(bad2), "second_reading_units_with_any": len({unit(r) for r in bad2}),
                        "fitted_total_shift_um_min_median_max": None if not ts else [round(ts[0], 2), round(ts[len(ts) // 2], 2), round(ts[-1], 2)]}
        per_slope[f"{s:g}"] = rec
    out["O3_profile_by_slope_um_per_vx"] = per_slope

    s3 = [r for r in obl if float(r["shear_um_per_vx"]) == 3.0]
    k1 = len({unit(r) for r in s3 if r["exp1010_verdict"] in DEC})
    out["O1_replication_exp1010_at_slope_3"] = {"units_with_any_false_decision": k1, "of": n_units, "false_decision_rows": sum(1 for r in s3 if r["exp1010_verdict"] in DEC),
                                               "prediction_at_least_one_unit_met": bool(k1 >= 1)}
    bad11 = [r for r in obl if r["x11_verdict"] in DEC]
    bad10 = [r for r in obl if r["exp1010_verdict"] in DEC]
    out["O2_repaired_arm_on_the_oblique_material"] = {"units_with_any_false_decision": len({unit(r) for r in bad11}), "of": n_units, "false_decision_rows": len(bad11), "bar_zero_met": bool(len(bad11) == 0),
                                                     "exp1010_units_with_any_false_decision": len({unit(r) for r in bad10}), "exp1010_false_decision_rows": len(bad10),
                                                     "reason_given_by_the_repaired_arm_on_the_exp1010_false_rows": dict(Counter(r["x11_reason"] for r in bad10))}
    ctl_dec10 = [r for r in ctl if r["exp1010_verdict"] in DEC]
    ctl_dec11 = [r for r in ctl if r["x11_verdict"] in DEC]
    out["O4_positive_control_known_shift"] = {
        "rows": len(ctl), "exp1010": {"decisions": len(ctl_dec10), "wrong_sign": sum(1 for r in ctl_dec10 if bool(r["exp1010_false_decision"])), "units_with_any_decision": len({unit(r) for r in ctl_dec10})},
        "exp1011_shadow": {"decisions": len(ctl_dec11), "wrong_sign": sum(1 for r in ctl_dec11 if bool(r["x11_false_decision"])), "units_with_any_decision": len({unit(r) for r in ctl_dec11})},
        "bar_zero_wrong_sign_met": bool(sum(1 for r in ctl_dec10 if bool(r["exp1010_false_decision"])) == 0 and sum(1 for r in ctl_dec11 if bool(r["x11_false_decision"])) == 0)}

    def _holds(sel: list[dict[str, Any]], shift_col: str) -> dict[str, Any]:
        lin = [float(r["lin_frob"]) for r in sel if r["lin_frob"] is not None]
        vx = [float(r[shift_col]) / float(r["pitch_um"]) for r in sel if r[shift_col] is not None]
        return {"rows": len(sel), "linear_part_frobenius_min_max": None if not lin else [round(min(lin), 4), round(max(lin), 4)], "rows_at_or_above_the_0p28_bound": sum(1 for x in lin if x >= LIN_BOUND - 1e-9),
                "rows_flagged_linear_bound_active": sum(1 for r in sel if bool(r["lin_bound_active"])),
                "fitted_total_displacement_voxel_pitches_min_max": None if not vx else [round(min(vx), 3), round(max(vx), 3)], **{f"rows_below_gate_{g:g}vx": sum(1 for x in vx if x < g) for g in GATES_VX}}

    ctl_ok11 = [r for r in ctl_dec11 if not bool(r["x11_false_decision"])]
    out["O5_the_two_holds_read_against_this_failure"] = {
        "false_decisions_of_exp1010": _holds(bad10, "anchor_median_total_shift_um"), "false_decisions_of_the_repaired_arm": _holds(bad11, "cvq_median_total_shift_um"),
        "correct_decisions_of_the_repaired_arm_on_the_control": _holds(ctl_ok11, "cvq_median_total_shift_um")}
    out["exceptions"] = {"frozen_evaluator_raised_rows": sum(1 for r in rows if r["evaluator_exception"] not in (None, "")), "rows_with_a_fold_fit_exception": sum(1 for r in rows if int(r["fold_fit_exceptions_n"] or 0) > 0)}
    out["false_decision_rows_of_the_repaired_arm"] = [
        {k: r[k] for k in ("world", "family", "pitch_um", "material", "offset_label", "direction", "x11_verdict", "error_estimate_um", "anchor_unexpl_frac", "cvq_unexpl_frac", "anchor_median_total_shift_um", "cvq_median_total_shift_um", "lin_frob")}
        for r in bad11][:80]
    return out


def write_freeze() -> int:
    G.assert_governed_runtime()
    p = HERE / FREEZE_NAME
    existing = sorted(x.name for x in HERE.glob("dev10_oblique_structure_*_rows.csv"))
    if existing or p.exists():
        print("refusing to write a freeze: a freeze or an output already exists:", existing, p.exists())
        return 2
    st = HERE / "dev10_selftest_oblique_structure_pinned_summary.json"
    st_seen = None
    if st.exists():  # the code-path check that was run, and looked at, before this freeze: record exactly what it showed
        sj = json.loads(st.read_text(encoding="utf-8"))
        st_seen = {"file": st.name, "sha256": G.sha256_file(st), "seed_policy": sj["seed_policy"], "n_rows": sj["n_rows"], "units": sj["n_units_world_x_family"],
                   "O1": sj["O1_replication_exp1010_at_slope_3"], "O4": sj["O4_positive_control_known_shift"],
                   "by_slope": {k: {"in_sample_anchor_consistent": v["in_sample_anchor_consistent"], "held_out_anchor_consistent": v["held_out_anchor_consistent"],
                                    "exp1010_false_decision_rows": v["exp1010"]["false_decision_rows"], "exp1011_shadow_false_decision_rows": v["exp1011_shadow"]["false_decision_rows"]}
                                for k, v in sj["O3_profile_by_slope_um_per_vx"].items()}}
    body = {
        "what": "design freeze for the fresh-entropy confirmation of the false decisions on a common structure inclined to the sheet normal (dev10), written BEFORE namespace 10696109 was drawn",
        "utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen": "this script and the five library modules it calls, byte for byte (digests below); slopes, offsets, families, the scoring rule and the endpoints as written in this script's docstring",
        "endpoints": {
            "O1_replication_prediction": "units (world x family, 32) with any false decision by exp1010 at slope 3 um per voxel; prediction: at least one; zero is reported as not replicated",
            "O2_repaired_arm_bar": "units with any false decision by exp1011_shadow on the oblique material at any slope; bar for calling the arm safe on this material: zero; prediction: missed",
            "O3_profile_no_bar": "the same counts per slope for both arms, with the anchor passes in sample and held out",
            "O4_positive_control_bar": "wrong-sign decisions on the known-shift material: zero for both arms; the number of correct decisions is reported",
            "O5_two_holds_no_bar": "on the false decisions, the linear part of the fit against 0.28 and the fitted total displacement in voxel pitches against 1.0 and 1.25; no threshold is chosen",
        },
        "expectation_stated_in_advance": "first-round Block S on the real verifier gave 3 of 12 units at slope 3 (two-sided 95 % interval 5.5 % to 57 %); with a true per-unit rate of 0.25, at least one of 32 units fails with probability 0.9999, and with 0.055 with probability 0.84. The replay of those worlds kept 11 of 12 false decisions under the repaired arm, so O2 is expected to be missed.",
        "size_note": "16 worlds x 2 families = 32 units is what one spare core allows beside the pinned rerun, not a power calculation; zero events in 32 units would bound the per-unit rate at 8.9 % (one-sided 95 %)",
        "seen_before_freeze": [
            "pinned rerun of first-round Block S (namespace 10696002, real verifier): exp1010 made 12 false decisions in 3 of 12 units, all at slope 3 and pitch 8.64 um",
            "replay of those worlds with exp1011_shadow (dev01_anchor_replay.py --block S): 11 of the 12 kept; held-out anchor consistent on 104 of 120 in-sample-consistent rows; no fit on the linear bound",
            "the stand-in run of the same design (Note 006): no signed decision, anchor consistent on 58 rows at slope 3",
        ],
        "selftest_seen_before_freeze": st_seen,
        "selftest_note": "one world, one family, on the self-test namespace 10696105 at source id 1000, run once to check the code path; its counts are copied above; it is not evidence and it is not one of the 32 units",
        "not_seen_before_freeze": "any world of namespace 10696109",
        "world_primitives": "the untouched Co-Scientist verifier only (the script refuses the stand-in)",
        "seed_policy": {"root": 1069600, "namespace": NS10_OBLIQUE, "source_id": "world 0..15", "cell_id": "texture-family index", "reserved_validation_roots_spent": False},
        "run": "dev10_oblique_structure_confirmation.py --worlds 16 --workers 1: 32 units, 88 rows per unit",
        "sha256": _digests(),
    }
    sha = G.write_json(p, body)
    print(FREEZE_NAME, "written", body["utc"], "sha256", sha)
    return 0


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-freeze", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="one-world code-path check on the self-test namespace; not evidence")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.write_freeze:
        return write_freeze()

    import gaal11_flat_lib as F
    import gaal11_shadow_repairs as X

    assert not bool(F.PROV.get("is_standin", True)), "this battery is defined on the real verifier only"
    fams = list(a.families) if a.families else list(F.L.FAMILIES)
    if a.selftest:
        ns, stem, src = C.NS11_SELFTEST, "dev10_selftest_oblique_structure", SELFTEST_SOURCE_BASE
        freeze_check = None
    else:
        ns, stem, src = NS10_OBLIQUE, "dev10_oblique_structure", 0
        fz_path = HERE / FREEZE_NAME
        assert fz_path.exists(), "write the design freeze first (--write-freeze)"
        fz = json.loads(fz_path.read_text(encoding="utf-8"))
        cur = _digests()
        changed = [n for n in cur if cur[n] != fz["sha256"].get(n)]
        assert not changed, f"a frozen module changed after the freeze: {changed}"
        assert a.worlds == 16 and fams == list(F.L.FAMILIES), "the frozen design is 16 worlds x both families"
        freeze_check = {"freeze_file": FREEZE_NAME, "freeze_utc": fz["utc"], "freeze_sha256": G.sha256_file(fz_path), "frozen_modules_unchanged": True}
    label = C.primitives_label(F.PROV)
    csv_path = HERE / f"{stem}_{label}_rows.csv"
    js_path = HERE / f"{stem}_{label}_summary.json"
    if not a.selftest:
        assert not csv_path.exists(), "the confirmation rows already exist; this battery is run once"
    tasks = [(ns, w, fam, src + w, F.L.FROZEN_N_NULL_10_10) for w in range(a.worlds) for fam in fams]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_worker, t): t for t in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                rows.extend(fu.result())
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} done {futs[fu][1:3]}", flush=True)
            except Exception as exc:  # noqa: BLE001  (keep every other unit; the run is reported as incomplete)
                failed.append({"unit": [str(x) for x in futs[fu][1:3]], "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} FAILED {futs[fu][1:3]} {type(exc).__name__}: {str(exc)[:200]}", flush=True)
    rows.sort(key=lambda r: (r["world"], r["family"], r["material"], r["offset_label"], r["direction"]))
    csv_sha = F.write_rows_csv(csv_path, rows)
    summary = {
        "script": "dev10_oblique_structure_confirmation", "runtime": rt, "world_primitives": F.PROV, "spec": X.SPEC,
        "seed_policy": {"root": C.AUDIT_ROOT, "namespace": ns, "source_ids": [src, src + a.worlds - 1], "selftest": bool(a.selftest), "reserved_validation_roots_spent": False},
        "design_freeze": freeze_check, "slopes_um_per_vx": list(SLOPES_UM_PER_VX), "elapsed_s": sw.s(), "units_failed_to_run": failed,
        "rows_csv": csv_path.name, "rows_csv_sha256": csv_sha,
        "scoring_rule": "any signed decision on the oblique material is false (first-round Block S rule); `second_reading_*` counts a decision false when its sign disagrees with the structure's displacement between the two surfaces at 25 um",
        **summarise(rows, len(tasks)),
    }
    sha = G.write_json(js_path, summary)
    for k in ("n_rows", "n_units_world_x_family", "elapsed_s", "O1_replication_exp1010_at_slope_3", "O2_repaired_arm_on_the_oblique_material", "O4_positive_control_known_shift", "exceptions"):
        print(k, summary[k])
    for s, v in summary["O3_profile_by_slope_um_per_vx"].items():
        print("slope", s, "| anchor in/out", v["in_sample_anchor_consistent"], v["held_out_anchor_consistent"], "| exp1010 units", v["exp1010"]["units_with_any_false_decision"], "rows", v["exp1010"]["false_decision_rows"],
              "| shadow units", v["exp1011_shadow"]["units_with_any_false_decision"], "rows", v["exp1011_shadow"]["false_decision_rows"], "| total shift", v["exp1010"]["fitted_total_shift_um_min_median_max"])
    print("O5", summary["O5_the_two_holds_read_against_this_failure"])
    print("units_failed_to_run", failed)
    print(js_path.name, "sha256", sha)
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
