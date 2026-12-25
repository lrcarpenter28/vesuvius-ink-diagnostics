"""Note 013, step 2a - the committed candidate arm against frozen Run F rows, cell for cell (`0.00 CU`).

NO NEW ENTROPY.  Every row is a replay of a unit of Run F of Note 011 (audit root `1069600`, namespace `10696119`),
drawn and tabled there.  Weaver's test `test_candidate_arm_reproduces_frozen_run_f_rows_cell_for_cell` compares 14
rows of world 0, with scenes rebuilt by the test itself.  This script does the same comparison on whole units, with the
scenes built by the FROZEN builder of Run F (imported read-only), so that the only thing under test is

    vesuvius_lab.round10_11_candidate_arm.evaluate_round10_11_candidate_x13c

as committed at `9fe8109`.  Units (Note 012 asks for a half-voxel 9.362 um unit and an `F4` unit; the rest are chosen
from the frozen table so that every branch of the arm occurs: the gate, the held-out anchor failing, the linear bound,
the lag test finding a span inconsistent, the lag test unavailable, and rows where only one ratio was formed):

    world  family   pitch   chart        what it has in the frozen table
       3   F3       9.362   half voxel   one row with one ratio only
       3   F4       9.362   half voxel   7 rows removed by the lag test
      23   F4       9.362   half voxel   2 rows stopped by the gate
      12   F3       8.640   on lattice   10 rows with one ratio only
      18   F3       8.640   half voxel   120 rows on the linear bound, 8 with one ratio only
       7   F3       9.362   half voxel   1 row stopped by the gate, 22 rows failing the held-out anchor

PASSES
    accelerated   the six units under the accelerator, as Run F ran (`backend = auto`).
    python        unit (3, F4) once more in pure Python, to compare the two backends on the committed arm.
    harness       only if a cell differs: the same rows through my frozen harness as it runs TODAY (with the routing of
                  `9fe8109` under it), to tell a port difference from an effect of the changed routing.

COMPARED
    * every column the arm returns that the frozen table also has: the cell as the frozen writer would write it
      (empty for None, `str()` otherwise) against the frozen cell;
    * the scene itself: volume digest, target size, chart sizes, surrogate seed, entropy tuple;
    * the shadow `x13c_oneratio`, which Run F did not have, against the rule of Note 012 Decision 26 applied by this
      script to the FROZEN ratios of the same row;
    * the two backends on unit (3, F4), every column the arm returns.

    python -B -W error::RuntimeWarning n13_candidate_arm_run_f_audit.py --workers 6
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
N11 = REVIEW / "round10_11_note011"
N9 = REVIEW / "round10_11_note009"
STEM = "n13_candidate_arm_run_f_audit"
PARTS = HERE / f"{STEM}_parts"
FROZEN_ROWS = N11 / "n11_x13c_confirmation_rows.csv"
UNITS = ((3, "F3_voronoi_cellular"), (3, "F4_bandpass_warped"), (23, "F4_bandpass_warped"), (12, "F3_voronoi_cellular"), (18, "F3_voronoi_cellular"), (7, "F3_voronoi_cellular"))
PYTHON_UNIT = (3, "F4_bandpass_warped")
KEY = ("world", "family", "geometry", "noise_model", "material", "direction", "proposal_label")
SCENE_COLS = ("lattice_phase", "fold_z_amp_um", "sample_pitch_b_factor", "material_class", "true_shift_um", "shear_um_per_vx", "common_variance_share", "proposal_along_um", "designed_residual_um",
              "truth_class", "target_px_with_separation_below_1vx_frac", "n_target_px", "chart_n_src", "chart_n_dst", "entropy_tuple", "surrogate_seed", "volume_sha256_16")
HOOKS = ("_estimate_defensible_3d_nuisances_v108", "_ray_filt_with_telemetry", "_evaluate_m3_profile_inner_on_demixed", "check_physical_anchor_total_map_consistency")
DEC = ("SUPPORT", "CONTRADICT")
LIMIT = 0.25


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def cell(v: Any) -> str:
    """A value as the frozen writer of Run F wrote it."""
    return "" if v is None else str(v)


# ----------------------------------------------------------------------------------------------------------------
# the worker
# ----------------------------------------------------------------------------------------------------------------


def unit(args: tuple) -> dict[str, Any]:
    world, family, backend, engine, blocks, only = args
    for p in (N9, N11):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import n11_x13c_confirmation as RF  # noqa: E402  (frozen: the scene lines of Run F)
    import vesuvius_lab.round10_6_registration as R6  # noqa: E402
    import vesuvius_lab.round10_10_registration as R10  # noqa: E402
    import vesuvius_lab.round10_11_candidate_arm as CA  # noqa: E402  (under test)
    from vesuvius_lab.round10_5_registration import trace_buffered_target_evaluation_voxels  # noqa: E402

    A, G, S, LL, G14 = RF.A, RF.G, RF.S, RF.LL, RF.G14
    G.assert_governed_runtime()
    A.refuse_reserved(RF.NS_X13C_CONFIRM, world)
    cv, prov = G.install_world_primitives()
    assert not bool(prov.get("is_standin", True)), "the real verifier is required"
    frozen_hooks = {h: getattr(R10, h) for h in HOOKS}
    assert all(frozen_hooks[h] is getattr(CA, n) for h, n in zip(HOOKS, ("_FROZEN_NUIS", "_FROZEN_RAYFILT", "_FROZEN_INNER", "_FROZEN_ANCHOR"))), "the arm must have captured the committed functions"
    envelope = R6.loewner_psd_upper_envelope
    spec12 = None
    if engine == "frozen_harness":
        G14.install(psd="committed_v1011")
        spec12 = A.load_span_spec()
    t0 = time.perf_counter()
    f = LL.unit_fields(cv, RF.NS_X13C_CONFIRM, world, family)  # drawn outside the accelerated block, as in Run F
    t1 = time.perf_counter()
    pitch, sd, dv_uv, phase = f["pitch"], f["surrogate_seed"], f["dv_uv"], RF.phase_of(f["world"])
    want_blocks = None if blocks is None else {tuple(b) for b in blocks}
    want_rows = None if only is None else {tuple(k) for k in only}
    rows: list[dict[str, Any]] = []
    with G14.accelerated(backend) as resolved:
        for noise in RF.NOISES:
            for fold in sorted({S.GEOMETRIES[g][1] for g, _ in RF.GEOMS}):
                geoms = [(g, fac) for g, fac in RF.GEOMS if S.GEOMETRIES[g][1] == fold and (want_blocks is None or (noise, g) in want_blocks)]
                if not geoms:
                    continue
                mats = RF.materials(f, phase, fold, noise, False)
                for geometry, factor in geoms:
                    for mat in mats:
                        vsha = S.volume_digest(mat["vol"])
                        for d_lbl in ("A_to_B", "B_to_A"):
                            pair = None
                            for p_lbl, along, res, tt in mat["proposals"]:
                                if want_rows is not None and (geometry, noise, mat["material"], d_lbl, p_lbl) not in want_rows:
                                    continue
                                if pair is None:
                                    pair = S.build_pair(cv, mat["vol"], pitch, geometry, d_lbl, factor_b=factor)
                                sign = -1.0 if pair["rev"] else 1.0
                                p_uv = sign * float(along) * dv_uv
                                prop = cv.ProposalFit(d_lbl, np.eye(2), np.asarray(p_uv, dtype=np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
                                _, ma, mb = trace_buffered_target_evaluation_voxels(pair["sa"], pair["sb"], pair["tgt"], prop)
                                ts = time.perf_counter()
                                if engine == "src_arm":
                                    assert all(getattr(R10, h) is frozen_hooks[h] for h in HOOKS) and R6.loewner_psd_upper_envelope is envelope, "a hook was left installed before the call"
                                    arm = CA.evaluate_round10_11_candidate_x13c(pair["vs"], pair["sa0"], pair["sb0"], pair["tgt"], prop, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb,
                                                                                n_null=int(R10.FROZEN_N_NULL_10_10), noise_mode=RF.MODE, stencil_policy="x11g_decided")
                                    assert all(getattr(R10, h) is frozen_hooks[h] for h in HOOKS) and R6.loewner_psd_upper_envelope is envelope, "the arm did not restore a hook"
                                    assert R10.FROZEN_ROUND10_10_CONFIG is CA._FROZEN_CFG, "the arm did not restore the frozen configuration"
                                else:
                                    arm = A.run_arm(pair["vs"], pair["sa0"], pair["sb0"], pair["tgt"], prop, mode=RF.MODE, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb,
                                                    n_null=int(R10.FROZEN_N_NULL_10_10), stencil_policy="x11g_decided", span_spec=spec12)
                                secs = time.perf_counter() - ts
                                rows.append({
                                    "world": f["world"], "family": f["family"], "lattice_phase": phase, "geometry": geometry, "fold_z_amp_um": S.GEOMETRIES[geometry][1],
                                    "sample_pitch_b_factor": factor, "noise_model": noise, "material": mat["material"], "material_class": mat["material_class"], "true_shift_um": mat["true_shift_um"],
                                    "shear_um_per_vx": mat["shear_um_per_vx"], "common_variance_share": mat["common_variance_share"], "direction": d_lbl, "proposal_label": p_lbl,
                                    "proposal_along_um": round(float(along), 4), "designed_residual_um": res, "truth_class": tt,
                                    "target_px_with_separation_below_1vx_frac": pair["target_px_with_separation_below_1vx_frac"], "n_target_px": pair["n_target_px"],
                                    "chart_n_src": pair["chart_n_src"], "chart_n_dst": pair["chart_n_dst"], "entropy_tuple": "-".join(str(x) for x in f["entropy_tuple"]), "surrogate_seed": sd,
                                    "volume_sha256_16": vsha, "seconds_arm": round(secs, 3), "arm": {k: (v.item() if hasattr(v, "item") else v) for k, v in arm.items()},
                                })
    if engine == "frozen_harness":
        A.X.remove_tap()
    return {"rows": rows, "resolved_backend": resolved, "engine": engine, "seconds_fields": round(t1 - t0, 2), "seconds_rows": round(time.perf_counter() - t1, 2)}


# ----------------------------------------------------------------------------------------------------------------
# comparisons
# ----------------------------------------------------------------------------------------------------------------


def key_of(r: dict[str, Any]) -> tuple:
    return tuple(str(r[k]) for k in KEY)


def one_ratio_rule(fr: dict[str, str]) -> tuple[str, str, int]:
    """Note 012 Decision 26 applied to a frozen row: at least one ratio formed, every formed ratio at most 0.25."""
    v, r = fr["x11g_verdict"], fr["x11g_reason"]
    formed = [float(fr[f"drop{d}_lagc_ratio"]) for d in (1, 2) if fr[f"drop{d}_lagc_ratio"] != ""]
    if v not in DEC:
        return v, r, len(formed)
    if any(x > LIMIT for x in formed):
        return "ABSTAIN", "ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG", len(formed)
    if not formed:
        return "ABSTAIN", "ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE", len(formed)
    return v, r, len(formed)


def smoke() -> int:
    """Five rows of unit (3, F4), one of each kind, through all three code paths of this script.  Writes nothing."""
    from concurrent.futures import ProcessPoolExecutor

    w, fam = PYTHON_UNIT
    fz: dict[tuple, dict[str, str]] = {}
    with open(FROZEN_ROWS, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if (int(r["world"]), r["family"]) == (w, fam):
                fz[key_of(r)] = r
    kinds = {
        "support": lambda r: r["x13c_verdict"] == "SUPPORT", "veto": lambda r: r["x13c_verdict"] == "CONTRADICT",
        "lag inconsistent": lambda r: r["x13c_reason"] == "ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG",
        "lag unavailable": lambda r: r["x13c_reason"] == "ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE", "plain abstention": lambda r: r["x11_verdict"] == "ABSTAIN" and r["anchor_stage"] == "False",
    }
    picked = {name: next(k for k in sorted(fz) if fn(fz[k])) for name, fn in kinds.items()}
    only = [[k[2], k[3], k[4], k[5], k[6]] for k in picked.values()]
    tasks = [(w, fam, "auto", "src_arm", None, only), (w, fam, "python", "src_arm", None, only), (w, fam, "auto", "frozen_harness", None, only)]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(unit, tasks))
    ok = True
    for t, u in zip(tasks, res):
        rows = {key_of(r): r for r in u["rows"]}
        assert set(rows) == set(picked.values()), (len(rows), len(picked))
        cols = [c for c in sorted({c for r in rows.values() for c in r["arm"]}) if c in next(iter(fz.values()))]
        bad = [(name, c, fz[k][c], cell(rows[k]["arm"].get(c))) for name, k in picked.items() for c in cols if cell(rows[k]["arm"].get(c)) != fz[k][c]]
        scene_bad = [(name, c) for name, k in picked.items() for c in SCENE_COLS if cell(rows[k][c]) != fz[k][c]]
        ok = ok and not bad and not scene_bad
        print(t[3], t[2], "->", u["resolved_backend"], "| rows", len(rows), "| columns compared", len(cols), "| cells that differ", len(bad), bad[:6], "| scene cells that differ", scene_bad,
              "| seconds per row", [rows[k]["seconds_arm"] for k in picked.values()], "| fields", u["seconds_fields"])
    for name, k in picked.items():
        r = res[0]["rows"]
        a = next(x for x in r if key_of(x) == k)["arm"]
        print("   ", name.ljust(18), k[2:], "|", a["x11g_verdict"], a["x13c_verdict"], a["x13c_reason"][:44], "| one ratio:", a["x13c_oneratio_verdict"], a["x13c_oneratio_n_formed_ratios"], "| expected", one_ratio_rule(fz[k]))
    print("SMOKE", "ok" if ok else "FAILED")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true", help="five rows through every code path of this script; writes nothing")
    a = ap.parse_args()
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert os.environ.get(k) == "1", f"{k} must be 1"
    os.environ["RAYON_NUM_THREADS"] = "1"
    if a.smoke:
        return smoke()
    for p in (N9, N11):
        sys.path.insert(0, str(p))
    import gaal12_pool as P  # noqa: E402  (frozen: the resumable unit pool)

    frozen = {}
    with open(FROZEN_ROWS, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        frozen_cols = list(rd.fieldnames or [])
        for r in rd:
            if (int(r["world"]), r["family"]) in UNITS:
                frozen[key_of(r)] = r
    assert len(frozen) == 384 * len(UNITS), len(frozen)

    stamp = {"battery": STEM, "head": __import__("subprocess").run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
             "arm_sha256": sha((REPO / "src/vesuvius_lab/round10_11_candidate_arm.py").read_bytes()), "registration_sha256": sha((REPO / "src/vesuvius_lab/round10_11_registration.py").read_bytes()),
             "script_sha256": sha(Path(__file__).read_bytes()), "frozen_rows_sha256": sha(FROZEN_ROWS.read_bytes())}
    ledgers = []

    # pass 1: the six units under the accelerator
    tasks = [(w, fam, "auto", "src_arm", None, None) for w, fam in UNITS]
    res, failed, ledger = P.run_units(unit, tasks, workers=a.workers, parts_dir=PARTS, key_fn=lambda t: f"acc_w{t[0]:02d}_{t[1][:2]}", stamp=stamp)
    ledgers.append({"pass": "accelerated", **ledger})
    if failed:
        print("FAILED", failed)
        return 2
    assert {res[k]["resolved_backend"] for k in res} == {"rust"}
    acc = {key_of(r): r for k in sorted(res) for r in res[k]["rows"]}
    assert set(acc) == set(frozen), "the rows rebuilt are not the rows of the frozen table"

    arm_cols = sorted({c for r in acc.values() for c in r["arm"]})
    common = [c for c in arm_cols if c in frozen_cols]
    only_arm = [c for c in arm_cols if c not in frozen_cols]
    only_frozen = [c for c in frozen_cols if c not in arm_cols and c not in KEY and c not in SCENE_COLS and c != "battery"]

    scene_diff = Counter()
    for k, r in acc.items():
        for c in SCENE_COLS:
            scene_diff[c] += cell(r[c]) != frozen[k][c]
    cell_diff = Counter()
    diff_rows: dict[tuple, list[str]] = {}
    for k, r in acc.items():
        for c in common:
            if cell(r["arm"].get(c)) != frozen[k][c]:
                cell_diff[c] += 1
                diff_rows.setdefault(k, []).append(c)
    examples = [{"row": dict(zip(KEY, k)), "column": c, "frozen": frozen[k][c], "arm": cell(acc[k]["arm"].get(c))} for k in sorted(diff_rows) for c in diff_rows[k]][:80]

    # the shadow, against the rule applied to the frozen ratios
    one = Counter()
    one_examples = []
    for k, r in acc.items():
        v, rs, n = one_ratio_rule(frozen[k])
        got = (r["arm"]["x13c_oneratio_verdict"], r["arm"]["x13c_oneratio_reason"], int(r["arm"]["x13c_oneratio_n_formed_ratios"]))
        ok = got[:2] == (v, rs) and (got[2] == n or frozen[k]["x11g_verdict"] not in DEC)
        one["rows"] += 1
        one["rows_where_x11g_decides"] += frozen[k]["x11g_verdict"] in DEC
        one["agree"] += ok
        if frozen[k]["x11g_verdict"] in DEC:
            one[f"formed_{n}"] += 1
            two = frozen[k]["x13c_verdict"]
            one["decides_where_the_primary_abstains_as_unavailable"] += (v in DEC and two not in DEC and frozen[k]["x13c_reason"] == "ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE")
            one["primary_abstains_as_unavailable"] += frozen[k]["x13c_reason"] == "ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE"
            one["decides_where_the_primary_decides"] += (v in DEC and two in DEC)
            one["primary_decides"] += two in DEC
            one["false_decisions_of_the_shadow"] += bool((v == "SUPPORT" and frozen[k]["truth_class"] != "CORRECT") or (v == "CONTRADICT" and frozen[k]["truth_class"] != "WRONG"))
        if not ok and len(one_examples) < 20:
            one_examples.append({"row": dict(zip(KEY, k)), "expected": [v, rs, n], "arm": list(got)})

    # new counters of the routing
    routed = Counter()
    for r in acc.values():
        for c in ("psd_input_singular_routed_n", "psd_backstop_exception_routed_n", "psd_committed_raised_n", "psd_fallback_used_n"):
            routed[c + "__rows_above_zero"] += int(r["arm"].get(c) or 0) > 0
            routed[c + "__sum"] += int(r["arm"].get(c) or 0)

    # pass 2: one unit in pure Python
    noises, geometries = sorted({k[3] for k in frozen}), sorted({k[2] for k in frozen})
    assert len(noises) == 2 and len(geometries) == 3, (noises, geometries)
    tasks_py = [(PYTHON_UNIT[0], PYTHON_UNIT[1], "python", "src_arm", [[n, g]], None) for n in noises for g in geometries]
    res_py, failed_py, ledger_py = P.run_units(unit, tasks_py, workers=a.workers, parts_dir=PARTS, key_fn=lambda t: f"py_w{t[0]:02d}_{t[1][:2]}_{t[4][0][0]}_{t[4][0][1]}", stamp=stamp)
    ledgers.append({"pass": "python", **ledger_py})
    if failed_py:
        print("FAILED", failed_py)
        return 2
    assert {res_py[k]["resolved_backend"] for k in res_py} == {"python"}
    py = {key_of(r): r for k in sorted(res_py) for r in res_py[k]["rows"]}
    assert len(py) == 384 and set(py) <= set(acc), (len(py), "the noise names of the blocks must be those of the frozen design")
    back_diff = Counter()
    back_examples = []
    for k, r in py.items():
        for c in arm_cols:
            x, y = cell(r["arm"].get(c)), cell(acc[k]["arm"].get(c))
            if x != y:
                back_diff[c] += 1
                if len(back_examples) < 40:
                    back_examples.append({"row": dict(zip(KEY, k)), "column": c, "python": x, "accelerated": y})
    py_frozen = Counter()
    for k, r in py.items():
        for c in common:
            py_frozen[c] += cell(r["arm"].get(c)) != frozen[k][c]

    # pass 3, only if needed: the frozen harness as it runs today on the rows that differ
    harness: Any = "not run: no cell differs"
    if diff_rows:
        by_unit: dict[tuple, list[list[str]]] = {}
        for k in diff_rows:
            by_unit.setdefault((int(k[0]), k[1]), []).append([k[2], k[3], k[4], k[5], k[6]])
        tasks_h = [(w, fam, "auto", "frozen_harness", None, rows_) for (w, fam), rows_ in sorted(by_unit.items())]
        res_h, failed_h, ledger_h = P.run_units(unit, tasks_h, workers=a.workers, parts_dir=PARTS, key_fn=lambda t: f"har_w{t[0]:02d}_{t[1][:2]}", stamp={**stamp, "rows": sorted(map(list, diff_rows))})
        ledgers.append({"pass": "harness", **ledger_h})
        if failed_h:
            print("FAILED", failed_h)
            return 2
        har = {key_of(r): r for k in sorted(res_h) for r in res_h[k]["rows"]}
        verdicts = Counter()
        detail = []
        for k, cols in sorted(diff_rows.items()):
            for c in cols:
                fz, arm_v, h_v = frozen[k][c], cell(acc[k]["arm"].get(c)), cell(har[k]["arm"].get(c))
                kind = "the harness today equals the arm: the frozen cell moved with the code under both" if h_v == arm_v else ("the harness today equals the frozen cell: a difference of the port" if h_v == fz else "all three differ")
                verdicts[kind] += 1
                if len(detail) < 80:
                    detail.append({"row": dict(zip(KEY, k)), "column": c, "frozen": fz, "arm": arm_v, "harness_today": h_v, "reading": kind})
        harness = {"rows_rerun": len(har), "cells": dict(verdicts), "detail": detail}

    secs_acc = [r["seconds_arm"] for r in acc.values()]
    secs_py = [r["seconds_arm"] for r in py.values()]
    secs_same = [acc[k]["seconds_arm"] for k in py]
    out = {
        "what_this_is": "The committed candidate arm run on six frozen units of Run F (2,304 rows; no new entropy) and compared cell for cell with the frozen table; one unit also in pure Python.",
        "is_post_hoc_on_seen_worlds": True, "fresh_entropy_drawn": False, "written_utc": utc(), "stamp": stamp, "ledger": ledgers,
        "units": [{"world": w, "family": fam} for w, fam in UNITS], "rows": len(acc), "share_of_run_f": round(len(acc) / 18432, 4),
        "columns": {"in_both": common, "in_the_arm_only": only_arm, "in_the_frozen_table_only__layers_the_arm_does_not_carry": only_frozen},
        "scene": {"cells_compared": len(acc) * len(SCENE_COLS), "cells_that_differ": int(sum(scene_diff.values())), "by_column": {c: n for c, n in scene_diff.items() if n}},
        "arm_against_the_frozen_table": {"columns_compared": len(common), "cells_compared": len(acc) * len(common), "cells_that_differ": int(sum(cell_diff.values())), "rows_with_a_differing_cell": len(diff_rows),
                                         "by_column": dict(cell_diff.most_common()), "examples": examples},
        "what_the_rows_exercise": {
            "x11g_decides": sum(frozen[k]["x11g_verdict"] in DEC for k in acc), "x13c_decides": sum(frozen[k]["x13c_verdict"] in DEC for k in acc),
            "gate": sum(frozen[k]["x11g_reason"] == "ABSTAIN_TOTAL_DISPLACEMENT_BELOW_ONE_VOXEL_CONTACT_GUARD" for k in acc),
            "held_out_anchor_failed": sum(frozen[k]["x11_reason"] == "ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED" for k in acc), "linear_bound_active": sum(frozen[k]["lin_bound_active"] == "True" for k in acc),
            "lag_inconsistent": sum(frozen[k]["x13c_reason"] == "ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG" for k in acc),
            "lag_unavailable": sum(frozen[k]["x13c_reason"] == "ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE" for k in acc),
            "reasons_of_x13c": dict(Counter(frozen[k]["x13c_reason"] for k in acc).most_common()),
        },
        "shadow_one_ratio_against_the_rule_on_frozen_ratios": {**dict(one), "examples_of_disagreement": one_examples},
        "routing_counters": dict(routed),
        "frozen_harness_today_on_differing_rows": harness,
        "python_against_accelerated": {"unit": {"world": PYTHON_UNIT[0], "family": PYTHON_UNIT[1]}, "rows": len(py), "columns_compared": len(arm_cols), "cells_compared": len(py) * len(arm_cols),
                                       "cells_that_differ": int(sum(back_diff.values())), "by_column": dict(back_diff.most_common()), "examples": back_examples,
                                       "python_against_the_frozen_table__cells_that_differ": int(sum(py_frozen.values())), "python_against_the_frozen_table__by_column": {c: n for c, n in py_frozen.items() if n}},
        "seconds_per_row_of_the_arm": {"accelerated_all_rows": {"n": len(secs_acc), "mean": round(float(np.mean(secs_acc)), 3), "median": round(float(np.median(secs_acc)), 3), "max": round(float(np.max(secs_acc)), 3)},
                                       "python_one_unit": {"n": len(secs_py), "mean": round(float(np.mean(secs_py)), 3), "median": round(float(np.median(secs_py)), 3), "max": round(float(np.max(secs_py)), 3)},
                                       "accelerated_same_unit": {"n": len(secs_same), "mean": round(float(np.mean(secs_same)), 3)}, "ratio_of_means_python_over_accelerated_same_unit": round(float(np.mean(secs_py) / np.mean(secs_same)), 3),
                                       "run_f_itself_per_row_with_the_two_older_lag_layers": 2.88},
    }
    claims = {
        "every scene rebuilt here is the scene of the frozen table (digest of the volume, target, charts, seed)": out["scene"]["cells_that_differ"] == 0,
        "every cell the arm shares with the frozen table is equal, on all rows": out["arm_against_the_frozen_table"]["cells_that_differ"] == 0,
        "the shadow equals the rule of Decision 26 applied to the frozen ratios, on all rows": one["agree"] == one["rows"],
        "pure Python and the accelerator give the same cells on every column of the arm": out["python_against_accelerated"]["cells_that_differ"] == 0,
    }
    out["claims"] = claims
    out["all_claims_hold"] = all(claims.values())
    txt = json.dumps(out, indent=1, allow_nan=False, default=str) + "\n"
    (HERE / f"{STEM}.json").write_bytes(txt.encode("utf-8"))
    # the rows of the arm, as a table
    cols = list(KEY) + [c for c in SCENE_COLS] + ["backend", "seconds_arm"] + arm_cols
    with open(HERE / f"{STEM}_rows.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        wr.writeheader()
        for lab, rr in (("accelerated", acc), ("python", py)):
            for k in sorted(rr):
                r = rr[k]
                wr.writerow({**{c: cell(r.get(c)) for c in list(KEY) + list(SCENE_COLS)}, "backend": lab, "seconds_arm": r["seconds_arm"], **{c: cell(r["arm"].get(c)) for c in arm_cols}})
    P.remove_parts(PARTS)
    for k, v in claims.items():
        print("ok  " if v else "FAIL", k)
    print("rows", len(acc), "| columns in both", len(common), "| arm only", only_arm, "| frozen only", len(only_frozen))
    print("arm vs frozen:", out["arm_against_the_frozen_table"]["cells_that_differ"], "of", out["arm_against_the_frozen_table"]["cells_compared"], dict(cell_diff.most_common(12)))
    print("scene:", out["scene"]["cells_that_differ"], "| shadow:", dict(one), "| routing:", dict(routed))
    print("exercise:", {k: v for k, v in out["what_the_rows_exercise"].items() if k != "reasons_of_x13c"})
    print("python vs accelerated:", out["python_against_accelerated"]["cells_that_differ"], "of", out["python_against_accelerated"]["cells_compared"], dict(back_diff.most_common(12)))
    print("harness:", harness if isinstance(harness, str) else harness["cells"])
    print("seconds:", out["seconds_per_row_of_the_arm"])
    print(f"{STEM}.json sha256", sha(txt.encode("utf-8")))
    return 0 if out["all_claims_hold"] else 1


if __name__ == "__main__":
    sys.exit(main())
