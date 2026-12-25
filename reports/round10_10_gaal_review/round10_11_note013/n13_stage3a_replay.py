"""Note 013, after Stage 3a: a replay of worlds the stage has already built (`0.00 CU`, local CPU).

WRITTEN AFTER THE STAGE WAS READ.  NO NEW ENTROPY.  Every world built here was built by Stage 3a (rehearsal root
1069700, namespace 10697005, the 16 parents of the frozen fraction) and its verdicts are in `n13_stage3a_rows.csv`.
Nothing here is a bar of the stage and nothing here changes its reading.  The script refuses to run before the stage's
row table exists, and it builds nothing outside the stage's own units.

Two questions.

  1. CELL 9.  The builder audit found that the displaced proposals of cell 9 are evaluated on buffered masks that hold
     voxels the proposal was fitted on.  On the one seen world, taking those pixels out moved no verdict (6
     observations).  The stage built cell 9 in 128 slots, 768 observations, and the reference arm (`exp1010` under NX
     with the fallback) signed two false SUPPORTs there (parent 41, cellular family, 9.362 um, both directions).  This
     script builds the 128 slots again and evaluates every observation twice with the stage's arm arguments: with the
     masks as built, and with the pixels whose footprint touches a fit voxel taken out of both masks (the builder's
     own last-resort repair in `_fit_ring_proposal_exact_pitch`).  It reports the overlap and every cell of the
     result that differs between the two.

  2. REPRODUCIBILITY.  The as-built pass must reproduce the stage's 768 rows of cell 9 in every column of the row
     table (the seconds apart).  Two whole units of the stage are also run again through the frozen driver's own
     worker and compared with the stage table row by row and column by column: parent 0, cellular family, 9.362 um
     (white noise, on the lattice) and parent 63, faint family, 8.640 um (correlated noise, half way).

EXPECTATIONS, written before this script ran:
  a. the as-built pass and the two whole units reproduce the stage table exactly: 0 cells differ;
  b. fit voxels lie under the masks of every one of the 768 observations, in the destination mask only, and taking the
     touching pixels out removes them all (on the audit worlds: 384 of 384);
  c. no verdict of x11, x11g, x13c or the one-ratio shadow changes with the trimmed masks (they abstain on all 768
     rows as built);
  d. the two false SUPPORTs of the reference arm stay.  They look like the known static-common failure (the two charts
     do correlate at zero shift and the proposal lies 12.5 um from it), not a product of the overlap.  I hold this at
     about five in six.

    python -B -W error::RuntimeWarning n13_stage3a_replay.py --workers 7     # resumable, unit by unit
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import n13_stage3a as S  # noqa: E402  (the frozen driver: its constants, its worker and its table reader; not changed)

STEM = "n13_stage3a_replay"
CELL = 9
WHOLE_UNITS = ((0, S.F3, 9.362), (63, S.F6, 8.640))
# what the driver writes itself; every other column of the row table is returned by the arm
DRIVER_KEYS = ("root", "namespace", "parent_idx", "family", "cell", "stratum", "pitch_um", "lattice_position", "fold_sign", "local_rotation_sign", "local_shear_sign", "noise_model", "faint_corner", "geometry",
               "sample_pitch_b_factor", "fold_z_amp_um", "direction", "obs_index_in_slot", "subcase_label", "intended_class", "realized_truth_class", "true_median_error_um", "is_true_proposal", "slope_um_per_vx",
               "tilt_direction", "common_variance_share", "entropy_tuple", "surrogate_seed", "volume_sha256_16", "obs_digest", "prop_trans_u_um", "prop_trans_v_um", "prop_a00", "prop_a01", "prop_a10", "prop_a11",
               "prop_n_fit_voxels", "n_target_px", "n_src_buffered_px", "n_dst_buffered_px", "seconds_build_slot", "evaluation_raised", "seconds_evaluation", "resolved_backend")
SECONDS = ("seconds_build_slot", "seconds_evaluation")
IDENTITY = ("entropy_tuple", "surrogate_seed", "volume_sha256_16", "obs_digest", "direction", "subcase_label", "realized_truth_class", "prop_n_fit_voxels", "n_target_px", "n_src_buffered_px", "n_dst_buffered_px")


def stage_is_complete() -> None:
    for name in ("n13_stage3a_rows.csv", "n13_stage3a_units.json", "n13_stage3a_summary.json"):
        if not (HERE / name).exists():
            raise RuntimeError("this replay runs only after Stage 3a is complete and read; " + name + " is absent")


def assert_seen(parent: int, family: str, pitch: float) -> None:
    stage_is_complete()
    if int(parent) not in S.fraction_parents() or family not in S.FAMILIES or not any(abs(float(pitch) - p) < 1e-9 for p in S.PITCHES):
        raise RuntimeError("not a unit of Stage 3a: nothing else is built here")


def touched(surface: Any, fit: np.ndarray) -> np.ndarray:
    """Pixels of a chart whose trilinear footprint holds a fit voxel with positive weight (the builder's own test)."""
    fp = surface.footprint
    return np.any(np.isin(fp.voxel_ids, fit) & (fp.voxel_ids >= 0) & (fp.weights > 0), axis=-1)


def worker(task: tuple) -> dict[str, Any]:
    kind, parent, family, pitch = task
    assert_seen(parent, family, pitch)
    if kind == "whole":
        fz = json.loads(S.freeze_path().read_text(encoding="utf-8"))
        res = S.unit((S.ROOT, S.NS_STAGE3A, int(parent), family, float(pitch), None, None, fz["design_digest"]))
        return {"kind": kind, **res}
    import gaal_probe_common as G
    from vesuvius_lab import round10_11_candidate_arm as CA
    from vesuvius_lab import round10_11_v2_builder as v2b
    from vesuvius_lab import round10_registration_accel as accel

    G.assert_governed_runtime()
    prow = v2b.build_validation_schedule_v2_schedule_b()[int(parent)]
    t_unit = time.perf_counter()
    obs = v2b.materialize_v2_cell_observations(prow, family, CELL, float(pitch), root_ns=S.ROOT, experiment_ns=S.NS_STAGE3A, texture_backend=S.TEXTURE_BACKEND)  # outside the accelerator block, as in the stage
    sec_build = time.perf_counter() - t_unit
    rows = []
    with accel.enable_round10_fast_hotpaths(backend=S.BACKEND) as resolved:
        for j, o in enumerate(obs):
            tup = [int(x) for x in o.entropy_tuple]
            assert tup[0] == S.ROOT and tup[1] == S.NS_STAGE3A and tup[2] == int(parent) and not (set(tup) & set(S.RESERVED))
            src, dst = o.surface_src_d0, o.surface_dst_d0
            fit = np.asarray(o.proposal.v_fit_ids, dtype=np.int64)
            ma, mb = np.asarray(o.buffered_src_mask, dtype=bool), np.asarray(o.buffered_dst_mask, dtype=bool)
            ts, td = touched(src, fit), touched(dst, fit)
            ma2, mb2 = ma & ~ts, mb & ~td
            v1 = np.union1d(src.footprint.voxels_for_mask(ma), dst.footprint.voxels_for_mask(mb))
            v2 = np.union1d(src.footprint.voxels_for_mask(ma2), dst.footprint.voxels_for_mask(mb2))
            geo = {"fit_voxels": int(fit.size), "voxels_under_the_masks": int(v1.size), "voxels_in_both": int(np.intersect1d(fit, v1).size), "voxels_in_both_after_trimming": int(np.intersect1d(fit, v2).size),
                   "src_mask_px": int(ma.sum()), "src_px_touching_a_fit_voxel": int((ma & ts).sum()), "dst_mask_px": int(mb.sum()), "dst_px_touching_a_fit_voxel": int((mb & td).sum()),
                   "target_px_touching_a_fit_voxel": int((np.asarray(o.target_mask, dtype=bool) & ts).sum())}
            amat = np.asarray(o.proposal.affine_A, dtype=np.float64)
            tr = np.asarray(o.proposal.trans_um, dtype=np.float64)
            ident = {"parent_idx": int(o.parent_idx), "family": str(o.family), "cell": int(o.cell), "pitch_um": float(o.pitch_um), "obs_index_in_slot": int(j), "direction": str(o.direction), "subcase_label": str(o.subcase_label),
                     "noise_model": str(o.noise_model), "lattice_position": str(o.lattice_position), "realized_truth_class": str(o.realized_truth_class), "entropy_tuple": tup, "surrogate_seed": int(o.surrogate_seed),
                     "volume_sha256_16": str(o.volume_sha256_16), "obs_digest": S._obs_digest(o), "prop_trans_u_um": float(tr[0]), "prop_trans_v_um": float(tr[1]), "prop_a00": float(amat[0, 0]), "prop_a01": float(amat[0, 1]),
                     "prop_a10": float(amat[1, 0]), "prop_a11": float(amat[1, 1]), "prop_n_fit_voxels": int(fit.size), "n_target_px": int(np.count_nonzero(o.target_mask)), "n_src_buffered_px": int(ma.sum()),
                     "n_dst_buffered_px": int(mb.sum()), "resolved_backend": str(resolved)}
            passes: dict[str, Any] = {}
            for name, (xa, xb) in (("as_built", (o.buffered_src_mask, o.buffered_dst_mask)), ("trimmed", (ma2, mb2))):
                t1 = time.perf_counter()
                try:
                    r = CA.evaluate_round10_11_candidate_x13c(o.vol_sampler, src, dst, o.target_mask, o.proposal, surrogate_seed=int(o.surrogate_seed), src_buffered_mask=xa, dst_buffered_mask=xb, **S.ARM)
                    raised = None
                except Exception as exc:  # noqa: BLE001  (recorded and reported; never hidden)
                    r, raised = {}, f"{type(exc).__name__}: {str(exc)[:500]}"
                arm_pitch = r.pop("pitch_um", None)
                passes[name] = {"result": r, "evaluation_raised": raised, "arm_pitch_um": arm_pitch, "seconds": round(time.perf_counter() - t1, 3)}
            rows.append({**ident, "geometry_of_the_overlap": geo, **passes})
    return {"kind": kind, "rows": rows, "seconds_build": round(sec_build, 2), "seconds_unit": round(time.perf_counter() - t_unit, 2)}


def key_of(task: tuple) -> str:
    kind, parent, family, pitch = task
    return f"{kind}_p{int(parent):02d}_{family.split('_')[0]}_{str(pitch).replace('.', 'p')}"


def same(x: Any, y: Any) -> bool:
    if x is None or y is None:
        return x is None and y is None
    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
        return True
    if isinstance(x, (list, dict)) or isinstance(y, (list, dict)):
        return json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)
    if isinstance(x, bool) or isinstance(y, bool):
        return isinstance(x, bool) and isinstance(y, bool) and x == y
    return x == y


def main() -> int:
    import gaal12_pool as P

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    stage_is_complete()
    stage_rows = S.read_table(HERE / "n13_stage3a_rows.csv", HERE / "n13_stage3a_rows_schema.json")
    cols = list(stage_rows[0].keys())
    arm_cols = [c for c in cols if c not in DRIVER_KEYS and c != "arm_pitch_um"]
    by_key = {(r["parent_idx"], r["family"], r["pitch_um"], r["cell"], r["obs_index_in_slot"]): r for r in stage_rows}
    assert len(by_key) == len(stage_rows)

    tasks = [("cell9", p, fam, pitch) for p in S.fraction_parents() for fam in S.FAMILIES for pitch in S.PITCHES] + [("whole", p, fam, pitch) for p, fam, pitch in WHOLE_UNITS]
    parts = HERE / f"{STEM}_parts"
    stamp = {"what": STEM, "script": S.file_sha(HERE / f"{STEM}.py"), "modules": S.module_digests(), "stage_rows_sha256": S.file_sha(HERE / "n13_stage3a_rows.csv"), "arm": S.ARM}
    results, failed, ledger = P.run_units(worker, tasks, workers=a.workers, parts_dir=parts, key_fn=key_of, stamp=stamp, label="unit")
    if failed or len(results) != len(tasks):
        print(f"NOT COMPLETE: {len(results)} of {len(tasks)} units on disk; {len(failed)} failed in this invocation. Run the same command again to resume.")
        for f in failed[:5]:
            print("   ", f)
        return 2

    # ---- 2. reproducibility: the two whole units against the stage table
    whole = {"units": [], "rows": 0, "cells_compared": 0, "cells_that_differ": 0, "columns_that_differ": Counter(), "first_differences": []}
    for p, fam, pitch in WHOLE_UNITS:
        res = results[key_of(("whole", p, fam, pitch))]
        n_diff_unit = 0
        for r in res["rows"]:
            st = by_key[(r["parent_idx"], r["family"], r["pitch_um"], r["cell"], r["obs_index_in_slot"])]
            for c in cols:
                if c in SECONDS:
                    continue
                whole["cells_compared"] += 1
                if not same(r.get(c), st[c]):
                    whole["cells_that_differ"] += 1
                    n_diff_unit += 1
                    whole["columns_that_differ"][c] += 1
                    if len(whole["first_differences"]) < 20:
                        whole["first_differences"].append({"unit": key_of(("whole", p, fam, pitch)), "cell": r["cell"], "obs": r["obs_index_in_slot"], "column": c, "replay": r.get(c), "stage": st[c]})
        whole["rows"] += len(res["rows"])
        whole["units"].append({"parent_idx": p, "family": fam, "pitch_um": pitch, "rows": len(res["rows"]), "build_failures": len(res["failures"]), "cells_that_differ": n_diff_unit, "resolved_backend": res["resolved_backend"],
                               "seconds_unit": res["seconds_unit"]})
    whole["columns_that_differ"] = dict(whole["columns_that_differ"])
    planned_whole = sum(1 for r in stage_rows if (r["parent_idx"], r["family"], r["pitch_um"]) in {(p, fam, pitch) for p, fam, pitch in WHOLE_UNITS})

    # ---- 1. cell 9: the as-built pass against the stage table, and the trimmed pass against the as-built pass
    c9 = []
    for p in S.fraction_parents():
        for fam in S.FAMILIES:
            for pitch in S.PITCHES:
                c9.extend(results[key_of(("cell9", p, fam, pitch))]["rows"])
    rep = {"rows": len(c9), "identity_cells_compared": 0, "identity_cells_that_differ": 0, "arm_cells_compared": 0, "arm_cells_that_differ": 0, "columns_that_differ": Counter(), "first_differences": [], "raised": 0}
    trim = {"rows": len(c9), "rows_with_an_overlap": 0, "rows_with_an_overlap_left_after_trimming": 0, "rows_with_a_touching_px_in_the_source_mask": 0, "rows_with_a_touching_px_in_the_destination_mask": 0,
            "rows_with_a_touching_px_in_the_target": 0, "raised_with_trimmed_masks": 0, "rows_with_any_differing_cell": 0, "rows_with_a_differing_verdict_or_reason": 0, "cells_compared": 0, "cells_that_differ": 0,
            "columns_that_differ": Counter(), "verdict_changes": Counter(), "rows_with_a_changed_verdict": []}
    ov, share, px_d, px_share = [], [], [], []
    out_rows = []
    verdict_cols = [c for c in arm_cols if c.endswith("_verdict") or c.endswith("_reason")]
    for r in c9:
        st = by_key[(r["parent_idx"], r["family"], r["pitch_um"], r["cell"], r["obs_index_in_slot"])]
        for c in IDENTITY:
            rep["identity_cells_compared"] += 1
            if not same(r[c], st[c]):
                rep["identity_cells_that_differ"] += 1
                rep["columns_that_differ"][c] += 1
        ab, tm = r["as_built"], r["trimmed"]
        if ab["evaluation_raised"] is not None or not same(ab["evaluation_raised"], st["evaluation_raised"]):
            rep["raised"] += 1
        assert ab["arm_pitch_um"] is None or abs(float(ab["arm_pitch_um"]) - float(r["pitch_um"])) < 1e-9
        for c in arm_cols:
            rep["arm_cells_compared"] += 1
            if not same(ab["result"].get(c), st[c]):
                rep["arm_cells_that_differ"] += 1
                rep["columns_that_differ"][c] += 1
                if len(rep["first_differences"]) < 20:
                    rep["first_differences"].append({"parent_idx": r["parent_idx"], "family": r["family"], "pitch_um": r["pitch_um"], "obs": r["obs_index_in_slot"], "column": c, "replay": ab["result"].get(c), "stage": st[c]})
        g = r["geometry_of_the_overlap"]
        trim["rows_with_an_overlap"] += int(g["voxels_in_both"] > 0)
        trim["rows_with_an_overlap_left_after_trimming"] += int(g["voxels_in_both_after_trimming"] > 0)
        trim["rows_with_a_touching_px_in_the_source_mask"] += int(g["src_px_touching_a_fit_voxel"] > 0)
        trim["rows_with_a_touching_px_in_the_destination_mask"] += int(g["dst_px_touching_a_fit_voxel"] > 0)
        trim["rows_with_a_touching_px_in_the_target"] += int(g["target_px_touching_a_fit_voxel"] > 0)
        ov.append(g["voxels_in_both"])
        share.append(g["voxels_in_both"] / max(g["voxels_under_the_masks"], 1))
        px_d.append(g["dst_px_touching_a_fit_voxel"])
        px_share.append(g["dst_px_touching_a_fit_voxel"] / max(g["dst_mask_px"], 1))
        if tm["evaluation_raised"] is not None:
            trim["raised_with_trimmed_masks"] += 1
        diff_cols = [c for c in arm_cols if not same(ab["result"].get(c), tm["result"].get(c))]
        trim["cells_compared"] += len(arm_cols)
        trim["cells_that_differ"] += len(diff_cols)
        for c in diff_cols:
            trim["columns_that_differ"][c] += 1
        vd = [c for c in diff_cols if c in verdict_cols]
        trim["rows_with_any_differing_cell"] += int(bool(diff_cols))
        trim["rows_with_a_differing_verdict_or_reason"] += int(bool(vd))
        for c in vd:
            if c.endswith("_verdict"):
                trim["verdict_changes"][f"{c}: {ab['result'].get(c)} -> {tm['result'].get(c)}"] += 1
        if vd:
            trim["rows_with_a_changed_verdict"].append({"parent_idx": r["parent_idx"], "family": r["family"], "pitch_um": r["pitch_um"], "obs": r["obs_index_in_slot"], "direction": r["direction"], "subcase_label": r["subcase_label"],
                                                        "noise_model": r["noise_model"], "voxels_in_both": g["voxels_in_both"], "what": {c: [ab["result"].get(c), tm["result"].get(c)] for c in vd}})
        out_rows.append({"parent_idx": r["parent_idx"], "family": r["family"], "pitch_um": r["pitch_um"], "obs_index_in_slot": r["obs_index_in_slot"], "direction": r["direction"], "subcase_label": r["subcase_label"],
                         "noise_model": r["noise_model"], "lattice_position": r["lattice_position"], "obs_digest": r["obs_digest"], **g,
                         **{f"as_built_{c}": ab["result"].get(c) for c in S.LAYERS}, **{f"trimmed_{c}": tm["result"].get(c) for c in S.LAYERS}, "arm_cells_that_differ_with_trimming": len(diff_cols),
                         "verdict_or_reason_cells_that_differ_with_trimming": len(vd)})
    for d in (rep, trim):
        d["columns_that_differ"] = dict(sorted(d["columns_that_differ"].items(), key=lambda kv: -kv[1])[:40])
    trim["verdict_changes"] = dict(trim["verdict_changes"])
    q = lambda v: [round(float(x), 4) for x in np.quantile(np.asarray(v, dtype=np.float64), [0.0, 0.25, 0.5, 0.75, 1.0])]  # noqa: E731
    trim["voxels_in_both_min_q1_median_q3_max"] = q(ov)
    trim["share_of_the_voxels_under_the_masks_min_q1_median_q3_max"] = q(share)
    trim["destination_px_touching_min_q1_median_q3_max"] = q(px_d)
    trim["share_of_the_destination_mask_px_min_q1_median_q3_max"] = q(px_share)

    ref = "exp1010_psdfb_verdict"
    ref_false = [r for r in out_rows if r[f"as_built_{ref}"] == "SUPPORT"]
    ref_false_after = [r for r in out_rows if r[f"trimmed_{ref}"] == "SUPPORT"]
    later = ("x11_verdict", "x11g_verdict", "x13c_verdict", "x13c_oneratio_verdict")
    claims = [
        {"claim": "a. the as-built pass reproduces the stage's rows of cell 9: the same worlds (digests, seeds, masks) and the same value in every column the arm returns", "ok": bool(rep["rows"] == 768 and rep["identity_cells_that_differ"] == 0 and rep["arm_cells_that_differ"] == 0 and rep["raised"] == 0),
         "rows": rep["rows"], "cells_compared": rep["identity_cells_compared"] + rep["arm_cells_compared"], "cells_that_differ": rep["identity_cells_that_differ"] + rep["arm_cells_that_differ"]},
        {"claim": "a. two whole units run again through the frozen worker reproduce the stage table in every column but the seconds", "ok": bool(whole["rows"] == planned_whole and whole["cells_that_differ"] == 0 and all(u["build_failures"] == 0 for u in whole["units"])),
         "rows": whole["rows"], "cells_compared": whole["cells_compared"], "cells_that_differ": whole["cells_that_differ"]},
        {"claim": "b. fit voxels lie under the masks of every observation of cell 9, in the destination mask only, and taking the touching pixels out removes them all",
         "ok": bool(trim["rows_with_an_overlap"] == 768 and trim["rows_with_an_overlap_left_after_trimming"] == 0 and trim["rows_with_a_touching_px_in_the_source_mask"] == 0 and trim["rows_with_a_touching_px_in_the_destination_mask"] == 768),
         "rows_with_an_overlap": trim["rows_with_an_overlap"], "in_the_source_mask": trim["rows_with_a_touching_px_in_the_source_mask"], "in_the_destination_mask": trim["rows_with_a_touching_px_in_the_destination_mask"],
         "left_after_trimming": trim["rows_with_an_overlap_left_after_trimming"]},
        {"claim": "c. no verdict of x11, x11g, x13c or the one-ratio shadow changes with the trimmed masks", "ok": bool(all(r[f"as_built_{c}"] == r[f"trimmed_{c}"] for r in out_rows for c in later) and trim["raised_with_trimmed_masks"] == 0),
         "rows_where_one_changes": sum(1 for r in out_rows if any(r[f"as_built_{c}"] != r[f"trimmed_{c}"] for c in later))},
        {"claim": "d. the false SUPPORTs of the reference arm on cell 9 stay with the trimmed masks, and no new one appears", "ok": bool(len(ref_false) == 2 and [(r["parent_idx"], r["family"], r["pitch_um"], r["obs_index_in_slot"]) for r in ref_false] == [(r["parent_idx"], r["family"], r["pitch_um"], r["obs_index_in_slot"]) for r in ref_false_after]),
         "as_built": len(ref_false), "with_trimmed_masks": len(ref_false_after)},
    ]
    S.write_table(out_rows, HERE / f"{STEM}_cell9_rows.csv", HERE / f"{STEM}_cell9_rows_schema.json")
    doc = {"what": "Note 013, after Stage 3a: a replay of worlds the stage built. Written after the stage was read; no new entropy; no bar of the stage.", **S.provenance(), "script": f"{STEM}.py", "script_sha256": S.file_sha(HERE / f"{STEM}.py"),
           "stage_rows_sha256": S.file_sha(HERE / "n13_stage3a_rows.csv"), "arm": S.ARM, "backend": S.BACKEND, "seeds": {"root": S.ROOT, "namespace": S.NS_STAGE3A, "new_entropy": False}, "ledger": ledger,
           "claims": claims, "all_expectations_met": bool(all(c["ok"] for c in claims)), "reproducibility_whole_units": whole, "reproducibility_cell_9_as_built": rep, "cell_9_trimmed_against_as_built": trim,
           "arm_columns_compared": len(arm_cols), "core_seconds_total": round(float(sum(res["seconds_unit"] for res in results.values())), 1), "cell9_rows_sha256": S.file_sha(HERE / f"{STEM}_cell9_rows.csv")}
    (HERE / f"{STEM}.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8")
    P.remove_parts(parts)
    for c in claims:
        print(("ok   " if c["ok"] else "MISS ") + c["claim"][:230], "|", {k: v for k, v in c.items() if k not in ("claim", "ok")})
    print("written", f"{STEM}.json", "| sha256", S.file_sha(HERE / f"{STEM}.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
