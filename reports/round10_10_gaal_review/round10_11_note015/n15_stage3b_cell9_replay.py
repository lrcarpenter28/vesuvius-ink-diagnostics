"""Note 015, after Stage 3b: cell 9 of the stage's own worlds once more, with the fit-touching pixels taken out (`0.00 CU`).

NO NEW ENTROPY.  Every world built here was built by Stage 3b (rehearsal root 1069700, namespace 10697005, the 48
parents of the frozen design) and its verdicts are in the stage's row tables.  Nothing here is a bar of the stage and
nothing here changes its reading.  The script refuses to run before the stage's unit record exists, and it builds
nothing but cell 9 of the stage's own parents.

Why.  The builder audit of Note 013 found that the displaced proposals of cell 9 are evaluated on buffered masks that
hold voxels the proposal was fitted on, and section 6.11 of that note showed on the 768 cell 9 observations of Stage 3a
that taking the touching pixels out changes no verdict of any layer.  Note 014, Decision 30, ruled that the builder is
fixed after Stage 3b, and set a verification gate for the patched builder: no fit-voxel overlap and no verdict change
of `x13c` on all 3,072 cell 9 observations of the 64 parents.  This replay does on the 2,304 observations of the 48
parents of Stage 3b what section 6.11 did on the 768 of Stage 3a, with the same worker: every observation is evaluated
twice with the stage's arm arguments, with the masks as built and with the pixels whose footprint touches a fit voxel
taken out of both masks (the builder's own last-resort repair).  It gives the patched builder a table to be compared
with, row by row.  It is an extra: the work order of Note 014 does not ask for it.

The worker is the one of `n13_stage3a_replay.py` (frozen, committed with Note 013), called unchanged.  Only its guard
is replaced, in the worker process, by the guard below: a unit of Stage 3b, after the stage is complete.

EXPECTATIONS, written while Stage 3b ran and before any row of it was read (the probability I give each is in the
result file beside its outcome):
  a. the as-built pass reproduces the stage's 2,304 rows of cell 9: the same worlds and the same value in every column
     the arm returns; 0 cells differ.  0.97: the two earlier replays reproduced the stage exactly;
  b. fit voxels lie under the masks of every one of the 2,304 observations, in the destination mask only, and taking
     the touching pixels out removes them all (Stage 3a: 768 of 768).  0.95: it follows from how the cell is built;
  c. no verdict of x11, x11g, x13c or the one-ratio shadow changes with the trimmed masks (on Stage 3a they abstained
     on all 768 rows as built).  0.90.  This is the one that bears on the gate of Decision 30;
  d. no verdict of the reference arm or of the baseline changes either: every false SUPPORT they sign on cell 9 as
     built stays, and no new one appears (Stage 3a: 2 of the reference, both stayed).  0.45, no better than a coin:
     none changed in 768 rows, but a count of zero in 768 still allows a rate that gives one or more in three times as
     many rows about half the time, and on Stage 3a an abstention gave another reason on 5 rows, so rows near an edge
     exist.  A miss of (d) would be a description of the two unguarded layers, not a failure of the gate.

    python -B -W error::RuntimeWarning n15_stage3b_cell9_replay.py --part selftest             # two seen slots of Stage 3a; while Stage 3b runs
    python -B -W error::RuntimeWarning n15_stage3b_cell9_replay.py --part run --workers 7      # after Stage 3b; resumable, slot by slot
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
N13 = REVIEW / "round10_11_note013"
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", N13, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import n13_stage3a as S  # noqa: E402  (the frozen driver of Stage 3a)
import n15_stage3b as B  # noqa: E402

STEM = "n15_stage3b_cell9_replay"
ROWS_PLANNED = 2304
LATER = ("x11_verdict", "x11g_verdict", "x13c_verdict", "x13c_oneratio_verdict")
EARLIER = ("baseline_exp1010_verdict", "exp1010_psdfb_verdict")


def stage_is_complete() -> None:
    for name in (f"{B.STEM}_units.json", f"{B.STEM}_rows_schema.json", *(B.rows_path(lab).name for lab in B.BLOCKS)):
        if not (HERE / name).exists():
            raise RuntimeError("this replay runs only after Stage 3b is complete; " + name + " is absent")


def is_stage3b_unit(parent: int, family: str, pitch: float) -> bool:
    return int(parent) in B.stage3b_parents() and family in S.FAMILIES and any(abs(float(pitch) - p) < 1e-9 for p in S.PITCHES)


def assert_seen(parent: int, family: str, pitch: float) -> None:
    """The guard of this replay: a unit of Stage 3b, after the stage is complete.  Nothing else is built here."""
    stage_is_complete()
    if not is_stage3b_unit(parent, family, pitch):
        raise RuntimeError("not a unit of Stage 3b: nothing else is built here")


def worker(task: tuple) -> dict[str, Any]:
    import n13_stage3a_replay as RP  # the frozen replay of Note 013: its worker is used unchanged

    assert task[0] == "cell9" and RP.CELL == 9
    RP.assert_seen = assert_seen  # in this process only; nothing is written anywhere
    return RP.worker(task)


def key_of(task: tuple) -> str:
    kind, parent, family, pitch = task
    return f"{kind}_p{int(parent):02d}_{family.split('_')[0]}_{str(pitch).replace('.', 'p')}"


def compare(c9: list[dict[str, Any]], stage_rows: list[dict[str, Any]], planned: int, block_of: Any) -> dict[str, Any]:
    """The as-built pass against the stage's rows, and the trimmed pass against the as-built pass.  `c9` is what the frozen worker returned."""
    import n13_stage3a_replay as RP

    cols = list(stage_rows[0].keys())
    arm_cols = [c for c in cols if c not in RP.DRIVER_KEYS and c != "arm_pitch_um"]
    by_key = {(r["parent_idx"], r["family"], r["pitch_um"], r["obs_index_in_slot"]): r for r in stage_rows if r["cell"] == RP.CELL}
    rep = {"rows": len(c9), "identity_cells_compared": 0, "identity_cells_that_differ": 0, "arm_cells_compared": 0, "arm_cells_that_differ": 0, "columns_that_differ": Counter(), "first_differences": [], "raised": 0}
    trim = {"rows": len(c9), "rows_with_an_overlap": 0, "rows_with_an_overlap_left_after_trimming": 0, "rows_with_a_touching_px_in_the_source_mask": 0, "rows_with_a_touching_px_in_the_destination_mask": 0,
            "rows_with_a_touching_px_in_the_target": 0, "raised_with_trimmed_masks": 0, "rows_with_any_differing_cell": 0, "rows_with_a_differing_verdict_or_reason": 0, "cells_compared": 0, "cells_that_differ": 0,
            "columns_that_differ": Counter(), "verdict_changes": Counter(), "rows_with_a_changed_verdict": []}
    ov, share, px_d, px_share = [], [], [], []
    out_rows = []
    verdict_cols = [c for c in arm_cols if c.endswith("_verdict") or c.endswith("_reason")]
    for r in c9:
        st = by_key[(r["parent_idx"], r["family"], r["pitch_um"], r["obs_index_in_slot"])]
        assert r["cell"] == RP.CELL == st["cell"] and r["resolved_backend"] == st["resolved_backend"] == "rust"
        for c in RP.IDENTITY:
            rep["identity_cells_compared"] += 1
            if not RP.same(r[c], st[c]):
                rep["identity_cells_that_differ"] += 1
                rep["columns_that_differ"][c] += 1
        ab, tm = r["as_built"], r["trimmed"]
        if ab["evaluation_raised"] is not None or not RP.same(ab["evaluation_raised"], st.get("evaluation_raised")):
            rep["raised"] += 1
        assert ab["arm_pitch_um"] is None or abs(float(ab["arm_pitch_um"]) - float(r["pitch_um"])) < 1e-9
        for c in arm_cols:
            rep["arm_cells_compared"] += 1
            if not RP.same(ab["result"].get(c), st[c]):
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
        diff_cols = [c for c in arm_cols if not RP.same(ab["result"].get(c), tm["result"].get(c))]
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
            trim["rows_with_a_changed_verdict"].append({"parent_idx": r["parent_idx"], "block": block_of(r["parent_idx"]), "family": r["family"], "pitch_um": r["pitch_um"], "obs": r["obs_index_in_slot"], "direction": r["direction"],
                                                        "subcase_label": r["subcase_label"], "noise_model": r["noise_model"], "realized_truth_class": r["realized_truth_class"], "voxels_in_both": g["voxels_in_both"],
                                                        "what": {c: [ab["result"].get(c), tm["result"].get(c)] for c in vd}})
        out_rows.append({"parent_idx": r["parent_idx"], "block": block_of(r["parent_idx"]), "family": r["family"], "pitch_um": r["pitch_um"], "obs_index_in_slot": r["obs_index_in_slot"], "direction": r["direction"],
                         "subcase_label": r["subcase_label"], "noise_model": r["noise_model"], "lattice_position": r["lattice_position"], "realized_truth_class": r["realized_truth_class"], "obs_digest": r["obs_digest"],
                         "entropy_tuple": r["entropy_tuple"], **g, **{f"as_built_{c}": ab["result"].get(c) for c in S.LAYERS}, **{f"trimmed_{c}": tm["result"].get(c) for c in S.LAYERS},
                         "arm_cells_that_differ_with_trimming": len(diff_cols), "verdict_or_reason_cells_that_differ_with_trimming": len(vd)})
    for d in (rep, trim):
        d["columns_that_differ"] = dict(sorted(d["columns_that_differ"].items(), key=lambda kv: -kv[1])[:40])
    trim["verdict_changes"] = dict(trim["verdict_changes"])
    q = lambda v: [round(float(x), 4) for x in np.quantile(np.asarray(v, dtype=np.float64), [0.0, 0.25, 0.5, 0.75, 1.0])]  # noqa: E731
    trim["voxels_in_both_min_q1_median_q3_max"] = q(ov)
    trim["share_of_the_voxels_under_the_masks_min_q1_median_q3_max"] = q(share)
    trim["destination_px_touching_min_q1_median_q3_max"] = q(px_d)
    trim["share_of_the_destination_mask_px_min_q1_median_q3_max"] = q(px_share)
    signed = {c: {"as_built": dict(Counter(r[f"as_built_{c}"] for r in out_rows)), "trimmed": dict(Counter(r[f"trimmed_{c}"] for r in out_rows)),
                  "false_as_built": sum(1 for r in out_rows if S.is_false(r[f"as_built_{c}"], r["realized_truth_class"])), "false_trimmed": sum(1 for r in out_rows if S.is_false(r[f"trimmed_{c}"], r["realized_truth_class"])),
                  "rows_where_the_verdict_changes": sum(1 for r in out_rows if r[f"as_built_{c}"] != r[f"trimmed_{c}"])} for c in S.LAYERS}
    claims = [
        {"claim": "a. the as-built pass reproduces the stage's rows of cell 9: the same worlds (digests, seeds, masks) and the same value in every column the arm returns",
         "ok": bool(rep["rows"] == planned and rep["identity_cells_that_differ"] == 0 and rep["arm_cells_that_differ"] == 0 and rep["raised"] == 0), "rows": rep["rows"],
         "cells_compared": rep["identity_cells_compared"] + rep["arm_cells_compared"], "cells_that_differ": rep["identity_cells_that_differ"] + rep["arm_cells_that_differ"], "probability_given_before_the_run": 0.97},
        {"claim": "b. fit voxels lie under the masks of every observation of cell 9, in the destination mask only, and taking the touching pixels out removes them all",
         "ok": bool(trim["rows_with_an_overlap"] == planned and trim["rows_with_an_overlap_left_after_trimming"] == 0 and trim["rows_with_a_touching_px_in_the_source_mask"] == 0
                    and trim["rows_with_a_touching_px_in_the_destination_mask"] == planned),
         "rows_with_an_overlap": trim["rows_with_an_overlap"], "in_the_source_mask": trim["rows_with_a_touching_px_in_the_source_mask"], "in_the_destination_mask": trim["rows_with_a_touching_px_in_the_destination_mask"],
         "left_after_trimming": trim["rows_with_an_overlap_left_after_trimming"], "probability_given_before_the_run": 0.95},
        {"claim": "c. no verdict of x11, x11g, x13c or the one-ratio shadow changes with the trimmed masks", "ok": bool(all(signed[c]["rows_where_the_verdict_changes"] == 0 for c in LATER) and trim["raised_with_trimmed_masks"] == 0),
         "rows_where_one_changes": sum(1 for r in out_rows if any(r[f"as_built_{c}"] != r[f"trimmed_{c}"] for c in LATER)), "probability_given_before_the_run": 0.9},
        {"claim": "d. no verdict of the reference arm or of the baseline changes with the trimmed masks: every false SUPPORT they sign as built stays, and no new one appears",
         "ok": bool(all(signed[c]["rows_where_the_verdict_changes"] == 0 for c in EARLIER)), "rows_where_one_changes": sum(1 for r in out_rows if any(r[f"as_built_{c}"] != r[f"trimmed_{c}"] for c in EARLIER)),
         "false_as_built": {c: signed[c]["false_as_built"] for c in EARLIER}, "false_with_trimmed_masks": {c: signed[c]["false_trimmed"] for c in EARLIER}, "probability_given_before_the_run": 0.45},
    ]
    return {"claims": claims, "verdicts_by_layer": signed, "reproducibility_cell_9_as_built": rep, "cell_9_trimmed_against_as_built": trim, "arm_columns_compared": len(arm_cols), "out_rows": out_rows}


def write_rows(out_rows: list[dict[str, Any]], path: Path, schema_file: Path) -> None:
    """One table with Unix line endings (the frozen `write_table` writes its schema with the platform's)."""
    cols: list[str] = []
    for r in out_rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    schema = {c: S._tag([r.get(c) for r in out_rows]) for c in cols}
    schema_file.write_text(json.dumps({"what": "the type of every column of the row table; an empty field is None", "columns": schema}, indent=1) + "\n", encoding="utf-8", newline="\n")
    B._write_one(out_rows, cols, schema, path)
    assert len(S.read_table(path, schema_file)) == len(out_rows)


SELFTEST_SLOTS = ((41, S.F3, 9.362), (0, S.F6, 8.640))  # seen slots of Stage 3a; the first holds the two false SUPPORTs of the reference that Note 013 reports


def part_selftest() -> int:
    """Two seen cell 9 slots of Stage 3a through the frozen worker and through `compare`, against the committed rows and the committed replay of Note 013."""
    import gaal_probe_common as G
    import n13_stage3a_replay as RP

    G.assert_governed_runtime()
    stage_rows = S.read_table(N13 / "n13_stage3a_rows.csv", N13 / "n13_stage3a_rows_schema.json")
    c9 = [r for p, fam, pitch in SELFTEST_SLOTS for r in RP.worker(("cell9", p, fam, pitch))["rows"]]  # the frozen worker with its own guard: these are units of Stage 3a
    res = compare(c9, stage_rows, planned=len(c9), block_of=lambda p: "A")
    committed = {(r["parent_idx"], r["family"], r["pitch_um"], r["obs_index_in_slot"]): r for r in S.read_table(N13 / "n13_stage3a_replay_cell9_rows.csv", N13 / "n13_stage3a_replay_cell9_rows_schema.json")}
    keys = [k for k in res["out_rows"][0] if k in next(iter(committed.values()))]
    same_as_committed = all(RP.same(r[k], committed[(r["parent_idx"], r["family"], r["pitch_um"], r["obs_index_in_slot"])][k]) for r in res["out_rows"] for k in keys)
    tmp_csv, tmp_schema = HERE / f"{STEM}_selftest_rows.csv", HERE / f"{STEM}_selftest_rows_schema.json"
    write_rows(res["out_rows"], tmp_csv, tmp_schema)
    lf = b"\r" not in tmp_csv.read_bytes() and b"\r" not in tmp_schema.read_bytes()
    back = S.read_table(tmp_csv, tmp_schema)
    reads_back = len(back) == len(res["out_rows"]) and all(RP.same(a.get(k), b[k]) or (isinstance(a.get(k), (list, dict)) and json.dumps(a[k], sort_keys=True) == json.dumps(b[k], sort_keys=True)) for a, b in zip(res["out_rows"], back) for k in a)
    tmp_csv.unlink()
    tmp_schema.unlink()
    claims = [
        {"claim": "two seen cell 9 slots of Stage 3a, built again by the frozen worker, reproduce the committed rows of Stage 3a in every identity cell and every column the arm returns", "ok": bool(res["claims"][0]["ok"]),
         "rows": len(c9), "cells_compared": res["claims"][0]["cells_compared"], "cells_that_differ": res["claims"][0]["cells_that_differ"]},
        {"claim": "the comparison gives those rows what the committed replay of Note 013 gives them: the overlap counts and every as-built and trimmed verdict, in every column the two tables share",
         "ok": bool(same_as_committed), "columns_shared": len(keys)},
        {"claim": "the two false SUPPORTs of the reference arm that Note 013 reports on parent 41 are there as built and stay with the trimmed masks; the four later layers abstain",
         "ok": bool(res["verdicts_by_layer"]["exp1010_psdfb_verdict"]["false_as_built"] == 2 == res["verdicts_by_layer"]["exp1010_psdfb_verdict"]["false_trimmed"] and all(res["verdicts_by_layer"][c]["as_built"] == {"ABSTAIN": len(c9)} for c in LATER)
                    and res["claims"][2]["ok"] and res["claims"][3]["ok"])},
        {"claim": "the row table is written with Unix line endings and reads back as written", "ok": bool(lf and reads_back)},
        {"claim": "the guard of this replay knows a unit of Stage 3b from a parent of Stage 3a, a family outside the design and another pitch, and it refuses every unit while Stage 3b is not complete",
         "ok": bool(is_stage3b_unit(1, S.F3, 8.640) and is_stage3b_unit(60, S.F5, 9.362) and not is_stage3b_unit(0, S.F3, 8.640) and not is_stage3b_unit(63, S.F6, 9.362) and not is_stage3b_unit(1, "F9_made_up", 8.640)
                    and not is_stage3b_unit(1, S.F3, 8.0) and sum(is_stage3b_unit(p, f, q) for p in range(64) for f in S.FAMILIES for q in S.PITCHES) == 384
                    and (_refused((1, S.F3, 8.640)) or (HERE / f"{B.STEM}_units.json").exists()) and _refused((0, S.F3, 8.640))),
         "refused_now_because_the_stage_is_not_complete": bool(_refused((1, S.F3, 8.640)))},
    ]
    doc = {"what": "Note 015: self-test of the cell 9 replay on two seen slots of Stage 3a. No row of Stage 3b was read; no new entropy.", "written_utc": S.utc(), "script_sha256": S.file_sha(HERE / f"{STEM}.py"),
           "frozen_replay_of_note_013_sha256": S.file_sha(N13 / "n13_stage3a_replay.py"), "slots": [list(t) for t in SELFTEST_SLOTS], "seeds": {"root": S.ROOT, "namespace": S.NS_STAGE3A, "new_entropy": False},
           "the_stage_at_this_moment": {"units_finished": len(list((HERE / f"{B.STEM}_parts").glob("*.json"))) if (HERE / f"{B.STEM}_parts").exists() else None, "the_unit_record_exists": (HERE / f"{B.STEM}_units.json").exists()},
           "claims": claims, "all_claims_hold": bool(all(c["ok"] for c in claims))}
    (HERE / f"{STEM}_selftest.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    for c in claims:
        print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:230], "|", {k: v for k, v in c.items() if k not in ("claim", "ok")})
    return 0 if doc["all_claims_hold"] else 1


def _refused(t: tuple) -> bool:
    try:
        assert_seen(*t)
    except RuntimeError:
        return True
    return False


def part_run(workers: int) -> int:
    import gaal12_pool as P
    import gaal_probe_common as G

    G.assert_governed_runtime()
    stage_is_complete()
    ud = json.loads((HERE / f"{B.STEM}_units.json").read_text(encoding="utf-8"))
    fz = json.loads(B.freeze_path().read_text(encoding="utf-8"))
    st = json.loads((HERE / f"{STEM}_selftest.json").read_text(encoding="utf-8"))
    assert st["all_claims_hold"] and st["script_sha256"] == S.file_sha(HERE / f"{STEM}.py") and st["written_utc"] < ud["last_unit_finished_utc"], "the self-test must have passed, with this file as it is, before the stage ended"
    assert fz["module_sha256"] == S.module_digests(), "a module or the accelerator binary changed since the design freeze"
    assert all(S.file_sha(B.rows_path(lab)) == ud["rows_sha256"][lab] for lab in B.BLOCKS), "the row files are not the ones the unit record names"
    replay_sha = S.file_sha(N13 / "n13_stage3a_replay.py")
    committed = json.loads((N13 / "n13_stage3a_replay.json").read_text(encoding="utf-8"))
    assert committed["script_sha256"] == replay_sha == st["frozen_replay_of_note_013_sha256"], "the replay script of Note 013 is not the file its committed result names"
    stage_rows = [r for r in B.read_rows() if r["cell"] == 9]
    assert len(stage_rows) == ROWS_PLANNED

    tasks = [("cell9", p, fam, pitch) for p in B.stage3b_parents() for fam in S.FAMILIES for pitch in S.PITCHES]
    assert len(tasks) == 384
    parts = HERE / f"{STEM}_parts"
    stamp = {"what": STEM, "script": S.file_sha(HERE / f"{STEM}.py"), "frozen_replay": replay_sha, "modules": S.module_digests(), "stage_rows_sha256": ud["rows_sha256"], "arm": S.ARM}
    results, failed, ledger = P.run_units(worker, tasks, workers=workers, parts_dir=parts, key_fn=key_of, stamp=stamp, label="slot")
    if failed or len(results) != len(tasks):
        print(f"NOT COMPLETE: {len(results)} of {len(tasks)} slots on disk; {len(failed)} failed in this invocation. Run the same command again to resume.")
        for f in failed[:5]:
            print("   ", f)
        return 2
    c9 = [r for t in tasks for r in results[key_of(t)]["rows"]]
    res = compare(c9, stage_rows, planned=ROWS_PLANNED, block_of=B.block_of)
    out_rows = res.pop("out_rows")
    write_rows(out_rows, HERE / f"{STEM}_rows.csv", HERE / f"{STEM}_rows_schema.json")
    c3a = committed["cell_9_trimmed_against_as_built"]
    doc = {"what": "Note 015, after Stage 3b: cell 9 of the stage's own worlds evaluated again as built and with the fit-touching pixels taken out. No new entropy; no bar of the stage; an extra the work order does not ask for.",
           **B.provenance(), "script": f"{STEM}.py", "script_sha256": S.file_sha(HERE / f"{STEM}.py"), "selftest_sha256": S.file_sha(HERE / f"{STEM}_selftest.json"), "selftest_written_utc": st["written_utc"],
           "frozen_replay_of_note_013": "n13_stage3a_replay.py", "frozen_replay_of_note_013_sha256": replay_sha, "stage_rows_sha256": ud["rows_sha256"], "arm": S.ARM, "backend": S.BACKEND,
           "seeds": {"root": S.ROOT, "namespace": S.NS_STAGE3A, "new_entropy": False}, "ledger": ledger, "stage_last_unit_finished_utc": ud["last_unit_finished_utc"], **res, "all_expectations_met": bool(all(c["ok"] for c in res["claims"])),
           "sum_of_slot_seconds": round(float(sum(r_["seconds_unit"] for r_ in results.values())), 1), "rows_sha256": S.file_sha(HERE / f"{STEM}_rows.csv"), "rows_schema_sha256": S.file_sha(HERE / f"{STEM}_rows_schema.json"),
           "beside_stage_3a": {"file": "n13_stage3a_replay.json", "rows": c3a["rows"], "rows_with_an_overlap": c3a["rows_with_an_overlap"], "rows_with_any_differing_cell": c3a["rows_with_any_differing_cell"],
                               "rows_with_a_differing_verdict_or_reason": c3a["rows_with_a_differing_verdict_or_reason"], "verdict_changes": c3a["verdict_changes"]}}
    (HERE / f"{STEM}.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    P.remove_parts(parts)
    for c in res["claims"]:
        print(("ok   " if c["ok"] else "MISS ") + c["claim"][:230], "|", {k: v for k, v in c.items() if k not in ("claim", "ok")})
    print("verdicts by layer (false as built, false trimmed, rows changed):", json.dumps({c: (v["false_as_built"], v["false_trimmed"], v["rows_where_the_verdict_changes"]) for c, v in res["verdicts_by_layer"].items()}))
    print("written", f"{STEM}.json", "| sha256", S.file_sha(HERE / f"{STEM}.json"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("selftest", "run"))
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    assert 1 <= a.workers <= 7
    return part_selftest() if a.part == "selftest" else part_run(a.workers)


if __name__ == "__main__":
    raise SystemExit(main())
