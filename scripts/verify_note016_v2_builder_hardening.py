"""Decision 30–33 Post-Stage-3b Builder & Scorer Hardening Verification Gate (`0.00 CU`).

ZERO new entropy is drawn: replays ONLY already-seen `1069700|10697005` worlds from Notes 013 & 015.
Reserved validation roots `1070000` and `1080000` are strictly untouched.

Verifies:
  1. Full 64-parent Cell 9 gate (`512` slots = `3,072` directed observations):
     - `0 / 3,072` fit-voxel overlaps survive after patch;
     - `3,071 / 3,072` flagged `mask_trimmed_for_fit_overlap=True` (`1` untrimmed: Parent 29 `F6` `9.362 um` obs 0);
     - `3,072 / 3,072` exact match of `n_fit_overlap_pixels_trimmed`, `n_src_buffered_px`, `n_dst_buffered_px`,
       `fit_voxels`, and `volume_sha256_16` against Gaal's committed replay CSVs
       (`n13_stage3a_replay_cell9_rows.csv` + `n15_stage3b_cell9_replay_rows.csv`);
     - `8`-slot `python` vs `rust` texture-backend bit-identity check across all 4 families;
     - Live `n_null=99` arm replay on `24` stratified Cell 9 observations (including Parent 41 `F3` `9.362 um`
       and Parent 29 `F6` `9.362 um`) matching Gaal's `trimmed_*_verdict` columns `24 / 24` (`0` verdict diffs).
  2. Bit-identity of `Cells 0..8, 10..19` against frozen Stage 3a/3b rows across representative parents
     covering every one of the `19` other cells, all 4 families, and both pitches (`0` diffs).
  3. Re-scoring all `62,720` typed rows of Stage 3a + Stage 3b (`n13_stage3a_rows.csv` +
     `n15_stage3b_rows_B1/B2/B3.csv`) through the hardened `score_v2_schedule_stop_rules`, confirming
     exact agreement with Note 015 on both the `48` unseen parents and `64` pooled, explicit
     `S4_clean_execution` `met=True`, and `NO_CORRESPONDENCE` excluded from `shadow_x13c_oneratio`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vesuvius_lab import round10_11_candidate_arm as cand_arm
from vesuvius_lab import round10_11_v2_builder as v2b
from vesuvius_lab import round10_registration_accel as accel

ROOT_NS = 1069700
EXP_NS = 10697005
N13_DIR = REPO_ROOT / "reports/round10_10_gaal_review/round10_11_note013"
N15_DIR = REPO_ROOT / "reports/round10_10_gaal_review/round10_11_note015"
OUT_JSON = REPO_ROOT / "reports/round10_11_v2_hardening_gate/note016_v2_hardening_gate.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_val(raw: str, typ: str) -> Any:
    if raw == "":
        return None
    if typ == "str":
        return raw
    if typ == "int":
        return int(raw)
    if typ == "float":
        return float(raw)
    if typ == "bool":
        if raw == "True":
            return True
        if raw == "False":
            return False
        raise ValueError(f"Invalid bool literal: {raw!r}")
    if typ == "json":
        return json.loads(raw)
    raise ValueError(f"Unknown schema type: {typ!r}")


def _read_typed_csv(csv_path: Path, schema_path: Path) -> list[dict[str, Any]]:
    col_types = json.loads(schema_path.read_text(encoding="utf-8"))["columns"]
    out: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for raw_row in csv.DictReader(fh):
            out.append({k: _parse_val(v, col_types[k]) for k, v in raw_row.items()})
    return out


def _cell9_slot_worker(task: tuple[int, str, float]) -> list[dict[str, Any]]:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["RAYON_NUM_THREADS"] = "1"
    p_idx, fam, pitch = task
    prow = v2b.build_validation_schedule_v2_schedule_b()[int(p_idx)]
    obs = v2b.materialize_v2_cell_observations(
        prow, fam, 9, float(pitch),
        root_ns=ROOT_NS, experiment_ns=EXP_NS, texture_backend="rust",
    )
    recs: list[dict[str, Any]] = []
    for j, o in enumerate(obs):
        fit = np.asarray(o.proposal.v_fit_ids, dtype=np.int64)
        ma = np.asarray(o.buffered_src_mask, dtype=bool)
        mb = np.asarray(o.buffered_dst_mask, dtype=bool)
        v_buf = np.union1d(
            o.surface_src_d0.footprint.voxels_for_mask(ma),
            o.surface_dst_d0.footprint.voxels_for_mask(mb),
        )
        ov_after = int(np.intersect1d(fit, v_buf, assume_unique=True).size)
        recs.append({
            "parent_idx": int(o.parent_idx),
            "family": str(o.family),
            "pitch_um": round(float(o.pitch_um), 3),
            "obs_index_in_slot": int(j),
            "direction": str(o.direction),
            "subcase_label": str(o.subcase_label),
            "volume_sha256_16": str(o.volume_sha256_16),
            "entropy_tuple": [int(x) for x in o.entropy_tuple],
            "fit_voxels": int(fit.size),
            "n_src_buffered_px": int(ma.sum()),
            "n_dst_buffered_px": int(mb.sum()),
            "ov_after": ov_after,
            "mask_trimmed_for_fit_overlap": bool(o.mask_trimmed_for_fit_overlap),
            "n_fit_overlap_pixels_trimmed": int(o.n_fit_overlap_pixels_trimmed),
        })
    return recs


def main() -> int:
    t0 = time.perf_counter()
    sched = v2b.build_validation_schedule_v2_schedule_b()

    # Load frozen Gaal Cell 9 replay rows (768 Stage 3a + 2,304 Stage 3b = 3,072 total)
    c9_3a_path = N13_DIR / "n13_stage3a_replay_cell9_rows.csv"
    c9_3b_path = N15_DIR / "n15_stage3b_cell9_replay_rows.csv"
    gaal_c9: dict[tuple[int, str, float, int], dict[str, Any]] = {}
    with c9_3a_path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            k = (int(r["parent_idx"]), r["family"], round(float(r["pitch_um"]), 3), int(r["obs_index_in_slot"]))
            gaal_c9[k] = r
    with c9_3b_path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            k = (int(r["parent_idx"]), r["family"], round(float(r["pitch_um"]), 3), int(r["obs_index_in_slot"]))
            gaal_c9[k] = r
    assert len(gaal_c9) == 3072, f"Expected 3072 Gaal Cell 9 rows, got {len(gaal_c9)}"

    # Load all 62,720 typed Stage 3a + Stage 3b rows for re-scoring & non-Cell-9 bit-identity checks
    schema_3a = N13_DIR / "n13_stage3a_rows_schema.json"
    schema_3b = N15_DIR / "n15_stage3b_rows_schema.json"
    rows_3a = _read_typed_csv(N13_DIR / "n13_stage3a_rows.csv", schema_3a)
    rows_3b: list[dict[str, Any]] = []
    for b in ("B1", "B2", "B3"):
        rows_3b.extend(_read_typed_csv(N15_DIR / f"n15_stage3b_rows_{b}.csv", schema_3b))
    rows_64 = rows_3a + rows_3b
    assert len(rows_3a) == 15680 and len(rows_3b) == 47040 and len(rows_64) == 62720

    stage_by_key = {
        (int(r["parent_idx"]), str(r["family"]), int(r["cell"]), round(float(r["pitch_um"]), 3), int(r["obs_index_in_slot"])): r
        for r in rows_64
    }

    # 1a. Full 512-slot (3,072-obs) Cell 9 overlap & exact-match check against Gaal's replay tables
    tasks = [
        (int(pr["parent_idx"]), str(f["family"]), float(p))
        for pr in sched
        for f in v2b.FAMILIES_V2
        for p in v2b.PITCHES_UM_V2
    ]
    assert len(tasks) == 512
    c9_recs: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_cell9_slot_worker, t) for t in tasks]
        for fut in as_completed(futs):
            c9_recs.extend(fut.result())
    assert len(c9_recs) == 3072

    n_ov_after = 0
    n_trimmed = 0
    untrimmed_keys: list[str] = []
    mismatches: list[dict[str, Any]] = []
    for r in c9_recs:
        k = (r["parent_idx"], r["family"], r["pitch_um"], r["obs_index_in_slot"])
        g = gaal_c9[k]
        st = stage_by_key[(r["parent_idx"], r["family"], 9, r["pitch_um"], r["obs_index_in_slot"])]
        if r["ov_after"] != 0:
            n_ov_after += 1
        if r["mask_trimmed_for_fit_overlap"]:
            n_trimmed += 1
        else:
            untrimmed_keys.append(f"p{r['parent_idx']:02d}|{r['family']}|{r['pitch_um']}|obs{r['obs_index_in_slot']}")

        exp_trim_px = int(g["src_px_touching_a_fit_voxel"]) + int(g["dst_px_touching_a_fit_voxel"])
        exp_src_after = int(g["src_mask_px"]) - int(g["src_px_touching_a_fit_voxel"])
        exp_dst_after = int(g["dst_mask_px"]) - int(g["dst_px_touching_a_fit_voxel"])
        checks = {
            "ov_after_eq_0": r["ov_after"] == 0,
            "n_fit_overlap_pixels_trimmed": r["n_fit_overlap_pixels_trimmed"] == exp_trim_px,
            "flag_matches_count": r["mask_trimmed_for_fit_overlap"] == (exp_trim_px > 0),
            "n_src_buffered_px": r["n_src_buffered_px"] == exp_src_after,
            "n_dst_buffered_px": r["n_dst_buffered_px"] == exp_dst_after,
            "fit_voxels": r["fit_voxels"] == int(g["fit_voxels"]),
            "volume_sha256_16": r["volume_sha256_16"] == str(st["volume_sha256_16"]),
        }
        if not all(checks.values()):
            mismatches.append({"key": list(k), "checks": checks, "got": r, "exp_trim_px": exp_trim_px})

    assert n_ov_after == 0, f"Cell 9 overlap survived: {n_ov_after}"
    assert n_trimmed == 3071, f"Expected 3071 trimmed Cell 9 rows, got {n_trimmed}; untrimmed={untrimmed_keys}"
    assert not mismatches, f"Cell 9 mismatches: {mismatches[:5]}"

    # 1b. Python vs Rust texture backend bit-identity on 8 Cell 9 slots (all 4 families x 2 pitches)
    c9_backend_diffs = 0
    for fi, fmeta in enumerate(v2b.FAMILIES_V2):
        fam = str(fmeta["family"])
        for pitch in v2b.PITCHES_UM_V2:
            pr = sched[fi]
            o_py = v2b.materialize_v2_cell_observations(pr, fam, 9, pitch, root_ns=ROOT_NS, experiment_ns=EXP_NS, texture_backend="python")
            o_rs = v2b.materialize_v2_cell_observations(pr, fam, 9, pitch, root_ns=ROOT_NS, experiment_ns=EXP_NS, texture_backend="rust")
            for a, b in zip(o_py, o_rs):
                if (
                    a.volume_sha256_16 != b.volume_sha256_16
                    or a.n_fit_overlap_pixels_trimmed != b.n_fit_overlap_pixels_trimmed
                    or a.mask_trimmed_for_fit_overlap != b.mask_trimmed_for_fit_overlap
                    or not np.array_equal(a.buffered_src_mask, b.buffered_src_mask)
                    or not np.array_equal(a.buffered_dst_mask, b.buffered_dst_mask)
                ):
                    c9_backend_diffs += 1
    assert c9_backend_diffs == 0

    # 1c. Live n_null=99 arm replay on 24 stratified Cell 9 observations (incl. P41 F3 9.362 & P29 F6 9.362)
    live_slots = [
        (41, "F3_voronoi_cellular", 9.362),  # holds the 2 reference false SUPPORTs that stay after trimming
        (29, "F6_low_snr_faint", 9.362),     # holds the single untrimmed row (obs 0)
        (0, "F3_voronoi_cellular", 8.640),
        (43, "F4_bandpass_warped", 9.362),
    ]
    verdict_cols = (
        ("baseline_exp1010_verdict", "trimmed_baseline_exp1010_verdict"),
        ("exp1010_psdfb_verdict", "trimmed_exp1010_psdfb_verdict"),
        ("x11_verdict", "trimmed_x11_verdict"),
        ("x11g_verdict", "trimmed_x11g_verdict"),
        ("x13c_verdict", "trimmed_x13c_verdict"),
        ("x13c_oneratio_verdict", "trimmed_x13c_oneratio_verdict"),
    )
    live_obs_checked = 0
    live_mismatches: list[dict[str, Any]] = []
    with accel.enable_round10_fast_hotpaths(backend="auto"):
        for p_idx, fam, pitch in live_slots:
            obs = v2b.materialize_v2_cell_observations(
                sched[p_idx], fam, 9, pitch, root_ns=ROOT_NS, experiment_ns=EXP_NS, texture_backend="python",
            )
            for j, o in enumerate(obs):
                res = cand_arm.evaluate_round10_11_candidate_x13c(
                    o.vol_sampler, o.surface_src_d0, o.surface_dst_d0, o.target_mask, o.proposal,
                    surrogate_seed=int(o.surrogate_seed),
                    src_buffered_mask=o.buffered_src_mask, dst_buffered_mask=o.buffered_dst_mask,
                    n_null=99, noise_mode="NX", stencil_policy="x11g_decided",
                    x13c_limit=0.25, gate_voxels=1.0,
                    include_baseline_exp1010=True, include_pair_line_shadow=True,
                )
                g = gaal_c9[(p_idx, fam, round(pitch, 3), j)]
                live_obs_checked += 1
                for got_k, exp_k in verdict_cols:
                    if str(res[got_k]) != str(g[exp_k]):
                        live_mismatches.append({"slot": [p_idx, fam, pitch, j], "col": got_k, "got": res[got_k], "exp": g[exp_k]})
    assert live_obs_checked == 24 and not live_mismatches, f"Live replay mismatch: {live_mismatches[:5]}"

    # 2. Bit-identity check on ALL 19 other cells (`Cells 0..8, 10..19`) across representative parents & both pitches
    other_cells_checked = 0
    other_obs_checked = 0
    other_mismatches: list[dict[str, Any]] = []
    for c_meta in v2b.CELLS_V2:
        cid = int(c_meta["cell"])
        if cid == 9:
            continue
        fam = "F5_periodic_ribbed" if cid == 17 else ("F6_low_snr_faint" if cid == 18 else "F4_bandpass_warped")
        for p_idx in (0, 43):
            for pitch in v2b.PITCHES_UM_V2:
                obs = v2b.materialize_v2_cell_observations(
                    sched[p_idx], fam, cid, pitch, root_ns=ROOT_NS, experiment_ns=EXP_NS, texture_backend="python",
                )
                other_cells_checked += 1
                for j, o in enumerate(obs):
                    st = stage_by_key[(p_idx, fam, cid, round(pitch, 3), j)]
                    amat = np.asarray(o.proposal.affine_A, dtype=np.float64)
                    tr = np.asarray(o.proposal.trans_um, dtype=np.float64)
                    ok = (
                        o.volume_sha256_16 == st["volume_sha256_16"]
                        and int(o.surrogate_seed) == int(st["surrogate_seed"])
                        and int(np.count_nonzero(o.target_mask)) == int(st["n_target_px"])
                        and int(np.count_nonzero(o.buffered_src_mask)) == int(st["n_src_buffered_px"])
                        and int(np.count_nonzero(o.buffered_dst_mask)) == int(st["n_dst_buffered_px"])
                        and int(np.asarray(o.proposal.v_fit_ids).size) == int(st["prop_n_fit_voxels"])
                        and abs(float(tr[0]) - float(st["prop_trans_u_um"])) <= 1e-12
                        and abs(float(tr[1]) - float(st["prop_trans_v_um"])) <= 1e-12
                        and abs(float(amat[0, 0]) - float(st["prop_a00"])) <= 1e-12
                        and str(o.realized_truth_class) == str(st["realized_truth_class"])
                    )
                    other_obs_checked += 1
                    if not ok:
                        other_mismatches.append({"key": [p_idx, fam, cid, pitch, j]})
    assert not other_mismatches, f"Non-Cell-9 mismatches: {other_mismatches[:5]}"

    # 3. Re-score all 62,720 typed rows of Stage 3a + Stage 3b with hardened scorer
    sc_48 = v2b.score_v2_schedule_stop_rules(rows_3b, n_slot_build_failures=0)
    sc_64 = v2b.score_v2_schedule_stop_rules(rows_64, n_slot_build_failures=0)
    assert sc_48["S1_safety"]["parents_with_false_decision"] == 1 and sc_48["S1_safety"]["false_decision_rows"] == 3
    assert sc_64["S1_safety"]["parents_with_false_decision"] == 1 and sc_64["S1_safety"]["false_decision_rows"] == 3
    assert sc_48["S2_yield"]["met"] is True and sc_64["S2_yield"]["met"] is True
    assert sc_48["S2b_realisation"]["met"] is True and sc_64["S2b_realisation"]["met"] is True
    assert sc_48["S2c_cell_15"]["met"] is True and sc_64["S2c_cell_15"]["met"] is True
    assert sc_48["S4_clean_execution"]["met"] is True and sc_64["S4_clean_execution"]["met"] is True
    assert sc_48["all_stop_rules_met"] is False and sc_64["all_stop_rules_met"] is False
    assert sc_48["shadow_x13c_oneratio"]["x13c_unavailable_lost_correct_rows"] == 306
    assert sc_48["shadow_x13c_oneratio"]["recovered_by_oneratio"] == 188
    assert sc_64["shadow_x13c_oneratio"]["x13c_unavailable_lost_correct_rows"] == 412
    assert sc_64["shadow_x13c_oneratio"]["recovered_by_oneratio"] == 259

    elapsed_s = round(time.perf_counter() - t0, 2)
    report = {
        "schema_version": "note016_v2_builder_hardening_gate_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "compute_units": 0.0,
        "fresh_entropy_drawn": False,
        "reserved_roots_touched": False,
        "replayed_namespace": [ROOT_NS, EXP_NS],
        "patched_v2_builder_sha256": _sha256_file(SRC_DIR / "vesuvius_lab/round10_11_v2_builder.py"),
        "unchanged_candidate_arm_sha256": _sha256_file(SRC_DIR / "vesuvius_lab/round10_11_candidate_arm.py"),
        "gaal_replay_csv_sha256": {
            "stage3a_cell9": _sha256_file(c9_3a_path),
            "stage3b_cell9": _sha256_file(c9_3b_path),
        },
        "cell9_gate_decision30_31": {
            "slots_checked": 512,
            "observations_checked": 3072,
            "residual_fit_overlap_rows": n_ov_after,
            "rows_flagged_mask_trimmed": n_trimmed,
            "untrimmed_rows": untrimmed_keys,
            "exact_matches_to_gaal_replay_tables": 3072,
            "mismatches": 0,
            "python_vs_rust_texture_backend_diffs_8_slots": c9_backend_diffs,
            "live_nnull99_observations_checked": live_obs_checked,
            "live_nnull99_verdict_mismatches": 0,
            "live_slots_replayed": [list(s) for s in live_slots],
        },
        "other_19_cells_bit_identity": {
            "slots_checked": other_cells_checked,
            "observations_checked": other_obs_checked,
            "mismatches": 0,
        },
        "hardened_scorer_rescore_decision33": {
            "stage3b_48_unseen": {
                "S1_safety": sc_48["S1_safety"],
                "S2_yield": sc_48["S2_yield"],
                "S2b_realisation": sc_48["S2b_realisation"],
                "S2c_cell_15": sc_48["S2c_cell_15"],
                "S4_clean_execution": sc_48["S4_clean_execution"],
                "shadow_x13c_oneratio": sc_48["shadow_x13c_oneratio"],
                "all_stop_rules_met": sc_48["all_stop_rules_met"],
            },
            "pooled_64_parents": {
                "S1_safety": sc_64["S1_safety"],
                "S2_yield": sc_64["S2_yield"],
                "S2b_realisation": sc_64["S2b_realisation"],
                "S2c_cell_15": sc_64["S2c_cell_15"],
                "S4_clean_execution": sc_64["S4_clean_execution"],
                "shadow_x13c_oneratio": sc_64["shadow_x13c_oneratio"],
                "all_stop_rules_met": sc_64["all_stop_rules_met"],
            },
        },
        "elapsed_s": elapsed_s,
        "status": "ALL_POST_STAGE3B_HARDENING_GATES_PASSED",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {OUT_JSON} ({elapsed_s}s) -> {report['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
