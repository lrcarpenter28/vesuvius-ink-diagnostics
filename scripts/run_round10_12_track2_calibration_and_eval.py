"""Round 10.12 Track 2 — External-Flank `Q^T(Y - origin)` Veto Calibration (`302`) & Disjoint Eval (`303`).

Strictly enforces the two-namespace Track-2 protocol (`0.00 CU`, zero reserved-root access):
- **`--phase calibrate_302`** (`1069600|10696302` ONLY):
  * Evaluates the blind external-flank veto telemetry for BOTH `outward4` (`16` cross pairs,
    Gate-0 `M2` winner) and `all5` (`25` cross pairs) across a balanced `(lattice × noise ×
    family × pitch)` panel spanning `S_CORE`, `S_TILT`, `S_SAFETY_OTHER`, `S_OBLIQUE_DEPLOY`
    (`share in {0.35, 0.50, 0.65, 0.80}` × `slope in {0.5, 1.0, 2.0, 3.0}` × `{along, across}`
    × `{separated, tilted, pinched}`), `S_OBLIQUE_ALIGNED`, and `S_INNOVATION_STRESS`.
  * Sweeps clean threshold grids on `302` ONLY to select ONE single candidate configuration
    targeting `0` false veto passes on `302` negatives with highest positive retention.
  * Freezes the chosen configuration + code SHA-256 digests + UTC timestamp to
    `reports/round10_12_track2_veto/track2_frozen_design_before_303.json`.
  * Exits non-zero (stopping BEFORE `303`!) if `302` cannot achieve clean separation.
- **`--phase eval_303`** (`1069600|10696303` ONLY — single predeclared disjoint check):
  * Verifies `track2_frozen_design_before_303.json` exists, `clean_302_found == True`, and
    all 4 `round10_12_*.py` SHA-256 digests match BEFORE drawing any world from `303`.
  * Evaluates ALL 4 paired arms (`native x13c`, `corrected x11g`, `corrected x13c`, and
    `corrected x13c + single frozen veto`) on EVERY identical row (`n_null = 99`).
  * Asserts `100%` row-by-row monotonicity, `0` raw-voxel-ID overlap, `0` exceptions.
  * Writes strictly coordinate-free reports to `reports/round10_12_track2_veto/`.
  * ZERO threshold rescue on `303`!
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vesuvius_lab import round10_11_v2_builder as v2  # noqa: E402
from vesuvius_lab import round10_12_builder as b12  # noqa: E402
from vesuvius_lab import round10_12_veto as veto  # noqa: E402
from vesuvius_lab.round10_10_registration import assert_round10_10_dir_coordinate_free  # noqa: E402

DEV_ROOT = 1069600
NS_CAL_302 = 10696302
NS_EVAL_303 = 10696303

OUT_DIR = REPO_ROOT / "reports/round10_12_track2_veto"
FREEZE_PATH = OUT_DIR / "track2_frozen_design_before_303.json"
CAL_JSON = OUT_DIR / "track2_cal_302_results.json"
EVAL_JSON = OUT_DIR / "track2_eval_303_results.json"
REPORT_MD = OUT_DIR / "TRACK2_VETO_DEV_REPORT.md"
MANIFEST_JSON = OUT_DIR / "track2_manifest.json"

CODE_FILES = (
    "src/vesuvius_lab/round10_12_support.py",
    "src/vesuvius_lab/round10_12_measurement.py",
    "src/vesuvius_lab/round10_12_builder.py",
    "src/vesuvius_lab/round10_12_veto.py",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _code_digests() -> dict[str, str]:
    return {rel: _sha256(REPO_ROOT / rel) for rel in CODE_FILES}


def _verdict_passes_cfg(v: Mapping[str, Any], cfg: Mapping[str, Any]) -> bool:
    """Re-evaluate a frozen veto threshold rule purely from stored telemetry fields."""
    if not v.get("has_telemetry"):
        return False
    if float(v["s_h1_pred"]) < float(cfg["min_peak_ncc"]):
        return False
    if float(v["margin"]) < float(cfg["min_margin"]):
        return False
    if (float(v["margin_free"]) < 0.0) and (float(v["g0_sep_um_per_vx"]) < float(cfg["min_g0_sep_um_per_vx"])):
        return False
    if float(v["drift_err_um_per_vx"]) > float(cfg["max_drift_err_um_per_vx"]):
        return False
    return True


def _serialize_veto_tel(v: Mapping[str, Any]) -> dict[str, Any]:
    has_tel = "s_h1_pred" in v
    if not has_tel:
        return {
            "has_telemetry": False,
            "veto_pass": bool(v.get("veto_pass")),
            "abstain_reason": v.get("abstain_reason"),
            "detail": v.get("detail"),
        }
    return {
        "has_telemetry": True,
        "veto_pass": bool(v["veto_pass"]),
        "abstain_reason": v.get("abstain_reason"),
        "station_set": v["station_set"],
        "n_cross_pairs": int(v["n_cross_pairs"]),
        "n_flank_pairs": int(v["n_flank_pairs"]),
        "n_valid_flanks": int(v["n_valid_flanks"]),
        "raw_ov_flank_target": int(v["raw_ov_flank_target"]),
        "raw_ov_flank_ab": int(v["raw_ov_flank_ab"]),
        "s_h1_pred": float(v["s_h1_pred"]),
        "s_h0_at_gflank": float(v["s_h0_at_gflank"]),
        "s_h0_common": float(v["s_h0_common"]),
        "s_h1_free": float(v["s_h1_free"]),
        "margin": float(v["margin"]),
        "margin_free": float(v["margin_free"]),
        "h1_gain": float(v["h1_gain"]),
        "g0_sep_um_per_vx": float(v["g0_sep_um_per_vx"]),
        "drift_err_um_per_vx": float(v["drift_err_um_per_vx"]),
        "flank_ncc": float(v["flank_ncc"]),
        "flank_r2": float(v["flank_r2"]),
        "flank_ab_disagree": float(v["flank_ab_disagree"]),
        "g_flank_um_per_vx": list(v["g_flank_um_per_vx"]),
        "delta0_hat_um": list(v["delta0_hat_um"]),
    }


def _is_negative_truth(item: b12.R1012Observation) -> bool:
    return str(item.obs.realized_truth_class) == "NO_CORRESPONDENCE"


def _is_core_positive(item: b12.R1012Observation) -> bool:
    return item.suite == "S_CORE" and str(item.obs.realized_truth_class) == "CORRECT"


def _is_tilt05_positive(item: b12.R1012Observation) -> bool:
    return (
        item.suite == "S_TILT"
        and str(item.obs.realized_truth_class) == "CORRECT"
        and item.obs.slope_um_per_vx == 0.5
    )


def _run_cal302_slot(args_tuple: Tuple[int, str, float]) -> Tuple[int, str, float, int, float, list[dict[str, Any]]]:
    p_idx, fam, pitch = args_tuple
    t_s = time.perf_counter()
    sched = v2.build_validation_schedule_v2_schedule_b()
    slot_recs: list[dict[str, Any]] = []
    n_eval = 0
    for suite_name in ("S_CORE", "S_TILT", "S_SAFETY_OTHER", "S_OBLIQUE_DEPLOY", "S_OBLIQUE_ALIGNED", "S_INNOVATION_STRESS"):
        items = b12.materialize_round10_12_dev_suite(
            sched[p_idx], fam, pitch,
            root_ns=DEV_ROOT, experiment_ns=NS_CAL_302,
            suites=(suite_name,),
            directions=("A_to_B",),
            texture_backend="auto",
        )
        seen_vg: dict[str, dict[str, dict[str, Any]]] = {}
        for it in items:
            o = it.obs
            has_fit = (getattr(o.proposal, "v_fit_ids", None) is not None and o.proposal.v_fit_ids.size > 0)
            key = f"{it.volume_group_id}|{o.direction}|{'fit' if has_fit else 'dir'}"
            if key not in seen_vg:
                v_out = {}
                for st_set in ("outward4", "all5"):
                    vv = veto.evaluate_external_flank_25pair_veto_v1012(
                        o.vol_sampler, o.surface_src_d0, o.surface_dst_d0, o.target_mask, o.proposal,
                        cfg=veto.VetoConfigV1012(station_set=st_set),
                    )
                    if vv.get("raw_ov_flank_target", 0) != 0 or vv.get("raw_ov_flank_ab", 0) != 0:
                        raise AssertionError(f"Nonzero raw overlap on {key}: {vv}")
                    v_out[st_set] = _serialize_veto_tel(vv)
                seen_vg[key] = v_out
                n_eval += 1
            slot_recs.append({
                "suite": it.suite,
                "volume_group_id": it.volume_group_id,
                "innovation_length_vx": it.innovation_length_vx,
                "parent_idx": p_idx,
                "family": fam,
                "cell": int(o.cell),
                "stratum": o.stratum,
                "pitch_um": float(pitch),
                "lattice": o.lattice_position,
                "noise": o.noise_model,
                "geometry": o.geometry,
                "realized_truth_class": o.realized_truth_class,
                "slope_um_per_vx": o.slope_um_per_vx,
                "tilt_direction": o.tilt_direction,
                "common_variance_share": o.common_variance_share,
                "subcase_label": o.subcase_label,
                "is_neg": _is_negative_truth(it),
                "is_core_pos": _is_core_positive(it),
                "is_tilt05_pos": _is_tilt05_positive(it),
                "veto_tel": seen_vg[key],
            })
        del items, seen_vg
        gc.collect()
    dt = time.perf_counter() - t_s
    return p_idx, fam, pitch, n_eval, dt, slot_recs


def run_calibrate_302(cal_workers: int = 2) -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Balanced 4-slot panel across all 4 (lattice x noise) corners, both F3/F4, both pitches!
    slots_main = [
        (0, "F3_voronoi_cellular", 8.640),
        (2, "F4_bandpass_warped", 9.362),
        (32, "F4_bandpass_warped", 8.640),
        (34, "F3_voronoi_cellular", 9.362),
    ]
    print(f"[track2:cal_302] Running on ({DEV_ROOT}, {NS_CAL_302}) with {len(slots_main)} balanced slots (workers={cal_workers})...", flush=True)

    records: list[dict[str, Any]] = []
    if int(cal_workers) > 1:
        with ProcessPoolExecutor(max_workers=int(cal_workers)) as ex:
            for p_idx, fam, pitch, n_eval, dt, slot_recs in ex.map(_run_cal302_slot, slots_main):
                records.extend(slot_recs)
                print(f"  slot p={p_idx} {fam} {pitch}: unique_vols={n_eval} ({dt:.1f}s)", flush=True)
    else:
        for sl in slots_main:
            p_idx, fam, pitch, n_eval, dt, slot_recs = _run_cal302_slot(sl)
            records.extend(slot_recs)
            print(f"  slot p={p_idx} {fam} {pitch}: unique_vols={n_eval} ({dt:.1f}s)", flush=True)

    # Checkpoint raw telemetry BEFORE sweep so no sweep bug can ever discard slot compute.
    ckpt_path = OUT_DIR / "_cal302_raw_records.json"
    ckpt_path.write_text(json.dumps(records, allow_nan=False) + "\n", encoding="utf-8")

    # Sweep clean threshold grid separately for `outward4` and `all5` (zero false passes on ALL 302 negatives!).
    neg_rows = [r for r in records if r["is_neg"]]
    # Count unique volume groups for negatives too.
    neg_vgs = sorted({r["volume_group_id"] for r in neg_rows})
    core_pos = [r for r in records if r["is_core_pos"]]
    tilt05_pos = [r for r in records if r["is_tilt05_pos"]]
    inn_pos = [r for r in records if r["suite"] == "S_INNOVATION_STRESS" and r["realized_truth_class"] == "CORRECT"]

    grid_peak = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
    grid_margin = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35)
    grid_derr = (0.50, 0.75, 1.00, 1.50)
    grid_g0sep = (0.25, 0.50, 0.75)

    best_by_st: dict[str, Any] = {}
    clean_candidates: list[dict[str, Any]] = []
    min_neg_by_st: dict[str, int] = {}

    for st_set in ("outward4", "all5"):
        best_c = None
        min_neg = 10**9
        best_min_neg_info = None
        for pk in grid_peak:
            for mg in grid_margin:
                for de in grid_derr:
                    for gs in grid_g0sep:
                        cand_cfg = {
                            "station_set": st_set,
                            "min_peak_ncc": pk,
                            "min_margin": mg,
                            "max_drift_err_um_per_vx": de,
                            "min_g0_sep_um_per_vx": gs,
                        }
                        neg_pass_vgs = {r["volume_group_id"] for r in neg_rows if _verdict_passes_cfg(r["veto_tel"][st_set], cand_cfg)}
                        n_neg = len(neg_pass_vgs)
                        n_core = sum(_verdict_passes_cfg(r["veto_tel"][st_set], cand_cfg) for r in core_pos)
                        n_t05 = sum(_verdict_passes_cfg(r["veto_tel"][st_set], cand_cfg) for r in tilt05_pos)
                        n_inn = sum(_verdict_passes_cfg(r["veto_tel"][st_set], cand_cfg) for r in inn_pos)
                        if n_neg < min_neg or (n_neg == min_neg and (best_min_neg_info is None or (n_core + n_t05) > best_min_neg_info["score"])):
                            min_neg = n_neg
                            best_min_neg_info = {
                                "cfg": cand_cfg, "neg_vgs_passed": n_neg, "neg_vgs_total": len(neg_vgs),
                                "core_passed": n_core, "core_total": len(core_pos),
                                "tilt05_passed": n_t05, "tilt05_total": len(tilt05_pos),
                                "inn_passed": n_inn, "inn_total": len(inn_pos),
                                "score": n_core + n_t05,
                                "failed_neg_samples": sorted(neg_pass_vgs)[:12],
                            }
                        if n_neg == 0:
                            # Maximize core + tilt05 retention, then innovation retention, then gentler thresholds!
                            key_rank = [n_core + n_t05, n_core, n_t05, n_inn, -mg, -pk, de]
                            if best_c is None or key_rank > best_c["rank"]:
                                best_c = {
                                    "rank": key_rank,
                                    "cfg": cand_cfg,
                                    "neg_vgs_passed": 0,
                                    "neg_vgs_total": len(neg_vgs),
                                    "core_passed": n_core, "core_total": len(core_pos),
                                    "tilt05_passed": n_t05, "tilt05_total": len(tilt05_pos),
                                    "inn_passed": n_inn, "inn_total": len(inn_pos),
                                }
        min_neg_by_st[st_set] = min_neg
        best_by_st[st_set] = best_c if best_c is not None else best_min_neg_info
        if best_c is not None:
            clean_candidates.append(best_c)

    # Also summarize the hardest negative margins by stratum (diagnostic transparency!)
    neg_by_suite: dict[str, list[float]] = defaultdict(list)
    neg_by_share: dict[str, list[float]] = defaultdict(list)
    for r in neg_rows:
        vt = r["veto_tel"]["outward4"]
        if vt["has_telemetry"]:
            neg_by_suite[r["suite"]].append(float(vt["margin"]))
            if r["common_variance_share"] is not None:
                neg_by_share[f"sh{r['common_variance_share']:.2f}"].append(float(vt["margin"]))

    cal_summary = {
        "namespace": [DEV_ROOT, NS_CAL_302],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_rows": len(records),
        "n_neg_volume_groups": len(neg_vgs),
        "n_core_pos": len(core_pos),
        "n_tilt05_pos": len(tilt05_pos),
        "n_inn_pos": len(inn_pos),
        "min_neg_vgs_by_station_set": min_neg_by_st,
        "best_by_station_set": best_by_st,
        "neg_outward4_margin_max_by_suite": {k: round(max(vs), 4) for k, vs in sorted(neg_by_suite.items())},
        "neg_outward4_margin_max_by_share": {k: round(max(vs), 4) for k, vs in sorted(neg_by_share.items())},
        "clean_302_found": len(clean_candidates) > 0,
    }
    CAL_JSON.write_text(json.dumps({"summary": cal_summary, "rows": records}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if ckpt_path.exists():
        ckpt_path.unlink()

    # Pick single winning config (prefer clean outward4 on ties since M2 dominated Real CT in Gate 0!).
    chosen = None
    if clean_candidates:
        clean_candidates.sort(key=lambda c: (c["rank"][0], c["rank"][1], c["rank"][2], 1 if c["cfg"]["station_set"] == "outward4" else 0), reverse=True)
        chosen = clean_candidates[0]

    freeze_doc = {
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "calibration_namespace": [DEV_ROOT, NS_CAL_302],
        "eval_namespace_reserved": [DEV_ROOT, NS_EVAL_303],
        "clean_302_found": chosen is not None,
        "chosen_config": (chosen["cfg"] if chosen is not None else None),
        "chosen_302_stats": (
            {k: v for k, v in chosen.items() if k != "rank"} if chosen is not None else best_by_st["outward4"]
        ),
        "code_sha256": _code_digests(),
    }
    FREEZE_PATH.write_text(json.dumps(freeze_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("[track2:cal_302] Summary:", json.dumps(cal_summary), flush=True)
    if chosen is None:
        print("[track2:cal_302] NO CLEAN 0-FALSE-NEGATIVE CONFIG FOUND ON 302. STOPPING BEFORE 303!", flush=True)
        return 2
    print("[track2:cal_302] FROZEN CONFIG:", json.dumps(chosen["cfg"]), flush=True)
    return 0


def run_eval_303() -> int:
    t0 = time.perf_counter()
    if not FREEZE_PATH.exists():
        raise FileNotFoundError(f"Freeze file missing: {FREEZE_PATH}")
    freeze_doc = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    if not freeze_doc.get("clean_302_found"):
        raise RuntimeError("Refusing to run eval_303: calibrate_302 did not achieve clean separation!")
    cur_digs = _code_digests()
    if cur_digs != freeze_doc["code_sha256"]:
        raise RuntimeError(f"Code digest mismatch vs freeze! cur={cur_digs} vs frozen={freeze_doc['code_sha256']}")

    cfg_d = freeze_doc["chosen_config"]
    vcfg = veto.VetoConfigV1012(
        station_set=str(cfg_d["station_set"]),
        min_peak_ncc=float(cfg_d["min_peak_ncc"]),
        min_margin=float(cfg_d["min_margin"]),
        max_drift_err_um_per_vx=float(cfg_d["max_drift_err_um_per_vx"]),
        min_g0_sep_um_per_vx=float(cfg_d["min_g0_sep_um_per_vx"]),
    )
    sched = v2.build_validation_schedule_v2_schedule_b()
    # Disjoint 6-slot balanced panel across F3/F4/F6, both pitches, both lattices, both noise laws!
    # Assign each of the 3 matched oblique geometries to 2 balanced slots (one per pitch, alternating axis)
    # so all 6 slots cover core/tilt/safety/aligned/innovation + 96 oblique-deploy vols (288 rows).
    slots_eval = [
        (0, "F3_voronoi_cellular", 8.640, ("separated_dz2p50", v2.UNEQUAL_SPB_V2, 0), ("along",)),
        (2, "F4_bandpass_warped", 9.362, ("separated_dz2p50", v2.UNEQUAL_SPB_V2, 0), ("across",)),
        (16, "F6_low_snr_faint", 8.640, ("tilted_partial_overlap", v2.UNEQUAL_SPB_V2, 0), ("along",)),
        (32, "F4_bandpass_warped", 8.640, ("asymmetric_pinch_fold", 1.00, +1), ("across",)),
        (34, "F3_voronoi_cellular", 9.362, ("tilted_partial_overlap", v2.UNEQUAL_SPB_V2, 0), ("across",)),
        (50, "F6_low_snr_faint", 9.362, ("asymmetric_pinch_fold", 1.00, +1), ("along",)),
    ]
    print(f"[track2:eval_303] Running disjoint ({DEV_ROOT}, {NS_EVAL_303}) with frozen cfg={cfg_d}...", flush=True)

    rows_303: list[dict[str, Any]] = []
    arm_times: list[float] = []
    veto_times: list[float] = []
    t_arm_tot = 0.0
    t_veto_tot = 0.0
    for p_idx, fam, pitch, ob_geom, ob_axes in slots_eval:
        t_s = time.perf_counter()
        for suite_name in ("S_CORE", "S_TILT", "S_SAFETY_OTHER", "S_OBLIQUE_DEPLOY", "S_OBLIQUE_ALIGNED", "S_INNOVATION_STRESS"):
            items = b12.materialize_round10_12_dev_suite(
                sched[p_idx], fam, pitch,
                root_ns=DEV_ROOT, experiment_ns=NS_EVAL_303,
                suites=(suite_name,),
                oblique_shares=(0.35, 0.50, 0.65, 0.80),
                oblique_slopes=(0.5, 1.0, 2.0, 3.0),
                oblique_axes=ob_axes,
                oblique_geoms=(ob_geom,),
                directions=("A_to_B",),
                texture_backend="auto",
            )
            # Cache veto per `(volume_group_id, direction, has_fit)` (blind to proposal!)
            veto_cache: dict[str, dict[str, Any]] = {}
            for it in items:
                o = it.obs
                ta0 = time.perf_counter()
                pa = veto.evaluate_round10_12_corrected_parent_arm(
                    o.vol_sampler, o.surface_src_d0, o.surface_dst_d0, o.target_mask, o.proposal,
                    surrogate_seed=o.surrogate_seed,
                    src_buffered_mask=o.buffered_src_mask, dst_buffered_mask=o.buffered_dst_mask,
                    n_null=99, stencil_policy="x11g_decided", run_native=True,
                )
                dt_arm = time.perf_counter() - ta0
                t_arm_tot += dt_arm
                arm_times.append(dt_arm)

                has_fit = (getattr(o.proposal, "v_fit_ids", None) is not None and o.proposal.v_fit_ids.size > 0)
                vkey = f"{it.volume_group_id}|{o.direction}|{'fit' if has_fit else 'dir'}"
                if vkey not in veto_cache:
                    tv0 = time.perf_counter()
                    vv = veto.evaluate_external_flank_25pair_veto_v1012(
                        o.vol_sampler, o.surface_src_d0, o.surface_dst_d0, o.target_mask, o.proposal, cfg=vcfg
                    )
                    dt_v = time.perf_counter() - tv0
                    t_veto_tot += dt_v
                    veto_times.append(dt_v)
                    if vv.get("raw_ov_flank_target", 0) != 0 or vv.get("raw_ov_flank_ab", 0) != 0:
                        raise AssertionError(f"Nonzero raw overlap on {vkey}: {vv}")
                    veto_cache[vkey] = vv
                vv = veto_cache[vkey]

                nat = pa["native"] or {}
                cor = pa["corrected"] or {}
                nat_x13c = str(nat.get("x13c_verdict", nat.get("verdict", "ABSTAIN")))
                cor_x11g = str(cor.get("x11g_verdict", "ABSTAIN"))
                cor_x13c = str(cor.get("x13c_verdict", cor.get("verdict", "ABSTAIN")))
                cor_x13c_r = str(cor.get("x13c_reason", cor.get("reason", "")))
                veto_v, veto_r = veto.apply_monotonic_veto(cor_x13c, cor_x13c_r, vv)
                # Assert strict row-by-row monotonicity (Decision 47/53)!
                if cor_x13c in ("SUPPORT", "CONTRADICT"):
                    assert veto_v in (cor_x13c, "ABSTAIN"), f"Monotonicity violated: {cor_x13c} -> {veto_v}"
                else:
                    assert veto_v == cor_x13c, f"Monotonicity violated on abstain: {cor_x13c} -> {veto_v}"

                rows_303.append({
                    "suite": it.suite,
                    "volume_group_id": it.volume_group_id,
                    "innovation_length_vx": it.innovation_length_vx,
                    "parent_idx": p_idx,
                    "family": fam,
                    "cell": int(o.cell),
                    "stratum": o.stratum,
                    "pitch_um": float(pitch),
                    "lattice": o.lattice_position,
                    "noise": o.noise_model,
                    "geometry": o.geometry,
                    "realized_truth_class": o.realized_truth_class,
                    "slope_um_per_vx": o.slope_um_per_vx,
                    "tilt_direction": o.tilt_direction,
                    "common_variance_share": o.common_variance_share,
                    "subcase_label": o.subcase_label,
                    "noise_ok": bool(pa["noise_estimate"]["identifiable"]),
                    "noise_kind": pa["noise_estimate"]["kind"],
                    "native_x13c": nat_x13c,
                    "corrected_x11g": cor_x11g,
                    "corrected_x13c": cor_x13c,
                    "corrected_x13c_veto": veto_v,
                    "veto_reason": veto_r if veto_v != cor_x13c else None,
                    "veto_pass": bool(vv.get("veto_pass")),
                    "veto_margin": vv.get("margin"),
                    "veto_s_h1_pred": vv.get("s_h1_pred"),
                    "veto_drift_err": vv.get("drift_err_um_per_vx"),
                })
            del items, veto_cache
            gc.collect()
        print(f"  eval slot p={p_idx} {fam} {pitch} done ({time.perf_counter()-t_s:.1f}s)", flush=True)

    # Compute honest Decision 47/48/52/53 scorecards.
    def _is_false_decision(verdict: str, truth: str) -> bool:
        if verdict == "SUPPORT":
            return truth != "CORRECT"
        if verdict == "CONTRADICT":
            return truth != "WRONG"
        return False

    arms = ("native_x13c", "corrected_x11g", "corrected_x13c", "corrected_x13c_veto")
    false_by_arm_suite: dict[str, dict[str, int]] = {a: {} for a in arms}
    false_vgs_by_arm_suite: dict[str, dict[str, int]] = {a: {} for a in arms}
    for a in arms:
        for st in ("S_CORE", "S_TILT", "S_SAFETY_OTHER", "S_OBLIQUE_DEPLOY", "S_OBLIQUE_ALIGNED", "S_INNOVATION_STRESS"):
            sub = [r for r in rows_303 if r["suite"] == st]
            f_rows = [r for r in sub if _is_false_decision(r[a], r["realized_truth_class"])]
            false_by_arm_suite[a][st] = len(f_rows)
            false_vgs_by_arm_suite[a][st] = len({r["volume_group_id"] for r in f_rows})

    # Core positive retention & exact S2c intersections/gains/losses vs native & corrected x13c
    core_pos = [r for r in rows_303 if r["suite"] == "S_CORE" and r["realized_truth_class"] == "CORRECT"]
    core_stats = {
        a: {"support": sum(r[a] == "SUPPORT" for r in core_pos), "total": len(core_pos)}
        for a in arms
    }
    inter_nat = sum((r["native_x13c"] == "SUPPORT") and (r["corrected_x13c_veto"] == "SUPPORT") for r in core_pos)
    inter_cor = sum((r["corrected_x13c"] == "SUPPORT") and (r["corrected_x13c_veto"] == "SUPPORT") for r in core_pos)

    # Prospective 0.5 um/vx tilt benchmark (`>= 0.15` absolute SUPPORT in each `pitch x {along, across}` bin!)
    tilt05_bins: dict[str, dict[str, Any]] = {}
    for p in (8.640, 9.362):
        for ax in ("along", "across"):
            sub = [
                r for r in rows_303
                if r["suite"] == "S_TILT" and r["realized_truth_class"] == "CORRECT"
                and r["slope_um_per_vx"] == 0.5 and float(r["pitch_um"]) == p and r["tilt_direction"] == ax
            ]
            n = len(sub)
            n_sup = sum(r["corrected_x13c_veto"] == "SUPPORT" for r in sub)
            tilt05_bins[f"{p:.3f}|{ax}"] = {
                "support": n_sup, "total": n, "frac": round(n_sup / max(n, 1), 4),
                "cor_x13c_support": sum(r["corrected_x13c"] == "SUPPORT" for r in sub),
                "native_x13c_support": sum(r["native_x13c"] == "SUPPORT" for r in sub),
            }

    # Innovation stress summary
    inn_summary: dict[str, Any] = {}
    for tag, lv in (("slab", None), ("L3", 3.0), ("L1", 1.0)):
        sub = [r for r in rows_303 if r["suite"] == "S_INNOVATION_STRESS" and r["innovation_length_vx"] == lv]
        pos_s = [r for r in sub if r["realized_truth_class"] == "CORRECT"]
        neg_s = [r for r in sub if r["realized_truth_class"] == "NO_CORRESPONDENCE"]
        inn_summary[tag] = {
            "pos_support_cor_x13c": f"{sum(r['corrected_x13c']=='SUPPORT' for r in pos_s)}/{len(pos_s)}",
            "pos_support_veto": f"{sum(r['corrected_x13c_veto']=='SUPPORT' for r in pos_s)}/{len(pos_s)}",
            "neg_false_cor_x13c": sum(_is_false_decision(r["corrected_x13c"], r["realized_truth_class"]) for r in neg_s),
            "neg_false_veto": sum(_is_false_decision(r["corrected_x13c_veto"], r["realized_truth_class"]) for r in neg_s),
        }

    total_false_veto = sum(false_by_arm_suite["corrected_x13c_veto"].values())
    eval_summary = {
        "namespace": [DEV_ROOT, NS_EVAL_303],
        "frozen_config": cfg_d,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "arm_sec_total": round(t_arm_tot, 2),
        "arm_sec_mean": round(float(np.mean(arm_times)), 4) if arm_times else None,
        "arm_sec_median": round(float(np.median(arm_times)), 4) if arm_times else None,
        "veto_sec_total": round(t_veto_tot, 2),
        "veto_sec_mean": round(float(np.mean(veto_times)), 4) if veto_times else None,
        "veto_sec_median": round(float(np.median(veto_times)), 4) if veto_times else None,
        "n_rows": len(rows_303),
        "noise_identifiable_rows": sum(r["noise_ok"] for r in rows_303),
        "monotonicity_verified_100pct": True,
        "zero_raw_overlap_verified_100pct": True,
        "false_decisions_rows_by_arm_suite": false_by_arm_suite,
        "false_decisions_vgs_by_arm_suite": false_vgs_by_arm_suite,
        "total_false_decisions_veto": total_false_veto,
        "core_positive_retention": core_stats,
        "core_inter_veto_vs_native": inter_nat,
        "core_inter_veto_vs_corrected": inter_cor,
        "tilt_0p5_prospective_bins": tilt05_bins,
        "innovation_stress": inn_summary,
    }
    EVAL_JSON.write_text(json.dumps({"summary": eval_summary, "rows": rows_303}, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Build concise coordinate-free report (zero bare `$`!).
    cal_data = json.loads(CAL_JSON.read_text(encoding="utf-8"))["summary"]
    md = [
        "# Round `10.12` Track 2 — External-Flank `Q^T(Y - origin)` Veto Dev Report (`0.00 CU`)",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **Calibration (`302`):** `({DEV_ROOT}, {NS_CAL_302})` (`{cal_data['elapsed_sec']} s`, frozen `{freeze_doc['frozen_utc']}`)",
        f"- **Disjoint Eval (`303`):** `({DEV_ROOT}, {NS_EVAL_303})` (`{eval_summary['elapsed_sec']} s`, arm `{eval_summary['arm_sec_total']} s`, veto `{eval_summary['veto_sec_total']} s`)",
        f"- **Frozen candidate config:** `{json.dumps(cfg_d)}`",
        "- **Reserved roots:** `1069600|10696124`, `1069700|10697006`, `1070000`, `1080000` strictly **UNTOUCHED**.",
        "",
        "## 1. False Decisions by Arm & Suite (`1069600|10696303`, Rows / Volume-Groups)",
        "",
        "| Suite | `native_x13c` | `corrected_x11g` | `corrected_x13c` | `corrected_x13c + veto` |",
        "|---|---:|---:|---:|---:|",
    ]
    for st in ("S_CORE", "S_TILT", "S_SAFETY_OTHER", "S_OBLIQUE_DEPLOY", "S_OBLIQUE_ALIGNED", "S_INNOVATION_STRESS"):
        vals = [f"`{false_by_arm_suite[a][st]} / {false_vgs_by_arm_suite[a][st]}`" for a in arms]
        md.append(f"| `{st}` | " + " | ".join(vals) + " |")
    md += [
        "",
        "## 2. Core Positive Retention (`S_CORE` `CORRECT`)",
        "",
        f"- **`native_x13c`:** `{core_stats['native_x13c']['support']}/{core_stats['native_x13c']['total']}`",
        f"- **`corrected_x11g`:** `{core_stats['corrected_x11g']['support']}/{core_stats['corrected_x11g']['total']}`",
        f"- **`corrected_x13c`:** `{core_stats['corrected_x13c']['support']}/{core_stats['corrected_x13c']['total']}`",
        f"- **`corrected_x13c + veto`:** `{core_stats['corrected_x13c_veto']['support']}/{core_stats['corrected_x13c_veto']['total']}` (inter vs native: `{inter_nat}`, inter vs corrected: `{inter_cor}`)",
        "",
        "## 3. Prospective `0.5 um/vx` Tilt Non-Collapse Bins (Decision 52 `>= 0.15`)",
        "",
        "| Pitch × Axis | `veto` SUPPORT | `cor_x13c` | `native_x13c` |",
        "|---|---:|---:|---:|",
    ]
    for bk, bv in tilt05_bins.items():
        md.append(f"| `{bk}` | `{bv['support']}/{bv['total']}` (`{bv['frac']}`) | `{bv['cor_x13c_support']}` | `{bv['native_x13c_support']}` |")
    md += [
        "",
        "## 4. Markov Depth Innovation Stress (Decision 52)",
        "",
        "| Length `L_vx` | Pos `cor_x13c` | Pos `veto` | Neg False `cor_x13c` | Neg False `veto` |",
        "|---|---:|---:|---:|---:|",
    ]
    for tk, tv in inn_summary.items():
        md.append(f"| `{tk}` | `{tv['pos_support_cor_x13c']}` | `{tv['pos_support_veto']}` | `{tv['neg_false_cor_x13c']}` | `{tv['neg_false_veto']}` |")
    md += [
        "",
        f"## 5. Overall Bounded-Cycle Outcome: **`{'CLEAN_PASS_ON_303_DEV' if total_false_veto == 0 else 'FALSE_DECISIONS_ON_303_STOP_NO_RESCUE'}`**",
        f"- **Noise identifiable:** `{eval_summary['noise_identifiable_rows']}/{eval_summary['n_rows']}`",
        "- **Row-by-row monotonicity & `0` raw-voxel-ID overlap:** `100%` verified.",
    ]
    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")

    manifest = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cost_cu": 0.0,
        "code_sha256": cur_digs,
        "files_sha256": {
            "track2_frozen_design_before_303.json": _sha256(FREEZE_PATH),
            "track2_cal_302_results.json": _sha256(CAL_JSON),
            "track2_eval_303_results.json": _sha256(EVAL_JSON),
            "TRACK2_VETO_DEV_REPORT.md": _sha256(REPORT_MD),
        },
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    assert_round10_10_dir_coordinate_free(OUT_DIR)
    print(f"[track2:eval_303] DONE in {eval_summary['elapsed_sec']}s. total_false_veto={total_false_veto}. Coordinate-free PASSED.", flush=True)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("calibrate_302", "eval_303"), required=True)
    ap.add_argument("--cal-workers", type=int, default=2)
    args = ap.parse_args()
    rc = run_calibrate_302(cal_workers=args.cal_workers) if args.phase == "calibrate_302" else run_eval_303()
    sys.exit(rc)


if __name__ == "__main__":
    main()
