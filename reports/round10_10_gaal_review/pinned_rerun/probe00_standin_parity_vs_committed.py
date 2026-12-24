"""Probe 00 - Is the stand-in faithful?  Re-derive committed Round 10.10 rows that need NO verifier texture.

Two of the seven flat-battery materials are generated purely by repo code:
  * `correlated_3d_noise_only`  (volume = `_generate_correlated_3d_noise`, role stream `noise_2`)
  * `periodic_2d_lambda28`      (volume = analytic 28 um lattice + i.i.d. noise, role stream `noise_1`)
Role streams are independent `SeedSequence` children, so these volumes can be regenerated bit-for-bit
without ever calling the verifier's texture generator.  This probe:
  1. regenerates those volumes from the COMMITTED development entropy `[1060000, 10601, j, 0]`
     (read-only replication of already-spent development worlds - no new randomness, never `1070000`);
  2. checks each volume sha256 against the committed CSV;
  3. re-runs all six arms through the untouched estimator code and compares every committed column.

A full match certifies the stand-in's geometry / masking / peak / DOF primitives against the outputs
produced on Landon's workstation with the untouched verifier.  Textured materials are NOT covered.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

import gaal_probe_common as G

RT = G.assert_governed_runtime()
CV, PROV = G.install_world_primitives()

from vesuvius_lab.round10_5_registration import trace_buffered_target_evaluation_voxels  # noqa: E402
from vesuvius_lab.round10_6_registration import EXP_NS_TOY_COUNTEREXAMPLE, spawn_role_rngs as spawn_role_rngs_10_6  # noqa: E402
from vesuvius_lab.round10_7_registration import _generate_correlated_3d_noise  # noqa: E402
from vesuvius_lab.round10_8_registration import (  # noqa: E402
    combine_m3_with_m2_veto_v108,
    evaluate_m2_cond_null_v108,
    make_unified_dense_ray_sampler,
    reobserve_surfaces_with_unified_ray_d0,
)
from vesuvius_lab.round10_9_registration import evaluate_exp109b_repaired_geom_shadow, make_c0_always_abstain_record  # noqa: E402
from vesuvius_lab.round10_10_registration import FROZEN_N_NULL_10_10, evaluate_exp1010_physical_anchor_shadow  # noqa: E402

COMMITTED_CSV = G.REPO_ROOT / "reports/round10_10_registration/round10_10_proposal_crossed_rows.csv"
NUMERIC_COLS = (
    "error_estimate_um",
    "error_ci_low_um",
    "error_ci_high_um",
    "nonrigid_orig_ci_low_um",
    "nonrigid_orig_ci_high_um",
)
EXACT_COLS = ("verdict", "reason", "n_original_eligible", "n_final_fitted", "physical_anchor_checked", "physical_anchor_consistent", "physical_anchor_outcome")


def _fmt(v):
    return "" if v is None else str(v)


def _num_equal(a: str, b) -> tuple[bool, float]:
    if a == "" and b is None:
        return True, 0.0
    if a == "" or b is None:
        return False, float("inf")
    fa, fb = float(a), float(b)
    d = abs(fa - fb)
    return d <= 1e-6 * max(1.0, abs(fa)), d


def run(worlds: list[int], n_null: int, limit: int | None) -> dict:
    committed = {}
    with COMMITTED_CSV.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["block"] == "F1010_flat_proposal_crossed":
                committed[(r["case_id"], r["method"])] = r
    sw = G.Stopwatch()
    vol_checks, cmp_rows, n_cases = [], [], 0
    for j in worlds:
        pitch = (8.640, 9.362)[j % 2]
        nz, n_xy, mid, dz = 12, 136, 5.5, 0.85
        rng = spawn_role_rngs_10_6(EXP_NS_TOY_COUNTEREXAMPLE, source_id=j, cell_id=0)
        e = rng["noise_1"].normal(0.0, 0.45, size=(nz, n_xy, n_xy))
        ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
        dv = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)
        dv_uv = np.array([dv[1], dv[0]], dtype=np.float64)
        e_corr = _generate_correlated_3d_noise((nz, n_xy, n_xy), sigma_vx=1.6, std=0.55, rng=rng["noise_2"])
        yy_p, xx_p = np.meshgrid(np.arange(n_xy) * pitch, np.arange(n_xy) * pitch, indexing="ij")
        per28 = np.sin(2.0 * math.pi * xx_p / 28.0) + np.sin(2.0 * math.pi * yy_p / 28.0)
        per28 = per28 / max(float(np.std(per28)), 1e-6)
        materials = [
            ("correlated_3d_noise_only", e_corr),
            ("periodic_2d_lambda28", np.broadcast_to(per28, (nz, n_xy, n_xy)) + e),
        ]
        offsets = [("off_0", np.zeros(2)), ("off_+1pitch_x", np.array([pitch, 0.0])), ("off_-1pitch_x", np.array([-pitch, 0.0]))]
        for mag in (12.5, 18.0, 23.0, 25.0, 27.0, 34.0):
            offsets.append((f"off_+{mag:g}", mag * dv_uv))
            offsets.append((f"off_-{mag:g}", -mag * dv_uv))
        sd = int(rng["surrogate_seed_int"])
        for mat_name, vol in materials:
            v_sha = hashlib.sha256(np.asarray(vol).tobytes()).hexdigest()
            ref_sha = committed[(f"R1010_w{j:02d}_{mat_name}_off_0_A_to_B", "c0_always_abstain")]["volume_sha256"]
            vol_checks.append({"world": j, "material": mat_name, "volume_sha256_match": bool(v_sha == ref_sha)})
            for off_lbl, prop_uv_ab in offsets:
                for d_lbl in ("A_to_B", "B_to_A"):
                    if limit is not None and n_cases >= limit:
                        continue
                    rev = d_lbl == "B_to_A"
                    vy_d = np.asarray(vol)[::-1].copy() if rev else np.asarray(vol)
                    p_uv = (-prop_uv_ab) if rev else prop_uv_ab
                    prop_d = CV.ProposalFit(d_lbl, np.eye(2), p_uv.astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
                    sa = CV._build_surface_grid("A", vy_d, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
                    sb = CV._build_surface_grid("B", vy_d, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
                    tgt = CV._make_target_mask(sa.uv_coords_um, "disk", 95.0)
                    _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop_d)
                    vs = make_unified_dense_ray_sampler(vy_d, vy_d, pitch_um=pitch)
                    sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
                    cid = f"R1010_w{j:02d}_{mat_name}_{off_lbl}_{d_lbl}"
                    r_c0 = make_c0_always_abstain_record(int(np.count_nonzero(tgt)))
                    r_109b = evaluate_exp109b_repaired_geom_shadow(vs, sa0, sb0, tgt, prop_d, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
                    r_m2 = evaluate_m2_cond_null_v108(vs, sa0, sb0, tgt, prop_d, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
                    r_109b_v, _ = combine_m3_with_m2_veto_v108(r_109b, r_m2, case_id=cid)
                    r_109b_v["method"] = "exp109b_with_m2_veto"
                    r_1010 = evaluate_exp1010_physical_anchor_shadow(vs, sa0, sb0, tgt, prop_d, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
                    r_1010_v, _ = combine_m3_with_m2_veto_v108(r_1010, r_m2, case_id=cid)
                    r_1010_v["method"] = "exp1010_with_m2_veto"
                    n_cases += 1
                    for arm in (r_c0, r_109b, r_m2, r_109b_v, r_1010, r_1010_v):
                        ref = committed[(cid, arm["method"])]
                        pa = arm.get("physical_anchor_audit") or {}
                        mine = {
                            "verdict": arm["verdict"],
                            "reason": arm["reason"],
                            "n_original_eligible": arm.get("n_original_eligible", 0),
                            "n_final_fitted": arm.get("n_final_fitted", 0),
                            "physical_anchor_checked": pa.get("checked"),
                            "physical_anchor_consistent": pa.get("consistent"),
                            "physical_anchor_outcome": pa.get("outcome"),
                        }
                        exact_bad = [c for c in EXACT_COLS if _fmt(mine[c]) != ref[c]]
                        num_bad, max_d = [], 0.0
                        for c in NUMERIC_COLS:
                            ok, d = _num_equal(ref[c], arm.get(c))
                            if not ok:
                                num_bad.append(c)
                            if math.isfinite(d):
                                max_d = max(max_d, d)
                        cmp_rows.append({
                            "case_id": cid,
                            "method": arm["method"],
                            "exact_columns_mismatched": exact_bad,
                            "numeric_columns_mismatched": num_bad,
                            "max_abs_numeric_diff": max_d,
                            "committed_verdict": ref["verdict"],
                            "committed_reason": ref["reason"],
                            "replayed_verdict": arm["verdict"],
                            "replayed_reason": arm["reason"],
                        })
    n_rows = len(cmp_rows)
    n_verdict = sum(1 for r in cmp_rows if r["committed_verdict"] == r["replayed_verdict"])
    n_reason = sum(1 for r in cmp_rows if r["committed_reason"] == r["replayed_reason"])
    n_exact = sum(1 for r in cmp_rows if not r["exact_columns_mismatched"])
    n_full = sum(1 for r in cmp_rows if not r["exact_columns_mismatched"] and not r["numeric_columns_mismatched"])
    by_method: dict[str, dict[str, int]] = {}
    for r in cmp_rows:
        b = by_method.setdefault(r["method"], {"rows": 0, "verdict_match": 0, "reason_match": 0, "all_columns_match": 0})
        b["rows"] += 1
        b["verdict_match"] += int(r["committed_verdict"] == r["replayed_verdict"])
        b["reason_match"] += int(r["committed_reason"] == r["replayed_reason"])
        b["all_columns_match"] += int(not r["exact_columns_mismatched"] and not r["numeric_columns_mismatched"])
    return {
        "probe": "probe00_standin_parity_vs_committed",
        "runtime": RT,
        "world_primitives": PROV,
        "seed_policy": "read-only replication of committed development entropy [1060000, 10601, j, 0]; no new draws; 1070000 untouched",
        "worlds": worlds,
        "n_null": n_null,
        "elapsed_s": sw.s(),
        "n_cases": n_cases,
        "volume_sha256_checks": vol_checks,
        "all_volume_sha256_match": bool(all(v["volume_sha256_match"] for v in vol_checks)),
        "rows_compared": n_rows,
        "rows_verdict_match": n_verdict,
        "rows_reason_match": n_reason,
        "rows_all_exact_columns_match": n_exact,
        "rows_all_columns_match_incl_numeric_1e-6": n_full,
        "max_abs_numeric_diff_over_all_rows": max((r["max_abs_numeric_diff"] for r in cmp_rows), default=0.0),
        "by_method": by_method,
        "mismatches": [r for r in cmp_rows if r["exact_columns_mismatched"] or r["numeric_columns_mismatched"]][:60],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, nargs="*", default=list(range(8)))
    ap.add_argument("--n-null", type=int, default=FROZEN_N_NULL_10_10)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=str, default=str(G.HERE / "probe00_standin_parity_vs_committed.json"))
    a = ap.parse_args()
    res = run(a.worlds, a.n_null, a.limit)
    sha = G.write_json(Path(a.out), res)
    keys = ("elapsed_s", "n_cases", "all_volume_sha256_match", "rows_compared", "rows_verdict_match", "rows_reason_match", "rows_all_exact_columns_match", "rows_all_columns_match_incl_numeric_1e-6", "max_abs_numeric_diff_over_all_rows")
    print({k: res[k] for k in keys})
    print("by_method:", res["by_method"])
    for m in res["mismatches"][:12]:
        print("MISMATCH", m)
    print("sha256", sha)
