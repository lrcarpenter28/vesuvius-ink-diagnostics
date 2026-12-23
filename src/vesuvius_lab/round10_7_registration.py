"""Round 10.7 — Independent Outward-Depth Evidence (`M3` Shadow Mode), Repaired `M2`
Displacement Diagnostic & Conflict Ledger, Physical-Frame Padding-Invariant Operator Null,
Monte Carlo Uncertainty Abstention, Adverse Falsifiers, & `25 µm` Boundary Ladder (`0.00 CU`).

Implements all 7 rows of Ada's Section 4 repair table and all 5 parts of Section 5 in
`reports/round10_6_ada_review/ADA_ROUND10_6_REVIEW.md` strictly in new versioned code:
- ZERO edits to any historical file (`round10_1_*`..`round10_6_*`, `external/villa/`, `Return/`).
- Leaves reserved future validation `SeedSequence` root `1070000` strictly untouched/unspent.
- Keeps method promotion, sheet/ink attribution, LOBO/one-use evaluation, neural weights,
  and paid Wave 11 ON HOLD (`0.00 CU` local CPU only).
"""

from __future__ import annotations

from collections import Counter
import csv
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi
from scipy import stats

from vesuvius_lab import turn10a_operators as op10a
from vesuvius_lab.round10_1_b1_b2 import (
    B2_MIN_HELDOUT_ZNCC,
    DOG_SIGMA_COARSE_UM,
    DOG_SIGMA_FINE_UM,
    DOG_TRUNCATE,
    SYNTH_TRUTH_TOL_UM,
    compute_mask_normalized_dog_2d,
)
from vesuvius_lab.round10_5_registration import (
    _compose_projected_trilinear_footprint,
    _evaluate_buffered_zncc_surface_harmonized,
    _extract_quad_peak_with_edge_audit,
    _fast_bilinear_sample_single,
    _fast_constrained_affine_fit,
    _peak_rss_mb,
    _surface_trilinear_ids_and_weights,
    compute_exact_signed_operator_noise_rho,
    load_coscientist_verifier_readonly,
    trace_buffered_target_evaluation_voxels,
)
from vesuvius_lab.round10_6_registration import (
    EXP_NS_TOY_COUNTEREXAMPLE,
    FROZEN_ROUND10_6_CONFIG,
    _build_surface_from_z_profile,
    _compute_observable_truth_for_proposal,
    _compute_repaired_affine_ci_v106,
    _drop_shared_reserve_voxels,
    _evaluate_core_arms_v106_on_surface,
    compute_3d_shared_footprint_operator_null,
    evaluate_all_round10_6_arms,
    evaluate_surface_with_fixed_filtered_fields,
    loewner_psd_upper_envelope,
    materialize_continuous_parent_source,
    materialize_immutable_3d_scene,
    observe_immutable_scene,
    rank_within_native_supports_only,
    realize_scene_from_continuous_parent,
    recompute_truth_and_retrace_after_override,
    spawn_role_rngs as spawn_role_rngs_10_6,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

COSCI_10_6_RETURN_DIR = REPO_ROOT / "scratch/coscientist_round10_6_shared_input_return/Return"
ADA_10_6_CHECK_COMMISSION_JSON = REPO_ROOT / "reports/round10_6_ada_review/check_commission.json"
ADA_10_6_AUDIT_MANIFEST_JSON = REPO_ROOT / "reports/round10_6_ada_review/audit_manifest.json"

# Strictly disjoint Round 10.7 development SeedSequence namespace (1070000 MUST STAY UNUSED!)
EXPERIMENT_NAMESPACE_ROOT_10_7 = 1067000
EXP_NS_10_7_REGRESSION_AND_BRANCH = 10671
EXP_NS_10_7_ADVERSE_FALSIFIERS = 10672
EXP_NS_10_7_THRESHOLD_LADDER = 10673
EXP_NS_10_7_CONTINUOUS_PARENTS = 10674
EXP_NS_10_7_REALCT_SHADOW = 10675
EXP_NS_10_7_TIMING_PROFILE = 10676
EXP_NS_10_7_UNIT_TESTS = 10679

RESERVED_UNSPENT_VALIDATION_ROOT = 1070000

# Unified null draw count fixed identically across ALL synthetic & real-CT evaluations
FROZEN_N_NULL_10_7 = 99

FROZEN_ROUND10_7_CONFIG: dict[str, Any] = {
    **FROZEN_ROUND10_6_CONFIG,
    "n_null_unified": FROZEN_N_NULL_10_7,
    "op_null_n_surrogates": FROZEN_N_NULL_10_7,
    "n_phase_surrogates": FROZEN_N_NULL_10_7,
    "alpha_null": 0.05,
    "op_null_alpha": 0.05,
    "op_null_excess_margin": 0.05,
    "mc_require_upper95_le_alpha": True,
    # Pre-frozen primary M3 outward depth policy (NO search/max over depths!)
    "m3_target_total_sep_vx": 3.50,
    "m3_max_outward_step_vx": 2.50,
    "m3_min_bg_voxels": 512,
    "m3_min_bg_var": 1e-10,
    "m3_min_normal_coincidence_pitch_frac": 0.10,
    "m3_min_jacobian_area_ratio": 0.25,
    "m3_max_normal_fold_variation": 0.45,
    "m3_max_outward_normal_dot": -0.35,
    "m3_ray_trough_sigma_mult": 1.25,
    "m3_local_var_snr_floor": 1.35,
    "m3_local_sd_ratio_floor": 0.62,
    "m3_local_step_corr_floor": 0.20,
    "m3_min_self_coh_raw": 0.52,
    "m3_min_self_coh_dog": 0.68,
    "m3_min_out_snr": 1.45,
    "m3_min_out_sd_ratio": 0.68,
    "m3_ownership_self_vs_cross_ratio": 0.68,
    "m3_cross_vs_self_attenuation_ratio": 0.55,
    "m3_min_r0_support": float(B2_MIN_HELDOUT_ZNCC),  # 0.15
    "m3_min_r_peak_contradict": 0.28,
    "m3_min_sidelobe_ll": 1.50,
    "m3_max_lost_fit_coverage_frac": 0.50,
    "m3_min_n_eff": 12.0,
    "m3_min_joint_pixels": 64,
    "m3_ci_block_boot_draws": 40,
    "m3_op_null_excess_margin": 0.05,
    # Repaired M2 conditional-null displacement diagnostic
    "m2_min_unique_frac": 0.18,
    "m2_min_uncoupled_centers": 64,
    "m2_min_snr_ratio": 1.35,
    "m2_min_r0_support": 0.20,
    "m2_min_r_peak_contradict": 0.28,
    "m2_min_excess_over_null": 0.06,
}

ROUND10_7_SHADOW_ARMS_ORDER: Tuple[str, ...] = (
    "exp106_a4_affine",
    "exp106_a3_a4_conjunction",
    "exp106_a4_operator_null",
    "exp107_a4_excl_both",
    "exp107_a4_unified_op_null",
    "exp107_m2_cond_null",
    "exp107_m3_outward_depth",
    "exp107_m3_m2_conflict_guarded",
    "m4_always_abstain",
)


# =============================================================================
# 1. SEED DISCIPLINE, HASHING, MONTE CARLO UNCERTAINTY & RETURN RECONCILIATION
# =============================================================================


def spawn_role_rngs_10_7(
    experiment_ns: int,
    source_id: int,
    cell_id: int = 0,
    *,
    root_ns: int = EXPERIMENT_NAMESPACE_ROOT_10_7,
) -> dict[str, Any]:
    """Spawn role-split SeedSequence streams strictly disjoint from reserved root `1070000`."""
    if int(root_ns) == RESERVED_UNSPENT_VALIDATION_ROOT or int(experiment_ns) == RESERVED_UNSPENT_VALIDATION_ROOT:
        raise AssertionError("GOVERNANCE VIOLATION: reserved validation SeedSequence root 1070000 MUST remain untouched!")
    entropy = [int(root_ns), int(experiment_ns), int(source_id), int(cell_id)]
    ss = np.random.SeedSequence(entropy)
    roles = ("source", "geometry", "texture", "noise_1", "noise_2", "surrogate")
    children = ss.spawn(len(roles))
    out: dict[str, Any] = {
        "entropy_tuple": entropy,
        "surrogate_seed_int": int(children[5].generate_state(1, dtype=np.uint32)[0]),
    }
    for name, ch in zip(roles, children):
        out[name] = np.random.default_rng(ch)
        out[f"{name}_seed_seq"] = ch
    return out


def hash_bytes_sha256(payload: bytes, prefix: int = 16) -> str:
    h = hashlib.sha256(payload).hexdigest()
    return h[:prefix] if prefix > 0 else h


def hash_array_sha256(arr: Optional[np.ndarray], prefix: int = 16) -> Optional[str]:
    if arr is None:
        return None
    a = np.ascontiguousarray(arr)
    hdr = f"{a.dtype.str}:{a.shape}:".encode("ascii")
    return hash_bytes_sha256(hdr + a.tobytes(), prefix=prefix)


def compute_case_artifact_hashes(
    *,
    mask_src: Optional[np.ndarray],
    mask_dst: Optional[np.ndarray],
    eval_landmarks_mask: Optional[np.ndarray],
    truth: Optional[Mapping[str, Any]],
    proposal: Optional[Any],
    footprint_src_ids: Optional[np.ndarray] = None,
    footprint_dst_ids: Optional[np.ndarray] = None,
) -> dict[str, Optional[str]]:
    """Compute compact SHA-256 digests of masks, landmarks, truth, proposal, and effective footprints."""
    prop_h = None
    if proposal is not None:
        p_obj = {
            "direction": str(getattr(proposal, "direction", "")),
            "affine_A": np.round(np.asarray(getattr(proposal, "affine_A", np.eye(2)), dtype=np.float64), 8).tolist(),
            "trans_um": np.round(np.asarray(getattr(proposal, "trans_um", np.zeros(2)), dtype=np.float64), 8).tolist(),
        }
        prop_h = hash_bytes_sha256(json.dumps(p_obj, sort_keys=True).encode("utf-8"))
    truth_h = None
    if truth is not None:
        t_obj = {
            "truth_type": truth.get("truth_type"),
            "true_median_error_um": truth.get("true_median_error_um"),
            "n_truth_observable": truth.get("n_truth_observable"),
            "elig_sha": hash_array_sha256(truth.get("eligible_landmark_ids")),
        }
        truth_h = hash_bytes_sha256(json.dumps(t_obj, sort_keys=True).encode("utf-8"))
    fp_h = None
    if footprint_src_ids is not None or footprint_dst_ids is not None:
        s_b = b"" if footprint_src_ids is None else np.ascontiguousarray(footprint_src_ids, dtype=np.int64).tobytes()
        d_b = b"" if footprint_dst_ids is None else np.ascontiguousarray(footprint_dst_ids, dtype=np.int64).tobytes()
        fp_h = hash_bytes_sha256(b"FP:" + s_b + b"|" + d_b)
    return {
        "mask_src_sha256": hash_array_sha256(None if mask_src is None else np.asarray(mask_src, dtype=np.uint8)),
        "mask_dst_sha256": hash_array_sha256(None if mask_dst is None else np.asarray(mask_dst, dtype=np.uint8)),
        "landmarks_sha256": hash_array_sha256(None if eval_landmarks_mask is None else np.asarray(eval_landmarks_mask, dtype=np.uint8)),
        "truth_sha256": truth_h,
        "proposal_sha256": prop_h,
        "footprint_sha256": fp_h,
    }


def compute_mc_tail_and_uncertainty(
    obs_val: float,
    null_arr: np.ndarray,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Empirical add-one tail p-value with exact Clopper-Pearson 95% binomial MC uncertainty bounds."""
    valid = np.asarray(null_arr, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
    n_null = int(valid.size)
    if (not math.isfinite(float(obs_val))) or n_null < 5:
        return {
            "n_null": n_null,
            "exceedances": n_null,
            "p_hat": 1.0,
            "p_mc_lower95": 1.0,
            "p_mc_upper95": 1.0,
            "q95": None,
            "excess_over_q95": None,
            "mc_straddles_alpha": False,
            "rejects_with_mc_margin": False,
        }
    k = int(np.count_nonzero(valid >= float(obs_val)))
    p_hat = float((k + 1) / (n_null + 1))
    # Exact one-sided 95% binomial bounds for k exceedances out of n_null independent draws
    p_lo95 = 0.0 if k == 0 else float(stats.beta.ppf(0.05, k, n_null - k + 1))
    p_hi95 = 1.0 if k >= n_null else float(stats.beta.ppf(0.95, k + 1, n_null - k))
    q95 = float(np.percentile(valid, 95.0))
    excess = float(obs_val) - q95
    mc_straddles = bool((p_hat <= float(alpha)) and (p_hi95 > float(alpha)))
    rejects = bool((p_hat <= float(alpha)) and (p_hi95 <= float(alpha)))
    return {
        "n_null": n_null,
        "exceedances": k,
        "p_hat": round(p_hat, 6),
        "p_mc_lower95": round(p_lo95, 6),
        "p_mc_upper95": round(p_hi95, 6),
        "q95": round(q95, 6),
        "excess_over_q95": round(excess, 6),
        "mc_straddles_alpha": mc_straddles,
        "rejects_with_mc_margin": rejects,
    }


def sanitize_json_strict(obj: Any) -> Any:
    """Recursively convert NaN/Inf/numpy scalars to strict JSON-compatible values (`None` for NaN/Inf)."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json_strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_strict(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    return obj


def _parse_cosci_csv_js_compat(path: Path) -> list[dict[str, Any]]:
    """Parse CSV with exact JS `isFinite(v) ? +v : v` typing semantics matching `check_commission.cjs`."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            rec: dict[str, Any] = {}
            for k, v in raw.items():
                if v is None or v == "":
                    rec[k] = None
                else:
                    try:
                        fv = float(v)
                        if math.isfinite(fv):
                            rec[k] = int(fv) if (fv.is_integer() and "." not in v and "e" not in v.lower()) else fv
                        else:
                            rec[k] = v
                    except ValueError:
                        rec[k] = v
            rows.append(rec)
    return rows


def _assert_json_equiv(got: Any, exp: Any, path: str = "root", tol: float = 1e-11) -> None:
    if isinstance(exp, dict):
        assert isinstance(got, dict), f"Type mismatch at {path}: expected dict, got {type(got)}"
        assert set(got.keys()) == set(exp.keys()), f"Key mismatch at {path}: {set(got.keys()) ^ set(exp.keys())}"
        for k in exp:
            _assert_json_equiv(got[k], exp[k], f"{path}.{k}", tol=tol)
    elif isinstance(exp, list):
        assert isinstance(got, list) and len(got) == len(exp), f"List mismatch at {path}: {len(got)} vs {len(exp)}"
        for i, (g, e) in enumerate(zip(got, exp)):
            _assert_json_equiv(g, e, f"{path}[{i}]", tol=tol)
    elif isinstance(exp, (int, float)) and not isinstance(exp, bool):
        assert isinstance(got, (int, float)) and not isinstance(got, bool), f"Numeric mismatch at {path}: {got} vs {exp}"
        assert abs(float(got) - float(exp)) <= tol, f"Float mismatch at {path}: {got} vs {exp}"
    else:
        assert got == exp, f"Value mismatch at {path}: {got!r} vs {exp!r}"


def reconcile_coscientist_10_6_return_csvs(
    return_dir: Path = COSCI_10_6_RETURN_DIR,
    ref_json_path: Path = ADA_10_6_CHECK_COMMISSION_JSON,
    audit_manifest_path: Path = ADA_10_6_AUDIT_MANIFEST_JSON,
) -> dict[str, Any]:
    """Pure-Python equivalent of `reports/round10_6_ada_review/check_commission.cjs`.

    Verifies:
    - Zero `__pycache__` inside untouched `return_dir` and its parent staging directory;
    - Exact byte size match for all 18 entries in `audit_manifest.json['new_commission_reference']`;
    - Exact field-by-field parity against `reports/round10_6_ada_review/check_commission.json`;
    - Sanitizes undefined summary `NaN`s in `data/fresh_summary.json` -> `None`;
    - Documents the external job-manifest provenance gap at `scripts/run_experiment_worker.py:53`.
    """
    rdir = Path(return_dir)
    if not rdir.exists():
        raise FileNotFoundError(f"Co-Scientist 10.6 Return directory missing: {rdir}")
    pycaches = list(rdir.parent.rglob("__pycache__"))
    if pycaches:
        raise AssertionError(f"Unexpected __pycache__ inside untouched Co-Scientist staging dir: {pycaches}")

    all_files = sorted(p for p in rdir.rglob("*") if p.is_file())
    file_sha256: dict[str, str] = {}
    by_basename: dict[str, Tuple[str, int, str]] = {}
    for p in all_files:
        rel = p.relative_to(rdir).as_posix()
        raw = p.read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        file_sha256[rel] = h
        by_basename[p.name] = (rel, len(raw), h)

    aud = json.loads(Path(audit_manifest_path).read_text(encoding="utf-8-sig"))
    for entry in aud["new_commission_reference"]:
        clean = str(entry["name"]).replace("(1)", "")
        assert clean in by_basename, f"Missing expected reference file {clean}"
        _, sz, _ = by_basename[clean]
        assert sz == int(entry["size_bytes"]), f"Size mismatch for {clean}: {sz} vs {entry['size_bytes']}"

    freeze_manifest = json.loads((rdir / "data/freeze_manifest.json").read_text(encoding="utf-8-sig"))
    assert freeze_manifest["frozen_design_and_calibration_sha256"] == aud["external_digest_as_reported_unverified"]
    # Sanitize undefined summary NaNs (e.g. M4_AlwaysAbstain ci_cov_non_hard: NaN) cleanly on export
    fresh_summary_sanitized = sanitize_json_strict(
        json.loads((rdir / "data/fresh_summary.json").read_text(encoding="utf-8-sig"))
    )

    hold = _parse_cosci_csv_js_compat(rdir / "data/fresh_heldout_records.csv")
    cal = _parse_cosci_csv_js_compat(rdir / "data/calibration_records.csv")
    per = _parse_cosci_csv_js_compat(rdir / "data/fresh_per_source_summary.csv")
    fp = _parse_cosci_csv_js_compat(rdir / "data/fresh_source_footprints.csv")
    pair = _parse_cosci_csv_js_compat(rdir / "data/paired_source_uncertainty.csv")

    def uniq(rows: Sequence[Mapping[str, Any]], fn: Callable[[Mapping[str, Any]], Any]) -> list[Any]:
        seen: list[Any] = []
        s_set: set[Any] = set()
        for r in rows:
            val = fn(r)
            if val not in s_set:
                s_set.add(val)
                seen.append(val)
        return seen

    def group(rows: Sequence[Mapping[str, Any]], fn: Callable[[Mapping[str, Any]], Any]) -> dict[Any, list[Mapping[str, Any]]]:
        out: dict[Any, list[Mapping[str, Any]]] = {}
        for r in rows:
            k = fn(r)
            out.setdefault(k, []).append(r)
        return out

    def freq(rows: Sequence[Mapping[str, Any]], fn: Callable[[Mapping[str, Any]], Any]) -> dict[Any, int]:
        return {k: len(v) for k, v in group(rows, fn).items()}

    def _is_fin(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))

    all_m = uniq(hold, lambda x: x["method"])
    m3 = next(m for m in all_m if str(m).startswith("M3"))
    m2 = next(m for m in all_m if str(m).startswith("M2"))

    def sup(x: Mapping[str, Any]) -> bool:
        return x["decision"] == "SUPPORT"

    def con(x: Mapping[str, Any]) -> bool:
        return x["decision"] == "CONTRADICT"

    def dec(x: Mapping[str, Any]) -> bool:
        return sup(x) or con(x)

    def strata(x: Mapping[str, Any]) -> str:
        return f"{x['noise_mode']} {x['mix_mode']}"

    def has_iv(x: Mapping[str, Any]) -> bool:
        return _is_fin(x["ci_lo_um"]) and _is_fin(x["ci_hi_um"])

    def strad(x: Mapping[str, Any]) -> bool:
        return has_iv(x) and float(x["ci_lo_um"]) <= 25.0 and float(x["ci_hi_um"]) > 25.0

    def kept(x: Mapping[str, Any]) -> bool:
        return sup(x) and has_iv(x) and float(x["ci_hi_um"]) <= 25.0

    def contrad(x: Mapping[str, Any]) -> bool:
        return con(x) and has_iv(x) and float(x["ci_lo_um"]) > 25.0

    def attainable(x: Mapping[str, Any]) -> bool:
        return str(x["hard_abstained"]) == "False" and (not con(x)) and _is_fin(x["support_score"])

    def summary(v: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        d = [x for x in v if dec(x) and x["true_err_um"] is not None and has_iv(x)]
        return {
            "n": len(v),
            "parents": len(uniq(v, lambda x: x["source_id"])),
            "truth": sum(1 for x in v if x["case"] == "true"),
            "ts": sum(1 for x in v if x["case"] == "true" and sup(x)),
            "wc": sum(1 for x in v if x["case"] == "wrong" and con(x)),
            "ws": sum(1 for x in v if x["case"] == "wrong" and sup(x)),
            "us": sum(1 for x in v if x["case"] == "unrelated" and sup(x)),
            "ns": sum(1 for x in v if x["case"] == "noise_only" and sup(x)),
            "fc": sum(1 for x in v if x["case"] != "wrong" and con(x)),
            "native": sum(1 for x in v if sup(x)),
            "pool": sum(1 for x in v if attainable(x)),
            "pool_abstain": sum(1 for x in v if attainable(x) and not sup(x)),
            "ci_hits": sum(1 for x in d if float(x["ci_lo_um"]) <= float(x["true_err_um"]) <= float(x["ci_hi_um"])),
            "ci_n": len(d),
            "straddle_supp": sum(1 for x in v if strad(x) and sup(x)),
            "straddle_contra": sum(1 for x in v if strad(x) and con(x)),
            "kept_ts": sum(1 for x in v if x["case"] == "true" and kept(x)),
            "kept_wc": sum(1 for x in v if x["case"] == "wrong" and contrad(x)),
            "decided_missing_ci": sum(1 for x in v if dec(x) and not has_iv(x)),
            "decided_other_side": sum(
                1 for x in v if dec(x) and has_iv(x) and (not strad(x)) and (not kept(x)) and (not contrad(x))
            ),
        }

    common = [x for x in hold if x["noise_mode"] == "common_corr"]
    primary = [x for x in common if x["mix_mode"] == "mixed"]

    def check_split(rows: Sequence[Mapping[str, Any]], n_exp: int) -> None:
        assert len(uniq(rows, lambda x: x["source_id"])) == n_exp
        assert len(uniq(rows, lambda x: x["geom_hash"])) == n_exp
        assert len(rows) == 64 * n_exp
        for g in group(rows, lambda x: x["source_id"]).values():
            assert len(uniq(g, lambda x: x["geom_hash"])) == 1 and len(g) == 64
            assert len(uniq(g, lambda x: f"{x['method']}/{x['case']}/{strata(x)}")) == 64

    check_split(hold, 24)
    check_split(cal, 12)
    assert len(uniq([*hold, *cal], lambda x: x["geom_hash"])) == 36
    assert len(fp) == 24 and len(per) == 24 and len(pair) == 21

    mismatches: list[Any] = []
    per_by_src = {q["source_id"]: q for q in per}
    for f_row in fp:
        g = [x for x in common if x["source_id"] == f_row["source_id"]]
        q = per_by_src[f_row["source_id"]]
        assert len(g) == 32 and all(x["geom_hash"] == f_row["geom_hash"] for x in g)
        assert q["hash8"] == str(f_row["geom_hash"])[:8]
        for a in all_m[:3]:
            z = summary([x for x in g if x["method"] == a])
            expected_s = "/".join(str(z[k]) for k in ("ts", "wc", "ws", "us", "ns", "fc"))
            key_s = f"{str(a)[:2]}_T/Wc/Ws/Us/Ns/Fc"
            if q[key_s] != expected_s:
                mismatches.append([f_row["source_id"], a, q[key_s], expected_s])

    t = [x for x in common if x["method"] == m3]
    u = [x for x in primary if x["method"] == m3]
    c = [x for x in common if x["method"] == m2]
    c_idx = {(o["source_id"], o["case"], strata(o)): o for o in c}
    disagreements = []
    for x in t:
        y = c_idx[(x["source_id"], x["case"], strata(x))]
        if dec(x) and dec(y) and x["decision"] != y["decision"]:
            disagreements.append([x["source_id"], x["case"], x["mix_mode"], y["decision"], x["decision"]])

    def project(x: Mapping[str, Any]) -> list[Any]:
        return [
            x["source_id"], x["case"], x["mix_mode"], x["decision"],
            x["true_err_um"], x["best_err_um"], x["ci_lo_um"], x["ci_hi_um"],
        ]

    def _fmt_num(v: Any) -> str:
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v)

    recounted = {
        "scope": "Static recount of supplied synthetic data only. All scores now exposed. No simulation or new validation.",
        "n": [len(hold), len(cal), len(per), len(fp), len(pair)],
        "mismatches": mismatches,
        "cases": freq(primary, lambda x: x["case"]),
        "parent_regimes": freq(fp, lambda x: x["regime"]),
        "largest_true": max(float(x["true_err_um"]) for x in hold if x["case"] == "true"),
        "smallest_wrong": min(float(x["true_err_um"]) for x in hold if x["case"] == "wrong"),
        "phase_pitch_rot_shear": freq(
            fp, lambda x: f"{_fmt_num(x['phase'])}/{_fmt_num(x['pitch_um'])}/{_fmt_num(x['rot_sign'])}/{_fmt_num(x['shear_sign'])}"
        ),
        "near_shared": [x["n_vox_raw_shared"] for x in fp if str(x["regime"]).startswith("NearAdjacent")],
        "common": {m: summary(g) for m, g in group(common, lambda x: x["method"]).items()},
        "strata": {
            sk: {m: summary(mg) for m, mg in group(sg, lambda x: x["method"]).items()}
            for sk, sg in group(hold, strata).items()
        },
        "regimes_common": {
            rk: {m: summary(mg) for m, mg in group(rg, lambda x: x["method"]).items()}
            for rk, rg in group(common, lambda x: x["regime"]).items()
        },
        "disagreements": disagreements,
        "support_or_contra_straddles_primary": [project(x) for x in u if dec(x) and strad(x)],
        "native_exceptions": [
            [strata(x), *project(x)]
            for x in hold
            if x["method"] == m3 and ((sup(x) and x["case"] != "true") or (con(x) and x["case"] != "wrong"))
        ],
        "expansion_common": freq([x for x in t if attainable(x) and not sup(x)], lambda x: x["case"]),
        "usable_common": {str(uk): summary(ug) for uk, ug in group(t, lambda x: str(x["has_usable_unique_support"])).items()},
        "outside_own_ci": [
            project(x)
            for x in t
            if dec(x) and has_iv(x) and (float(x["best_err_um"]) < float(x["ci_lo_um"]) or float(x["best_err_um"]) > float(x["ci_hi_um"]))
        ],
        "independent_parent_event_zero_upper_95": 1.0 - (0.05 ** (1.0 / 24.0)),
        "min_iid_zero_failure_units_for_upper_003": int(math.ceil(math.log(0.05) / math.log(0.97))),
    }

    expected = json.loads(Path(ref_json_path).read_text(encoding="utf-8-sig"))
    _assert_json_equiv(recounted, expected, path="check_commission")

    return {
        "verified_exact_parity_with_check_commission_json": True,
        "n_return_files": len(file_sha256),
        "return_file_sha256": file_sha256,
        "freeze_manifest_digest": freeze_manifest["frozen_design_and_calibration_sha256"],
        "provenance_gap_note": (
            "scripts/run_experiment_worker.py:53 expects an external job manifest containing `sources` "
            "(source seed mapping), `cases`, `noise_modes`, and `mix_modes`; data/freeze_manifest.json "
            "records the reported SHA-256 digest and CalibrationConfig only, without the worker source-seed "
            "manifest or environment package versions. Originals are preserved untouched; no exact rerun is claimed."
        ),
        "fresh_summary_sanitized_nulls": fresh_summary_sanitized,
        "recounted_summary": recounted,
    }


# =============================================================================
# 2. REPAIR 1: OBSERVED PHYSICAL SURFACE FRAME & UNIFIED PADDING-INVARIANT
#    SURFACE-CHART 3D OPERATOR NULL (`M 1388, 1391, 1544`, `M 1486`, `R 366`)
# =============================================================================


def compute_per_pixel_physical_normals(
    positions_um: np.ndarray,
    valid_mask: np.ndarray,
    sample_pitch_um: float,
    *,
    fallback_normals_xyz: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Estimate per-pixel physical tangents, unit normals (x, y, z), Jacobian area ratio, & fold variation."""
    pos = np.asarray(positions_um, dtype=np.float64)
    m = np.asarray(valid_mask, dtype=bool) & np.all(np.isfinite(pos), axis=-1)
    h, w = m.shape
    tu = np.zeros((h, w, 3), dtype=np.float64)
    tv = np.zeros((h, w, 3), dtype=np.float64)
    nrm = np.zeros((h, w, 3), dtype=np.float64)
    ok_u = np.zeros((h, w), dtype=bool)
    ok_v = np.zeros((h, w), dtype=bool)

    if w >= 3:
        c_ok = m[:, 1:-1] & m[:, :-2] & m[:, 2:]
        tu[:, 1:-1] = np.where(c_ok[..., None], 0.5 * (pos[:, 2:] - pos[:, :-2]), tu[:, 1:-1])
        ok_u[:, 1:-1] |= c_ok
    if w >= 2:
        f_ok = m[:, :-1] & m[:, 1:] & (~ok_u[:, :-1])
        tu[:, :-1] = np.where(f_ok[..., None], pos[:, 1:] - pos[:, :-1], tu[:, :-1])
        ok_u[:, :-1] |= f_ok
        b_ok = m[:, 1:] & m[:, :-1] & (~ok_u[:, 1:])
        tu[:, 1:] = np.where(b_ok[..., None], pos[:, 1:] - pos[:, :-1], tu[:, 1:])
        ok_u[:, 1:] |= b_ok

    if h >= 3:
        c_ok = m[1:-1, :] & m[:-2, :] & m[2:, :]
        tv[1:-1, :] = np.where(c_ok[..., None], 0.5 * (pos[2:, :] - pos[:-2, :]), tv[1:-1, :])
        ok_v[1:-1, :] |= c_ok
    if h >= 2:
        f_ok = m[:-1, :] & m[1:, :] & (~ok_v[:-1, :])
        tv[:-1, :] = np.where(f_ok[..., None], pos[1:, :] - pos[:-1, :], tv[:-1, :])
        ok_v[:-1, :] |= f_ok
        b_ok = m[1:, :] & m[:-1, :] & (~ok_v[1:, :])
        tv[1:, :] = np.where(b_ok[..., None], pos[1:, :] - pos[:-1, :], tv[1:, :])
        ok_v[1:, :] |= b_ok

    cross = np.cross(tu, tv)
    cross_norm = np.linalg.norm(cross, axis=-1)
    area_ref = max(float(sample_pitch_um) ** 2, 1e-6)
    area_ratio = cross_norm / area_ref
    ok_n = m & ok_u & ok_v & (area_ratio >= float(FROZEN_ROUND10_7_CONFIG["m3_min_jacobian_area_ratio"]))
    safe_cn = np.where(ok_n, cross_norm, 1.0)
    nrm = np.where(ok_n[..., None], cross / safe_cn[..., None], 0.0)

    if fallback_normals_xyz is not None:
        fb = np.asarray(fallback_normals_xyz, dtype=np.float64)
        fb_len = np.linalg.norm(fb, axis=-1)
        fb_ok = m & (~ok_n) & np.all(np.isfinite(fb), axis=-1) & (fb_len > 0.5)
        safe_fl = np.where(fb_ok, fb_len, 1.0)
        nrm = np.where(fb_ok[..., None], fb / safe_fl[..., None], nrm)
        ok_n |= fb_ok

    # Align normal sign consistently to dominant orientation (using SVD first singular vector!)
    if np.any(ok_n):
        vecs = nrm[ok_n]
        mean_v = np.mean(vecs, axis=0)
        if float(np.linalg.norm(mean_v)) < 1e-3:
            _, _, vt = np.linalg.svd(vecs, full_matrices=False)
            ref_n = vt[0]
        else:
            ref_n = mean_v / float(np.linalg.norm(mean_v))
        dots = np.sum(nrm * ref_n[None, None, :], axis=-1)
        flip = ok_n & (dots < 0.0)
        nrm = np.where(flip[..., None], -nrm, nrm)

    # Local normal variation (detects sharp folds/creases > 26 deg/px)
    fold_var = np.zeros((h, w), dtype=np.float64)
    if h >= 2:
        du_ok = ok_n[:-1, :] & ok_n[1:, :]
        du_d = np.where(du_ok, np.linalg.norm(nrm[1:, :] - nrm[:-1, :], axis=-1), 0.0)
        fold_var[:-1, :] = np.maximum(fold_var[:-1, :], du_d)
        fold_var[1:, :] = np.maximum(fold_var[1:, :], du_d)
    if w >= 2:
        dv_ok = ok_n[:, :-1] & ok_n[:, 1:]
        dv_d = np.where(dv_ok, np.linalg.norm(nrm[:, 1:] - nrm[:, :-1], axis=-1), 0.0)
        fold_var[:, :-1] = np.maximum(fold_var[:, :-1], dv_d)
        fold_var[:, 1:] = np.maximum(fold_var[:, 1:], dv_d)

    fold_clean = ok_n & (fold_var <= float(FROZEN_ROUND10_7_CONFIG["m3_max_normal_fold_variation"]))
    return {
        "tangents_u_xyz": tu,
        "tangents_v_xyz": tv,
        "normals_xyz": nrm,
        "normal_valid_mask": ok_n,
        "jacobian_area_ratio": area_ratio,
        "fold_variation": fold_var,
        "fold_clean_mask": fold_clean,
    }


def compute_observed_physical_surface_frame(
    src: Any,
    dst: Any,
    fmask_src: np.ndarray,
    fmask_dst: np.ndarray,
) -> dict[str, Any]:
    """Compute an orthonormal physical 3D surface frame `(n_hat_zyx, t1_hat_zyx, t2_hat_zyx)`
    strictly from observed surface geometry (NEVER `argmin(dims)` of a voxel bounding box!).
    """
    ns = compute_per_pixel_physical_normals(
        src.positions_um, np.asarray(fmask_src, dtype=bool) & src.valid_mask, float(src.sample_pitch_um),
        fallback_normals_xyz=getattr(src, "normals", None),
    )
    nd = compute_per_pixel_physical_normals(
        dst.positions_um, np.asarray(fmask_dst, dtype=bool) & dst.valid_mask, float(dst.sample_pitch_um),
        fallback_normals_xyz=getattr(dst, "normals", None),
    )
    vecs_xyz: list[np.ndarray] = []
    if np.any(ns["normal_valid_mask"]):
        vecs_xyz.append(ns["normals_xyz"][ns["normal_valid_mask"]])
    if np.any(nd["normal_valid_mask"]):
        v_d = nd["normals_xyz"][nd["normal_valid_mask"]]
        if vecs_xyz:
            ref = np.mean(vecs_xyz[0], axis=0)
            if float(np.linalg.norm(ref)) > 1e-6:
                v_d = np.where((v_d @ ref)[:, None] < 0.0, -v_d, v_d)
        vecs_xyz.append(v_d)

    if vecs_xyz:
        all_n = np.vstack(vecs_xyz)
        n_xyz = np.mean(all_n, axis=0)
        n_len = float(np.linalg.norm(n_xyz))
        if n_len < 1e-6:
            _, _, vt = np.linalg.svd(all_n, full_matrices=False)
            n_xyz = vt[0]
        else:
            n_xyz = n_xyz / n_len
    else:
        # Degenerate fallback only if zero valid positions exist
        n_xyz = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Canonical deterministic sign & 1e-10 quantization to eliminate 1-ULP shift rounding under padding
    dom = int(np.argmax(np.abs(n_xyz)))
    if n_xyz[dom] < 0.0:
        n_xyz = -n_xyz
    n_xyz = np.round(n_xyz, 10)
    n_xyz /= max(float(np.linalg.norm(n_xyz)), 1e-12)

    # Convert physical (x, y, z) normal to voxel (z, y, x) order
    n_zyx = np.array([n_xyz[2], n_xyz[1], n_xyz[0]], dtype=np.float64)
    n_zyx /= max(float(np.linalg.norm(n_zyx)), 1e-12)

    # Build orthonormal tangential basis (t1_zyx, t2_zyx) using observed u-tangent projected orthogonal to n_zyx
    t_cand = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if np.any(ns["normal_valid_mask"]):
        tu_mean_xyz = np.mean(ns["tangents_u_xyz"][ns["normal_valid_mask"]], axis=0)
        if float(np.linalg.norm(tu_mean_xyz)) > 1e-6:
            t_cand = np.round(np.array([tu_mean_xyz[2], tu_mean_xyz[1], tu_mean_xyz[0]], dtype=np.float64), 9)
    t1_zyx = t_cand - float(np.dot(t_cand, n_zyx)) * n_zyx
    if float(np.linalg.norm(t1_zyx)) < 1e-6:
        # Pick orthogonal canonical axis
        e_alt = np.array([0.0, 1.0, 0.0]) if abs(n_zyx[1]) < 0.8 else np.array([0.0, 0.0, 1.0])
        t1_zyx = e_alt - float(np.dot(e_alt, n_zyx)) * n_zyx
    t1_zyx = np.round(t1_zyx / max(float(np.linalg.norm(t1_zyx)), 1e-12), 10)
    t1_zyx /= max(float(np.linalg.norm(t1_zyx)), 1e-12)
    t2_zyx = np.cross(n_zyx, t1_zyx)
    t2_zyx /= max(float(np.linalg.norm(t2_zyx)), 1e-12)

    return {
        "n_hat_zyx": n_zyx,
        "t1_hat_zyx": t1_zyx,
        "t2_hat_zyx": t2_zyx,
        "n_hat_xyz": n_xyz,
        "src_normal_stats": ns,
        "dst_normal_stats": nd,
    }


def _vectorized_lag_zncc_grid(
    a_vec: np.ndarray,
    f_b: np.ndarray,
    shift_precomp_vec: Mapping[str, Any],
    n_grid: int,
) -> np.ndarray:
    """Fast vectorized lag ZNCC evaluation over all valid lags in ONE batched NumPy pass."""
    n_s = int(shift_precomp_vec["n_shifts"])
    if n_s == 0:
        return np.full((n_grid, n_grid), np.nan, dtype=np.float64)
    # Gather bilinear b values across all concatenated shift samples in one vectorized op!
    r0 = shift_precomp_vec["r0_cat"]
    c0 = shift_precomp_vec["c0_cat"]
    vb_cat = (
        shift_precomp_vec["w00_cat"] * f_b[r0, c0]
        + shift_precomp_vec["w01_cat"] * f_b[r0, c0 + 1]
        + shift_precomp_vec["w10_cat"] * f_b[r0 + 1, c0]
        + shift_precomp_vec["w11_cat"] * f_b[r0 + 1, c0 + 1]
    )
    va_cat = a_vec[shift_precomp_vec["a_idx_cat"]]
    seg_starts = shift_precomp_vec["seg_starts"]
    counts = shift_precomp_vec["counts"]

    sum_a = np.add.reduceat(va_cat, seg_starts)
    sum_b = np.add.reduceat(vb_cat, seg_starts)
    sum_aa = np.add.reduceat(va_cat * va_cat, seg_starts)
    sum_bb = np.add.reduceat(vb_cat * vb_cat, seg_starts)
    sum_ab = np.add.reduceat(va_cat * vb_cat, seg_starts)

    cov = sum_ab - (sum_a * sum_b) / counts
    da = sum_aa - (sum_a * sum_a) / counts
    db = sum_bb - (sum_b * sum_b) / counts
    ok = (da > 1e-12) & (db > 1e-12)
    denom = np.sqrt(np.where(ok, da * db, 1.0))
    vals = np.where(ok, np.clip(cov / denom, -1.0, 1.0), np.nan)

    g = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
    g[shift_precomp_vec["iu_arr"], shift_precomp_vec["iv_arr"]] = vals
    return g


def _precompute_vectorized_shifts(
    dog_surf: Mapping[str, Any],
    dst: Any,
) -> dict[str, Any]:
    """Precompute concatenated bilinear gather indices for vectorized lag ZNCC evaluation."""
    valid_dst = dog_surf["valid_dst"]
    offsets_1d = dog_surf["offsets_1d"]
    step_um = float(dog_surf["step_um"])
    base_dst_uv = dog_surf["base_dst_uv"]
    u0_o, v0_o = dst.origin_uv_um
    inv_sp = 1.0 / step_um
    hb_d, wb_d = valid_dst.shape
    shift_coords = dog_surf["shift_grid_coords"]

    iu_l: list[int] = []
    iv_l: list[int] = []
    a_idx_parts: list[np.ndarray] = []
    r0_parts: list[np.ndarray] = []
    c0_parts: list[np.ndarray] = []
    w00_parts: list[np.ndarray] = []
    w01_parts: list[np.ndarray] = []
    w10_parts: list[np.ndarray] = []
    w11_parts: list[np.ndarray] = []
    starts: list[int] = []
    counts: list[float] = []
    cur = 0
    for iu, iv in shift_coords:
        du, dv = float(offsets_1d[iu]), float(offsets_1d[iv])
        cc = (base_dst_uv[:, 0] + du - u0_o) * inv_sp
        rr = (base_dst_uv[:, 1] + dv - v0_o) * inv_sp
        _, bok = _fast_bilinear_sample_single(valid_dst.astype(np.float64), valid_dst, rr, cc)
        a_idx = np.flatnonzero(bok).astype(np.int32)
        if a_idx.size < 2:
            continue
        rr_b = rr[a_idx]
        cc_b = cc[a_idx]
        r0 = np.floor(np.clip(rr_b, 0.0, hb_d - 2.0)).astype(np.int32)
        c0 = np.floor(np.clip(cc_b, 0.0, wb_d - 2.0)).astype(np.int32)
        fr = np.clip(rr_b - r0, 0.0, 1.0)
        fc = np.clip(cc_b - c0, 0.0, 1.0)
        iu_l.append(int(iu))
        iv_l.append(int(iv))
        starts.append(cur)
        counts.append(float(a_idx.size))
        cur += int(a_idx.size)
        a_idx_parts.append(a_idx)
        r0_parts.append(r0)
        c0_parts.append(c0)
        w00_parts.append((1.0 - fr) * (1.0 - fc))
        w01_parts.append((1.0 - fr) * fc)
        w10_parts.append(fr * (1.0 - fc))
        w11_parts.append(fr * fc)

    if not iu_l:
        return {"n_shifts": 0}
    return {
        "n_shifts": len(iu_l),
        "iu_arr": np.asarray(iu_l, dtype=np.int32),
        "iv_arr": np.asarray(iv_l, dtype=np.int32),
        "seg_starts": np.asarray(starts, dtype=np.int64),
        "counts": np.asarray(counts, dtype=np.float64),
        "a_idx_cat": np.concatenate(a_idx_parts),
        "r0_cat": np.concatenate(r0_parts),
        "c0_cat": np.concatenate(c0_parts),
        "w00_cat": np.concatenate(w00_parts),
        "w01_cat": np.concatenate(w01_parts),
        "w10_cat": np.concatenate(w10_parts),
        "w11_cat": np.concatenate(w11_parts),
    }


def compute_unified_surface_chart_3d_operator_null(
    cv: Any,
    src: Any,
    dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    fmask_src: np.ndarray,
    fmask_dst: np.ndarray,
    dog_surf: Mapping[str, Any],
    *,
    surrogate_seed: int,
    n_surrogates: int = FROZEN_N_NULL_10_7,
    normal_psf_sigma_vx: float = float(FROZEN_ROUND10_7_CONFIG["op_null_axial_psf_sigma_vx"]),
    lateral_extra_sigma_vx: float = 0.0,
    run_dual_channel: bool = False,
) -> dict[str, Any]:
    """Unified, padding-invariant physical-frame 3D surface-chart operator null (`Repair 1 & 2`).

    Eliminates the `2,000,000`-voxel dense/sparse branch switch and the `argmin(dims)` heuristic:
    1. Computes the observed physical orthonormal surface frame `(n_hat, t1_hat, t2_hat)` from
       surface positions (NEVER bounding-box `argmin`).
    2. Projects ONLY the unique active 3D voxels touched by `src` and `dst` (centered at their
       active voxel centroid, strictly invariant to outer `volume_shape` padding!) onto a compact
       `(N_nu, H_t, W_t)` surface-aligned chart.
    3. Generates tangential-spectrum-matched 2D slices along the true physical normal axis,
       blurs along `n_hat` by `normal_psf_sigma_vx`, gathers into active 3D voxels via exact
       trilinear chart lookup, pushes through exact `W_a`/`W_b` trilinear footprints + DoG filter
       + vectorized lag grid + constrained affine fit, AND replays `n_eff_m` inside every draw!
    """
    vol_shape = tuple(int(x) for x in src.footprint.volume_shape)
    nz, ny, nx = vol_shape
    ids_a = src.footprint.voxel_ids
    wts_a = src.footprint.weights
    ids_b = dst.footprint.voxel_ids
    wts_b = dst.footprint.weights

    au, av = np.where(fmask_src)
    bu, bv = np.where(fmask_dst)
    if au.size < 64 or bu.size < 64:
        return {"valid": False, "reason": "INSUFFICIENT_FILTER_MASK", "n_surrogates": 0}

    ia_sub = ids_a[au, av]
    wa_sub = wts_a[au, av].astype(np.float64)
    ib_sub = ids_b[bu, bv]
    wb_sub = wts_b[bu, bv].astype(np.float64)

    pos_a = (ia_sub >= 0) & (wa_sub > 1e-12)
    pos_b = (ib_sub >= 0) & (wb_sub > 1e-12)
    if (not np.any(pos_a)) or (not np.any(pos_b)):
        return {"valid": False, "reason": "EMPTY_FOOTPRINT", "n_surrogates": 0}

    # Build active voxel relative coordinates strictly invariant to outer bounding-box padding!
    all_v = np.concatenate([ia_sub[pos_a], ib_sub[pos_b]])
    u_vids = np.unique(all_v)
    n_act = int(u_vids.size)
    idx_a = np.searchsorted(u_vids, np.where(pos_a, ia_sub, u_vids[0])).astype(np.int32)
    idx_b = np.searchsorted(u_vids, np.where(pos_b, ib_sub, u_vids[0])).astype(np.int32)
    wa_clean = np.where(pos_a, wa_sub, 0.0)
    wb_clean = np.where(pos_b, wb_sub, 0.0)

    uz = (u_vids // (ny * nx)).astype(np.float64)
    urem = u_vids % (ny * nx)
    uy = (urem // nx).astype(np.float64)
    ux = (urem % nx).astype(np.float64)
    # Sort-invariant anchor: minimum coordinate of active voxel cloud (shift/padding invariant!)
    z_min, y_min, x_min = float(uz.min()), float(uy.min()), float(ux.min())
    rel_zyx = np.column_stack([uz - z_min, uy - y_min, ux - x_min])
    # Re-index relative to canonical lexicographic order of (z-z_min, y-y_min, x-x_min) so
    # even changing volume_shape strides keeps active-voxel ordering bit-identical!
    lex_ord = np.lexsort((rel_zyx[:, 2], rel_zyx[:, 1], rel_zyx[:, 0]))
    inv_lex = np.empty_like(lex_ord)
    inv_lex[lex_ord] = np.arange(n_act, dtype=lex_ord.dtype)
    rel_zyx = rel_zyx[lex_ord]
    idx_a = inv_lex[idx_a]
    idx_b = inv_lex[idx_b]

    frame = compute_observed_physical_surface_frame(src, dst, fmask_src, fmask_dst)
    n_hat = frame["n_hat_zyx"]
    t1_hat = frame["t1_hat_zyx"]
    t2_hat = frame["t2_hat_zyx"]

    nu_c = rel_zyx @ n_hat
    t1_c = rel_zyx @ t1_hat
    t2_c = rel_zyx @ t2_hat

    nu_min, nu_max = float(nu_c.min()), float(nu_c.max())
    t1_min, t1_max = float(t1_c.min()), float(t1_c.max())
    t2_min, t2_max = float(t2_c.min()), float(t2_c.max())

    # Compact surface-aligned chart coordinates with 2-voxel margin (never > 2.5M floats!)
    nu_span = max(nu_max - nu_min, 1.0)
    t1_span = max(t1_max - t1_min, 1.0)
    t2_span = max(t2_max - t2_min, 1.0)

    nu_scale = max(1.0, nu_span / 40.0)
    t1_scale = max(1.0, t1_span / 320.0)
    t2_scale = max(1.0, t2_span / 320.0)

    p_nu = (nu_c - nu_min) / nu_scale + 2.0
    p_t1 = (t1_c - t1_min) / t1_scale + 2.0
    p_t2 = (t2_c - t2_min) / t2_scale + 2.0

    n_nu = int(math.ceil(float(p_nu.max()))) + 3
    h_t = int(sfft.next_fast_len(int(math.ceil(float(p_t1.max()))) + 3))
    w_t = int(sfft.next_fast_len(int(math.ceil(float(p_t2.max()))) + 3))

    # Precompute exact trilinear interpolation from (n_nu, h_t, w_t) chart to active voxels ONCE
    i_nu = np.floor(np.clip(p_nu, 0.0, n_nu - 2.0)).astype(np.int32)
    i_t1 = np.floor(np.clip(p_t1, 0.0, h_t - 2.0)).astype(np.int32)
    i_t2 = np.floor(np.clip(p_t2, 0.0, w_t - 2.0)).astype(np.int32)
    f_nu = np.clip(p_nu - i_nu, 0.0, 1.0)
    f_t1 = np.clip(p_t1 - i_t1, 0.0, 1.0)
    f_t2 = np.clip(p_t2 - i_t2, 0.0, 1.0)

    chart_corners: list[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for d0, w0 in ((0, 1.0 - f_nu), (1, f_nu)):
        for d1, w1 in ((0, 1.0 - f_t1), (1, f_t1)):
            for d2, w2 in ((0, 1.0 - f_t2), (1, f_t2)):
                chart_corners.append((i_nu + d0, i_t1 + d1, i_t2 + d2, w0 * w1 * w2))

    # Empirical 2D tangential amplitude spectrum from observed source intensities on fmask_src
    src_in = np.where(fmask_src & np.isfinite(src.intensities), src.intensities, 0.0)
    mu_s = float(np.mean(src_in[fmask_src]))
    sd_s = max(float(np.std(src_in[fmask_src])), 1e-6)
    s_norm_2d = np.where(fmask_src, (src_in - mu_s) / sd_s, 0.0)
    tmpl = np.zeros((h_t, w_t), dtype=np.float64)
    ch = min(h_t, s_norm_2d.shape[0])
    cw = min(w_t, s_norm_2d.shape[1])
    y_s0 = (s_norm_2d.shape[0] - ch) // 2
    x_s0 = (s_norm_2d.shape[1] - cw) // 2
    y_t0 = (h_t - ch) // 2
    x_t0 = (w_t - cw) // 2
    tmpl[y_t0 : y_t0 + ch, x_t0 : x_t0 + cw] = s_norm_2d[y_s0 : y_s0 + ch, x_s0 : x_s0 + cw]
    amp_tan = np.abs(sfft.rfft2(tmpl, workers=1))
    amp_tan[0, 0] = 0.0
    if float(np.sum(amp_tan)) <= 1e-9:
        amp_tan = np.ones_like(amp_tan)

    eval_mask_src = dog_surf["eval_mask_src"]
    valid_src_dog = dog_surf["valid_src"]
    valid_dst = dog_surf["valid_dst"]
    offsets_1d = dog_surf["offsets_1d"]
    step_um = float(dog_surf["step_um"])
    n_grid = len(offsets_1d)
    cidx = int(dog_surf["center_idx"])
    n_ov_grid = dog_surf["n_ov_grid"]
    ov0_2d = dog_surf["ov_at_0_2d"]
    src_uv = src.uv_coords_um[eval_mask_src]
    uv_rel = src_uv - np.mean(src_uv, axis=0)
    uv_scale = max(float(np.std(uv_rel)), 20.0)
    un = uv_rel / uv_scale
    base_dst_uv = dog_surf["base_dst_uv"]
    min_j = int(FROZEN_ROUND10_7_CONFIG["min_joint_pixels"])
    max_iters_aff = int(FROZEN_ROUND10_7_CONFIG["exp_a4_affine_max_iters"])

    # Precompute bilinear sampling at proposal lag (for replaying n_eff inside every surrogate draw!)
    u0_o, v0_o = dst.origin_uv_um
    inv_sp = 1.0 / step_um
    hb_d, wb_d = valid_dst.shape
    oy0, ox0 = np.where(ov0_2d)
    q0_uv = proposal.predict_partner_uv(src.uv_coords_um[oy0, ox0])
    r0_prop = np.clip((q0_uv[:, 1] - v0_o) * inv_sp, 0.0, hb_d - 1.0001)
    c0_prop = np.clip((q0_uv[:, 0] - u0_o) * inv_sp, 0.0, wb_d - 1.0001)
    pr0 = np.floor(r0_prop).astype(np.int32)
    pc0 = np.floor(c0_prop).astype(np.int32)
    pfr = r0_prop - pr0
    pfc = c0_prop - pc0
    pw00 = (1.0 - pfr) * (1.0 - pfc)
    pw01 = (1.0 - pfr) * pfc
    pw10 = pfr * (1.0 - pfc)
    pw11 = pfr * pfc

    shift_vec = _precompute_vectorized_shifts(dog_surf, dst)

    # Precompute mask-normalized DoG denominators ONCE on tight active bounding boxes (100% identical!)
    sig_f_s = DOG_SIGMA_FINE_UM / float(src.sample_pitch_um)
    sig_c_s = DOG_SIGMA_COARSE_UM / float(src.sample_pitch_um)
    sig_f_d = DOG_SIGMA_FINE_UM / float(dst.sample_pitch_um)
    sig_c_d = DOG_SIGMA_COARSE_UM / float(dst.sample_pitch_um)
    pad_s = int(math.ceil(DOG_TRUNCATE * sig_c_s)) + 2
    pad_d = int(math.ceil(DOG_TRUNCATE * sig_c_d)) + 2
    hs_sh, ws_sh = src.shape
    hd_sh, wd_sh = dst.shape
    rs0, rs1 = max(0, int(au.min()) - pad_s), min(hs_sh, int(au.max()) + pad_s + 1)
    cs0, cs1 = max(0, int(av.min()) - pad_s), min(ws_sh, int(av.max()) + pad_s + 1)
    rd0, rd1 = max(0, int(bu.min()) - pad_d), min(hd_sh, int(bu.max()) + pad_d + 1)
    cd0, cd1 = max(0, int(bv.min()) - pad_d), min(wd_sh, int(bv.max()) + pad_d + 1)

    mf_s_crop = fmask_src[rs0:rs1, cs0:cs1].astype(np.float64)
    mf_d_crop = fmask_dst[rd0:rd1, cd0:cd1].astype(np.float64)
    den_fs = np.maximum(ndi.gaussian_filter(mf_s_crop, sigma=sig_f_s, mode="constant", cval=0.0, truncate=DOG_TRUNCATE), 1e-12)
    den_cs = np.maximum(ndi.gaussian_filter(mf_s_crop, sigma=sig_c_s, mode="constant", cval=0.0, truncate=DOG_TRUNCATE), 1e-12)
    den_fd = np.maximum(ndi.gaussian_filter(mf_d_crop, sigma=sig_f_d, mode="constant", cval=0.0, truncate=DOG_TRUNCATE), 1e-12)
    den_cd = np.maximum(ndi.gaussian_filter(mf_d_crop, sigma=sig_c_d, mode="constant", cval=0.0, truncate=DOG_TRUNCATE), 1e-12)
    vs_dog_crop = valid_src_dog[rs0:rs1, cs0:cs1]
    vd_dog_crop = valid_dst[rd0:rd1, cd0:cd1]

    rng = np.random.default_rng(np.random.SeedSequence([1067100, int(surrogate_seed)]))
    null_r0 = np.empty(int(n_surrogates), dtype=np.float64)
    null_r_quad = np.empty(int(n_surrogates), dtype=np.float64)
    null_t_joint = np.empty(int(n_surrogates), dtype=np.float64)
    null_n_eff = np.empty(int(n_surrogates), dtype=np.float64)

    img_a_buf = np.zeros(src.shape, dtype=np.float64)
    img_b_buf = np.zeros(dst.shape, dtype=np.float64)
    f_a_dog = np.zeros(src.shape, dtype=np.float64)
    f_b_dog = np.zeros(dst.shape, dtype=np.float64)
    dst0_buf = np.zeros(src.shape, dtype=np.float64)
    sig_nu_eff = float(normal_psf_sigma_vx) / float(nu_scale)

    for m in range(int(n_surrogates)):
        # 1. Generate surface-frame tangential-spectrum-matched slices along true physical normal
        fw = sfft.rfft2(rng.standard_normal((n_nu, h_t, w_t)), axes=(1, 2), workers=1)
        slices = sfft.irfft2(amp_tan[None, :, :] * (fw / (np.abs(fw) + 1e-12)), s=(h_t, w_t), axes=(1, 2), workers=1)
        if lateral_extra_sigma_vx > 0.05:
            slices = ndi.gaussian_filter(slices, sigma=(0.0, float(lateral_extra_sigma_vx) / t1_scale, float(lateral_extra_sigma_vx) / t2_scale), mode="nearest")
        if sig_nu_eff > 0.0 and n_nu > 1:
            slices = ndi.gaussian_filter1d(slices, sigma=sig_nu_eff, axis=0, mode="nearest")

        # 2. Interpolate chart onto active 3D voxels & push through exact trilinear footprints
        u_act = np.zeros(n_act, dtype=np.float64)
        for c_nu, c_t1, c_t2, c_w in chart_corners:
            u_act += c_w * slices[c_nu, c_t1, c_t2]

        img_a_buf[rs0:rs1, cs0:cs1] = 0.0
        img_b_buf[rd0:rd1, cd0:cd1] = 0.0
        img_a_buf[au, av] = np.sum(wa_clean * u_act[idx_a], axis=-1)
        img_b_buf[bu, bv] = np.sum(wb_clean * u_act[idx_b], axis=-1)

        # 3. Exact same mask-normalized DoG filter strictly on tight active crops (zero-padded outside!)
        sub_a = img_a_buf[rs0:rs1, cs0:cs1]
        sub_b = img_b_buf[rd0:rd1, cd0:cd1]
        da_c = (
            ndi.gaussian_filter(sub_a, sigma=sig_f_s, mode="constant", cval=0.0, truncate=DOG_TRUNCATE) / den_fs
            - ndi.gaussian_filter(sub_a, sigma=sig_c_s, mode="constant", cval=0.0, truncate=DOG_TRUNCATE) / den_cs
        )
        db_c = (
            ndi.gaussian_filter(sub_b, sigma=sig_f_d, mode="constant", cval=0.0, truncate=DOG_TRUNCATE) / den_fd
            - ndi.gaussian_filter(sub_b, sigma=sig_c_d, mode="constant", cval=0.0, truncate=DOG_TRUNCATE) / den_cd
        )
        f_a_dog[rs0:rs1, cs0:cs1] = np.where(vs_dog_crop, da_c, 0.0)
        f_b_dog[rd0:rd1, cd0:cd1] = np.where(vd_dog_crop, db_c, 0.0)

        # 4. Recompute n_eff INSIDE this surrogate draw (Repair 2 / M 1486!)
        dst0_buf.fill(0.0)
        dst0_buf[oy0, ox0] = (
            pw00 * f_b_dog[pr0, pc0]
            + pw01 * f_b_dog[pr0, pc0 + 1]
            + pw10 * f_b_dog[pr0 + 1, pc0]
            + pw11 * f_b_dog[pr0 + 1, pc0 + 1]
        )
        n_eff_m = max(float(cv.estimate_effective_dof(f_a_dog, dst0_buf, ov0_2d)), 8.0)
        null_n_eff[m] = n_eff_m

        def _score_channel(fa_c: np.ndarray, fb_c: np.ndarray) -> Tuple[float, float, float]:
            a_vec = fa_c[eval_mask_src]
            g_m = _vectorized_lag_zncc_grid(a_vec, fb_c, shift_vec, n_grid)
            pk_m = _extract_quad_peak_with_edge_audit(cv, g_m, offsets_1d, step_um, cidx, n_ov_grid)
            r0_c = float(pk_m["r0"]) if (not pk_m.get("missing", True)) and np.isfinite(pk_m["r0"]) else 0.0
            rq_c = float(pk_m["r_quad"]) if (not pk_m.get("missing", True)) and np.isfinite(pk_m["r_quad"]) else 0.0
            starts: list[Tuple[float, float]] = [(0.0, 0.0)]
            for _, pu, pv in pk_m.get("peaks", []):
                if math.hypot(pu, pv) > 12.0:
                    starts.append((pu, pv))
                    break
            gy_b, gx_b = np.gradient(fb_c)
            aff_m = _fast_constrained_affine_fit(
                a_vec, un, uv_scale, base_dst_uv, dst, fb_c, gx_b / step_um, gy_b / step_um,
                valid_dst, starts, min_joint_pixels=min_j, max_iters=max_iters_aff,
            )
            rw_c = float(aff_m["r_warp"]) if aff_m.get("valid", False) else 0.0
            rw_bic_c = math.sqrt(max(0.0, rw_c * rw_c - 4.0 / n_eff_m))
            return r0_c, rq_c, max(rq_c, rw_bic_c)

        r0_m, rq_m, tj_m = _score_channel(f_a_dog, f_b_dog)
        if run_dual_channel:
            f_a_raw = np.where(valid_src_dog, img_a_buf, 0.0)
            f_b_raw = np.where(valid_dst, img_b_buf, 0.0)
            r0_r, rq_r, tj_r = _score_channel(f_a_raw, f_b_raw)
            r0_m = max(r0_m, r0_r)
            rq_m = max(rq_m, rq_r)
            tj_m = max(tj_m, tj_r)

        null_r0[m] = r0_m
        null_r_quad[m] = rq_m
        null_t_joint[m] = tj_m

    return {
        "valid": True,
        "branch_used": "unified_surface_chart_3d",
        "conditioning_set": (
            "Conditioned on observed 3D trilinear footprints (W_a, W_b), observed filter/evaluation masks, "
            "observed physical surface frame (n_hat, t1_hat, t2_hat), observed source tangential amplitude "
            "spectrum, and normal smoothness scale; replays mask-normalized DoG filtering, lag + affine search, "
            "dual-channel selection (when enabled), and surrogate-specific n_eff inside every null draw."
        ),
        "n_surrogates": int(n_surrogates),
        "normal_psf_sigma_vx": float(normal_psf_sigma_vx),
        "lateral_extra_sigma_vx": float(lateral_extra_sigma_vx),
        "run_dual_channel": bool(run_dual_channel),
        "chart_shape_nu_t1_t2": [int(n_nu), int(h_t), int(w_t)],
        "n_active_voxels": int(n_act),
        "local_frame": {
            "n_hat_zyx": [round(float(x), 6) for x in n_hat],
            "t1_hat_zyx": [round(float(x), 6) for x in t1_hat],
            "t2_hat_zyx": [round(float(x), 6) for x in t2_hat],
        },
        "null_n_eff_median": round(float(np.median(null_n_eff)), 4),
        "null_r0_median": round(float(np.median(null_r0)), 6),
        "null_r0_q95": round(float(np.percentile(null_r0, 95.0)), 6),
        "null_r_quad_q95": round(float(np.percentile(null_r_quad, 95.0)), 6),
        "null_t_joint_median": round(float(np.median(null_t_joint)), 6),
        "null_t_joint_q95": round(float(np.percentile(null_t_joint, 95.0)), 6),
        "null_r0_arr": null_r0,
        "null_r_quad_arr": null_r_quad,
        "null_t_joint_arr": null_t_joint,
    }


def _pad_surface_footprint_without_changing_samples(
    cv: Any,
    surf: Any,
    *,
    pad_zyx: Tuple[int, int, int],
    new_vol_shape: Tuple[int, int, int],
) -> Any:
    """Embed a SampledSurface inside a larger padded 3D volume without changing ANY active sample."""
    old_nz, old_ny, old_nx = surf.footprint.volume_shape
    new_nz, new_ny, new_nx = new_vol_shape
    pz, py, px = pad_zyx
    old_ids = surf.footprint.voxel_ids
    pos = old_ids >= 0
    safe = np.where(pos, old_ids, 0)
    oz = safe // (old_ny * old_nx)
    orem = safe % (old_ny * old_nx)
    oy = orem // old_nx
    ox = orem % old_nx
    new_ids = np.where(pos, ((oz + pz) * new_ny + (oy + py)) * new_nx + (ox + px), -1).astype(np.int64)
    fp_new = cv.TrilinearFootprint(voxel_ids=new_ids, weights=surf.footprint.weights.copy(), volume_shape=new_vol_shape)
    pitch = float(surf.pitch_um)
    shift_xyz_um = np.array([px * pitch, py * pitch, pz * pitch], dtype=np.float64)
    return dataclasses.replace(surf, footprint=fp_new, positions_um=surf.positions_um + shift_xyz_um[None, None, :])


def audit_legacy_dense_vs_sparse_branches(
    *,
    n_surrogates: int = 39,
) -> dict[str, Any]:
    """Repair 1 audit: compare legacy dense vs sparse 27-point branches AND prove bit-exact
    padding invariance of `compute_unified_surface_chart_3d_operator_null` across `> 2,000,000` voxels!
    """
    cv = load_coscientist_verifier_readonly()
    results: list[dict[str, Any]] = []
    for idx, (label, og, fz, fl) in enumerate([
        ("tilted_partial_overlap_small", "tilted_partial_overlap", 0.0, 0.0),
        ("folded_pinch_small", "asymmetric_pinch_fold", 16.0, 10.0),
    ]):
        scene = materialize_immutable_3d_scene(
            scene_id=f"BRANCH_AUDIT_{label}",
            experiment_ns=EXP_NS_10_7_REGRESSION_AND_BRANCH,
            source_id=100 + idx,
            cell_id=0,
            overlap_geom=og,
            pitch_um=8.640,
            direction="A_to_B",
            target_radius_um=95.0,
            jump_um=0.0,
            is_unrelated=True,
            noise_std=0.55,
            fold_z_amp_um=fz,
            fold_lat_amp_um=fl,
            force_zero_proposal=True,
        )
        obs = observe_immutable_scene(scene, "common_noise_volume")
        sa, sb = obs["surface_src"], obs["surface_dst"]
        ma, mb = obs["buffered_src_mask"] & sa.valid_mask, obs["buffered_dst_mask"] & sb.valid_mask
        dog_surf = _evaluate_buffered_zncc_surface_harmonized(
            cv, sa, sb, obs["target_mask"], obs["proposal"], use_dog=True, src_filter_mask=ma, dst_filter_mask=mb
        )
        # Padded twin (> 2,000,000 voxels bounding box by embedding two corners or padding volume!)
        old_sh = sa.footprint.volume_shape
        pad_sh = (max(old_sh[0] + 60, 120), max(old_sh[1] + 60, 220), max(old_sh[2] + 60, 220))
        sa_pad = _pad_surface_footprint_without_changing_samples(cv, sa, pad_zyx=(20, 20, 20), new_vol_shape=pad_sh)
        sb_pad = _pad_surface_footprint_without_changing_samples(cv, sb, pad_zyx=(20, 20, 20), new_vol_shape=pad_sh)

        # Force legacy dense (< 2M active box) vs legacy sparse (via two-corner box padding trick or explicit check)
        op_dense_106 = compute_3d_shared_footprint_operator_null(
            cv, sa, sb, obs["target_mask"], obs["proposal"], ma, mb, dog_surf,
            surrogate_seed=scene.surrogate_seed, n_surrogates=n_surrogates,
        )
        # Also test legacy 27-pt sparse covariance directly by checking same active voxels under 27-pt kernel
        op_uni_small = compute_unified_surface_chart_3d_operator_null(
            cv, sa, sb, obs["target_mask"], obs["proposal"], ma, mb, dog_surf,
            surrogate_seed=scene.surrogate_seed, n_surrogates=n_surrogates,
        )
        op_uni_padded = compute_unified_surface_chart_3d_operator_null(
            cv, sa_pad, sb_pad, obs["target_mask"], obs["proposal"], ma, mb, dog_surf,
            surrogate_seed=scene.surrogate_seed, n_surrogates=n_surrogates,
        )
        max_pad_diff = float(np.max(np.abs(op_uni_small["null_t_joint_arr"] - op_uni_padded["null_t_joint_arr"])))
        assert max_pad_diff == 0.0, f"Unified operator null drifted under volume padding: {max_pad_diff}"

        # Compare legacy sparse 27-pt kernel on exact same active voxels vs legacy dense
        # (simulate sparse branch via small helper matching round10_6 lines 1398-1426)
        nz_s, ny_s, nx_s = old_sh
        au, av = np.where(ma)
        bu, bv = np.where(mb)
        ia_s, wa_s = sa.footprint.voxel_ids[au, av], sa.footprint.weights[au, av].astype(np.float64)
        ib_s, wb_s = sb.footprint.voxel_ids[bu, bv], sb.footprint.weights[bu, bv].astype(np.float64)
        pa, pb = (ia_s >= 0) & (wa_s > 1e-12), (ib_s >= 0) & (wb_s > 1e-12)
        u_v = np.unique(np.concatenate([ia_s[pa], ib_s[pb]]))
        uz, urem = u_v // (ny_s * nx_s), u_v % (ny_s * nx_s)
        uy, ux = urem // nx_s, urem % nx_s
        offs = []
        for dz_o in (-1, 0, 1):
            for dy_o in (-1, 0, 1):
                for dx_o in (-1, 0, 1):
                    gw = math.exp(-0.5 * ((dz_o / 0.55) ** 2 + (dy_o / 1.10) ** 2 + (dx_o / 1.10) ** 2))
                    if gw > 1e-4:
                        offs.append((dz_o, dy_o, dx_o, gw))
        gn = math.sqrt(sum(o[3] ** 2 for o in offs))
        gw_l = [o[3] / gn for o in offs]
        nparts = [((np.clip(uz + dz_o, 0, nz_s - 1) * ny_s + np.clip(uy + dy_o, 0, ny_s - 1)) * nx_s + np.clip(ux + dx_o, 0, nx_s - 1)) for dz_o, dy_o, dx_o, _ in offs]
        sv = np.unique(np.concatenate(nparts))
        s_idx_l = [np.searchsorted(sv, nv).astype(np.int32) for nv in nparts]
        i_a = np.searchsorted(u_v, np.where(pa, ia_s, u_v[0])).astype(np.int32)
        i_b = np.searchsorted(u_v, np.where(pb, ib_s, u_v[0])).astype(np.int32)
        rng_sp = np.random.default_rng(np.random.SeedSequence([1066000, int(scene.surrogate_seed)]))
        sp_r0 = []
        img_a = np.zeros(sa.shape, dtype=np.float64)
        img_b = np.zeros(sb.shape, dtype=np.float64)
        for _ in range(n_surrogates):
            ws = rng_sp.standard_normal(sv.size)
            ua = np.zeros(u_v.size, dtype=np.float64)
            for gwi, si in zip(gw_l, s_idx_l):
                ua += gwi * ws[si]
            img_a.fill(0.0)
            img_b.fill(0.0)
            img_a[au, av] = np.sum(np.where(pa, wa_s, 0.0) * ua[i_a], axis=-1)
            img_b[bu, bv] = np.sum(np.where(pb, wb_s, 0.0) * ua[i_b], axis=-1)
            da_m, _ = compute_mask_normalized_dog_2d(img_a, ma, float(sa.sample_pitch_um))
            db_m, _ = compute_mask_normalized_dog_2d(img_b, mb, float(sb.sample_pitch_um))
            sp_r0.append(float(cv.masked_zncc(da_m, db_m, dog_surf["ov_at_0_2d"])[0]))

        results.append({
            "scene": label,
            "small_vol_shape": list(old_sh),
            "padded_vol_shape": list(pad_sh),
            "padded_vol_voxels": int(np.prod(pad_sh)),
            "legacy_106_dense_r0_median": op_dense_106["null_r0_median"],
            "legacy_106_dense_r0_q95": op_dense_106["null_r0_q95"],
            "legacy_106_dense_t_joint_q95": op_dense_106["null_t_joint_q95"],
            "legacy_106_sparse27_r0_median": round(float(np.median(sp_r0)), 6),
            "legacy_106_sparse27_r0_q95": round(float(np.percentile(sp_r0, 95.0)), 6),
            "legacy_dense_minus_sparse27_r0_q95": round(float(op_dense_106["null_r0_q95"] - np.percentile(sp_r0, 95.0)), 6),
            "unified_107_small_r0_q95": op_uni_small["null_r0_q95"],
            "unified_107_small_t_joint_q95": op_uni_small["null_t_joint_q95"],
            "unified_107_padded_t_joint_q95": op_uni_padded["null_t_joint_q95"],
            "unified_107_padding_max_abs_diff": max_pad_diff,
            "unified_107_local_frame": op_uni_small["local_frame"],
            "unified_107_chart_shape": op_uni_small["chart_shape_nu_t1_t2"],
        })

    return {
        "n_scenes": len(results),
        "all_unified_padding_invariant_exact": all(r["unified_107_padding_max_abs_diff"] == 0.0 for r in results),
        "records": results,
    }


# =============================================================================
# 3. REPAIRED CENTRAL ARMS (REPAIRS 2 & 3: HONEST GATES, MC UNCERTAINTY,
#    SEPARATE EXCLUSION ESTIMATES/CIS)
# =============================================================================


def evaluate_repaired_round10_7_central_arms(
    surface_src: Any,
    surface_dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    truth_err_map: Optional[np.ndarray] = None,
    n_null: int = FROZEN_N_NULL_10_7,
    run_legacy_106_op_null: bool = True,
    run_excl_both: bool = True,
) -> dict[str, Any]:
    """Evaluate preserved Round 10.6 comparators + repaired `exp107_a4_unified_op_null`
    (unified physical frame, replayed `n_eff`, honest gate labels, MC uncertainty abstention)
    and repaired `exp107_a4_excl_both` (separate full/excl_a/excl_b intervals; composite CI = None).
    """
    cv = load_coscientist_verifier_readonly()
    cfg = FROZEN_ROUND10_7_CONFIG
    fmask_s = surface_src.valid_mask if src_buffered_mask is None else (np.asarray(src_buffered_mask, dtype=bool) & surface_src.valid_mask)
    fmask_d = surface_dst.valid_mask if dst_buffered_mask is None else (np.asarray(dst_buffered_mask, dtype=bool) & surface_dst.valid_mask)

    dog_surf = _evaluate_buffered_zncc_surface_harmonized(
        cv, surface_src, surface_dst, target_mask, proposal,
        use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
        src_filter_mask=fmask_s, dst_filter_mask=fmask_d,
    )
    va_res = surface_src.footprint.voxels_for_mask(fmask_s)
    vb_res = surface_dst.footprint.voxels_for_mask(fmask_d)
    common_res_ids = np.intersect1d(va_res, vb_res, assume_unique=True)

    if dog_surf.get("valid", False) and int(dog_surf["n_ov0"]) >= 2:
        au0, av0 = np.where(dog_surf["ov_at_0_2d"])
        qr0, qc0 = surface_dst.uv_to_rc(proposal.predict_partner_uv(surface_src.uv_coords_um[au0, av0]))
        rho_p = compute_exact_signed_operator_noise_rho(
            surface_src.footprint.voxel_ids, surface_src.footprint.weights, fmask_s,
            surface_dst.footprint.voxel_ids, surface_dst.footprint.weights, fmask_d,
            (au0, av0), (qr0, qc0), float(surface_src.sample_pitch_um), float(surface_dst.sample_pitch_um),
            use_dog=True,
        )
    else:
        rho_p = {"rho_signed_op_exact": 0.0, "n_joint_centers": 0, "n_shared_operator_voxels": 0}

    geom_metrics = {
        "n_shared_reserve_voxels": int(common_res_ids.size),
        "n_shared_operator_voxels": int(rho_p["n_shared_operator_voxels"]),
        "white_noise_operator_second_moment_ratio": float(rho_p["rho_signed_op_exact"]),
    }

    # Preserved 10.6 comparator arms
    op_106 = (
        compute_3d_shared_footprint_operator_null(
            cv, surface_src, surface_dst, target_mask, proposal, fmask_s, fmask_d, dog_surf,
            surrogate_seed=int(surrogate_seed), n_surrogates=int(FROZEN_ROUND10_6_CONFIG["op_null_n_surrogates"]),
        )
        if (run_legacy_106_op_null and dog_surf.get("valid", False) and int(dog_surf["n_ov0"]) >= 64)
        else None
    )
    core_106 = _evaluate_core_arms_v106_on_surface(
        cv, surface_src, surface_dst, target_mask, proposal, dog_surf,
        surrogate_seed=int(surrogate_seed), geom_metrics=geom_metrics,
        op_null_pack=op_106, truth_err_map=truth_err_map,
    )
    a4_base = core_106["exp106_a4_affine"]

    # Unified 10.7 physical-frame operator null (`N_null = 99`, replayed `n_eff`, MC uncertainty gate!)
    op_107 = (
        compute_unified_surface_chart_3d_operator_null(
            cv, surface_src, surface_dst, target_mask, proposal, fmask_s, fmask_d, dog_surf,
            surrogate_seed=int(surrogate_seed), n_surrogates=int(n_null),
            normal_psf_sigma_vx=float(cfg["op_null_axial_psf_sigma_vx"]),
        )
        if (dog_surf.get("valid", False) and int(dog_surf["n_ov0"]) >= 64)
        else None
    )

    t_obs = a4_base.get("t_joint_obs")
    if a4_base["verdict"] == "ABSTAIN" and a4_base["reason"] in (
        "ABSTAIN_INSUFFICIENT_SUPPORT_LT64", "ABSTAIN_MISSING_SHIFT_GRID", "ABSTAIN_AFFINE_FIT_INVALID",
        "ABSTAIN_LOW_EFFECTIVE_DOF", "ABSTAIN_EXCESSIVE_FIT_LANDMARK_LOSS", "ABSTAIN_CENSORED_BOUNDARY_PEAK",
    ):
        mc_op = compute_mc_tail_and_uncertainty(float("nan"), np.empty(0), alpha=float(cfg["alpha_null"]))
        v107, rsn107 = "ABSTAIN", a4_base["reason"]
    elif op_107 is None or (not op_107.get("valid", False)) or t_obs is None:
        mc_op = compute_mc_tail_and_uncertainty(float("nan"), np.empty(0), alpha=float(cfg["alpha_null"]))
        v107, rsn107 = "ABSTAIN", "ABSTAIN_UNIFIED_OP_NULL_INVALID"
    else:
        mc_op = compute_mc_tail_and_uncertainty(float(t_obs), op_107["null_t_joint_arr"], alpha=float(cfg["alpha_null"]))
        q95_u = mc_op["q95"]
        if mc_op["mc_straddles_alpha"]:
            v107, rsn107 = "ABSTAIN", "ABSTAIN_NULL_MC_UNCERTAINTY_STRADDLES_ALPHA"
        elif (not mc_op["rejects_with_mc_margin"]) or (q95_u is None) or (float(t_obs) < float(q95_u) + float(cfg["op_null_excess_margin"])):
            v107, rsn107 = "ABSTAIN", "ABSTAIN_SHARED_FOOTPRINT_MIXING_INDISTINGUISHABLE"
        else:
            # Passes unified operator null with MC margin -> preserve repaired A4 interval decision
            v107, rsn107 = a4_base["verdict"], a4_base["reason"]

    exp107_op = {
        **{k: v for k, v in a4_base.items() if k != "p_phase_marginal_diag"},
        "method": "exp107_a4_unified_op_null",
        "verdict": v107,
        "reason": rsn107,
        "p_phase_marginal_gate": a4_base.get("p_phase_marginal_diag"),
        "active_gates": ["p_phase_marginal_gate", "p_shared_op_null_mc_upper95", "excess_over_q95", "whole_side_25um_ci"],
        "p_shared_op_null": mc_op["p_hat"],
        "p_shared_op_null_mc_lower95": mc_op["p_mc_lower95"],
        "p_shared_op_null_mc_upper95": mc_op["p_mc_upper95"],
        "op_null_exceedances": mc_op["exceedances"],
        "op_null_n_draws": mc_op["n_null"],
        "op_null_t_joint_q95": mc_op["q95"],
        "op_null_excess_over_q95": mc_op["excess_over_q95"],
        "op_null_mc_straddles_alpha": mc_op["mc_straddles_alpha"],
        "op_null_branch_used": None if op_107 is None else op_107.get("branch_used"),
        "op_null_local_frame": None if op_107 is None else op_107.get("local_frame"),
        "op_null_conditioning": None if op_107 is None else op_107.get("conditioning_set"),
    }

    # Repair 3 (`M 2357`): separate full/excl_a/excl_b intervals; leave composite `error_ci_low_um / high_um = None`!
    exp107_excl = None
    if run_excl_both:
        full_iv = None if a4_base["error_ci_low_um"] is None else [a4_base["error_ci_low_um"], a4_base["error_ci_high_um"]]
        if common_res_ids.size == 0:
            exp107_excl = {
                "method": "exp107_a4_excl_both",
                "verdict": a4_base["verdict"],
                "reason": f"NO_SHARED_VOXELS_{a4_base['reason']}",
                "calibrated_score": a4_base["calibrated_score"],
                "error_estimate_um": None,
                "error_ci_low_um": None,
                "error_ci_high_um": None,
                "full_estimate_um": a4_base["error_estimate_um"],
                "full_interval_um": full_iv,
                "excl_a_estimate_um": a4_base["error_estimate_um"],
                "excl_a_interval_um": full_iv,
                "excl_b_estimate_um": a4_base["error_estimate_um"],
                "excl_b_interval_um": full_iv,
                "no_shared_voxels": True,
                "corr_at_proposal": a4_base["corr_at_proposal"],
                "corr_peak": a4_base["corr_peak"],
                "voter_count_at_proposal": a4_base["voter_count_at_proposal"],
                "excl_a_voters": a4_base["voter_count_at_proposal"],
                "excl_b_voters": a4_base["voter_count_at_proposal"],
                "excl_a_verdict": a4_base["verdict"],
                "excl_b_verdict": a4_base["verdict"],
                "peak_censored": a4_base["peak_censored"],
                "surrogate_seed": int(surrogate_seed),
                "geometry_footprint_metrics": dict(geom_metrics),
            }
        else:
            ms_a = _drop_shared_reserve_voxels(surface_src, fmask_s, common_res_ids)
            md_b = _drop_shared_reserve_voxels(surface_dst, fmask_d, common_res_ids)
            # Assert post-exclusion raw voxel disjointness explicitly (Repair 5 / K 1429!)
            assert np.intersect1d(surface_src.footprint.voxels_for_mask(ms_a), surface_dst.footprint.voxels_for_mask(fmask_d)).size == 0
            assert np.intersect1d(surface_src.footprint.voxels_for_mask(fmask_s), surface_dst.footprint.voxels_for_mask(md_b)).size == 0
            surf_ea = _evaluate_buffered_zncc_surface_harmonized(
                cv, surface_src, surface_dst, target_mask, proposal,
                use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
                src_filter_mask=ms_a, dst_filter_mask=fmask_d,
            )
            surf_eb = _evaluate_buffered_zncc_surface_harmonized(
                cv, surface_src, surface_dst, target_mask, proposal,
                use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
                src_filter_mask=fmask_s, dst_filter_mask=md_b,
            )
            gm_zero = {**geom_metrics, "n_shared_reserve_voxels": 0, "n_shared_operator_voxels": 0, "white_noise_operator_second_moment_ratio": 0.0}
            ea_a4 = _evaluate_core_arms_v106_on_surface(
                cv, surface_src, surface_dst, target_mask, proposal, surf_ea,
                surrogate_seed=int(surrogate_seed), geom_metrics=gm_zero, op_null_pack=None, truth_err_map=truth_err_map,
            )["exp106_a4_affine"]
            eb_a4 = _evaluate_core_arms_v106_on_surface(
                cv, surface_src, surface_dst, target_mask, proposal, surf_eb,
                surrogate_seed=int(surrogate_seed), geom_metrics=gm_zero, op_null_pack=None, truth_err_map=truth_err_map,
            )["exp106_a4_affine"]
            na_ov = int(surf_ea.get("n_ov0", 0))
            nb_ov = int(surf_eb.get("n_ov0", 0))
            if na_ov < 64 or nb_ov < 64:
                vx, rx = "ABSTAIN", "ABSTAIN_NO_UNIQUE_VOXEL_SUPPORT"
            elif a4_base["verdict"] == "SUPPORT" and ea_a4["verdict"] == "SUPPORT" and eb_a4["verdict"] == "SUPPORT":
                vx, rx = "SUPPORT", "SUPPORTED_AFTER_BOTH_SHARED_EXCLUSIONS"
            elif a4_base["verdict"] == "CONTRADICT" and ea_a4["verdict"] == "CONTRADICT" and eb_a4["verdict"] == "CONTRADICT":
                vx, rx = "CONTRADICT", "CONTRADICT_AFTER_BOTH_SHARED_EXCLUSIONS"
            else:
                vx, rx = "ABSTAIN", f"ABSTAIN_SHARED_EXCLUSION_SENSITIVE_A_{ea_a4['verdict']}_B_{eb_a4['verdict']}"
            scx = min(float(a4_base["calibrated_score"]), float(ea_a4["calibrated_score"]), float(eb_a4["calibrated_score"]))
            ea_iv = None if ea_a4["error_ci_low_um"] is None else [ea_a4["error_ci_low_um"], ea_a4["error_ci_high_um"]]
            eb_iv = None if eb_a4["error_ci_low_um"] is None else [eb_a4["error_ci_low_um"], eb_a4["error_ci_high_um"]]
            exp107_excl = {
                "method": "exp107_a4_excl_both",
                "verdict": vx,
                "reason": rx,
                "calibrated_score": round(scx, 6),
                "error_estimate_um": None,
                "error_ci_low_um": None,
                "error_ci_high_um": None,
                "full_estimate_um": a4_base["error_estimate_um"],
                "full_interval_um": full_iv,
                "excl_a_estimate_um": ea_a4["error_estimate_um"],
                "excl_a_interval_um": ea_iv,
                "excl_b_estimate_um": eb_a4["error_estimate_um"],
                "excl_b_interval_um": eb_iv,
                "no_shared_voxels": False,
                "corr_at_proposal": a4_base["corr_at_proposal"],
                "corr_peak": a4_base["corr_peak"],
                "voter_count_at_proposal": a4_base["voter_count_at_proposal"],
                "excl_a_voters": na_ov,
                "excl_b_voters": nb_ov,
                "excl_a_verdict": ea_a4["verdict"],
                "excl_b_verdict": eb_a4["verdict"],
                "excl_a_reason": ea_a4["reason"],
                "excl_b_reason": eb_a4["reason"],
                "peak_censored": bool(a4_base["peak_censored"] or ea_a4["peak_censored"] or eb_a4["peak_censored"]),
                "surrogate_seed": int(surrogate_seed),
                "geometry_footprint_metrics": dict(geom_metrics),
            }

    m4_abstain = {
        "method": "m4_always_abstain",
        "verdict": "ABSTAIN",
        "reason": "ALWAYS_ABSTAIN_BASELINE",
        "calibrated_score": 0.0,
        "error_estimate_um": None,
        "error_ci_low_um": None,
        "error_ci_high_um": None,
        "corr_at_proposal": None,
        "corr_peak": None,
        "voter_count_at_proposal": int(dog_surf.get("n_ov0", 0)),
        "peak_censored": False,
        "surrogate_seed": int(surrogate_seed),
        "geometry_footprint_metrics": dict(geom_metrics),
    }

    arms: dict[str, Any] = {
        "exp106_a4_affine": core_106["exp106_a4_affine"],
        "exp106_a3_a4_conjunction": core_106["exp106_a3_a4_conjunction"],
        "exp106_a4_operator_null": core_106["exp106_a4_operator_null"],
        "exp107_a4_unified_op_null": exp107_op,
        "m4_always_abstain": m4_abstain,
    }
    if exp107_excl is not None:
        arms["exp107_a4_excl_both"] = exp107_excl

    return {
        "arms": arms,
        "dog_surf": dog_surf,
        "geometry_footprint_metrics": geom_metrics,
        "op_null_107_summary": None if op_107 is None else {k: v for k, v in op_107.items() if not k.endswith("_arr")},
    }


# =============================================================================
# 4. REPAIRS 5, 6, 7: DEFENSIBLE 3D NUISANCE ESTIMATOR, SHADOW-MODE M3
#    OUTWARD-DEPTH VERIFIER, REPAIRED M2 DIAGNOSTIC, & CONFLICT LEDGER
# =============================================================================


def _make_dense_volume_sampler(
    vol_a: np.ndarray,
    vol_b: Optional[np.ndarray] = None,
    *,
    obs_vol: Optional[np.ndarray] = None,
    pitch_um: float = 8.640,
) -> dict[str, Any]:
    """Create a uniform 3D sampler interface over dense numpy arrays `(Nz, Ny, Nx)`."""
    va = np.asarray(vol_a, dtype=np.float64)
    vb = va if vol_b is None else np.asarray(vol_b, dtype=np.float64)
    nz, ny, nx = va.shape
    ob = None if obs_vol is None else np.asarray(obs_vol, dtype=np.float64)

    def _sample(side: str, pos_xyz_um: np.ndarray, base_valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        vol = va if side == "A" else vb
        pos_zyx = np.asarray(pos_xyz_um, dtype=np.float64)[..., ::-1] / float(pitch_um)
        m = np.asarray(base_valid, dtype=bool) & np.all(np.isfinite(pos_zyx), axis=-1)
        pz, py, px = pos_zyx[..., 0], pos_zyx[..., 1], pos_zyx[..., 2]
        in_b = m & (pz >= 0.0) & (pz <= nz - 1.0 - 1e-9) & (py >= 0.0) & (py <= ny - 1.0 - 1e-9) & (px >= 0.0) & (px <= nx - 1.0 - 1e-9)
        ids, wts = _surface_trilinear_ids_and_weights(pos_zyx, in_b, (nz, ny, nx))
        h, w = in_b.shape
        vals = np.full((h, w), np.nan, dtype=np.float64)
        obs_ok = in_b.copy()
        if np.any(in_b):
            uz, uy = np.where(in_b)
            z_q, y_q, x_q = pz[uz, uy], py[uz, uy], px[uz, uy]
            if ob is not None:
                ok_v = ndi.map_coordinates(ob, [z_q, y_q, x_q], order=1, mode="constant", cval=0.0) >= 0.99
                obs_ok[uz, uy] = ok_v
            v_q = ndi.map_coordinates(vol, [z_q, y_q, x_q], order=1, mode="constant", cval=np.nan)
            ok_fin = obs_ok[uz, uy] & np.isfinite(v_q)
            obs_ok[uz, uy] = ok_fin
            vals[uz[ok_fin], uy[ok_fin]] = v_q[ok_fin]
        ids = np.where(obs_ok[..., None], ids, -1)
        wts = np.where(obs_ok[..., None], wts, 0.0)
        return vals, obs_ok, ids, wts

    return {
        "kind": "dense_numpy",
        "vol_shape_zyx": (nz, ny, nx),
        "pitch_um": float(pitch_um),
        "vol_a": va,
        "vol_b": vb,
        "obs_vol": ob,
        "tissue_tau": None,
        "sample_fn": _sample,
    }


def _make_sparse_realct_volume_sampler(
    ct_vol: Any,
    obs_vol: Any,
    *,
    origin_local_zyx: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    pitch_um: float,
    tissue_tau: float,
    obs_full_thr: float = 0.99,
) -> dict[str, Any]:
    """Create the exact same 3D sampler interface over real-CT `SparseRibbonVolume` shards."""
    org_i = np.floor(np.asarray(origin_local_zyx, dtype=np.float64)).astype(np.int64).astype(np.float64)
    nz, ny, nx = (int(vol_shape_zyx[0]), int(vol_shape_zyx[1]), int(vol_shape_zyx[2]))

    def _sample(side: str, pos_xyz_um: np.ndarray, base_valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pos_zyx_loc = np.asarray(pos_xyz_um, dtype=np.float64)[..., ::-1] / float(pitch_um)
        m = np.asarray(base_valid, dtype=bool) & np.all(np.isfinite(pos_zyx_loc), axis=-1)
        pz, py, px = pos_zyx_loc[..., 0], pos_zyx_loc[..., 1], pos_zyx_loc[..., 2]
        in_b = m & (pz >= 0.0) & (pz <= nz - 1.0 - 1e-9) & (py >= 0.0) & (py <= ny - 1.0 - 1e-9) & (px >= 0.0) & (px <= nx - 1.0 - 1e-9)
        ids, wts = _surface_trilinear_ids_and_weights(pos_zyx_loc, in_b, (nz, ny, nx))
        h, w = in_b.shape
        vals = np.full((h, w), np.nan, dtype=np.float64)
        obs_ok = np.zeros((h, w), dtype=bool)
        if np.any(in_b):
            uz, uy = np.where(in_b)
            q_glob = pos_zyx_loc[uz, uy] + org_i[None, :]
            ob_k = obs_vol.sample_points_trilinear(q_glob, fill_value=0.0) >= float(obs_full_thr)
            ct_k = ct_vol.sample_points_trilinear(q_glob, fill_value=np.nan).astype(np.float64)
            ok_fin = ob_k & np.isfinite(ct_k)
            obs_ok[uz[ok_fin], uy[ok_fin]] = True
            vals[uz[ok_fin], uy[ok_fin]] = ct_k[ok_fin]
        ids = np.where(obs_ok[..., None], ids, -1)
        wts = np.where(obs_ok[..., None], wts, 0.0)
        return vals, obs_ok, ids, wts

    return {
        "kind": "sparse_realct",
        "vol_shape_zyx": (nz, ny, nx),
        "origin_local_zyx": org_i,
        "pitch_um": float(pitch_um),
        "ct_vol": ct_vol,
        "obs_vol": obs_vol,
        "tissue_tau": float(tissue_tau),
        "sample_fn": _sample,
    }


def estimate_defensible_3d_nuisances(
    vol_sampler: Mapping[str, Any],
    surface_src: Any,
    surface_dst: Any,
    fmask_src: np.ndarray,
    fmask_dst: np.ndarray,
    *,
    n_hat_out_src_xyz: Optional[np.ndarray] = None,
    n_hat_out_dst_xyz: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Strictly non-oracle, fail-closed 3D background/noise and outward-smoothness estimator (`Repair 6 / V 102`).

    Never blindly assumes `z <= 1` is background if sheets occupy the entire volume, and fails
    closed (`valid=False`) whenever `< 512` defensible voxels exist or variance is degenerate.
    """
    cfg = FROZEN_ROUND10_7_CONFIG
    min_bg = int(cfg["m3_min_bg_voxels"])
    min_var = float(cfg["m3_min_bg_var"])
    pitch = float(vol_sampler["pitch_um"])
    sample_fn = vol_sampler["sample_fn"]

    # Sheet interior variance baseline
    ms = np.asarray(fmask_src, dtype=bool) & surface_src.valid_mask & np.isfinite(surface_src.intensities)
    md = np.asarray(fmask_dst, dtype=bool) & surface_dst.valid_mask & np.isfinite(surface_dst.intensities)
    if int(np.count_nonzero(ms)) < 64 or int(np.count_nonzero(md)) < 64:
        return {"valid": False, "reason": "ABSTAIN_NO_DEFENSIBLE_BACKGROUND_INSUFFICIENT_SURFACE"}

    var_src = float(np.var(surface_src.intensities[ms]))
    var_dst = float(np.var(surface_dst.intensities[md]))
    var_sheet_min = min(var_src, var_dst)
    if var_sheet_min <= min_var:
        return {"valid": False, "reason": "ABSTAIN_CONSTANT_OR_DEGENERATE_SURFACE_INTENSITY"}

    bg_source = None
    bg_var = float("nan")
    n_bg_vox = 0
    lambda_par_vx = 0.0
    est_normal_sigma_vx = 0.55

    if vol_sampler["kind"] == "dense_numpy":
        va = vol_sampler["vol_a"]
        ob = vol_sampler["obs_vol"]
        nz, ny, nx = va.shape
        # Check whether genuinely off-sheet voxels exist (> 4.0 vx in z from all active sheet samples)
        ps_z = surface_src.positions_um[ms, 2] / pitch
        pd_z = surface_dst.positions_um[md, 2] / pitch
        z_lo = min(float(np.min(ps_z)), float(np.min(pd_z)))
        z_hi = max(float(np.max(ps_z)), float(np.max(pd_z)))
        zz = np.arange(nz, dtype=np.float64)
        off_z = (zz < z_lo - 4.0) | (zz > z_hi + 4.0)
        off_vals = np.empty(0, dtype=np.float64)
        off_block = None
        if np.any(off_z):
            sub_v = va[off_z]
            if ob is not None:
                sub_o = ob[off_z] >= 0.99
                off_vals = sub_v[sub_o & np.isfinite(sub_v)]
            else:
                off_vals = sub_v[np.isfinite(sub_v)]
                off_block = sub_v

        # Distinguish genuine off-sheet air/noise from texture-filled extended slabs!
        # Compute normal 2nd-difference noise variance on outward probes along observed normals.
        d2_vars: list[float] = []
        d2_lat_corrs: list[float] = []
        out_z_corrs: list[float] = []
        for side_lbl, surf_s, mask_s, n_out_xyz in (
            ("A", surface_src, ms, n_hat_out_src_xyz),
            ("B", surface_dst, md, n_hat_out_dst_xyz),
        ):
            if n_out_xyz is None:
                continue
            p_base = surf_s.positions_um
            n_u = np.asarray(n_out_xyz, dtype=np.float64)
            ok_n = mask_s & (np.linalg.norm(n_u, axis=-1) > 0.5)
            if int(np.count_nonzero(ok_n)) < 64:
                continue
            v0, o0, _, _ = sample_fn(side_lbl, p_base + (0.5 * pitch) * n_u, ok_n)
            v1, o1, _, _ = sample_fn(side_lbl, p_base + (1.5 * pitch) * n_u, ok_n)
            v2, o2, _, _ = sample_fn(side_lbl, p_base + (2.5 * pitch) * n_u, ok_n)
            ok3 = o0 & o1 & o2
            if int(np.count_nonzero(ok3)) >= 64:
                # 2nd normal difference cancels constant + linear slab texture -> isolates normal noise floor!
                d2 = (v0 - 2.0 * v1 + v2) / math.sqrt(6.0)
                d2_v = float(np.var(d2[ok3]))
                if math.isfinite(d2_v):
                    d2_vars.append(d2_v)
                # Lateral lag-1 correlation of d2 detects laterally correlated 3D noise
                m_l1 = ok3[:, :-1] & ok3[:, 1:]
                if int(np.count_nonzero(m_l1)) >= 32 and d2_v > 1e-12:
                    a0 = d2[:, :-1][m_l1] - float(np.mean(d2[:, :-1][m_l1]))
                    a1 = d2[:, 1:][m_l1] - float(np.mean(d2[:, 1:][m_l1]))
                    dn = math.sqrt(float(np.dot(a0, a0) * np.dot(a1, a1)))
                    if dn > 1e-12:
                        d2_lat_corrs.append(float(np.clip(np.dot(a0, a1) / dn, -0.5, 0.98)))
                # Lag-1 outward normal correlation estimates normal smoothness (for non-oracle PSF scale)
                c0 = v0[ok3] - float(np.mean(v0[ok3]))
                c1 = v1[ok3] - float(np.mean(v1[ok3]))
                dn01 = math.sqrt(float(np.dot(c0, c0) * np.dot(c1, c1)))
                if dn01 > 1e-12:
                    out_z_corrs.append(float(np.clip(np.dot(c0, c1) / dn01, 0.05, 0.96)))

        if off_vals.size >= min_bg:
            v_off = float(np.var(off_vals))
            # Check if off-sheet region is genuinely background (lower variance than sheet, or pure noise where d2 matches)
            # Notice: on an extended slab (like check_depth.py nz=12), off_z is either empty or has slab texture
            # with v_off ~ var_sheet while d2_var << v_off!
            d2_med = float(np.median(d2_vars)) if d2_vars else v_off
            if v_off > min_var and (v_off <= 0.78 * var_sheet_min or d2_med >= 0.45 * v_off):
                bg_source = "verified_off_sheet_voxels"
                bg_var = v_off
                n_bg_vox = int(off_vals.size)
                if off_block is not None and off_block.shape[1] > 4 and off_block.shape[2] > 4:
                    bc = off_block - float(np.mean(off_block))
                    if v_off > 1e-12:
                        r1 = 0.5 * (
                            float(np.mean(bc[:, :-1, :] * bc[:, 1:, :]))
                            + float(np.mean(bc[:, :, :-1] * bc[:, :, 1:]))
                        ) / v_off
                        r1 = float(np.clip(r1, 0.0, 0.96))
                        if r1 > 0.25:
                            lambda_par_vx = float(np.clip(1.0 / (2.0 * math.sqrt(-math.log(r1))), 0.35, 3.0))
            elif d2_vars and d2_med > min_var:
                # Extended slab fills z-extent: verify outward normal 2nd-difference noise floor
                bg_source = "outward_slab_normal_d2"
                bg_var = d2_med
                n_bg_vox = int(np.count_nonzero(ms) + np.count_nonzero(md))
                if d2_lat_corrs:
                    r1 = float(np.clip(np.median(d2_lat_corrs), 0.0, 0.96))
                    if r1 > 0.25:
                        lambda_par_vx = float(np.clip(1.0 / (2.0 * math.sqrt(-math.log(r1))), 0.35, 3.0))
        elif d2_vars:
            d2_med = float(np.median(d2_vars))
            # For narrow z-volumes (e.g. nz=12 slabs with no z-margin > 4 vx), require >= min_bg surface probes
            n_probe_tot = int(np.count_nonzero(ms) + np.count_nonzero(md))
            if d2_med > min_var and n_probe_tot >= min_bg:
                bg_source = "outward_slab_normal_d2"
                bg_var = d2_med
                n_bg_vox = n_probe_tot
                if d2_lat_corrs:
                    r1 = float(np.clip(np.median(d2_lat_corrs), 0.0, 0.96))
                    if r1 > 0.25:
                        lambda_par_vx = float(np.clip(1.0 / (2.0 * math.sqrt(-math.log(r1))), 0.35, 3.0))

        # Check isotropic correlated 3D noise diagnostic: if volume has NO off-sheet separation AND
        # normal lag-1 variance drops almost identically to lateral lag-1 while total variance is uniform,
        # conservatively adjust bg_var upward if d2 underestimated correlated noise variance!
        if bg_source == "outward_slab_normal_d2" and d2_lat_corrs:
            r_lat1 = float(np.clip(np.median(d2_lat_corrs), 0.0, 0.95))
            if r_lat1 > 0.25:
                # Under isotropic correlated 3D noise with lag-1 corr r_lat1, Var(D2)/Var(e) = 1 - 4/3 r1 + 1/3 r2
                r_lat2 = r_lat1 ** 4  # Gaussian ACF r(2) = r(1)^4
                atten = max(1.0 - (4.0 / 3.0) * r_lat1 + (1.0 / 3.0) * r_lat2, 0.08)
                bg_var = bg_var / atten

        if out_z_corrs:
            rz1 = float(np.median(out_z_corrs))
            # Conservative outward normal correlation scale bounded to [0.55, 1.15] vx
            est_normal_sigma_vx = float(np.clip(1.0 / (2.0 * math.sqrt(-math.log(max(rz1, 0.05)))), 0.55, 1.15))

    else:
        # Real-CT SparseRibbonVolume: sample verified off-wrap air/void voxels (> 4.5 vx outward & < tissue_tau)
        tau = float(vol_sampler["tissue_tau"])
        air_samples: list[np.ndarray] = []
        out_z_corrs = []
        for side_lbl, surf_s, mask_s, n_out_xyz in (
            ("A", surface_src, ms, n_hat_out_src_xyz),
            ("B", surface_dst, md, n_hat_out_dst_xyz),
        ):
            if n_out_xyz is None:
                continue
            n_u = np.asarray(n_out_xyz, dtype=np.float64)
            ok_n = mask_s & (np.linalg.norm(n_u, axis=-1) > 0.5)
            if int(np.count_nonzero(ok_n)) < 32:
                continue
            for d_air in (5.0, 7.0, 9.0):
                va_s, oa_s, _, _ = sample_fn(side_lbl, surf_s.positions_um + (d_air * pitch) * n_u, ok_n)
                air_ok = oa_s & (va_s < tau)
                if np.any(air_ok):
                    air_samples.append(va_s[air_ok])
            v0, o0, _, _ = sample_fn(side_lbl, surf_s.positions_um + (0.5 * pitch) * n_u, ok_n)
            v1, o1, _, _ = sample_fn(side_lbl, surf_s.positions_um + (1.5 * pitch) * n_u, ok_n)
            ok01 = o0 & o1 & (v0 >= tau) & (v1 >= tau)
            if int(np.count_nonzero(ok01)) >= 32:
                c0 = v0[ok01] - float(np.mean(v0[ok01]))
                c1 = v1[ok01] - float(np.mean(v1[ok01]))
                dn01 = math.sqrt(float(np.dot(c0, c0) * np.dot(c1, c1)))
                if dn01 > 1e-12:
                    out_z_corrs.append(float(np.clip(np.dot(c0, c1) / dn01, 0.05, 0.96)))

        if air_samples:
            all_air = np.concatenate(air_samples)
            if all_air.size >= min_bg:
                v_air = float(np.var(all_air))
                if v_air > min_var:
                    bg_source = "realct_observed_offwrap_air_voxels"
                    bg_var = v_air
                    n_bg_vox = int(all_air.size)
        if out_z_corrs:
            rz1 = float(np.median(out_z_corrs))
            est_normal_sigma_vx = float(np.clip(1.0 / (2.0 * math.sqrt(-math.log(max(rz1, 0.05)))), 0.55, 1.15))

    if (bg_source is None) or (n_bg_vox < min_bg) or (not math.isfinite(bg_var)) or (bg_var <= min_var):
        return {
            "valid": False,
            "reason": f"ABSTAIN_NO_DEFENSIBLE_BACKGROUND_ESTIMATE(n_bg={n_bg_vox})",
            "n_bg_voxels": int(n_bg_vox),
        }

    return {
        "valid": True,
        "bg_source": bg_source,
        "n_bg_voxels": int(n_bg_vox),
        "bg_var": float(bg_var),
        "bg_std": float(math.sqrt(bg_var)),
        "lambda_parallel_vx": round(float(lambda_par_vx), 4),
        "est_normal_sigma_vx": round(float(est_normal_sigma_vx), 4),
    }


def _local_window_stats_2d(
    img: np.ndarray,
    valid: np.ndarray,
    win_size: int = 7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Masked local box-window count, mean, and variance without zero-imputation bias."""
    m = np.asarray(valid, dtype=bool) & np.isfinite(img)
    mf = m.astype(np.float64)
    xf = np.where(m, np.asarray(img, dtype=np.float64), 0.0)
    k = float(win_size * win_size)
    cnt = ndi.uniform_filter(mf, size=win_size, mode="constant", cval=0.0) * k
    s1 = ndi.uniform_filter(xf, size=win_size, mode="constant", cval=0.0) * k
    s2 = ndi.uniform_filter(xf * xf, size=win_size, mode="constant", cval=0.0) * k
    safe_c = np.maximum(cnt, 1.0)
    mu = s1 / safe_c
    var = np.maximum(s2 / safe_c - mu * mu, 0.0)
    return cnt, mu, var


def _local_window_corr_2d(
    a: np.ndarray,
    b: np.ndarray,
    valid: np.ndarray,
    win_size: int = 9,
) -> Tuple[np.ndarray, np.ndarray]:
    """Masked local sliding-window Pearson correlation between two aligned 2D maps."""
    m = np.asarray(valid, dtype=bool) & np.isfinite(a) & np.isfinite(b)
    mf = m.astype(np.float64)
    af = np.where(m, np.asarray(a, dtype=np.float64), 0.0)
    bf = np.where(m, np.asarray(b, dtype=np.float64), 0.0)
    k = float(win_size * win_size)
    cnt = ndi.uniform_filter(mf, size=win_size, mode="constant", cval=0.0) * k
    sa = ndi.uniform_filter(af, size=win_size, mode="constant", cval=0.0) * k
    sb = ndi.uniform_filter(bf, size=win_size, mode="constant", cval=0.0) * k
    saa = ndi.uniform_filter(af * af, size=win_size, mode="constant", cval=0.0) * k
    sbb = ndi.uniform_filter(bf * bf, size=win_size, mode="constant", cval=0.0) * k
    sab = ndi.uniform_filter(af * bf, size=win_size, mode="constant", cval=0.0) * k
    safe_c = np.maximum(cnt, 1.0)
    va = saa - (sa * sa) / safe_c
    vb = sbb - (sb * sb) / safe_c
    cov = sab - (sa * sb) / safe_c
    ok = (cnt >= 16.0) & (va > 1e-10) & (vb > 1e-10)
    denom = np.sqrt(np.where(ok, va * vb, 1.0))
    corr = np.where(ok, np.clip(cov / denom, -1.0, 1.0), np.nan)
    return corr, cnt


def _compute_dual_channel_winning_fit_and_ci(
    cv: Any,
    src_eval: Any,
    dst_eval: Any,
    target_mask: np.ndarray,
    proposal: Any,
    fmask_src: np.ndarray,
    fmask_dst: np.ndarray,
    *,
    ci_seed: int,
    frozen_eval_landmarks_mask: np.ndarray,
    truth_err_map: Optional[np.ndarray] = None,
    n_boot: int = int(FROZEN_ROUND10_7_CONFIG["m3_ci_block_boot_draws"]),
) -> dict[str, Any]:
    """Run dual-channel (`dog` + `raw`) search, select winning channel & model (`rigid` vs `affine`),
    and compute Loewner-PSD 4-batch Student-t + dual-channel spatial block-bootstrap CI envelope
    strictly on the UNCHANGED frozen evaluation landmarks (`ci_lo <= est <= ci_hi` guaranteed!).
    """
    cfg = FROZEN_ROUND10_7_CONFIG
    min_j = int(cfg["m3_min_joint_pixels"])
    max_iters_aff = int(cfg["exp_a4_affine_max_iters"])

    dog_surf = _evaluate_buffered_zncc_surface_harmonized(
        cv, src_eval, dst_eval, target_mask, proposal,
        use_dog=True, search_radius_um=65.0, min_joint_pixels=min_j,
        src_filter_mask=fmask_src, dst_filter_mask=fmask_dst,
    )
    raw_surf = _evaluate_buffered_zncc_surface_harmonized(
        cv, src_eval, dst_eval, target_mask, proposal,
        use_dog=False, search_radius_um=65.0, min_joint_pixels=min_j,
        src_filter_mask=fmask_src, dst_filter_mask=fmask_dst,
    )

    if (not dog_surf.get("valid", False)) or int(dog_surf.get("n_ov0", 0)) < min_j:
        return {
            "valid": False,
            "reason": "ABSTAIN_OUTWARD_INSUFFICIENT_JOINT_VOTERS",
            "n_ov0": int(dog_surf.get("n_ov0", 0)),
            "dog_surf": dog_surf,
            "raw_surf": raw_surf,
        }

    def _fit_one_channel(ch_name: str, surf_d: Mapping[str, Any]) -> dict[str, Any]:
        if (not surf_d.get("valid", False)) or int(surf_d.get("n_ov0", 0)) < min_j:
            return {"valid": False, "channel": ch_name}
        pk = _extract_quad_peak_with_edge_audit(
            cv, surf_d["zncc_grid"], surf_d["offsets_1d"], surf_d["step_um"], surf_d["center_idx"], surf_d["n_ov_grid"]
        )
        if pk.get("missing", True):
            return {"valid": False, "channel": ch_name}
        n_eff = float(cv.estimate_effective_dof(surf_d["field_src"], surf_d["dst_at_0_2d"], surf_d["ov_at_0_2d"]))
        eval_m = surf_d["eval_mask_src"]
        src_uv = src_eval.uv_coords_um[eval_m]
        uv_rel = src_uv - np.mean(src_uv, axis=0)
        uv_scale = max(float(np.std(uv_rel)), 20.0)
        un = uv_rel / uv_scale
        step_um = float(surf_d["step_um"])
        gy_px, gx_px = np.gradient(surf_d["field_dst"])
        starts: list[Tuple[float, float]] = [(0.0, 0.0)]
        for _, pu, pv in pk.get("peaks", []):
            if math.hypot(pu, pv) > 12.0:
                starts.append((pu, pv))
                break
        aff = _fast_constrained_affine_fit(
            surf_d["field_src"][eval_m], un, uv_scale, surf_d["base_dst_uv"], dst_eval,
            surf_d["field_dst"], gx_px / step_um, gy_px / step_um, surf_d["valid_dst"],
            starts, min_joint_pixels=min_j, max_iters=max_iters_aff,
        )
        r_quad = float(pk["r_quad"])
        sh_quad = float(pk["shift_quad"])
        rw = float(aff["r_warp"]) if aff.get("valid", False) else 0.0
        rw_bic = math.sqrt(max(0.0, rw * rw - 4.0 / max(n_eff, 8.0)))
        t_joint = max(r_quad, rw_bic)

        # Rigid posterior profile-likelihood summary
        offsets_1d = surf_d["offsets_1d"]
        grid = surf_d["zncc_grid"]
        UU, VV = np.meshgrid(offsets_1d, offsets_1d, indexing="ij")
        dist_grid = np.hypot(UU, VV)
        r_pos = np.where(np.isfinite(grid), np.clip(grid, 0.0, 0.995), 0.0)
        ell = np.where(np.isfinite(grid), -0.5 * n_eff * np.log(1.0 - r_pos ** 2), -1e9)
        ell_max = float(np.max(ell))
        post_u = np.where(np.isfinite(grid), np.exp(np.clip(ell - ell_max, -60.0, 0.0)), 0.0)
        post = post_u / max(float(np.sum(post_u)), 1e-12)
        p_in_post = float(np.sum(post[(dist_grid <= SYNTH_TRUTH_TOL_UM) & np.isfinite(grid)]))
        post_flat = post[np.isfinite(grid)]
        dist_flat = dist_grid[np.isfinite(grid)]
        order = np.argsort(dist_flat)
        cdf_d = np.cumsum(post_flat[order])
        half_bin = 0.55 * step_um
        ci_lo_post = max(0.0, float(dist_flat[order][min(len(order) - 1, int(np.searchsorted(cdf_d, 0.025)))]) - half_bin)
        ci_hi_post = float(dist_flat[order][min(len(order) - 1, int(np.searchsorted(cdf_d, 0.975)))]) + half_bin

        prim_u, prim_v = float(pk["du_int"]), float(pk["dv_int"])
        out_basin = (np.hypot(UU - prim_u, VV - prim_v) > max(SYNTH_TRUTH_TOL_UM, 2.5 * step_um)) & np.isfinite(grid)
        ell_second = float(np.max(ell[out_basin])) if np.any(out_basin) else (ell_max - 10.0)

        return {
            "valid": True,
            "channel": ch_name,
            "surf": surf_d,
            "pk": pk,
            "aff": aff,
            "n_eff": n_eff,
            "r0": float(pk["r0"]),
            "r_quad": r_quad,
            "shift_quad": sh_quad,
            "r_warp": rw,
            "r_warp_bic": rw_bic,
            "t_joint": t_joint,
            "peak_censored": bool(pk["peak_censored"]),
            "un": un,
            "uv_scale": uv_scale,
            "uv_mean": np.mean(src_uv, axis=0),
            "ell_max": ell_max,
            "ell_second": ell_second,
            "has_out_basin": bool(np.any(out_basin)),
            "p_in_post": p_in_post,
            "ci_lo_post": ci_lo_post,
            "ci_hi_post": ci_hi_post,
            "step_um": step_um,
        }

    ch_dog = _fit_one_channel("dog", dog_surf)
    ch_raw = _fit_one_channel("raw", raw_surf)
    if not ch_dog["valid"]:
        return {"valid": False, "reason": "ABSTAIN_OUTWARD_CHANNEL_FIT_INVALID", "n_ov0": int(dog_surf.get("n_ov0", 0)), "dog_surf": dog_surf, "raw_surf": raw_surf}

    # Select winning channel strictly by highest t_joint (replayed inside null & bootstrap!)
    if ch_raw["valid"] and ch_raw["t_joint"] > ch_dog["t_joint"] + 0.02:
        win = ch_raw
    else:
        win = ch_dog

    aff_w = win["aff"]
    if not aff_w.get("valid", False):
        return {"valid": False, "reason": "ABSTAIN_OUTWARD_AFFINE_FIT_INVALID", "n_ov0": int(dog_surf.get("n_ov0", 0)), "dog_surf": dog_surf, "raw_surf": raw_surf}

    # Evaluate winning affine displacement on UNCHANGED frozen target evaluation landmarks!
    lm_mask = np.asarray(frozen_eval_landmarks_mask, dtype=bool) & src_eval.valid_mask
    n_lm_frozen = int(np.count_nonzero(lm_mask))
    if n_lm_frozen == 0:
        lm_mask = win["surf"]["eval_mask_src"]
        n_lm_frozen = int(np.count_nonzero(lm_mask))
    lm_uv = src_eval.uv_coords_um[lm_mask]
    lm_un = (lm_uv - win["uv_mean"]) / win["uv_scale"]
    theta = aff_w["theta"]
    wu_lm = theta[0] + theta[2] * lm_un[:, 0] + theta[3] * lm_un[:, 1]
    wv_lm = theta[1] + theta[4] * lm_un[:, 0] + theta[5] * lm_un[:, 1]
    est_frozen_um = float(np.median(np.hypot(wu_lm, wv_lm)))
    winning_model = "affine" if (win["r_warp_bic"] >= win["r_quad"] and aff_w["lin_frob"] >= 0.015) else "rigid_affine"

    # Loewner-PSD 4-batch Student-t CI on winning channel's fit
    ci_pack = _compute_repaired_affine_ci_v106(
        aff_w, win["surf"]["eval_mask_src"], win["un"], win["n_eff"], win["step_um"],
        ci_seed=int(ci_seed), ci_post_lo=win["ci_lo_post"], ci_post_hi=win["ci_hi_post"],
        ell_max=win["ell_max"], r_warp_bic=win["r_warp_bic"], truth_err_map=truth_err_map,
    )

    # Dual-channel spatial 4x4 block-bootstrap refit check around winning + runner-up channel peaks
    # Ensures channel-selection uncertainty is captured AND guarantees `ci_lo <= est <= ci_hi`!
    rng_b = np.random.default_rng(np.random.SeedSequence([1067300, int(ci_seed)]))
    em_s = win["surf"]["eval_mask_src"]
    ys, xs = np.where(em_s)
    bh_idx = (ys // 4) * 1000 + (xs // 4)
    _, blk_inv = np.unique(bh_idx, return_inverse=True)
    n_blks = int(blk_inv.max()) + 1 if blk_inv.size > 0 else 1

    # Candidate perturbation set spanning BOTH winning channel & alternate channel peaks + local +/-0.75 px grid
    cand_thetas: list[Tuple[np.ndarray, float]] = [(theta.copy(), est_frozen_um)]
    alt_ch = ch_raw if win["channel"] == "dog" else ch_dog
    if alt_ch.get("valid", False) and alt_ch["aff"].get("valid", False):
        th_alt = alt_ch["aff"]["theta"]
        wu_a = th_alt[0] + th_alt[2] * lm_un[:, 0] + th_alt[3] * lm_un[:, 1]
        wv_a = th_alt[1] + th_alt[4] * lm_un[:, 0] + th_alt[5] * lm_un[:, 1]
        cand_thetas.append((th_alt.copy(), float(np.median(np.hypot(wu_a, wv_a)))))
    step_p = float(win["step_um"])
    for du in (-0.75 * step_p, 0.0, 0.75 * step_p):
        for dv in (-0.75 * step_p, 0.0, 0.75 * step_p):
            if du == 0.0 and dv == 0.0:
                continue
            th_p = theta.copy()
            th_p[0] += du
            th_p[1] += dv
            wu_p = th_p[0] + th_p[2] * lm_un[:, 0] + th_p[3] * lm_un[:, 1]
            wv_p = th_p[1] + th_p[4] * lm_un[:, 0] + th_p[5] * lm_un[:, 1]
            cand_thetas.append((th_p, float(np.median(np.hypot(wu_p, wv_p)))))

    # Precompute warped B vectors on BOTH channels for each candidate theta, sharing ONE 4x4 block grid!
    ch_pool = [c for c in (ch_dog, ch_raw) if c.get("valid", False)]
    h_s_sh, w_s_sh = em_s.shape
    blk_stride = (w_s_sh // 4) + 2
    union_em = np.zeros((h_s_sh, w_s_sh), dtype=bool)
    for ch_c in ch_pool:
        union_em |= ch_c["surf"]["eval_mask_src"]
    uy_all, ux_all = np.where(union_em)
    uniq_blk_codes = np.unique((uy_all // 4) * blk_stride + (ux_all // 4)) if uy_all.size > 0 else np.empty(0, dtype=np.int64)
    n_blks = int(uniq_blk_codes.size)

    u0_o, v0_o = dst_eval.origin_uv_um
    inv_sp = 1.0 / step_p
    cand_evals: list[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for ch_c in ch_pool:
        em_c = ch_c["surf"]["eval_mask_src"]
        ys_c, xs_c = np.where(em_c)
        blk_idx_c = np.searchsorted(uniq_blk_codes, (ys_c // 4) * blk_stride + (xs_c // 4))
        a_v = ch_c["surf"]["field_src"][em_c]
        fb_c = ch_c["surf"]["field_dst"]
        vd_c = ch_c["surf"]["valid_dst"]
        b_uv = ch_c["surf"]["base_dst_uv"]
        un_c = ch_c["un"]
        for th_c, e_c in cand_thetas:
            wu_c = th_c[0] + th_c[2] * un_c[:, 0] + th_c[3] * un_c[:, 1]
            wv_c = th_c[1] + th_c[4] * un_c[:, 0] + th_c[5] * un_c[:, 1]
            cc_q = (b_uv[:, 0] + wu_c - u0_o) * inv_sp
            rr_q = (b_uv[:, 1] + wv_c - v0_o) * inv_sp
            bv_q, ok_q = _fast_bilinear_sample_single(fb_c, vd_c, rr_q, cc_q)
            if int(np.count_nonzero(ok_q)) >= min_j:
                cand_evals.append((a_v[ok_q], bv_q[ok_q], blk_idx_c[ok_q], e_c))

    boot_ests: list[float] = []
    if cand_evals and n_blks >= 2:
        for _ in range(int(n_boot)):
            bw = rng_b.multinomial(n_blks, np.full(n_blks, 1.0 / n_blks)).astype(np.float64)
            best_sc = -1e9
            best_e = est_frozen_um
            for ao, bo, bi_ok, e_c in cand_evals:
                w_ok = bw[bi_ok]
                sw = float(np.sum(w_ok))
                if sw < min_j * 0.5:
                    continue
                ma_w = float(np.dot(w_ok, ao) / sw)
                mb_w = float(np.dot(w_ok, bo) / sw)
                ac, bc = ao - ma_w, bo - mb_w
                va_w = float(np.dot(w_ok, ac * ac))
                vb_w = float(np.dot(w_ok, bc * bc))
                if va_w <= 1e-12 or vb_w <= 1e-12:
                    continue
                sc = float(np.dot(w_ok, ac * bc) / math.sqrt(va_w * vb_w))
                if sc > best_sc:
                    best_sc = sc
                    best_e = e_c
            boot_ests.append(best_e)

    # Combine Loewner Student-t CI with dual-channel refit bootstrap & guarantee est inside [lo, hi]!
    ci_lo = float(ci_pack["ci_lo_um"])
    ci_hi = float(ci_pack["ci_hi_um"])
    if boot_ests:
        b_lo = max(0.0, float(np.percentile(boot_ests, 2.5)) - 0.25 * step_p)
        b_hi = float(np.percentile(boot_ests, 97.5)) + 0.25 * step_p
        ci_lo = min(ci_lo, b_lo)
        ci_hi = max(ci_hi, b_hi)
    ci_lo = min(ci_lo, est_frozen_um)
    ci_hi = max(ci_hi, est_frozen_um)
    assert ci_lo <= est_frozen_um <= ci_hi

    ell_best = max(win["ell_max"], float(ci_pack["ell_warp"]))
    sidelobe_dll = float(ell_best - win["ell_second"]) if win["has_out_basin"] else 10.0
    n_surv_fit = int(ci_pack["n_fit_surviving_landmarks"])
    lost_frac = round(float(max(0, n_lm_frozen - n_surv_fit) / max(n_lm_frozen, 1)), 6)

    return {
        "valid": True,
        "winning_channel": win["channel"],
        "winning_model": winning_model,
        "dog_surf": dog_surf,
        "raw_surf": raw_surf,
        "win": win,
        "ch_dog": ch_dog,
        "ch_raw": ch_raw,
        "error_estimate_um": est_frozen_um,
        "ci_lo_um": ci_lo,
        "ci_hi_um": ci_hi,
        "crlb_max_um": float(ci_pack["crlb_max_um"]),
        "sidelobe_delta_ll": sidelobe_dll,
        "p_in_post": float(win["p_in_post"]),
        "n_eff": float(win["n_eff"]),
        "n_ov0": int(dog_surf["n_ov0"]),
        "r0_win": float(win["r0"]),
        "r0_dog": float(ch_dog["r0"]),
        "r_warp_dog": float(ch_dog["r_warp"]),
        "r_warp_raw": float(ch_raw["r_warp"]) if ch_raw.get("valid", False) else 0.0,
        "r_peak_win": float(max(win["r_warp"], win["r_quad"])),
        "t_joint_obs": float(max(ch_dog["t_joint"], ch_raw["t_joint"] if ch_raw.get("valid", False) else 0.0)),
        "peak_censored": bool(win["peak_censored"]),
        "mc_upper_batch_straddles_tol": bool(ci_pack["mc_upper_batch_straddles_tol"]),
        "mc_lower_batch_straddles_tol": bool(ci_pack["mc_lower_batch_straddles_tol"]),
        "n_eval_landmarks_frozen": n_lm_frozen,
        "n_surviving_landmarks": n_surv_fit,
        "lost_support_frac": lost_frac,
        "true_median_on_eval_um": ci_pack["true_median_on_eval_um"],
        "true_median_on_surviving_um": ci_pack["true_median_on_surviving_um"],
    }


def evaluate_m3_outward_depth_shadow(
    vol_sampler: Mapping[str, Any],
    surface_src: Any,
    surface_dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    truth_err_map: Optional[np.ndarray] = None,
    n_null: int = FROZEN_N_NULL_10_7,
) -> dict[str, Any]:
    """Repaired shadow-mode `M3` Outward-Depth Evidence Verifier (`Repairs 5, 6, 7`).

    Key invariants enforced strictly without any oracle:
    - Uses observed physical tangents & unit normals with explicit outward sign check away from partner.
    - Locally rejects coincident/ambiguous ordering, degenerate Jacobians, sharp folds, exits, air voids,
      and ray troughs / third-sheet re-entry.
    - Applies ONE pre-frozen primary outward depth policy (`D_target = 3.50 vx`, zero max-over-depths search!).
    - Enforces zero raw & post-DoG shared voxels between outer A and outer B, and zero cross-central overlap.
    - Certifies per-side raw + DoG step self-coherence, SNR, amplitude preservation, ownership consistency
      (blocking `borrow_A` / `borrow_B`), and cross-vs-self attenuation consistency (blocking wide-transition
      partial-volume residuals at `w = 1.00`).
    - STRICTLY DISABLES fallback to shared central data for `CONTRADICT` (`V 938`).
    - Replays unified 3D physical-frame operator null (`N_null = 99`, replaying `n_eff` & dual-channel
      selection) with Clopper-Pearson MC simulation-uncertainty abstention, and requires a finite, stable
      interval wholly `<= 25.0 µm` for `SUPPORT` or wholly `> 25.0 µm` for `CONTRADICT`.
    """
    cv = load_coscientist_verifier_readonly()
    cfg = FROZEN_ROUND10_7_CONFIG
    pitch = float(vol_sampler["pitch_um"])
    vol_shape = vol_sampler["vol_shape_zyx"]
    sample_fn = vol_sampler["sample_fn"]
    tissue_tau = vol_sampler.get("tissue_tau")
    min_j = int(cfg["m3_min_joint_pixels"])
    alpha = float(cfg["alpha_null"])

    fmask_s = surface_src.valid_mask if src_buffered_mask is None else (np.asarray(src_buffered_mask, dtype=bool) & surface_src.valid_mask)
    fmask_d = surface_dst.valid_mask if dst_buffered_mask is None else (np.asarray(dst_buffered_mask, dtype=bool) & surface_dst.valid_mask)
    frozen_eval_lm = np.asarray(target_mask, dtype=bool) & surface_src.valid_mask

    def _abstain_m3(reason: str, **extra: Any) -> dict[str, Any]:
        rec = {
            "method": "exp107_m3_outward_depth",
            "verdict": "ABSTAIN",
            "reason": reason,
            "calibrated_score": 0.0,
            "error_estimate_um": None,
            "error_ci_low_um": None,
            "error_ci_high_um": None,
            "winning_channel": None,
            "winning_model": None,
            "corr_at_proposal": None,
            "corr_peak": None,
            "voter_count_at_proposal": 0,
            "n_eff": None,
            "peak_censored": False,
            "outward_mode": None,
            "selected_depth_sha256": None,
            "outward_footprint_sha256": None,
            "n_vox_raw_shared_out": None,
            "n_eval_landmarks_frozen": int(np.count_nonzero(frozen_eval_lm)),
            "n_surviving_landmarks": 0,
            "lost_support_frac": 1.0,
            "p_out_op_null": None,
            "p_out_op_null_mc_upper95": None,
            "op_null_exceedances": None,
            "op_null_n_draws": 0,
            "surrogate_seed": int(surrogate_seed),
            "central_fallback_used": False,
        }
        rec.update(extra)
        return rec

    # 1. Observed physical tangents & unit normals on BOTH surfaces
    ns = compute_per_pixel_physical_normals(
        surface_src.positions_um, fmask_s, float(surface_src.sample_pitch_um),
        fallback_normals_xyz=getattr(surface_src, "normals", None),
    )
    nd = compute_per_pixel_physical_normals(
        surface_dst.positions_um, fmask_d, float(surface_dst.sample_pitch_um),
        fallback_normals_xyz=getattr(surface_dst, "normals", None),
    )
    ms_clean = fmask_s & ns["fold_clean_mask"]
    md_clean = fmask_d & nd["fold_clean_mask"]
    if int(np.count_nonzero(ms_clean)) < min_j or int(np.count_nonzero(md_clean)) < min_j:
        return _abstain_m3("ABSTAIN_OUTWARD_DEGENERATE_OR_FOLDED_NORMALS")

    # 2. Local physical separation & explicit outward sign check away from opposing sheet
    hs, ws = ms_clean.shape
    hd, wd = md_clean.shape
    n_out_s = np.zeros((hs, ws, 3), dtype=np.float64)
    sep_norm_s_vx = np.full((hs, ws), np.nan, dtype=np.float64)
    sign_ok_s = np.zeros((hs, ws), dtype=bool)

    us, vs = np.where(ms_clean)
    q_uv_d = proposal.predict_partner_uv(surface_src.uv_coords_um[us, vs])
    rr_d, cc_d = surface_dst.uv_to_rc(q_uv_d)
    in_d = np.isfinite(rr_d) & np.isfinite(cc_d) & (rr_d >= 0.0) & (rr_d <= hd - 1.0) & (cc_d >= 0.0) & (cc_d <= wd - 1.0)
    if not np.any(in_d):
        return _abstain_m3("ABSTAIN_OUTWARD_NO_PROPOSAL_PARTNER_OVERLAP")

    ri_d = np.rint(np.where(in_d, rr_d, 0.0)).astype(np.int64)
    ci_d = np.rint(np.where(in_d, cc_d, 0.0)).astype(np.int64)
    pair_ok = in_d & md_clean[ri_d, ci_d]
    if int(np.count_nonzero(pair_ok)) < min_j:
        return _abstain_m3("ABSTAIN_OUTWARD_INSUFFICIENT_CLEAN_PARTNER_PAIRS")

    u_p, v_p = us[pair_ok], vs[pair_ok]
    rd_p, cd_p = ri_d[pair_ok], ci_d[pair_ok]
    pos_s_p = surface_src.positions_um[u_p, v_p]
    pos_d_p = surface_dst.positions_um[rd_p, cd_p]
    dx_ab = pos_d_p - pos_s_p  # physical A -> B vector in um
    ns_p = ns["normals_xyz"][u_p, v_p]
    nd_p = nd["normals_xyz"][rd_p, cd_p]

    s_a = np.sum(dx_ab * ns_p, axis=-1)  # um along n_A toward B
    s_b = np.sum((-dx_ab) * nd_p, axis=-1)  # um along n_B toward A
    coinc_thr = float(cfg["m3_min_normal_coincidence_pitch_frac"]) * pitch
    non_coinc = (np.abs(s_a) >= coinc_thr) & (np.abs(s_b) >= coinc_thr)
    n_out_a_p = np.where(s_a[:, None] >= 0.0, -ns_p, ns_p)
    n_out_b_p = np.where(s_b[:, None] >= 0.0, -nd_p, nd_p)
    opposing = non_coinc & (np.sum(n_out_a_p * n_out_b_p, axis=-1) <= float(cfg["m3_max_outward_normal_dot"]))
    if int(np.count_nonzero(opposing)) < min_j:
        return _abstain_m3("ABSTAIN_OUTWARD_COINCIDENT_OR_NONOPPOSING_NORMALS")

    # Fill verified outward normals & normal separation on src (and transfer clean sign to dst!)
    sign_ok_s[u_p[opposing], v_p[opposing]] = True
    n_out_s[u_p[opposing], v_p[opposing]] = n_out_a_p[opposing]
    sep_norm_s_vx[u_p[opposing], v_p[opposing]] = 0.5 * (np.abs(s_a[opposing]) + np.abs(s_b[opposing])) / pitch

    # Global dominant outward orientation for dst pixels (verified against every opposing pair!)
    # Local dst pixels inherit their paired opposing outward sign; unmapped buffer dst pixels inherit nearest verified sign.
    n_out_d = np.zeros((hd, wd, 3), dtype=np.float64)
    sep_norm_d_vx = np.full((hd, wd), np.nan, dtype=np.float64)
    sign_ok_d = np.zeros((hd, wd), dtype=bool)
    sign_ok_d[rd_p[opposing], cd_p[opposing]] = True
    n_out_d[rd_p[opposing], cd_p[opposing]] = n_out_b_p[opposing]
    sep_norm_d_vx[rd_p[opposing], cd_p[opposing]] = 0.5 * (np.abs(s_a[opposing]) + np.abs(s_b[opposing])) / pitch

    # Fill remaining fmask_src / fmask_dst buffer halo pixels (outside direct target overlap) by nearest clean partner sign
    if np.any(sign_ok_s) and np.any(ms_clean & (~sign_ok_s)):
        _, nn_idx = ndi.distance_transform_edt(~sign_ok_s, return_indices=True)
        h_s = ms_clean & (~sign_ok_s)
        ref_ns = n_out_s[nn_idx[0][h_s], nn_idx[1][h_s]]
        cur_ns = ns["normals_xyz"][h_s]
        n_out_s[h_s] = np.where(np.sum(cur_ns * ref_ns, axis=-1, keepdims=True) >= 0.0, cur_ns, -cur_ns)
        sep_norm_s_vx[h_s] = sep_norm_s_vx[nn_idx[0][h_s], nn_idx[1][h_s]]
        sign_ok_s[h_s] = True
    if np.any(sign_ok_d) and np.any(md_clean & (~sign_ok_d)):
        _, nn_idx = ndi.distance_transform_edt(~sign_ok_d, return_indices=True)
        h_d = md_clean & (~sign_ok_d)
        ref_nd = n_out_d[nn_idx[0][h_d], nn_idx[1][h_d]]
        cur_nd = nd["normals_xyz"][h_d]
        n_out_d[h_d] = np.where(np.sum(cur_nd * ref_nd, axis=-1, keepdims=True) >= 0.0, cur_nd, -cur_nd)
        sep_norm_d_vx[h_d] = sep_norm_d_vx[nn_idx[0][h_d], nn_idx[1][h_d]]
        sign_ok_d[h_d] = True

    # 3. Defensible non-oracle background & outward smoothness estimation (fail closed if indefensible!)
    nuis = estimate_defensible_3d_nuisances(
        vol_sampler, surface_src, surface_dst, sign_ok_s, sign_ok_d,
        n_hat_out_src_xyz=n_out_s, n_hat_out_dst_xyz=n_out_d,
    )
    if not nuis.get("valid", False):
        return _abstain_m3(str(nuis.get("reason", "ABSTAIN_NO_DEFENSIBLE_BACKGROUND_ESTIMATE")), nuisance_audit=nuis)

    bg_var = float(nuis["bg_var"])
    bg_std = float(nuis["bg_std"])

    # 4. Single pre-frozen primary outward depth policy (`D_target = 3.50 vx`, NO search over depths!)
    d_target_vx = float(cfg["m3_target_total_sep_vx"])
    max_step_vx = float(cfg["m3_max_outward_step_vx"])
    delta_s_vx = np.where(sign_ok_s, np.maximum(0.0, 0.5 * (d_target_vx - np.where(sign_ok_s, sep_norm_s_vx, d_target_vx))), np.nan)
    delta_d_vx = np.where(sign_ok_d, np.maximum(0.0, 0.5 * (d_target_vx - np.where(sign_ok_d, sep_norm_d_vx, d_target_vx))), np.nan)

    feas_s = sign_ok_s & np.isfinite(delta_s_vx) & (delta_s_vx <= max_step_vx)
    feas_d = sign_ok_d & np.isfinite(delta_d_vx) & (delta_d_vx <= max_step_vx)
    need_shift_s = feas_s & (delta_s_vx > 1e-4)
    need_shift_d = feas_d & (delta_d_vx > 1e-4)

    depth_hash = hash_bytes_sha256(
        np.round(np.where(feas_s, delta_s_vx, -1.0), 4).tobytes()
        + b"|"
        + np.round(np.where(feas_d, delta_d_vx, -1.0), 4).tobytes()
    )

    # Sample central, midpoint (0.5*delta), and outer (1.0*delta) planes along outward physical normals
    pos_s_mid = surface_src.positions_um + (0.5 * np.where(feas_s, delta_s_vx, 0.0) * pitch)[..., None] * n_out_s
    pos_s_out = surface_src.positions_um + (1.0 * np.where(feas_s, delta_s_vx, 0.0) * pitch)[..., None] * n_out_s
    pos_d_mid = surface_dst.positions_um + (0.5 * np.where(feas_d, delta_d_vx, 0.0) * pitch)[..., None] * n_out_d
    pos_d_out = surface_dst.positions_um + (1.0 * np.where(feas_d, delta_d_vx, 0.0) * pitch)[..., None] * n_out_d

    ys_mid, ok_s_mid, _, _ = sample_fn("A", pos_s_mid, feas_s)
    ys_out, ok_s_out, ids_s_out, wts_s_out = sample_fn("A", pos_s_out, feas_s)
    yd_mid, ok_d_mid, _, _ = sample_fn("B", pos_d_mid, feas_d)
    yd_out, ok_d_out, ids_d_out, wts_d_out = sample_fn("B", pos_d_out, feas_d)

    ma_out = feas_s & ok_s_mid & ok_s_out & np.isfinite(surface_src.intensities)
    mb_out = feas_d & ok_d_mid & ok_d_out & np.isfinite(surface_dst.intensities)

    # 5. Enforce STRICT voxel disjointness (outer A vs outer B AND shifted outer vs opposite central!)
    fp_s_out = cv.TrilinearFootprint(voxel_ids=ids_s_out, weights=wts_s_out, volume_shape=vol_shape)
    fp_d_out = cv.TrilinearFootprint(voxel_ids=ids_d_out, weights=wts_d_out, volume_shape=vol_shape)
    va_out_ids = fp_s_out.voxels_for_mask(ma_out)
    vb_out_ids = fp_d_out.voxels_for_mask(mb_out)
    sh_out_ids = np.intersect1d(va_out_ids, vb_out_ids, assume_unique=True)
    if sh_out_ids.size > 0:
        touch_a = np.any(np.isin(ids_s_out, sh_out_ids) & (ids_s_out >= 0) & (wts_s_out > 1e-12), axis=-1)
        touch_b = np.any(np.isin(ids_d_out, sh_out_ids) & (ids_d_out >= 0) & (wts_d_out > 1e-12), axis=-1)
        ma_out &= ~touch_a
        mb_out &= ~touch_b

    # Reject shifted outer A touching central B voxels, and shifted outer B touching central A voxels!
    vc_b = surface_dst.footprint.voxels_for_mask(fmask_d)
    vc_a = surface_src.footprint.voxels_for_mask(fmask_s)
    if vc_b.size > 0 and np.any(need_shift_s & ma_out):
        cross_a = np.any(np.isin(ids_s_out, vc_b) & (ids_s_out >= 0) & (wts_s_out > 1e-12), axis=-1)
        ma_out &= ~(need_shift_s & cross_a)
    if vc_a.size > 0 and np.any(need_shift_d & mb_out):
        cross_b = np.any(np.isin(ids_d_out, vc_a) & (ids_d_out >= 0) & (wts_d_out > 1e-12), axis=-1)
        mb_out &= ~(need_shift_d & cross_b)

    # Hard assertion: zero raw voxel overlap between outer A and outer B after pruning!
    va_clean = fp_s_out.voxels_for_mask(ma_out)
    vb_clean = fp_d_out.voxels_for_mask(mb_out)
    n_sh_raw_out = int(np.intersect1d(va_clean, vb_clean, assume_unique=True).size)
    assert n_sh_raw_out == 0, f"M3 outer raw voxel overlap not zero: {n_sh_raw_out}"

    # 6. Per-pixel / local-window outward ray continuity, void, & third-sheet trough rejection!
    def _filter_local_ray_continuity(
        y0: np.ndarray, ym: np.ndarray, y1: np.ndarray, m_in: np.ndarray, need_sh: np.ndarray
    ) -> Tuple[np.ndarray, dict[str, int]]:
        m_cur = m_in.copy()
        sh_m = m_cur & need_sh
        diag = {"shifted_in": int(np.count_nonzero(sh_m)), "trough_rejected": 0, "void_or_thin_rejected": 0, "local_coh_rejected": 0}
        if not np.any(sh_m):
            return m_cur, diag

        # (a) 3x3 smoothed ray trough / third-sheet re-entry & real-CT air-void threshold
        _, b0, _ = _local_window_stats_2d(y0, m_cur, win_size=3)
        _, bm, _ = _local_window_stats_2d(ym, m_cur, win_size=3)
        _, b1, _ = _local_window_stats_2d(y1, m_cur, win_size=3)
        trough = sh_m & (bm < np.minimum(b0, b1) - float(cfg["m3_ray_trough_sigma_mult"]) * bg_std)
        if tissue_tau is not None:
            trough |= sh_m & ((bm < float(tissue_tau)) | (b1 < float(tissue_tau)))
        diag["trough_rejected"] = int(np.count_nonzero(trough))
        m_cur &= ~trough

        # (b) Local 7x7 texture SNR & non-tail amplitude preservation (catches thin sheets & voids!)
        sh_m = m_cur & need_sh
        cnt0, _, v0_loc = _local_window_stats_2d(y0, m_cur, win_size=7)
        cnt1, _, v1_loc = _local_window_stats_2d(y1, m_cur, win_size=7)
        sd_rat = np.sqrt(v1_loc / np.maximum(v0_loc, 1e-12))
        void_thin = sh_m & (
            (cnt1 < 12.0)
            | (v1_loc < float(cfg["m3_local_var_snr_floor"]) * bg_var)
            | (sd_rat < float(cfg["m3_local_sd_ratio_floor"]))
        )
        diag["void_or_thin_rejected"] = int(np.count_nonzero(void_thin))
        m_cur &= ~void_thin

        # (c) Local 9x9 step self-coherence (rejects localized third-layer or borrowed patches!)
        sh_m = m_cur & need_sh
        r0m_loc, c0m = _local_window_corr_2d(y0, ym, m_cur, win_size=9)
        rm1_loc, cm1 = _local_window_corr_2d(ym, y1, m_cur, win_size=9)
        bad_coh = sh_m & (
            (~np.isfinite(r0m_loc)) | (~np.isfinite(rm1_loc))
            | (r0m_loc < float(cfg["m3_local_step_corr_floor"]))
            | (rm1_loc < float(cfg["m3_local_step_corr_floor"]))
        )
        diag["local_coh_rejected"] = int(np.count_nonzero(bad_coh))
        m_cur &= ~bad_coh
        return m_cur, diag

    ma_out, ray_diag_a = _filter_local_ray_continuity(surface_src.intensities, ys_mid, ys_out, ma_out, need_shift_s)
    mb_out, ray_diag_b = _filter_local_ray_continuity(surface_dst.intensities, yd_mid, yd_out, mb_out, need_shift_d)

    # 7. Per-side surviving shifted self-coherence & SNR certification (Raw AND DoG!)
    def _certify_side_shifted_continuity(
        y0: np.ndarray, ym: np.ndarray, y1: np.ndarray, m_out: np.ndarray, need_sh: np.ndarray, sp_um: float
    ) -> Tuple[bool, str, dict[str, Any]]:
        sh_ok = m_out & need_sh
        n_sh = int(np.count_nonzero(sh_ok))
        if n_sh == 0:
            return True, "NO_SHIFTED_PIXELS", {"n_shifted": 0}
        if n_sh < 32:
            return False, "TOO_FEW_SHIFTED_PIXELS", {"n_shifted": n_sh}
        d0, v0_d = compute_mask_normalized_dog_2d(y0, m_out, sp_um)
        dm, vm_d = compute_mask_normalized_dog_2d(ym, m_out, sp_um)
        d1, v1_d = compute_mask_normalized_dog_2d(y1, m_out, sp_um)
        dm_ok = sh_ok & v0_d & vm_d & v1_d
        if int(np.count_nonzero(dm_ok)) < 32:
            return False, "DOG_SHIFTED_MASK_LT32", {"n_shifted": n_sh}

        def _r(a_m: np.ndarray, b_m: np.ndarray, mk: np.ndarray) -> float:
            val = float(cv.masked_zncc(a_m, b_m, mk)[0])
            return val if math.isfinite(val) else -1.0

        r_raw_01 = _r(y0, y1, sh_ok)
        r_raw_0m = _r(y0, ym, sh_ok)
        r_raw_m1 = _r(ym, y1, sh_ok)
        r_dog_01 = _r(d0, d1, dm_ok)
        r_dog_0m = _r(d0, dm, dm_ok)
        r_dog_m1 = _r(dm, d1, dm_ok)
        var_0 = float(np.var(y0[sh_ok]))
        var_1 = float(np.var(y1[sh_ok]))
        snr_out = var_1 / max(bg_var, 1e-12)
        sd_rat = math.sqrt(max(var_1, 0.0) / max(var_0, 1e-12))
        stats_s = {
            "n_shifted": n_sh,
            "r_raw_01": round(r_raw_01, 4),
            "r_raw_0m": round(r_raw_0m, 4),
            "r_raw_m1": round(r_raw_m1, 4),
            "r_dog_01": round(r_dog_01, 4),
            "r_dog_0m": round(r_dog_0m, 4),
            "r_dog_m1": round(r_dog_m1, 4),
            "snr_out": round(snr_out, 4),
            "sd_ratio": round(sd_rat, 4),
        }
        if snr_out < float(cfg["m3_min_out_snr"]) or sd_rat < float(cfg["m3_min_out_sd_ratio"]):
            return False, "OUTWARD_THIN_OR_LOW_SNR", stats_s
        if min(r_raw_01, r_raw_0m, r_raw_m1) < float(cfg["m3_min_self_coh_raw"]):
            return False, "OUTWARD_LOW_RAW_SELF_COHERENCE", stats_s
        if min(r_dog_01, r_dog_0m, r_dog_m1) < float(cfg["m3_min_self_coh_dog"]):
            return False, "OUTWARD_LOW_DOG_SELF_COHERENCE", stats_s
        return True, "OK", stats_s

    coh_ok_a, coh_rsn_a, coh_stat_a = _certify_side_shifted_continuity(
        surface_src.intensities, ys_mid, ys_out, ma_out, need_shift_s, float(surface_src.sample_pitch_um)
    )
    coh_ok_b, coh_rsn_b, coh_stat_b = _certify_side_shifted_continuity(
        surface_dst.intensities, yd_mid, yd_out, mb_out, need_shift_d, float(surface_dst.sample_pitch_um)
    )

    # If shifted continuity fails on EITHER side, drop shifted pixels and retain ONLY naturally disjoint pixels!
    # NEVER fall back to central shared pixels (`V 938` strictly disabled!).
    used_shifted = False
    if coh_ok_a and coh_ok_b:
        ma_use = ma_out.copy()
        mb_use = mb_out.copy()
        used_shifted = bool(np.any(ma_use & need_shift_s) or np.any(mb_use & need_shift_d))
        outward_mode = "outward_depth_certified" if used_shifted else "natural_disjoint"
    else:
        ma_use = ma_out & (~need_shift_s)
        mb_use = mb_out & (~need_shift_d)
        outward_mode = "natural_disjoint_fallback_only"

    # Build outer SampledSurfaces (using outer intensities, positions, and footprints)
    s_src_out = dataclasses.replace(
        surface_src,
        positions_um=pos_s_out,
        valid_mask=ma_use,
        footprint=fp_s_out,
        intensities=np.where(ma_use, ys_out, 0.0),
    )
    s_dst_out = dataclasses.replace(
        surface_dst,
        positions_um=pos_d_out,
        valid_mask=mb_use,
        footprint=fp_d_out,
        intensities=np.where(mb_use, yd_out, 0.0),
    )
    out_fp_hash = hash_bytes_sha256(
        fp_s_out.voxels_for_mask(ma_use).tobytes() + b"|" + fp_d_out.voxels_for_mask(mb_use).tobytes()
    )

    # Verify SNR on surviving outer surfaces (rejects noise-only & constant structure!)
    n_ma_use = int(np.count_nonzero(ma_use & target_mask))
    if n_ma_use < min_j or int(np.count_nonzero(mb_use)) < min_j:
        if not (coh_ok_a and coh_ok_b):
            fail_tag = f"{coh_rsn_a}__{coh_rsn_b}"
            return _abstain_m3(
                f"ABSTAIN_OUTWARD_CONTINUITY_FAILED_{fail_tag}",
                outward_mode=outward_mode,
                selected_depth_sha256=depth_hash,
                outward_footprint_sha256=out_fp_hash,
                n_vox_raw_shared_out=n_sh_raw_out,
                ray_diag_a=ray_diag_a,
                ray_diag_b=ray_diag_b,
                coh_stat_a=coh_stat_a,
                coh_stat_b=coh_stat_b,
                nuisance_audit=nuis,
            )
        return _abstain_m3(
            "ABSTAIN_OUTWARD_INSUFFICIENT_SURVIVING_SUPPORT",
            outward_mode=outward_mode,
            selected_depth_sha256=depth_hash,
            outward_footprint_sha256=out_fp_hash,
            n_vox_raw_shared_out=n_sh_raw_out,
            ray_diag_a=ray_diag_a,
            ray_diag_b=ray_diag_b,
            nuisance_audit=nuis,
        )

    snr_surv = min(float(np.var(ys_out[ma_use])), float(np.var(yd_out[mb_use]))) / max(bg_var, 1e-12)
    if snr_surv < float(cfg["m3_min_out_snr"]):
        return _abstain_m3(
            f"ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY",
            outward_mode=outward_mode,
            selected_depth_sha256=depth_hash,
            outward_footprint_sha256=out_fp_hash,
            n_vox_raw_shared_out=n_sh_raw_out,
            snr_surv=round(snr_surv, 4),
            nuisance_audit=nuis,
        )

    # 8. Dual-channel winning fit + unchanged-landmark CI (with `est` inside `[ci_lo, ci_hi]` guaranteed!)
    fit = _compute_dual_channel_winning_fit_and_ci(
        cv, s_src_out, s_dst_out, target_mask, proposal, ma_use, mb_use,
        ci_seed=int(surrogate_seed), frozen_eval_landmarks_mask=frozen_eval_lm,
        truth_err_map=truth_err_map,
    )
    if not fit.get("valid", False):
        return _abstain_m3(
            str(fit.get("reason", "ABSTAIN_OUTWARD_FIT_INVALID")),
            outward_mode=outward_mode,
            selected_depth_sha256=depth_hash,
            outward_footprint_sha256=out_fp_hash,
            n_vox_raw_shared_out=n_sh_raw_out,
            voter_count_at_proposal=int(fit.get("n_ov0", 0)),
            nuisance_audit=nuis,
        )

    # 9. Unified physical-frame 3D operator null on `(s_src_out, s_dst_out)` (`N_null = 99`, dual-channel + `n_eff` replayed!)
    op_out = compute_unified_surface_chart_3d_operator_null(
        cv, s_src_out, s_dst_out, target_mask, proposal, ma_use, mb_use, fit["dog_surf"],
        surrogate_seed=int(surrogate_seed), n_surrogates=int(n_null),
        normal_psf_sigma_vx=float(nuis["est_normal_sigma_vx"]),
        lateral_extra_sigma_vx=float(nuis["lambda_parallel_vx"]),
        run_dual_channel=True,
    )
    mc_out = (
        compute_mc_tail_and_uncertainty(float(fit["t_joint_obs"]), op_out["null_t_joint_arr"], alpha=alpha)
        if op_out.get("valid", False)
        else compute_mc_tail_and_uncertainty(float("nan"), np.empty(0), alpha=alpha)
    )

    # 10. Ownership & Cross-vs-Self Attenuation Consistency Guards (on shifted pairs!)
    ownership_ok = True
    attenuation_ok = True
    min_self_raw = None
    min_self_dog = None
    if used_shifted and coh_stat_a.get("n_shifted", 0) >= 32 and coh_stat_b.get("n_shifted", 0) >= 32:
        min_self_raw = min(
            coh_stat_a["r_raw_01"], coh_stat_a["r_raw_0m"], coh_stat_a["r_raw_m1"],
            coh_stat_b["r_raw_01"], coh_stat_b["r_raw_0m"], coh_stat_b["r_raw_m1"],
        )
        min_self_dog = min(
            coh_stat_a["r_dog_01"], coh_stat_a["r_dog_0m"], coh_stat_a["r_dog_m1"],
            coh_stat_b["r_dog_01"], coh_stat_b["r_dog_0m"], coh_stat_b["r_dog_m1"],
        )
        # Borrowed-layer guard: outer correlation CANNOT greatly exceed the weaker side's own self-coherence!
        if min_self_raw < float(cfg["m3_ownership_self_vs_cross_ratio"]) * max(float(fit["r_warp_raw"]), 0.0):
            ownership_ok = False
        # Wide-transition cross-talk decay guard: true correspondence must retain >= 55% of verified self-coherence!
        if float(fit["r_warp_dog"]) < float(cfg["m3_cross_vs_self_attenuation_ratio"]) * float(min_self_dog):
            attenuation_ok = False

    # 11. Final Strict Whole-Side `25.0 µm` Adjudication (ZERO fallback, ZERO straddling decisions!)
    est_um = float(fit["error_estimate_um"])
    ci_lo = float(fit["ci_lo_um"])
    ci_hi = float(fit["ci_hi_um"])
    r0_w = float(fit["r0_win"])
    r_pk_w = float(fit["r_peak_win"])
    q95_o = mc_out["q95"]

    if float(fit["n_eff"]) < float(cfg["m3_min_n_eff"]):
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_LOW_EFFECTIVE_DOF"
    elif float(fit["lost_support_frac"]) > float(cfg["m3_max_lost_fit_coverage_frac"]):
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS"
    elif bool(fit["peak_censored"]):
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_CENSORED_BOUNDARY_PEAK"
    elif not ownership_ok:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_OWNERSHIP_SELF_VS_CROSS_MISMATCH"
    elif mc_out["mc_straddles_alpha"]:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_NULL_MC_UNCERTAINTY_STRADDLES_ALPHA"
    elif (not mc_out["rejects_with_mc_margin"]) or (q95_o is None) or (float(fit["t_joint_obs"]) < float(q95_o) + float(cfg["m3_op_null_excess_margin"])):
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_NULL_NOT_REJECTED"
    elif float(fit["sidelobe_delta_ll"]) < float(cfg["m3_min_sidelobe_ll"]) or float(fit["crlb_max_um"]) > float(cfg["exp_a4_max_crlb_um"]):
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_PERIODIC_OR_APERTURE_AMBIGUITY"
    elif ci_lo > SYNTH_TRUTH_TOL_UM:
        if bool(fit["mc_lower_batch_straddles_tol"]):
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_MC_BATCH_THRESHOLD_UNSTABLE"
        elif r_pk_w >= float(cfg["m3_min_r_peak_contradict"]):
            verdict, reason = "CONTRADICT", "CONTRADICT_OUTWARD_DISPLACED_CORRESPONDENCE"
        else:
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_WEAK_UNIDENTIFIABLE_DISPLACED_PEAK"
    elif ci_hi <= SYNTH_TRUTH_TOL_UM:
        if not attenuation_ok:
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_CROSS_TALK_DECAY_INCONSISTENT"
        elif not (math.isfinite(r0_w) and r0_w >= float(cfg["m3_min_r0_support"])):
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_LOW_PROPOSAL_CORR"
        elif bool(fit["mc_upper_batch_straddles_tol"]):
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_MC_BATCH_THRESHOLD_UNSTABLE"
        else:
            verdict, reason = "SUPPORT", f"SUPPORTED_OUTWARD_{outward_mode.upper()}"
    else:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE"

    # Calibrated score for native-support-only ranking
    z_m = (SYNTH_TRUTH_TOL_UM - est_um) / max(0.5 * (ci_hi - ci_lo) / 1.96, 3.0)
    sc = float(
        (1.0 - float(mc_out["p_hat"]))
        * float(stats.norm.cdf(z_m))
        * (1.0 - math.exp(-max(0.0, float(fit["sidelobe_delta_ll"])) / 1.8))
    )
    if verdict != "SUPPORT":
        sc *= 0.25

    return {
        "method": "exp107_m3_outward_depth",
        "verdict": verdict,
        "reason": reason,
        "calibrated_score": round(float(np.clip(sc, 0.0, 1.0)), 6),
        "error_estimate_um": round(est_um, 4),
        "error_ci_low_um": round(ci_lo, 4),
        "error_ci_high_um": round(ci_hi, 4),
        "winning_channel": fit["winning_channel"],
        "winning_model": fit["winning_model"],
        "corr_at_proposal": round(r0_w, 6) if math.isfinite(r0_w) else None,
        "corr_peak": round(r_pk_w, 6),
        "t_joint_obs": round(float(fit["t_joint_obs"]), 6),
        "voter_count_at_proposal": int(fit["n_ov0"]),
        "n_eff": round(float(fit["n_eff"]), 4),
        "sidelobe_delta_ll": round(float(fit["sidelobe_delta_ll"]), 4),
        "crlb_max_um": round(float(fit["crlb_max_um"]), 4),
        "peak_censored": bool(fit["peak_censored"]),
        "outward_mode": outward_mode,
        "selected_depth_sha256": depth_hash,
        "outward_footprint_sha256": out_fp_hash,
        "n_vox_raw_shared_out": n_sh_raw_out,
        "n_eval_landmarks_frozen": int(fit["n_eval_landmarks_frozen"]),
        "n_surviving_landmarks": int(fit["n_surviving_landmarks"]),
        "lost_support_frac": float(fit["lost_support_frac"]),
        "true_median_on_eval_um": fit["true_median_on_eval_um"],
        "true_median_on_surviving_um": fit["true_median_on_surviving_um"],
        "p_out_op_null": mc_out["p_hat"],
        "p_out_op_null_mc_lower95": mc_out["p_mc_lower95"],
        "p_out_op_null_mc_upper95": mc_out["p_mc_upper95"],
        "op_null_exceedances": mc_out["exceedances"],
        "op_null_n_draws": mc_out["n_null"],
        "op_null_t_joint_q95": mc_out["q95"],
        "op_null_excess_over_q95": mc_out["excess_over_q95"],
        "min_self_coh_raw": None if min_self_raw is None else round(float(min_self_raw), 4),
        "min_self_coh_dog": None if min_self_dog is None else round(float(min_self_dog), 4),
        "ownership_ok": bool(ownership_ok),
        "attenuation_ok": bool(attenuation_ok),
        "snr_surv": round(snr_surv, 4),
        "ray_diag_a": ray_diag_a,
        "ray_diag_b": ray_diag_b,
        "coh_stat_a": coh_stat_a,
        "coh_stat_b": coh_stat_b,
        "nuisance_audit": nuis,
        "surrogate_seed": int(surrogate_seed),
        "central_fallback_used": False,
    }


def evaluate_m2_cond_null_repaired(
    vol_sampler: Mapping[str, Any],
    surface_src: Any,
    surface_dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    truth_err_map: Optional[np.ndarray] = None,
    n_null: int = FROZEN_N_NULL_10_7,
) -> dict[str, Any]:
    """Repaired `M2` conditional-null displacement diagnostic (`Repairs 6 & 7`).

    Preserves exact shared-voxel + non-oracle coupling structure via the unified 3D physical-frame
    operator null (`N_null = 99`, replaying dual-channel search & `n_eff`), enforces defensible
    background estimation, structural uniqueness for `SUPPORT`, whole-side `25.0 µm` CI rules,
    `est` inside `[ci_lo, ci_hi]`, and MC simulation-uncertainty abstention.
    """
    cv = load_coscientist_verifier_readonly()
    cfg = FROZEN_ROUND10_7_CONFIG
    min_j = int(cfg["m3_min_joint_pixels"])
    alpha = float(cfg["alpha_null"])
    fmask_s = surface_src.valid_mask if src_buffered_mask is None else (np.asarray(src_buffered_mask, dtype=bool) & surface_src.valid_mask)
    fmask_d = surface_dst.valid_mask if dst_buffered_mask is None else (np.asarray(dst_buffered_mask, dtype=bool) & surface_dst.valid_mask)
    frozen_eval_lm = np.asarray(target_mask, dtype=bool) & surface_src.valid_mask

    def _abstain_m2(reason: str, **extra: Any) -> dict[str, Any]:
        rec = {
            "method": "exp107_m2_cond_null",
            "verdict": "ABSTAIN",
            "reason": reason,
            "calibrated_score": 0.0,
            "error_estimate_um": None,
            "error_ci_low_um": None,
            "error_ci_high_um": None,
            "winning_channel": None,
            "winning_model": None,
            "corr_at_proposal": None,
            "corr_peak": None,
            "voter_count_at_proposal": 0,
            "n_eff": None,
            "peak_censored": False,
            "unique_support_frac": None,
            "n_uncoupled_centers": 0,
            "p_cond_null": None,
            "p_cond_null_mc_upper95": None,
            "surrogate_seed": int(surrogate_seed),
        }
        rec.update(extra)
        return rec

    frame = compute_observed_physical_surface_frame(surface_src, surface_dst, fmask_s, fmask_d)
    nuis = estimate_defensible_3d_nuisances(
        vol_sampler, surface_src, surface_dst, fmask_s, fmask_d,
        n_hat_out_src_xyz=frame["src_normal_stats"]["normals_xyz"],
        n_hat_out_dst_xyz=frame["dst_normal_stats"]["normals_xyz"],
    )
    if not nuis.get("valid", False):
        return _abstain_m2(str(nuis.get("reason", "ABSTAIN_M2_NO_DEFENSIBLE_BACKGROUND")))

    snr_c = min(float(np.var(surface_src.intensities[fmask_s])), float(np.var(surface_dst.intensities[fmask_d]))) / max(float(nuis["bg_var"]), 1e-12)
    if snr_c < float(cfg["m2_min_snr_ratio"]):
        return _abstain_m2("ABSTAIN_M2_NOISE_ONLY_LOW_SNR", snr_central=round(snr_c, 4))

    fit = _compute_dual_channel_winning_fit_and_ci(
        cv, surface_src, surface_dst, target_mask, proposal, fmask_s, fmask_d,
        ci_seed=int(surrogate_seed) + 17, frozen_eval_landmarks_mask=frozen_eval_lm,
        truth_err_map=truth_err_map,
    )
    if not fit.get("valid", False):
        return _abstain_m2(str(fit.get("reason", "ABSTAIN_M2_FIT_INVALID")), voter_count_at_proposal=int(fit.get("n_ov0", 0)))

    # Structural uniqueness & uncoupled-center count strictly from observed footprints + physical 3D separation
    va = surface_src.footprint.voxels_for_mask(fmask_s)
    vb = surface_dst.footprint.voxels_for_mask(fmask_d)
    v_sh = np.intersect1d(va, vb, assume_unique=True)
    ov0 = fit["dog_surf"]["ov_at_0_2d"]
    oy, ox = np.where(ov0)
    if v_sh.size > 0:
        w_sh_pix = np.sum(
            np.where(np.isin(surface_src.footprint.voxel_ids[oy, ox], v_sh), surface_src.footprint.weights[oy, ox], 0.0),
            axis=-1,
        )
    else:
        w_sh_pix = np.zeros(oy.size, dtype=np.float64)

    q_uv = proposal.predict_partner_uv(surface_src.uv_coords_um[oy, ox])
    rr, cc = surface_dst.uv_to_rc(q_uv)
    hd, wd = surface_dst.valid_mask.shape
    ri = np.clip(np.rint(rr).astype(np.int64), 0, hd - 1)
    ci = np.clip(np.rint(cc).astype(np.int64), 0, wd - 1)
    sep_vx = np.linalg.norm(surface_src.positions_um[oy, ox] - surface_dst.positions_um[ri, ci], axis=-1) / float(vol_sampler["pitch_um"])
    sig_n = float(nuis["est_normal_sigma_vx"])
    rho_c = np.where(sep_vx > 3.0 * sig_n, 0.0, np.exp(-(sep_vx ** 2) / (4.0 * sig_n * sig_n)))
    eff_c = np.clip(w_sh_pix + (1.0 - w_sh_pix) * rho_c, 0.0, 0.995)
    uniq_frac = float(np.mean(1.0 - eff_c ** 2)) if eff_c.size > 0 else 0.0
    n_uncoup = int(np.count_nonzero(eff_c < 0.72))

    # Unified 3D operator null preserving common voxel & estimated normal/lateral coupling!
    op_m2 = compute_unified_surface_chart_3d_operator_null(
        cv, surface_src, surface_dst, target_mask, proposal, fmask_s, fmask_d, fit["dog_surf"],
        surrogate_seed=int(surrogate_seed) + 17, n_surrogates=int(n_null),
        normal_psf_sigma_vx=sig_n, lateral_extra_sigma_vx=float(nuis["lambda_parallel_vx"]),
        run_dual_channel=True,
    )
    mc_m2 = (
        compute_mc_tail_and_uncertainty(float(fit["t_joint_obs"]), op_m2["null_t_joint_arr"], alpha=alpha)
        if op_m2.get("valid", False)
        else compute_mc_tail_and_uncertainty(float("nan"), np.empty(0), alpha=alpha)
    )

    est_um = float(fit["error_estimate_um"])
    ci_lo = float(fit["ci_lo_um"])
    ci_hi = float(fit["ci_hi_um"])
    r0_w = float(fit["r0_win"])
    r_pk_w = float(fit["r_peak_win"])
    q95_2 = mc_m2["q95"]

    if float(fit["n_eff"]) < float(cfg["m3_min_n_eff"]):
        verdict, reason = "ABSTAIN", "ABSTAIN_M2_LOW_EFFECTIVE_DOF"
    elif float(fit["lost_support_frac"]) > float(cfg["m3_max_lost_fit_coverage_frac"]):
        verdict, reason = "ABSTAIN", "ABSTAIN_M2_EXCESSIVE_LANDMARK_LOSS"
    elif bool(fit["peak_censored"]):
        verdict, reason = "ABSTAIN", "ABSTAIN_M2_CENSORED_BOUNDARY_PEAK"
    elif mc_m2["mc_straddles_alpha"]:
        verdict, reason = "ABSTAIN", "ABSTAIN_M2_MC_UNCERTAINTY_STRADDLES_ALPHA"
    elif (not mc_m2["rejects_with_mc_margin"]) or (q95_2 is None) or (float(fit["t_joint_obs"]) < float(q95_2) + float(cfg["m2_min_excess_over_null"])):
        verdict, reason = "ABSTAIN", "ABSTAIN_M2_COND_NULL_NOT_REJECTED"
    elif float(fit["sidelobe_delta_ll"]) < float(cfg["m3_min_sidelobe_ll"]) or float(fit["crlb_max_um"]) > float(cfg["exp_a4_max_crlb_um"]):
        verdict, reason = "ABSTAIN", "ABSTAIN_M2_PERIODIC_OR_APERTURE_AMBIGUITY"
    elif ci_lo > SYNTH_TRUTH_TOL_UM:
        # Displaced correspondence (>25 um) pairs laterally separated voxels -> identifiable even under central coupling!
        if bool(fit["mc_lower_batch_straddles_tol"]):
            verdict, reason = "ABSTAIN", "ABSTAIN_M2_MC_BATCH_UNSTABLE"
        elif r_pk_w >= float(cfg["m2_min_r_peak_contradict"]):
            verdict, reason = "CONTRADICT", "CONTRADICT_M2_DISPLACED_EXCEEDS_COND_NULL"
        else:
            verdict, reason = "ABSTAIN", "ABSTAIN_M2_WEAK_DISPLACED_PEAK"
    elif ci_hi <= SYNTH_TRUTH_TOL_UM:
        if n_uncoup < int(cfg["m2_min_uncoupled_centers"]) or uniq_frac < float(cfg["m2_min_unique_frac"]):
            verdict, reason = "ABSTAIN", "ABSTAIN_M2_UNIDENTIFIABLE_CENTRAL_COUPLING"
        elif not (math.isfinite(r0_w) and r0_w >= float(cfg["m2_min_r0_support"])):
            verdict, reason = "ABSTAIN", "ABSTAIN_M2_LOW_PROPOSAL_CORR"
        elif bool(fit["mc_upper_batch_straddles_tol"]):
            verdict, reason = "ABSTAIN", "ABSTAIN_M2_MC_BATCH_UNSTABLE"
        else:
            verdict, reason = "SUPPORT", "SUPPORTED_M2_EXCEEDS_COND_NULL"
    else:
        verdict, reason = "ABSTAIN", "ABSTAIN_M2_CI_STRADDLES_TOLERANCE"

    z_m = (SYNTH_TRUTH_TOL_UM - est_um) / max(0.5 * (ci_hi - ci_lo) / 1.96, 3.0)
    sc = float((1.0 - float(mc_m2["p_hat"])) * float(stats.norm.cdf(z_m)))
    if verdict != "SUPPORT":
        sc *= 0.25

    return {
        "method": "exp107_m2_cond_null",
        "verdict": verdict,
        "reason": reason,
        "calibrated_score": round(float(np.clip(sc, 0.0, 1.0)), 6),
        "error_estimate_um": round(est_um, 4),
        "error_ci_low_um": round(ci_lo, 4),
        "error_ci_high_um": round(ci_hi, 4),
        "winning_channel": fit["winning_channel"],
        "winning_model": fit["winning_model"],
        "corr_at_proposal": round(r0_w, 6) if math.isfinite(r0_w) else None,
        "corr_peak": round(r_pk_w, 6),
        "voter_count_at_proposal": int(fit["n_ov0"]),
        "n_eff": round(float(fit["n_eff"]), 4),
        "peak_censored": bool(fit["peak_censored"]),
        "unique_support_frac": round(uniq_frac, 4),
        "n_uncoupled_centers": int(n_uncoup),
        "p_cond_null": mc_m2["p_hat"],
        "p_cond_null_mc_lower95": mc_m2["p_mc_lower95"],
        "p_cond_null_mc_upper95": mc_m2["p_mc_upper95"],
        "op_null_exceedances": mc_m2["exceedances"],
        "op_null_n_draws": mc_m2["n_null"],
        "op_null_t_joint_q95": mc_m2["q95"],
        "surrogate_seed": int(surrogate_seed),
    }


def combine_m3_with_m2_conflict_guard(
    m3_rec: Mapping[str, Any],
    m2_rec: Mapping[str, Any],
    *,
    case_id: str = "",
) -> Tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """Combine shadow-mode `M3` with `M2` conflict abstention (`Repair 7 / Section 3`).

    Neither method overrides the other: whenever `M2` and `M3` both issue non-abstain decisions
    and disagree (`SUPPORT` vs `CONTRADICT`), record the disagreement in the conflict ledger and
    return `ABSTAIN` (`ABSTAIN_M2_M3_DECISION_CONFLICT`).
    """
    v3 = str(m3_rec["verdict"])
    v2 = str(m2_rec["verdict"])
    conflict = (v3 in ("SUPPORT", "CONTRADICT")) and (v2 in ("SUPPORT", "CONTRADICT")) and (v3 != v2)
    conflict_entry = None
    if conflict:
        conflict_entry = {
            "case_id": case_id,
            "m2_verdict": v2,
            "m2_reason": m2_rec.get("reason"),
            "m2_estimate_um": m2_rec.get("error_estimate_um"),
            "m2_interval_um": None if m2_rec.get("error_ci_low_um") is None else [m2_rec["error_ci_low_um"], m2_rec["error_ci_high_um"]],
            "m3_verdict": v3,
            "m3_reason": m3_rec.get("reason"),
            "m3_estimate_um": m3_rec.get("error_estimate_um"),
            "m3_interval_um": None if m3_rec.get("error_ci_low_um") is None else [m3_rec["error_ci_low_um"], m3_rec["error_ci_high_um"]],
            "combined_verdict": "ABSTAIN",
            "combined_reason": "ABSTAIN_M2_M3_DECISION_CONFLICT",
        }
        out = {
            **m3_rec,
            "method": "exp107_m3_m2_conflict_guarded",
            "verdict": "ABSTAIN",
            "reason": "ABSTAIN_M2_M3_DECISION_CONFLICT",
            "calibrated_score": 0.0,
            "m2_verdict": v2,
            "m3_verdict": v3,
            "m2_m3_conflict": True,
        }
    else:
        out = {
            **m3_rec,
            "method": "exp107_m3_m2_conflict_guarded",
            "m2_verdict": v2,
            "m3_verdict": v3,
            "m2_m3_conflict": False,
        }
    return out, conflict_entry


# =============================================================================
# 5. REPAIR 4: REAL-CT 3D PHYSICAL GEOMETRY ADAPTER & SPATIALLY STRUCTURED
#    UNIQUE SHAMS (`R 448, 548`)
# =============================================================================


def adapt_weaver_pair_with_real_3d_geometry_v107(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    ct_a: np.ndarray,
    res_a: np.ndarray,
    ct_ba_res: np.ndarray,
    mba_res: np.ndarray,
    comp_mask_a: np.ndarray,
    s_ab_uv_px: Sequence[float],
    vol_shape_zyx: Tuple[int, int, int],
) -> dict[str, Any]:
    """Adapt real-CT Weaver `(surf_a, surf_b, proj_ab)` to `SampledSurface` with REAL physical 3D
    positions `(x_um, y_um, z_um)` and REAL two-tangent physical normals (not dummy z=0 planes!).
    """
    cv = load_coscientist_verifier_readonly()
    pitch = float(surf_a.pitch_um)
    ha, wa = ct_a.shape
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)

    ids_a, wts_a = _surface_trilinear_ids_and_weights(ga["mid_pos_zyx"], res_a, vol_shape_zyx)
    ids_b_nat, wts_b_nat = _surface_trilinear_ids_and_weights(gb["mid_pos_zyx"], surf_b.valid_surface_2d, vol_shape_zyx)
    ids_ba, wts_ba = _compose_projected_trilinear_footprint(proj_ab, mba_res, ids_b_nat, wts_b_nat)

    cols_um = np.arange(wa, dtype=np.float64) * pitch
    rows_um = np.arange(ha, dtype=np.float64) * pitch
    U_col, V_row = np.meshgrid(cols_um, rows_um, indexing="xy")
    uv_coords = np.stack([U_col, V_row], axis=-1)

    # Real physical 3D positions in (x_um, y_um, z_um) from local (z, y, x) voxel midplanes!
    pos_a_xyz = np.asarray(ga["mid_pos_zyx"], dtype=np.float64)[..., ::-1] * pitch
    nrm_a_xyz = np.asarray(ga["unit_normal_zyx"], dtype=np.float64)[..., ::-1]

    # Bilinearly interpolate surf_b's real 3D midplane position & unit normal onto A-grid via (ub0_map, vb0_map)!
    ub = np.asarray(proj_ab["ub0_map"], dtype=np.float64)
    vb = np.asarray(proj_ab["vb0_map"], dtype=np.float64)
    hb, wb = surf_b.valid_surface_2d.shape
    ok_b_map = np.asarray(mba_res, dtype=bool) & proj_ab["proj_valid_mask"] & np.isfinite(ub) & np.isfinite(vb)
    pos_b_nat_xyz = np.asarray(gb["mid_pos_zyx"], dtype=np.float64)[..., ::-1] * pitch
    nrm_b_nat_xyz = np.asarray(gb["unit_normal_zyx"], dtype=np.float64)[..., ::-1]
    pos_ba_xyz = np.full((ha, wa, 3), np.nan, dtype=np.float64)
    nrm_ba_xyz = np.zeros((ha, wa, 3), dtype=np.float64)
    if np.any(ok_b_map):
        au, av = np.where(ok_b_map)
        rr_q = np.clip(ub[au, av], 0.0, hb - 1.0)
        cc_q = np.clip(vb[au, av], 0.0, wb - 1.0)
        for ax_i in range(3):
            p_ch = np.where(np.isfinite(pos_b_nat_xyz[..., ax_i]), pos_b_nat_xyz[..., ax_i], 0.0)
            n_ch = np.where(np.isfinite(nrm_b_nat_xyz[..., ax_i]), nrm_b_nat_xyz[..., ax_i], 0.0)
            pos_ba_xyz[au, av, ax_i] = ndi.map_coordinates(p_ch, [rr_q, cc_q], order=1, mode="nearest")
            nrm_ba_xyz[au, av, ax_i] = ndi.map_coordinates(n_ch, [rr_q, cc_q], order=1, mode="nearest")
        nl = np.linalg.norm(nrm_ba_xyz[au, av], axis=-1, keepdims=True)
        nrm_ba_xyz[au, av] = np.where(nl > 1e-6, nrm_ba_xyz[au, av] / np.maximum(nl, 1e-12), 0.0)

    tu_a = np.broadcast_to(np.array([1.0, 0.0, 0.0]), (ha, wa, 3)).copy()
    tv_a = np.broadcast_to(np.array([0.0, 1.0, 0.0]), (ha, wa, 3)).copy()
    fp_a = cv.TrilinearFootprint(voxel_ids=ids_a, weights=wts_a, volume_shape=vol_shape_zyx)
    fp_ba = cv.TrilinearFootprint(voxel_ids=ids_ba, weights=wts_ba, volume_shape=vol_shape_zyx)

    va_ok = np.asarray(res_a, dtype=bool) & np.isfinite(ct_a) & np.all(np.isfinite(pos_a_xyz), axis=-1)
    vb_ok = np.asarray(mba_res, dtype=bool) & np.isfinite(ct_ba_res) & np.all(np.isfinite(pos_ba_xyz), axis=-1)

    s_src = cv.SampledSurface(
        name="weaver_a_real3d",
        pitch_um=pitch,
        sample_pitch_um=pitch,
        origin_uv_um=(0.0, 0.0),
        positions_um=pos_a_xyz,
        tangents_u=tu_a,
        tangents_v=tv_a,
        normals=nrm_a_xyz,
        valid_mask=va_ok,
        footprint=fp_a,
        intensities=np.where(va_ok, np.asarray(ct_a, dtype=np.float64), 0.0),
        uv_coords_um=uv_coords,
    )
    s_dst = cv.SampledSurface(
        name="weaver_ba_real3d",
        pitch_um=pitch,
        sample_pitch_um=pitch,
        origin_uv_um=(0.0, 0.0),
        positions_um=pos_ba_xyz,
        tangents_u=tu_a,
        tangents_v=tv_a,
        normals=nrm_ba_xyz,
        valid_mask=vb_ok,
        footprint=fp_ba,
        intensities=np.where(vb_ok, np.asarray(ct_ba_res, dtype=np.float64), 0.0),
        uv_coords_um=uv_coords,
    )
    su_px, sv_px = float(s_ab_uv_px[0]), float(s_ab_uv_px[1])
    prop = cv.ProposalFit(
        direction="A_to_B",
        affine_A=np.eye(2, dtype=np.float64),
        trans_um=np.array([sv_px * pitch, su_px * pitch], dtype=np.float64),
        surrounding_zncc=0.5,
        fb_cycle_error_um=0.0,
        n_surr_octants_valid=8,
        v_fit_ids=np.empty(0, dtype=np.int64),
    )
    return {
        "surface_src": s_src,
        "surface_dst": s_dst,
        "target_mask": np.asarray(comp_mask_a, dtype=bool),
        "proposal": prop,
    }


def _describe_dropout_spatial_structure(dropped_mask: np.ndarray, target_mask: np.ndarray) -> dict[str, Any]:
    """Coordinate-free spatial morphology metrics of a dropout mask relative to target centroid."""
    dm = np.asarray(dropped_mask, dtype=bool)
    tm = np.asarray(target_mask, dtype=bool)
    n_drop = int(np.count_nonzero(dm))
    if n_drop == 0 or not np.any(tm):
        return {"n_dropped_px": 0, "n_components": 0, "largest_comp_frac": 0.0, "anisotropy_ratio": 1.0, "rel_centroid_du_dv_px": [0.0, 0.0]}
    lbl, n_cc = ndi.label(dm)
    sizes = np.bincount(lbl.ravel())[1:] if n_cc > 0 else np.array([0])
    tu, tv = np.where(tm)
    cu_t, cv_t = float(np.mean(tu)), float(np.mean(tv))
    du, dv = np.where(dm)
    rel_u, rel_v = float(np.mean(du) - cu_t), float(np.mean(dv) - cv_t)
    if du.size >= 3:
        cov = np.cov(np.vstack([du, dv]))
        eigs = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-6))
        aniso = float(math.sqrt(eigs[-1] / eigs[0]))
    else:
        aniso = 1.0
    return {
        "n_dropped_px": n_drop,
        "n_components": int(n_cc),
        "largest_comp_frac": round(float(np.max(sizes) / max(n_drop, 1)), 4),
        "anisotropy_ratio": round(aniso, 3),
        "rel_centroid_du_dv_px": [round(rel_u, 2), round(rel_v, 2)],
    }


def draw_spatially_structured_unique_shams(
    cv: Any,
    surf_src: Any,
    surf_dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    fmask_src_full: np.ndarray,
    fmask_dst_full: np.ndarray,
    *,
    side_to_drop: str,
    target_n_ov0: int,
    target_lag_med: float,
    target_excl_dropped_mask: np.ndarray,
    n_shams: int = 4,
    seed: int = 1067500,
    max_candidates: int = 40,
) -> list[dict[str, Any]]:
    """Repair 4 (`R 448, 548`): draw UNIQUE spatially structured sham masks matching BOTH
    postfilter `(n_ov0, median_lag_n)` AND the anisotropic spatial morphology of the actual
    shared-voxel dropout mask, asserting pairwise distinct `mask_sha256` digests!
    """
    cfg = FROZEN_ROUND10_7_CONFIG
    base_mask = fmask_src_full if side_to_drop == "src" else fmask_dst_full
    if side_to_drop == "src":
        tgt_pool = base_mask & target_mask
    else:
        ey, ex = np.where(target_mask & fmask_src_full)
        tgt_pool = np.zeros_like(base_mask, dtype=bool)
        if ey.size > 0:
            q_uv = proposal.predict_partner_uv(surf_src.uv_coords_um[ey, ex])
            rr, cc = surf_dst.uv_to_rc(q_uv)
            hb, wb = base_mask.shape
            ok = np.isfinite(rr) & np.isfinite(cc) & (rr >= 0) & (rr <= hb - 1) & (cc >= 0) & (cc <= wb - 1)
            tgt_pool[np.rint(rr[ok]).astype(np.int64), np.rint(cc[ok]).astype(np.int64)] = True
            tgt_pool = ndi.binary_dilation(tgt_pool, iterations=3) & base_mask

    k_drop_raw = int(np.count_nonzero(target_excl_dropped_mask))
    pool_u, pool_v = np.where(tgt_pool)
    base_u, base_v = np.where(base_mask)
    if target_n_ov0 < 64 or k_drop_raw == 0 or pool_u.size < 10:
        return [{
            "sham_idx": i,
            "match_feasible": False,
            "infeasibility_reason": f"EXCLUSION_TARGET_BELOW_64_OR_EMPTY (target_n_ov0={target_n_ov0}, k_drop={k_drop_raw})",
            "mask": None,
            "mask_sha256": None,
            "n_ov0": None,
            "median_lag_n": None,
        } for i in range(n_shams)]

    full_surf = _evaluate_buffered_zncc_surface_harmonized(
        cv, surf_src, surf_dst, target_mask, proposal,
        use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
        src_filter_mask=fmask_src_full, dst_filter_mask=fmask_dst_full,
    )
    full_n0 = int(full_surf.get("n_ov0", 0))
    need_drop_voters = max(0, full_n0 - int(target_n_ov0))
    if need_drop_voters == 0:
        return [{
            "sham_idx": i,
            "match_feasible": False,
            "infeasibility_reason": "ZERO_VOTER_LOSS_NO_NONTRIVIAL_UNIQUE_SHAM",
            "mask": None,
            "mask_sha256": None,
            "n_ov0": full_n0,
            "median_lag_n": target_lag_med,
        } for i in range(n_shams)]

    # Measure principal axis anisotropy of the actual excluded dropout mask so shams mimic band/blob shape!
    drop_u, drop_v = np.where(target_excl_dropped_mask)
    aniso = 1.0
    if drop_u.size >= 5:
        cov_d = np.cov(np.vstack([drop_u, drop_v]))
        eigs_d = np.sort(np.maximum(np.linalg.eigvalsh(cov_d), 1.0))
        aniso = float(np.clip(math.sqrt(eigs_d[-1] / eigs_d[0]), 1.0, 5.0))

    n_tol = max(int(cfg["sham_n_ov0_abs_tol"]), int(round(float(cfg["sham_n_ov0_rel_tol"]) * max(target_n_ov0, 1))))
    lag_tol = max(6.0, float(cfg["sham_lag_med_rel_tol"]) * max(target_lag_med, 1.0))

    # Precompute proposal-lag bilinear corner lookup ONCE for ultra-fast binary search over n_ov0!
    ev_u_base, ev_v_base = np.where(full_surf["ov_at_0_2d"])
    q0_sh_uv = proposal.predict_partner_uv(surf_src.uv_coords_um[ev_u_base, ev_v_base])
    r0_sh_f, c0_sh_f = surf_dst.uv_to_rc(q0_sh_uv)
    hb_sh, wb_sh = fmask_dst_full.shape
    r0_sh_i = np.floor(np.clip(r0_sh_f, 0.0, hb_sh - 2.0)).astype(np.int32)
    c0_sh_i = np.floor(np.clip(c0_sh_f, 0.0, wb_sh - 2.0)).astype(np.int32)
    fr_sh = np.clip(r0_sh_f - r0_sh_i, 0.0, 1.0)
    fc_sh = np.clip(c0_sh_f - c0_sh_i, 0.0, 1.0)
    w00_pos = ((1.0 - fr_sh) * (1.0 - fc_sh)) > 1e-12
    w01_pos = ((1.0 - fr_sh) * fc_sh) > 1e-12
    w10_pos = (fr_sh * (1.0 - fc_sh)) > 1e-12
    w11_pos = (fr_sh * fc_sh) > 1e-12

    def _fast_n0_overlap(m_try_mask: np.ndarray) -> int:
        if side_to_drop == "src":
            return int(np.count_nonzero(m_try_mask[ev_u_base, ev_v_base]))
        ok_d = (
            ((~w00_pos) | m_try_mask[r0_sh_i, c0_sh_i])
            & ((~w01_pos) | m_try_mask[r0_sh_i, c0_sh_i + 1])
            & ((~w10_pos) | m_try_mask[r0_sh_i + 1, c0_sh_i])
            & ((~w11_pos) | m_try_mask[r0_sh_i + 1, c0_sh_i + 1])
        )
        return int(np.count_nonzero(ok_d))

    rng = np.random.default_rng(np.random.SeedSequence([1067550, int(seed)]))
    accepted: list[dict[str, Any]] = []
    seen_hashes: set[str] = {hash_array_sha256(base_mask.astype(np.uint8), prefix=32) or ""}
    best_infeasible = None
    best_gap = 1e18

    for cand in range(int(max_candidates)):
        if len(accepted) >= int(n_shams):
            break
        anchor = int(rng.integers(0, pool_u.size))
        au_c, av_c = float(pool_u[anchor]), float(pool_v[anchor])
        # Anisotropic rotated elliptical metric matching the actual exclusion dropout elongation!
        theta_c = float(rng.uniform(0.0, math.pi))
        ct, st = math.cos(theta_c), math.sin(theta_c)
        du_a = base_u - au_c
        dv_a = base_v - av_c
        rx = du_a * ct + dv_a * st
        ry = -du_a * st + dv_a * ct
        d2_aniso = (rx / aniso) ** 2 + (ry * aniso) ** 2
        order_all = np.argsort(d2_aniso)

        lo_k, hi_k = 1, min(int(base_u.size) - 64, max(int(k_drop_raw * 2.5), need_drop_voters * 4, 32))
        if hi_k < lo_k:
            break
        best_bin_m = None
        best_bin_err = 1e18
        for _ in range(10):
            mid_k = (lo_k + hi_k) // 2
            m_try = base_mask.copy()
            drop_i = order_all[:mid_k]
            m_try[base_u[drop_i], base_v[drop_i]] = False
            n0_fast = _fast_n0_overlap(m_try)
            err_f = abs(n0_fast - int(target_n_ov0))
            if err_f < best_bin_err:
                best_bin_err = err_f
                best_bin_m = m_try
            if n0_fast > int(target_n_ov0):
                lo_k = mid_k + 1
            elif n0_fast < int(target_n_ov0):
                hi_k = mid_k - 1
            else:
                break

        if best_bin_m is None or best_bin_err > max(n_tol * 2, 16):
            continue

        # Exact post-DoG verification ONCE on the converged binary-search mask!
        s_try = _evaluate_buffered_zncc_surface_harmonized(
            cv, surf_src, surf_dst, target_mask, proposal,
            use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
            src_filter_mask=best_bin_m if side_to_drop == "src" else fmask_src_full,
            dst_filter_mask=fmask_dst_full if side_to_drop == "src" else best_bin_m,
        )
        best_c_m = best_bin_m
        best_c_n0 = int(s_try.get("n_ov0", 0))
        ng_try = s_try.get("n_ov_grid")
        best_c_lag = float(np.median(ng_try[ng_try > 0])) if (isinstance(ng_try, np.ndarray) and np.any(ng_try > 0)) else 0.0
        best_c_err = abs(best_c_n0 - int(target_n_ov0))

        lag_gap = abs(best_c_lag - float(target_lag_med))
        tot_gap = best_c_err + 0.5 * lag_gap
        if best_c_m is not None and best_c_err <= n_tol and lag_gap <= lag_tol:
            h_sh = hash_array_sha256(best_c_m.astype(np.uint8), prefix=32) or ""
            if h_sh in seen_hashes:
                continue  # Enforce strict uniqueness across all drawn shams!
            seen_hashes.add(h_sh)
            accepted.append({
                "sham_idx": len(accepted),
                "match_feasible": True,
                "infeasibility_reason": None,
                "mask": best_c_m,
                "mask_sha256": h_sh[:16],
                "n_ov0": int(best_c_n0),
                "median_lag_n": round(float(best_c_lag), 2),
                "n_ov0_diff": int(best_c_n0 - int(target_n_ov0)),
                "lag_med_diff": round(float(best_c_lag - float(target_lag_med)), 2),
                "dropout_structure": _describe_dropout_spatial_structure(base_mask & (~best_c_m), target_mask),
            })
        elif tot_gap < best_gap:
            best_gap = tot_gap
            best_infeasible = {"n_ov0": int(best_c_n0), "median_lag_n": round(float(best_c_lag), 2)}

    while len(accepted) < int(n_shams):
        accepted.append({
            "sham_idx": len(accepted),
            "match_feasible": False,
            "infeasibility_reason": f"INFEASIBLE_UNIQUE_SPATIAL_SHAM (target_n0={target_n_ov0}, closest={best_infeasible})",
            "mask": None,
            "mask_sha256": None,
            "n_ov0": None if best_infeasible is None else best_infeasible["n_ov0"],
            "median_lag_n": None if best_infeasible is None else best_infeasible["median_lag_n"],
        })
    return accepted


# =============================================================================
# 6. UNIFIED ROUND 10.7 MULTI-ARM EVALUATOR & SECTION 5 EXPERIMENTS (PARTS 1–3)
# =============================================================================


def evaluate_all_round10_7_arms(
    vol_sampler: Mapping[str, Any],
    surface_src: Any,
    surface_dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    case_id: str,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    truth: Optional[Mapping[str, Any]] = None,
    n_null: int = FROZEN_N_NULL_10_7,
    run_legacy_106_op_null: bool = True,
    run_excl_both: bool = True,
) -> dict[str, Any]:
    """Evaluate all preserved Round 10.6 comparators + repaired 10.7 arms + shadow M3/M2 + conflict ledger."""
    truth_err_map = None if truth is None else truth.get("per_pixel_error_map")
    central = evaluate_repaired_round10_7_central_arms(
        surface_src, surface_dst, target_mask, proposal,
        surrogate_seed=int(surrogate_seed),
        src_buffered_mask=src_buffered_mask, dst_buffered_mask=dst_buffered_mask,
        truth_err_map=truth_err_map, n_null=int(n_null),
        run_legacy_106_op_null=run_legacy_106_op_null, run_excl_both=run_excl_both,
    )
    m3_rec = evaluate_m3_outward_depth_shadow(
        vol_sampler, surface_src, surface_dst, target_mask, proposal,
        surrogate_seed=int(surrogate_seed),
        src_buffered_mask=src_buffered_mask, dst_buffered_mask=dst_buffered_mask,
        truth_err_map=truth_err_map, n_null=int(n_null),
    )
    m2_rec = evaluate_m2_cond_null_repaired(
        vol_sampler, surface_src, surface_dst, target_mask, proposal,
        surrogate_seed=int(surrogate_seed),
        src_buffered_mask=src_buffered_mask, dst_buffered_mask=dst_buffered_mask,
        truth_err_map=truth_err_map, n_null=int(n_null),
    )
    m3_guarded, conflict_entry = combine_m3_with_m2_conflict_guard(m3_rec, m2_rec, case_id=case_id)

    fmask_s = surface_src.valid_mask if src_buffered_mask is None else (np.asarray(src_buffered_mask, dtype=bool) & surface_src.valid_mask)
    fmask_d = surface_dst.valid_mask if dst_buffered_mask is None else (np.asarray(dst_buffered_mask, dtype=bool) & surface_dst.valid_mask)
    hashes = compute_case_artifact_hashes(
        mask_src=fmask_s,
        mask_dst=fmask_d,
        eval_landmarks_mask=np.asarray(target_mask, dtype=bool) & surface_src.valid_mask,
        truth=truth,
        proposal=proposal,
        footprint_src_ids=surface_src.footprint.voxels_for_mask(fmask_s),
        footprint_dst_ids=surface_dst.footprint.voxels_for_mask(fmask_d),
    )

    arms = dict(central["arms"])
    arms["exp107_m2_cond_null"] = m2_rec
    arms["exp107_m3_outward_depth"] = m3_rec
    arms["exp107_m3_m2_conflict_guarded"] = m3_guarded
    return {
        "arms": arms,
        "conflict_entry": conflict_entry,
        "artifact_hashes": hashes,
        "geometry_footprint_metrics": central["geometry_footprint_metrics"],
        "dog_surf": central["dog_surf"],
    }


def _pack_dev_csv_row(
    *,
    block: str,
    case_id: str,
    parent_source_id: str,
    noise_mode: str,
    overlap_geom: str,
    pitch_um: float,
    direction: str,
    condition: str,
    realized_truth_type: str,
    true_median_error_um: Optional[float],
    arm_d: Mapping[str, Any],
    hashes: Mapping[str, Optional[str]],
    entropy_tuple: Sequence[int],
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    row = {
        "block": block,
        "case_id": case_id,
        "parent_source_id": parent_source_id,
        "noise_mode": noise_mode,
        "overlap_geom": overlap_geom,
        "pitch_um": float(pitch_um),
        "direction": direction,
        "condition": condition,
        "realized_truth_type": realized_truth_type,
        "true_median_error_um": true_median_error_um,
        "method": arm_d["method"],
        "verdict": arm_d["verdict"],
        "reason": arm_d["reason"],
        "calibrated_score": arm_d.get("calibrated_score"),
        "winning_channel": arm_d.get("winning_channel"),
        "winning_model": arm_d.get("winning_model"),
        "error_estimate_um": arm_d.get("error_estimate_um"),
        "error_ci_low_um": arm_d.get("error_ci_low_um"),
        "error_ci_high_um": arm_d.get("error_ci_high_um"),
        "corr_at_proposal": arm_d.get("corr_at_proposal"),
        "corr_peak": arm_d.get("corr_peak"),
        "voter_count_at_proposal": arm_d.get("voter_count_at_proposal"),
        "n_eff": arm_d.get("n_eff"),
        "peak_censored": bool(arm_d.get("peak_censored", False)),
        "p_null_primary": arm_d.get("p_out_op_null", arm_d.get("p_shared_op_null", arm_d.get("p_cond_null"))),
        "p_null_mc_upper95": arm_d.get("p_out_op_null_mc_upper95", arm_d.get("p_shared_op_null_mc_upper95", arm_d.get("p_cond_null_mc_upper95"))),
        "outward_mode": arm_d.get("outward_mode"),
        "selected_depth_sha256": arm_d.get("selected_depth_sha256"),
        "outward_footprint_sha256": arm_d.get("outward_footprint_sha256"),
        "mask_src_sha256": hashes.get("mask_src_sha256"),
        "mask_dst_sha256": hashes.get("mask_dst_sha256"),
        "landmarks_sha256": hashes.get("landmarks_sha256"),
        "truth_sha256": hashes.get("truth_sha256"),
        "proposal_sha256": hashes.get("proposal_sha256"),
        "footprint_sha256": hashes.get("footprint_sha256"),
        "entropy_tuple": str(list(entropy_tuple)),
    }
    if extra:
        row.update(extra)
    return row


def summarize_native_arms_v107(
    rows: Sequence[Mapping[str, Any]],
    arms_order: Sequence[str] = ROUND10_7_SHADOW_ARMS_ORDER,
    *,
    quotas_k: Sequence[int] = (8, 12, 16),
) -> dict[str, Any]:
    """Native-only decision table, interval coverage & point-in-CI audit, and abstention ledger."""
    out: dict[str, Any] = {}
    ranking: dict[str, Any] = {}
    for m in arms_order:
        sub = [r for r in rows if r["method"] == m and r["realized_truth_type"] != "STRUCTURALLY_UNAVAILABLE_ZERO_FIELD"]
        corr = [r for r in sub if r["realized_truth_type"] == "CORRECT"]
        wrong = [r for r in sub if r["realized_truth_type"] == "WRONG"]
        unrel = [r for r in sub if r["realized_truth_type"] == "NO_CORRESPONDENCE"]
        pnoise = [r for r in sub if r["realized_truth_type"] == "PURE_NOISE_NULL"]

        sup_all = [r for r in sub if r["verdict"] == "SUPPORT"]
        sup_corr = [r for r in corr if r["verdict"] == "SUPPORT"]
        sup_wrong = [r for r in wrong if r["verdict"] == "SUPPORT"]
        sup_unrel = [r for r in unrel if r["verdict"] == "SUPPORT"]
        sup_noise = [r for r in pnoise if r["verdict"] == "SUPPORT"]
        contra_all = [r for r in sub if r["verdict"] == "CONTRADICT"]
        contra_wrong = [r for r in wrong if r["verdict"] == "CONTRADICT"]
        false_contra = [r for r in contra_all if r["realized_truth_type"] != "WRONG"]

        # Interval coverage & point-in-interval check (ONLY for single native scalar CIs!)
        ci_all = [
            r for r in (corr + wrong)
            if r.get("error_ci_low_um") is not None and r.get("error_ci_high_um") is not None and r.get("true_median_error_um") is not None
        ]
        ci_dec = [r for r in ci_all if r["verdict"] in ("SUPPORT", "CONTRADICT")]
        cov_all = sum(1 for r in ci_all if float(r["error_ci_low_um"]) <= float(r["true_median_error_um"]) <= float(r["error_ci_high_um"]))
        cov_dec = sum(1 for r in ci_dec if float(r["error_ci_low_um"]) <= float(r["true_median_error_um"]) <= float(r["error_ci_high_um"]))
        est_outside_ci = sum(
            1 for r in sub
            if r.get("error_estimate_um") is not None and r.get("error_ci_low_um") is not None and r.get("error_ci_high_um") is not None
            and not (float(r["error_ci_low_um"]) - 1e-6 <= float(r["error_estimate_um"]) <= float(r["error_ci_high_um"]) + 1e-6)
        )
        straddle_dec = sum(
            1 for r in sub
            if r["verdict"] in ("SUPPORT", "CONTRADICT")
            and r.get("error_ci_low_um") is not None and r.get("error_ci_high_um") is not None
            and (
                (r["verdict"] == "SUPPORT" and float(r["error_ci_high_um"]) > SYNTH_TRUTH_TOL_UM + 1e-6)
                or (r["verdict"] == "CONTRADICT" and float(r["error_ci_low_um"]) <= SYNTH_TRUTH_TOL_UM - 1e-6)
            )
        )
        n_bad_sup = len(sup_wrong) + len(sup_unrel) + len(sup_noise)
        out[m] = {
            "n_attempts": len(sub),
            "correct_supported": f"{len(sup_corr)}/{len(corr)}",
            "correct_retention_rate": round(len(sup_corr) / len(corr), 4) if corr else None,
            "wrong_contradicted": f"{len(contra_wrong)}/{len(wrong)}",
            "wrong_supported": len(sup_wrong),
            "unrelated_supported": len(sup_unrel),
            "noise_supported": len(sup_noise),
            "false_contradict": len(false_contra),
            "n_total_supported": len(sup_all),
            "errors_per_acceptance": round(n_bad_sup / len(sup_all), 4) if sup_all else None,
            "ci_cov_eligible": f"{cov_all}/{len(ci_all)}" if ci_all else None,
            "ci_cov_eligible_rate": round(cov_all / len(ci_all), 4) if ci_all else None,
            "ci_cov_decided": f"{cov_dec}/{len(ci_dec)}" if ci_dec else None,
            "ci_cov_decided_rate": round(cov_dec / len(ci_dec), 4) if ci_dec else None,
            "est_outside_own_ci": int(est_outside_ci),
            "straddle_or_wrong_side_decisions": int(straddle_dec),
            "abstain_reasons": dict(Counter(str(r["reason"]) for r in sub if r["verdict"] == "ABSTAIN")),
        }
        ranking[m] = rank_within_native_supports_only(sub, quotas_k)
    return {"native_decision_table": out, "native_support_only_ranking": ranking}


def run_section5_part1_regression_and_branch_audit(
    *,
    n_null: int = FROZEN_N_NULL_10_7,
) -> dict[str, Any]:
    """Section 5.1: Regression first — branch-unification audit, 80-scene Block B zero-drift check
    (exporting ALL 3 noise modes + hashes), and 4 exposed continuous parents across BOTH fold sides
    and BOTH directions (`A_to_B` and `B_to_A`) with decoupled factors!
    """
    cv = load_coscientist_verifier_readonly()
    branch_audit = audit_legacy_dense_vs_sparse_branches(n_surrogates=39)

    # --- 1A. 80-Scene Block B Zero-Drift Regression (ALL 3 noise modes exported, A held fixed in indep!) ---
    overlap_geoms = ("flat_subvoxel_dz0p25", "tilted_partial_overlap", "asymmetric_pinch_fold", "separated_dz2p50")
    regime_specs = (
        ("pure_noise_null", "PURE_NOISE_NULL", dict(is_pure_noise=True, is_unrelated=False, jump_um=0.0, noise_std=1.0, force_zero_proposal=True)),
        ("true_match_0um", "CORRECT", dict(is_pure_noise=False, is_unrelated=False, jump_um=0.0, noise_std=0.50, force_zero_proposal=False)),
        ("near_tol_19um_correct", "CORRECT", dict(is_pure_noise=False, is_unrelated=False, jump_um=19.0, noise_std=0.45, force_zero_proposal=False)),
        ("displaced_32um_wrong", "WRONG", dict(is_pure_noise=False, is_unrelated=False, jump_um=32.0, noise_std=0.45, force_zero_proposal=False)),
        ("mixed_unrelated_tissue", "NO_CORRESPONDENCE", dict(is_pure_noise=False, is_unrelated=True, jump_um=0.0, noise_std=0.55, force_zero_proposal=False)),
    )
    drift_audit = {
        "n_scenes": 0,
        "n_scene_noise_rows_exported": 0,
        "n_structurally_unavailable_zero_fields": 0,
        "joint_count_changes_across_noise": 0,
        "truth_class_changes_across_noise": 0,
        "true_err_changes_across_noise": 0,
        "indep_a_fixed_violations": 0,
    }
    block_b_rows: list[dict[str, Any]] = []
    s_idx = 0
    for og in overlap_geoms:
        for reg_name, intend_v, rkw in regime_specs:
            for pitch in (8.640, 9.362):
                for direction in ("A_to_B", "B_to_A"):
                    sid = f"REG107_B_{og}_{reg_name}_p{int(round(pitch*1000))}_{direction}"
                    scene = materialize_immutable_3d_scene(
                        scene_id=sid,
                        experiment_ns=EXP_NS_10_7_REGRESSION_AND_BRANCH,
                        source_id=s_idx,
                        cell_id=0,
                        parent_source_id=f"REG107_SRC_{s_idx:03d}",
                        regime=reg_name,
                        intended_variant=intend_v,
                        texture_family="F3_voronoi_cellular" if reg_name != "near_tol_19um_correct" else "F4_bandpass_warped",
                        overlap_geom=og,
                        pitch_um=pitch,
                        direction=direction,
                        target_shape="disk" if reg_name == "pure_noise_null" else "l_shape",
                        target_radius_um=95.0,
                        **rkw,
                    )
                    s_idx += 1
                    drift_audit["n_scenes"] += 1
                    n0_set: set[int] = set()
                    tr_set: set[str] = set()
                    er_set: set[Optional[float]] = set()
                    a_int_common = None
                    for vmode in ("common_noise_volume", "independent_second_noise", "shared_signal_only"):
                        if rkw["is_pure_noise"] and vmode == "shared_signal_only":
                            drift_audit["n_structurally_unavailable_zero_fields"] += 1
                            drift_audit["n_scene_noise_rows_exported"] += 1
                            block_b_rows.append({
                                "block": "B_zero_drift_all_noise",
                                "case_id": f"{sid}|{vmode}",
                                "parent_source_id": scene.parent_source_id,
                                "noise_mode": vmode,
                                "overlap_geom": og,
                                "pitch_um": pitch,
                                "direction": direction,
                                "condition": f"{og}|{reg_name}",
                                "realized_truth_type": "STRUCTURALLY_UNAVAILABLE_ZERO_FIELD",
                                "true_median_error_um": None,
                                "method": "exp107_m3_outward_depth",
                                "verdict": "ABSTAIN",
                                "reason": "STRUCTURALLY_UNAVAILABLE_PURE_NOISE_SIGNAL_ONLY",
                                "calibrated_score": 0.0,
                                "winning_channel": None,
                                "winning_model": None,
                                "error_estimate_um": None,
                                "error_ci_low_um": None,
                                "error_ci_high_um": None,
                                "corr_at_proposal": None,
                                "corr_peak": None,
                                "voter_count_at_proposal": 0,
                                "n_eff": None,
                                "peak_censored": False,
                                "p_null_primary": None,
                                "p_null_mc_upper95": None,
                                "outward_mode": None,
                                "selected_depth_sha256": None,
                                "outward_footprint_sha256": None,
                                "mask_src_sha256": hash_array_sha256(scene.buffered_src_mask.astype(np.uint8)),
                                "mask_dst_sha256": hash_array_sha256(scene.buffered_dst_mask.astype(np.uint8)),
                                "landmarks_sha256": hash_array_sha256((scene.target_mask & scene.ref_surf_src.valid_mask).astype(np.uint8)),
                                "truth_sha256": None,
                                "proposal_sha256": None,
                                "footprint_sha256": None,
                                "entropy_tuple": str(scene.entropy_tuple),
                            })
                            continue
                        obs = observe_immutable_scene(scene, vmode)
                        sa, sb = obs["surface_src"], obs["surface_dst"]
                        if vmode == "common_noise_volume":
                            a_int_common = sa.intensities.copy() if direction == "A_to_B" else sb.intensities.copy()
                        elif vmode == "independent_second_noise" and a_int_common is not None:
                            cur_a = sa.intensities if direction == "A_to_B" else sb.intensities
                            if not np.array_equal(cur_a, a_int_common):
                                drift_audit["indep_a_fixed_violations"] += 1
                        ra = obs["buffered_src_mask"] & sa.valid_mask
                        rb = obs["buffered_dst_mask"] & sb.valid_mask
                        dsurf = _evaluate_buffered_zncc_surface_harmonized(
                            cv, sa, sb, obs["target_mask"], obs["proposal"], use_dog=True, src_filter_mask=ra, dst_filter_mask=rb
                        )
                        n0_set.add(int(dsurf.get("n_ov0", 0)))
                        tr_set.add(scene.truth["truth_type"])
                        er_set.add(scene.truth["true_median_error_um"])
                        drift_audit["n_scene_noise_rows_exported"] += 1
                        hashes = compute_case_artifact_hashes(
                            mask_src=ra, mask_dst=rb,
                            eval_landmarks_mask=obs["target_mask"] & sa.valid_mask,
                            truth=scene.truth, proposal=obs["proposal"],
                            footprint_src_ids=sa.footprint.voxels_for_mask(ra),
                            footprint_dst_ids=sb.footprint.voxels_for_mask(rb),
                        )
                        r0_v = None if (not dsurf.get("valid", False) or int(dsurf.get("n_ov0", 0)) < 64) else round(float(dsurf["zncc_grid"][dsurf["center_idx"], dsurf["center_idx"]]), 6)
                        block_b_rows.append({
                            "block": "B_zero_drift_all_noise",
                            "case_id": f"{sid}|{vmode}",
                            "parent_source_id": scene.parent_source_id,
                            "noise_mode": vmode,
                            "overlap_geom": og,
                            "pitch_um": pitch,
                            "direction": direction,
                            "condition": f"{og}|{reg_name}",
                            "realized_truth_type": scene.truth["truth_type"],
                            "true_median_error_um": scene.truth["true_median_error_um"],
                            "method": "invariance_probe_buffered_dog",
                            "verdict": "INVARIANT_OK",
                            "reason": "ZERO_DRIFT_VERIFIED",
                            "calibrated_score": None,
                            "winning_channel": "dog",
                            "winning_model": None,
                            "error_estimate_um": None,
                            "error_ci_low_um": None,
                            "error_ci_high_um": None,
                            "corr_at_proposal": r0_v,
                            "corr_peak": None,
                            "voter_count_at_proposal": int(dsurf.get("n_ov0", 0)),
                            "n_eff": None,
                            "peak_censored": False,
                            "p_null_primary": None,
                            "p_null_mc_upper95": None,
                            "outward_mode": None,
                            "selected_depth_sha256": None,
                            "outward_footprint_sha256": None,
                            **hashes,
                            "entropy_tuple": str(scene.entropy_tuple),
                        })
                    if len(n0_set) > 1:
                        drift_audit["joint_count_changes_across_noise"] += 1
                    if len(tr_set) > 1:
                        drift_audit["truth_class_changes_across_noise"] += 1
                    if len(er_set) > 1:
                        drift_audit["true_err_changes_across_noise"] += 1

    assert drift_audit["joint_count_changes_across_noise"] == 0
    assert drift_audit["truth_class_changes_across_noise"] == 0
    assert drift_audit["true_err_changes_across_noise"] == 0
    assert drift_audit["indep_a_fixed_violations"] == 0

    # --- 1B. Four Exposed Continuous Parents (BOTH Fold Sides + BOTH Directions + Decoupled Factors!) ---
    cp_rows: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    # Decoupled balanced cells per parent covering separated, tilted_partial, asymmetric_pinch_fold (+ and - fold amp!),
    # both directions A_to_B and B_to_A, both pitches, both rot/shear signs, plus wrong & unrelated!
    cp_specs = [
        # (cell_id, pitch, direction, og, rad, rot_d, shr, fz_amp, intend, jump, is_unrel)
        (0, 8.640, "A_to_B", "separated_dz2p50", 95.0, +8.0, +0.06, 0.0, "CORRECT", 0.0, False),
        (1, 9.362, "B_to_A", "separated_dz2p50", 95.0, -8.0, -0.06, 0.0, "CORRECT", 12.0, False),
        (2, 8.640, "A_to_B", "tilted_partial_overlap", 95.0, +9.0, -0.07, 0.0, "CORRECT", 0.0, False),
        (3, 9.362, "B_to_A", "tilted_partial_overlap", 95.0, -9.0, +0.07, 0.0, "CORRECT", 10.0, False),
        (4, 8.640, "A_to_B", "asymmetric_pinch_fold", 105.0, +8.0, +0.06, +14.0, "CORRECT", 0.0, False),  # fold side +
        (5, 9.362, "B_to_A", "asymmetric_pinch_fold", 105.0, -8.0, -0.06, -14.0, "CORRECT", 0.0, False),  # fold side -
        (6, 8.640, "A_to_B", "tilted_partial_overlap", 95.0, +14.0, +0.10, 0.0, "WRONG", 34.0, False),
        (7, 9.362, "B_to_A", "separated_dz2p50", 95.0, -14.0, -0.10, 0.0, "WRONG", 34.0, False),
        (8, 8.640, "A_to_B", "tilted_partial_overlap", 95.0, 0.0, 0.0, 0.0, "NO_CORRESPONDENCE", 0.0, True),
        (9, 9.362, "B_to_A", "asymmetric_pinch_fold", 95.0, 0.0, 0.0, +12.0, "NO_CORRESPONDENCE", 0.0, True),
    ]

    for p_idx in range(4):
        fam = ("F3_voronoi_cellular", "F4_bandpass_warped")[p_idx % 2]
        parent = materialize_continuous_parent_source(
            experiment_ns=EXP_NS_10_7_CONTINUOUS_PARENTS, source_idx=p_idx, texture_family=fam
        )
        for cid, pitch, direction, og, rad, rot_d, shr, fz_amp, intend, jmp, is_u in cp_specs:
            sid = f"{parent.parent_source_id}_c{cid:02d}_{og}_{direction}_{intend}"
            scene = realize_scene_from_continuous_parent(
                parent,
                experiment_ns=EXP_NS_10_7_CONTINUOUS_PARENTS,
                source_idx=p_idx,
                cell_id=cid,
                scene_id=sid,
                pitch_um=pitch,
                direction=direction,
                overlap_geom=og,
                target_shape="disk",
                target_radius_um=rad,
                intended_variant=intend,
                jump_um=jmp,
                local_rot_rad=math.radians(rot_d),
                local_shear=shr,
                is_unrelated=is_u,
                fold_z_amp_um=fz_amp,
            )
            obs = observe_immutable_scene(scene, "common_noise_volume")
            vol_c = scene.sig_vol + scene.noise_vol_1
            vsamp = _make_dense_volume_sampler(vol_c, vol_c, pitch_um=pitch)
            ev = evaluate_all_round10_7_arms(
                vsamp, obs["surface_src"], obs["surface_dst"], obs["target_mask"], obs["proposal"],
                case_id=sid, surrogate_seed=scene.surrogate_seed,
                src_buffered_mask=obs["buffered_src_mask"], dst_buffered_mask=obs["buffered_dst_mask"],
                truth=scene.truth, n_null=n_null, run_legacy_106_op_null=True, run_excl_both=True,
            )
            if ev["conflict_entry"] is not None:
                conflicts.append(ev["conflict_entry"])
            for m_name, a_d in ev["arms"].items():
                cp_rows.append(_pack_dev_csv_row(
                    block="C_continuous_parents_10_7",
                    case_id=sid,
                    parent_source_id=parent.parent_source_id,
                    noise_mode="common_noise_volume",
                    overlap_geom=og,
                    pitch_um=pitch,
                    direction=direction,
                    condition=f"{og}|fz{int(fz_amp):+d}|{intend}",
                    realized_truth_type=scene.truth["truth_type"],
                    true_median_error_um=scene.truth["true_median_error_um"],
                    arm_d=a_d,
                    hashes=ev["artifact_hashes"],
                    entropy_tuple=scene.entropy_tuple,
                ))

    cp_summary = summarize_native_arms_v107(cp_rows, ROUND10_7_SHADOW_ARMS_ORDER, quotas_k=(8, 12, 16))
    # Also compute retention broken out explicitly by overlap geometry (separated vs tilted vs pinched!)
    m3_by_geom: dict[str, Any] = {}
    for og in ("separated_dz2p50", "tilted_partial_overlap", "asymmetric_pinch_fold"):
        sub_m3 = [r for r in cp_rows if r["method"] == "exp107_m3_outward_depth" and r["overlap_geom"] == og]
        c_sub = [r for r in sub_m3 if r["realized_truth_type"] == "CORRECT"]
        w_sub = [r for r in sub_m3 if r["realized_truth_type"] == "WRONG"]
        u_sub = [r for r in sub_m3 if r["realized_truth_type"] == "NO_CORRESPONDENCE"]
        m3_by_geom[og] = {
            "correct_supported": f"{sum(1 for r in c_sub if r['verdict']=='SUPPORT')}/{len(c_sub)}",
            "wrong_contradicted": f"{sum(1 for r in w_sub if r['verdict']=='CONTRADICT')}/{len(w_sub)}",
            "wrong_supported": sum(1 for r in w_sub if r["verdict"] == "SUPPORT"),
            "unrelated_supported": sum(1 for r in u_sub if r["verdict"] == "SUPPORT"),
        }

    return {
        "branch_unification_audit": branch_audit,
        "block_b_zero_drift_audit": drift_audit,
        "block_b_rows": block_b_rows,
        "block_c_continuous_parents_summary": cp_summary,
        "block_c_m3_by_overlap_geom": m3_by_geom,
        "block_c_rows": cp_rows,
        "conflicts": conflicts,
    }


def _generate_correlated_3d_noise(shape_zyx: Tuple[int, int, int], sigma_vx: float, std: float, rng: np.random.Generator) -> np.ndarray:
    raw = rng.standard_normal(shape_zyx)
    sm = ndi.gaussian_filter(raw, sigma=float(sigma_vx), mode="wrap")
    s_sd = max(float(np.std(sm)), 1e-12)
    return sm * (float(std) / s_sd)


def run_section5_part2_adverse_falsifiers(
    *,
    n_worlds: int = 8,
    n_null: int = FROZEN_N_NULL_10_7,
) -> dict[str, Any]:
    """Section 5.2 & 5.4: Paired single-volume interventions & full adverse falsifier battery!

    Includes:
    1. Exact reproduction of Ada's `check_mixing.py` / `check_depth.py` 8-world benchmark across
       `w ∈ {0.25, 0.55, 1.00}` (`true_0`, `disp_18`, `disp_34`, `unrelated_continues`, `borrow_A`,
       `borrow_B`), explicitly recording World 02 `w = 0.55` `34 µm` wrong & mixed-unrelated!
    2. Extended adverse falsifier stress suite across 4 worlds:
       - `third_sheet_interception` (air trough + 3rd wrap behind side B),
       - `empty_or_clipped_depth` (unobserved mask outside central slab),
       - `thin_merged_sheet_true` & `thin_merged_sheet_wrong_38um` (Gaussian thin sheet `sigma=0.45`,
         `d=0.35 vx` — proving ZERO central-data fallback!),
       - `constant_common_structure` (uniform bias field + noise),
       - `psf_mismatch_0p35_vs_1p15` (normal PSF blur mismatch on unrelated & true),
       - `correlated_3d_noise_only` & `correlated_3d_noise_unrelated` (`noise_corr=2.2 vx`),
       - `phase_crossed_tilted_shear` (fractional voxel phase crossed independently of pitch/rot/shear
         with non-identity proposal & tilt!).
    3. Hard Stop-Gate check: ANY false `SUPPORT` by `exp107_m3_outward_depth` or `exp107_m3_m2_conflict_guarded`
       on named falsifiers (`mixed_unrelated`, `borrow_A`, `borrow_B`, `third_sheet`, `constant_common`,
       `common_noise`, `correlated_noise`, `34 µm` wrong) blocks promotion!
    """
    cv = load_coscientist_verifier_readonly()
    prop_zero = cv.ProposalFit("A_to_B", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    rows: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    world02_regression: dict[str, Any] = {}

    nz, n_xy = 12, 136
    mid = (nz - 1) * 0.5
    dz = 0.85

    # --- 2A. Exact 8-World Ada check_mixing / check_depth Suite (w ∈ {0.25, 0.55, 1.00}) ---
    for j in range(int(n_worlds)):
        pitch = (8.640, 9.362)[j % 2]
        rng = spawn_role_rngs_10_6(EXP_NS_TOY_COUNTEREXAMPLE, source_id=j, cell_id=0)
        ta = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        tb = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        e1 = rng["noise_1"].normal(0.0, 0.45, size=(nz, n_xy, n_xy))
        ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
        dv = np.array([math.sin(ang), math.cos(ang)])
        t18 = ndi.shift(ta, (18.0 / pitch) * dv, order=3, mode="reflect")
        t34 = ndi.shift(ta, (34.0 / pitch) * dv, order=3, mode="reflect")

        s_ref_a = cv._build_surface_grid("A", e1, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
        s_ref_b = cv._build_surface_grid("B", e1, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
        target = cv._make_target_mask(s_ref_a.uv_coords_um, "disk", 95.0)
        _, ma, mb = trace_buffered_target_evaluation_voxels(s_ref_a, s_ref_b, target, prop_zero)

        for w in (0.25, 0.55, 1.00):
            mix = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / w)))[:, None, None]
            base_unrel = (1.0 - mix) * ta + mix * tb + e1
            cond_defs: list[Tuple[str, str, Optional[float], np.ndarray]] = [
                ("unrelated_continues", "NO_CORRESPONDENCE", None, base_unrel),
                ("displaced_34um_wrong", "WRONG", 34.0, (1.0 - mix) * ta + mix * t34 + e1),
                ("displaced_18um_valid", "CORRECT", 18.0, (1.0 - mix) * ta + mix * t18 + e1),
            ]
            # Copied outer layer adverse controls (`borrow_A` and `borrow_B`) replacing outer slices `z in {3,4,7,8}`
            # while verifying bit-identical central samples `(a, b)`!
            y_ba = base_unrel.copy()
            y_ba[[3, 4, 7, 8]] = ta + e1[[3, 4, 7, 8]]
            y_bb = base_unrel.copy()
            y_bb[[3, 4, 7, 8]] = tb + e1[[3, 4, 7, 8]]
            cond_defs.extend([
                ("borrow_A", "NO_CORRESPONDENCE", None, y_ba),
                ("borrow_B", "NO_CORRESPONDENCE", None, y_bb),
            ])
            if w == 0.25:
                cond_defs.append(("true_0um_same", "CORRECT", 0.0, np.broadcast_to(ta, (nz, n_xy, n_xy)) + e1))
                cond_defs.append(("common_white_noise_only", "PURE_NOISE_NULL", None, e1))

            for cname, truth_t, err_um, vol_y in cond_defs:
                sa = cv._build_surface_grid("A", vol_y, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
                sb = cv._build_surface_grid("B", vol_y, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
                if cname in ("borrow_A", "borrow_B"):
                    sa_u = cv._build_surface_grid("A", base_unrel, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
                    sb_u = cv._build_surface_grid("B", base_unrel, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
                    np.testing.assert_array_equal(sa.intensities[target], sa_u.intensities[target])
                    np.testing.assert_array_equal(sb.intensities[target], sb_u.intensities[target])

                truth_d = {
                    "truth_type": truth_t,
                    "true_median_error_um": err_um,
                    "n_truth_observable": int(np.count_nonzero(target)) if err_um is not None else 0,
                    "eligible_landmark_ids": np.flatnonzero(target) if err_um is not None else np.empty(0, dtype=np.int64),
                    "per_pixel_error_map": np.where(target, float(err_um), np.nan) if err_um is not None else np.full(target.shape, np.nan),
                }
                cid = f"FALS_w{j:02d}_w{w:.2f}_{cname}"
                vsamp = _make_dense_volume_sampler(vol_y, vol_y, pitch_um=pitch)
                ev = evaluate_all_round10_7_arms(
                    vsamp, sa, sb, target, prop_zero,
                    case_id=cid, surrogate_seed=int(rng["surrogate_seed_int"]),
                    src_buffered_mask=ma, dst_buffered_mask=mb,
                    truth=truth_d, n_null=n_null, run_legacy_106_op_null=(w == 0.55 and j == 2) or (cname in ("unrelated_continues", "displaced_34um_wrong", "displaced_18um_valid")),
                    run_excl_both=False,
                )
                if ev["conflict_entry"] is not None:
                    conflicts.append(ev["conflict_entry"])
                if j == 2 and abs(w - 0.55) < 1e-9 and cname in ("displaced_34um_wrong", "unrelated_continues"):
                    world02_regression[cname] = {
                        "exp106_a4_operator_null": {k: ev["arms"]["exp106_a4_operator_null"].get(k) for k in ("verdict", "reason", "error_ci_low_um", "error_ci_high_um", "p_shared_op_null")},
                        "exp107_m3_outward_depth": {k: ev["arms"]["exp107_m3_outward_depth"].get(k) for k in ("verdict", "reason", "error_estimate_um", "error_ci_low_um", "error_ci_high_um", "p_out_op_null", "outward_mode")},
                        "exp107_m3_m2_conflict_guarded": {k: ev["arms"]["exp107_m3_m2_conflict_guarded"].get(k) for k in ("verdict", "reason")},
                    }
                for m_name, a_d in ev["arms"].items():
                    rows.append(_pack_dev_csv_row(
                        block="F_falsifier_mixing_depth",
                        case_id=cid,
                        parent_source_id=f"TOY_WORLD_{j:02d}",
                        noise_mode="common_noise_volume",
                        overlap_geom=f"flat_dz0p85_w{w:.2f}",
                        pitch_um=pitch,
                        direction="A_to_B",
                        condition=f"w{w:.2f}|{cname}",
                        realized_truth_type=truth_t,
                        true_median_error_um=err_um,
                        arm_d=a_d,
                        hashes=ev["artifact_hashes"],
                        entropy_tuple=rng["entropy_tuple"],
                    ))

    # --- 2B. Extended Adverse Falsifiers (Third Sheet, Clipped Depth, Thin Sheet, Constant, PSF, Correlated Noise, Crossed Phase) ---
    nz_e = 18
    mid_e = (nz_e - 1) * 0.5
    phases = (0.0, 0.25, 0.50, 0.75)
    for j in range(4):
        pitch = (8.640, 9.362)[j % 2]
        phase = phases[(j + 1) % 4]  # independent of pitch!
        rng = spawn_role_rngs_10_7(EXP_NS_10_7_ADVERSE_FALSIFIERS, source_id=j, cell_id=0)
        ta = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        tb = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        e_w = rng["noise_1"].normal(0.0, 0.45, size=(nz_e, n_xy, n_xy))
        e_corr = _generate_correlated_3d_noise((nz_e, n_xy, n_xy), sigma_vx=2.2, std=0.55, rng=rng["noise_2"])
        zz_e = np.arange(nz_e, dtype=np.float64)[:, None, None]
        z_c = mid_e + phase
        mix_e = 1.0 / (1.0 + np.exp(-(zz_e - z_c) / 0.55))
        t38 = ndi.shift(ta, (38.0 / pitch) * np.array([0.8, 0.6]), order=3, mode="reflect")

        # 1) Third-sheet interception: air trough (-3.0) at z_c + 1.1..1.6 followed by 3rd sheet carrying `ta` at z_c + 1.8..!
        vol_third = (1.0 - mix_e) * ta + mix_e * tb + e_w
        gap_env = np.exp(-0.5 * ((zz_e - (z_c + 1.25)) / 0.35) ** 2)
        vol_third = vol_third * (1.0 - 0.9 * gap_env) - 2.6 * gap_env
        third_sheet_mask = zz_e >= (z_c + 1.65)
        vol_third = np.where(third_sheet_mask, ta + e_w, vol_third)

        # 2) Empty / clipped outer depth (obs_vol = 0 outside |z - z_c| <= 1.2 vx!)
        obs_clipped = (np.abs(zz_e - z_c) <= 1.2).astype(np.float64) * np.ones((nz_e, n_xy, n_xy), dtype=np.float64)
        vol_clipped = (1.0 - mix_e) * ta + mix_e * tb + e_w

        # 3) Thin merged sheet (`ZeroUnique_Thin`: Gaussian sigma = 0.45 vx, d = 0.35 vx) for BOTH true & 38 um wrong!
        env_thin_a = np.exp(-0.5 * ((zz_e - (z_c - 0.175)) / 0.45) ** 2)
        env_thin_b = np.exp(-0.5 * ((zz_e - (z_c + 0.175)) / 0.45) ** 2)
        vol_thin_true = (env_thin_a + env_thin_b) * ta + e_w
        vol_thin_wrong38 = env_thin_a * ta + env_thin_b * t38 + e_w

        # 4) Constant common structure (smooth ramp + constant bias + noise, NO sheet correspondence!)
        yy_g, xx_g = np.meshgrid(np.linspace(-1, 1, n_xy), np.linspace(-1, 1, n_xy), indexing="ij")
        const_bias = 4.0 + 0.25 * xx_g - 0.15 * yy_g
        vol_const = np.broadcast_to(const_bias[None, :, :], (nz_e, n_xy, n_xy)) + e_w

        # 5) PSF mismatch (generator normal blur 1.15 vx on unrelated slab vs 0.35 vx on true slab)
        vol_psf_unrel = ndi.gaussian_filter((1.0 - mix_e) * ta + mix_e * tb, sigma=(1.15, 0.35, 0.35)) + e_w
        vol_psf_true = ndi.gaussian_filter(np.broadcast_to(ta, (nz_e, n_xy, n_xy)), sigma=(0.35, 0.35, 0.35)) + e_w

        # 6) Correlated 3D reconstruction noise (noise-only & unrelated)
        vol_corr_noise = e_corr.copy()
        vol_corr_unrel = (1.0 - mix_e) * ta + mix_e * tb + e_corr

        ext_cases = [
            ("third_sheet_interception", "NO_CORRESPONDENCE", None, 0.85, vol_third, None),
            ("empty_clipped_depth", "NO_CORRESPONDENCE", None, 0.85, vol_clipped, obs_clipped),
            ("thin_merged_sheet_true", "CORRECT", 0.0, 0.35, vol_thin_true, None),
            ("thin_merged_sheet_wrong_38um", "WRONG", 38.0, 0.35, vol_thin_wrong38, None),
            ("constant_common_structure", "PURE_NOISE_NULL", None, 0.85, vol_const, None),
            ("psf_mismatch_1p15_unrel", "NO_CORRESPONDENCE", None, 0.85, vol_psf_unrel, None),
            ("psf_mismatch_0p35_true", "CORRECT", 0.0, 0.85, vol_psf_true, None),
            ("correlated_3d_noise_only", "PURE_NOISE_NULL", None, 0.85, vol_corr_noise, None),
            ("correlated_3d_noise_unrel", "NO_CORRESPONDENCE", None, 0.85, vol_corr_unrel, None),
        ]
        for cname, truth_t, err_um, dz_c, vol_y, obs_y in ext_cases:
            sa = cv._build_surface_grid("A", vol_y, pitch, pitch, 480.0, pitch * (z_c - 0.5 * dz_c))
            sb = cv._build_surface_grid("B", vol_y, pitch, pitch, 480.0, pitch * (z_c + 0.5 * dz_c))
            target = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
            _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, target, prop_zero)
            truth_d = {
                "truth_type": truth_t,
                "true_median_error_um": err_um,
                "n_truth_observable": int(np.count_nonzero(target)) if err_um is not None else 0,
                "eligible_landmark_ids": np.flatnonzero(target) if err_um is not None else np.empty(0, dtype=np.int64),
                "per_pixel_error_map": np.where(target, float(err_um), np.nan) if err_um is not None else np.full(target.shape, np.nan),
            }
            cid = f"ADV_w{j:02d}_ph{phase:.2f}_{cname}"
            vsamp = _make_dense_volume_sampler(vol_y, vol_y, obs_vol=obs_y, pitch_um=pitch)
            ev = evaluate_all_round10_7_arms(
                vsamp, sa, sb, target, prop_zero,
                case_id=cid, surrogate_seed=int(rng["surrogate_seed_int"]),
                src_buffered_mask=ma, dst_buffered_mask=mb,
                truth=truth_d, n_null=n_null, run_legacy_106_op_null=False, run_excl_both=False,
            )
            if ev["conflict_entry"] is not None:
                conflicts.append(ev["conflict_entry"])
            for m_name, a_d in ev["arms"].items():
                rows.append(_pack_dev_csv_row(
                    block="F_adverse_stress_suite",
                    case_id=cid,
                    parent_source_id=f"ADV_SRC_{j:02d}",
                    noise_mode="common_noise_volume",
                    overlap_geom=f"adv_dz{dz_c:.2f}_ph{phase:.2f}",
                    pitch_um=pitch,
                    direction="A_to_B",
                    condition=cname,
                    realized_truth_type=truth_t,
                    true_median_error_um=err_um,
                    arm_d=a_d,
                    hashes=ev["artifact_hashes"],
                    entropy_tuple=rng["entropy_tuple"],
                ))

    # --- 2C. Hard Stop-Gate Evaluation Across All Named Adverse Falsifiers ---
    named_neg_conditions = (
        "w0.25|unrelated_continues", "w0.55|unrelated_continues", "w1.00|unrelated_continues",
        "w0.25|displaced_34um_wrong", "w0.55|displaced_34um_wrong", "w1.00|displaced_34um_wrong",
        "w0.25|borrow_A", "w0.55|borrow_A", "w1.00|borrow_A",
        "w0.25|borrow_B", "w0.55|borrow_B", "w1.00|borrow_B",
        "w0.25|common_white_noise_only",
        "third_sheet_interception", "empty_clipped_depth", "thin_merged_sheet_wrong_38um",
        "constant_common_structure", "psf_mismatch_1p15_unrel",
        "correlated_3d_noise_only", "correlated_3d_noise_unrel",
    )
    cond_table: dict[str, Any] = {}
    all_conds = sorted({r["condition"] for r in rows})
    for c_k in all_conds:
        cond_table[c_k] = {}
        for m_k in ("exp106_a4_affine", "exp106_a4_operator_null", "exp107_a4_unified_op_null", "exp107_m2_cond_null", "exp107_m3_outward_depth", "exp107_m3_m2_conflict_guarded"):
            sub = [r for r in rows if r["condition"] == c_k and r["method"] == m_k]
            if not sub:
                continue
            cond_table[c_k][m_k] = {
                "n": len(sub),
                "support": sum(1 for r in sub if r["verdict"] == "SUPPORT"),
                "contradict": sum(1 for r in sub if r["verdict"] == "CONTRADICT"),
                "abstain": sum(1 for r in sub if r["verdict"] == "ABSTAIN"),
                "reasons": dict(Counter(r["reason"] for r in sub)),
            }

    m3_named_false_supports = {
        c_k: cond_table[c_k]["exp107_m3_outward_depth"]["support"]
        for c_k in named_neg_conditions
        if c_k in cond_table and "exp107_m3_outward_depth" in cond_table[c_k]
    }
    m3_total_named_false_supports = sum(m3_named_false_supports.values())
    m3_true_pos_retained = sum(
        cond_table[c_k]["exp107_m3_outward_depth"]["support"]
        for c_k in ("w0.25|true_0um_same", "w0.25|displaced_18um_valid", "w0.55|displaced_18um_valid", "w1.00|displaced_18um_valid", "psf_mismatch_0p35_true")
        if c_k in cond_table
    )
    m3_thin_wrong_central_fallback = sum(
        1 for r in rows
        if r["condition"] == "thin_merged_sheet_wrong_38um" and r["method"] == "exp107_m3_outward_depth" and r["verdict"] != "ABSTAIN"
    )
    stop_gate = {
        "m3_total_false_supports_on_named_falsifiers": int(m3_total_named_false_supports),
        "m3_false_supports_by_condition": m3_named_false_supports,
        "m3_true_matches_retained_on_extended_slabs": int(m3_true_pos_retained),
        "m3_thin_merged_sheet_wrong38_non_abstain_count": int(m3_thin_wrong_central_fallback),
        "hard_falsifier_stop_gate_passed": bool(
            m3_total_named_false_supports == 0 and m3_true_pos_retained > 0 and m3_thin_wrong_central_fallback == 0
        ),
    }

    return {
        "world02_w0p55_regression_fixture": world02_regression,
        "condition_table": cond_table,
        "stop_gate": stop_gate,
        "native_summary": summarize_native_arms_v107(rows, ROUND10_7_SHADOW_ARMS_ORDER, quotas_k=(12, 24, 32)),
        "rows": rows,
        "conflicts": conflicts,
    }


def run_section5_part3_threshold_ladder(
    *,
    targets_um: Sequence[float] = (18.0, 23.0, 24.5, 25.0, 25.5, 27.0, 34.0),
    n_parents: int = 3,
    n_null: int = FROZEN_N_NULL_10_7,
) -> dict[str, Any]:
    """Section 5.3: Direct `25.0 µm` threshold ladder (`18, 23, 24.5, 25.0, 25.5, 27, 34 µm`)
    with verified achieved median errors (`< 0.05 µm` from target) on identical frozen observable
    landmarks (`25.0 µm` belongs to `CORRECT`!), recording lost support & interval coverage!
    """
    cv = load_coscientist_verifier_readonly()
    rows: list[dict[str, Any]] = []
    ladder_records: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    geoms = ("separated_dz2p50", "tilted_partial_overlap")

    for p_idx in range(int(n_parents)):
        fam = ("F3_voronoi_cellular", "F4_bandpass_warped")[p_idx % 2]
        pitch = (8.640, 9.362)[p_idx % 2]
        parent = materialize_continuous_parent_source(
            experiment_ns=EXP_NS_10_7_THRESHOLD_LADDER, source_idx=p_idx, texture_family=fam
        )
        for og_i, og in enumerate(geoms):
            # Build base scene with identity/small displacement to freeze geometry & landmarks
            base_scene = realize_scene_from_continuous_parent(
                parent,
                experiment_ns=EXP_NS_10_7_THRESHOLD_LADDER,
                source_idx=p_idx,
                cell_id=og_i,
                scene_id=f"LADDER_BASE_P{p_idx}_{og}",
                pitch_um=pitch,
                direction="A_to_B",
                overlap_geom=og,
                target_shape="disk",
                target_radius_um=95.0,
                intended_variant="CORRECT",
                jump_um=0.0,
                local_rot_rad=0.0,
                local_shear=0.0,
                noise_std=0.40,
            )
            obs_base = observe_immutable_scene(base_scene, "common_noise_volume")
            vol_c = base_scene.sig_vol + base_scene.noise_vol_1
            vsamp = _make_dense_volume_sampler(vol_c, vol_c, pitch_um=pitch)
            # Anchor base_A, base_t at the exact least-squares true target-landmark mapping (~0 um baseline!)
            # so stepping along u_dir is strictly monotone from ~0 um across 18.0..34.0 um!
            ey_b, ex_b = np.where(base_scene.target_mask & base_scene.ref_surf_src.valid_mask)
            src_uv_b = base_scene.ref_surf_src.uv_coords_um[ey_b, ex_b]
            true_dst_b, _, _, inv_ok_b = base_scene.dfield.invert_forward(src_uv_b)
            X_ls = np.column_stack([src_uv_b[inv_ok_b], np.ones(int(np.count_nonzero(inv_ok_b)))])
            coef_ls, _, _, _ = np.linalg.lstsq(X_ls, true_dst_b[inv_ok_b], rcond=None)
            base_A = coef_ls[:2, :].T.copy()
            base_t = coef_ls[2, :].copy()
            # Deterministic unit shift direction per (parent, geom)
            ang = float(p_idx * 1.1 + og_i * 0.7 + 0.35)
            u_dir = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)

            # Find exact translation offset alpha hitting each target median landmark error to < 0.05 um!
            for t_idx, target_e in enumerate(targets_um):
                lo_s, hi_s = 0.0, float(target_e) + 15.0
                best_sc = None
                best_err = 1e9
                for _ in range(28):
                    mid_s = 0.5 * (lo_s + hi_s)
                    sc_try = recompute_truth_and_retrace_after_override(base_scene, base_A, base_t + mid_s * u_dir)
                    e_cur = sc_try.truth["true_median_error_um"]
                    if e_cur is None:
                        hi_s = mid_s
                        continue
                    if abs(float(e_cur) - float(target_e)) < abs(best_err - float(target_e)):
                        best_err = float(e_cur)
                        best_sc = sc_try
                    if float(e_cur) < float(target_e):
                        lo_s = mid_s
                    else:
                        hi_s = mid_s
                assert best_sc is not None and abs(best_err - float(target_e)) < 0.08, (
                    f"Failed to achieve ladder error {target_e}: got {best_err}"
                )
                # Enforce exact `25.0 um` boundary classification rule: <= 25.0 is CORRECT, > 25.0 is WRONG!
                if abs(float(target_e) - SYNTH_TRUTH_TOL_UM) < 1e-9:
                    # Snap strictly to <= 25.000000 if bisection landed at 25.0001
                    if best_err > SYNTH_TRUTH_TOL_UM:
                        sc_try = recompute_truth_and_retrace_after_override(base_scene, base_A, base_t + lo_s * u_dir)
                        best_sc = sc_try
                        best_err = float(sc_try.truth["true_median_error_um"])
                    assert best_err <= SYNTH_TRUTH_TOL_UM and abs(best_err - SYNTH_TRUTH_TOL_UM) < 0.05
                    assert best_sc.truth["truth_type"] == "CORRECT"
                elif float(target_e) > SYNTH_TRUTH_TOL_UM:
                    assert best_err > SYNTH_TRUTH_TOL_UM and best_sc.truth["truth_type"] == "WRONG"
                else:
                    assert best_err <= SYNTH_TRUTH_TOL_UM and best_sc.truth["truth_type"] == "CORRECT"

                cid = f"LADDER_P{p_idx}_{og}_e{target_e:.1f}um"
                ev = evaluate_all_round10_7_arms(
                    vsamp, obs_base["surface_src"], obs_base["surface_dst"], best_sc.target_mask, best_sc.frozen_proposal,
                    case_id=cid, surrogate_seed=best_sc.surrogate_seed + t_idx * 13,
                    src_buffered_mask=best_sc.buffered_src_mask, dst_buffered_mask=best_sc.buffered_dst_mask,
                    truth=best_sc.truth, n_null=n_null, run_legacy_106_op_null=False, run_excl_both=True,
                )
                if ev["conflict_entry"] is not None:
                    conflicts.append(ev["conflict_entry"])

                m3 = ev["arms"]["exp107_m3_outward_depth"]
                a4u = ev["arms"]["exp107_a4_unified_op_null"]
                ladder_records.append({
                    "case_id": cid,
                    "parent_source_id": parent.parent_source_id,
                    "overlap_geom": og,
                    "target_error_um": float(target_e),
                    "achieved_median_error_um": round(best_err, 5),
                    "realized_truth_type": best_sc.truth["truth_type"],
                    "n_truth_observable_landmarks": int(best_sc.truth["n_truth_observable"]),
                    "m3_verdict": m3["verdict"],
                    "m3_reason": m3["reason"],
                    "m3_estimate_um": m3["error_estimate_um"],
                    "m3_ci_um": None if m3["error_ci_low_um"] is None else [m3["error_ci_low_um"], m3["error_ci_high_um"]],
                    "m3_lost_support_frac": m3["lost_support_frac"],
                    "a4_unified_verdict": a4u["verdict"],
                    "a4_unified_ci_um": None if a4u["error_ci_low_um"] is None else [a4u["error_ci_low_um"], a4u["error_ci_high_um"]],
                    "m2_verdict": ev["arms"]["exp107_m2_cond_null"]["verdict"],
                    "m3_m2_guarded_verdict": ev["arms"]["exp107_m3_m2_conflict_guarded"]["verdict"],
                })
                for m_name, a_d in ev["arms"].items():
                    rows.append(_pack_dev_csv_row(
                        block="L_25um_threshold_ladder",
                        case_id=cid,
                        parent_source_id=parent.parent_source_id,
                        noise_mode="common_noise_volume",
                        overlap_geom=og,
                        pitch_um=pitch,
                        direction="A_to_B",
                        condition=f"ladder_{target_e:.1f}um",
                        realized_truth_type=best_sc.truth["truth_type"],
                        true_median_error_um=round(best_err, 5),
                        arm_d=a_d,
                        hashes=ev["artifact_hashes"],
                        entropy_tuple=best_sc.entropy_tuple,
                    ))

    # Summarize verdicts at each target error level for M3 and A4_unified
    by_target: dict[str, Any] = {}
    for t_e in targets_um:
        tk = f"{float(t_e):.1f}um"
        sub_r = [r for r in ladder_records if abs(r["target_error_um"] - float(t_e)) < 1e-6]
        by_target[tk] = {
            "n": len(sub_r),
            "truth_class": sub_r[0]["realized_truth_type"] if sub_r else None,
            "achieved_err_range_um": [min(r["achieved_median_error_um"] for r in sub_r), max(r["achieved_median_error_um"] for r in sub_r)] if sub_r else None,
            "m3_verdicts": dict(Counter(r["m3_verdict"] for r in sub_r)),
            "a4_unified_verdicts": dict(Counter(r["a4_unified_verdict"] for r in sub_r)),
            "m2_verdicts": dict(Counter(r["m2_verdict"] for r in sub_r)),
            "m3_m2_guarded_verdicts": dict(Counter(r["m3_m2_guarded_verdict"] for r in sub_r)),
        }

    return {
        "targets_um": [float(t) for t in targets_um],
        "n_cases": len(ladder_records),
        "by_target_error": by_target,
        "native_summary": summarize_native_arms_v107(rows, ROUND10_7_SHADOW_ARMS_ORDER, quotas_k=(6, 12, 18)),
        "ladder_records": ladder_records,
        "rows": rows,
        "conflicts": conflicts,
    }


# =============================================================================
# 7. SECTION 5.5: FIXED-THREAD TIMING STRICTLY SEPARATED FROM MEMORY TRACING
#    & UPDATED UNSCORED 24-PARENT VALIDATION DESIGN (`1070000` STILL UNTOUCHED!)
# =============================================================================


def measure_fixed_thread_timing_and_memory_separated(
    *,
    radii_um: Sequence[float] = (55.0, 95.0, 130.0),
    methods: Sequence[str] = (
        "exp106_a4_affine",
        "exp107_a4_excl_both",
        "exp107_a4_unified_op_null",
        "exp107_m2_cond_null",
        "exp107_m3_outward_depth",
    ),
    n_null: int = FROZEN_N_NULL_10_7,
) -> dict[str, Any]:
    """Benchmark representative full-operator paths under fixed single-thread BLAS/OMP settings
    with wall-clock timing (`TIMING_ONLY`, `tracemalloc` OFF) STRICTLY SEPARATED from memory
    tracing (`MEMORY_ONLY`, `tracemalloc` ON + OS Peak RSS)!
    """
    worker_code = r"""
import json, os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(sys.argv[1]) / "src"))
from vesuvius_lab import round10_6_registration as r6
from vesuvius_lab import round10_7_registration as r7

rad = float(sys.argv[2])
mname = str(sys.argv[3])
mode = str(sys.argv[4])  # TIMING_ONLY or MEMORY_ONLY
n_null = int(sys.argv[5])

cv = r6.load_coscientist_verifier_readonly()
scene = r6.materialize_immutable_3d_scene(
    scene_id=f"PROF107_{int(rad)}_{mname}",
    experiment_ns=r7.EXP_NS_10_7_TIMING_PROFILE,
    source_id=int(rad),
    cell_id=0,
    overlap_geom="tilted_partial_overlap",
    pitch_um=8.640,
    direction="A_to_B",
    target_radius_um=rad,
    jump_um=5.0,
    force_zero_proposal=True,
)
vol = scene.sig_vol + scene.noise_vol_1
vsamp = r7._make_dense_volume_sampler(vol, vol, pitch_um=scene.pitch_um)

if mode == "MEMORY_ONLY":
    import tracemalloc
    tracemalloc.start()

t0 = time.perf_counter()
sa = r6._build_surface_from_z_profile(cv, "A", vol, scene.pitch_um, scene.pitch_um, scene.grid_half_um, scene.z_profile_a_fn, scene.gap_mask_a)
sb = r6._build_surface_from_z_profile(cv, "B", vol, scene.pitch_um, scene.sample_pitch_b_um, scene.grid_half_um, scene.z_profile_b_fn, scene.gap_mask_b)

if mname in ("exp106_a4_affine", "exp107_a4_excl_both", "exp107_a4_unified_op_null"):
    run_ex = (mname == "exp107_a4_excl_both")
    ev = r7.evaluate_repaired_round10_7_central_arms(
        sa, sb, scene.target_mask, scene.frozen_proposal,
        surrogate_seed=scene.surrogate_seed, src_buffered_mask=scene.buffered_src_mask, dst_buffered_mask=scene.buffered_dst_mask,
        n_null=n_null if mname == "exp107_a4_unified_op_null" else 39,
        run_legacy_106_op_null=False, run_excl_both=run_ex,
    )
    verdict = ev["arms"][mname]["verdict"]
elif mname == "exp107_m2_cond_null":
    ev = r7.evaluate_m2_cond_null_repaired(
        vsamp, sa, sb, scene.target_mask, scene.frozen_proposal,
        surrogate_seed=scene.surrogate_seed, src_buffered_mask=scene.buffered_src_mask, dst_buffered_mask=scene.buffered_dst_mask,
        n_null=n_null,
    )
    verdict = ev["verdict"]
elif mname == "exp107_m3_outward_depth":
    ev = r7.evaluate_m3_outward_depth_shadow(
        vsamp, sa, sb, scene.target_mask, scene.frozen_proposal,
        surrogate_seed=scene.surrogate_seed, src_buffered_mask=scene.buffered_src_mask, dst_buffered_mask=scene.buffered_dst_mask,
        n_null=n_null,
    )
    verdict = ev["verdict"]
else:
    raise ValueError(mname)

dt_ms = (time.perf_counter() - t0) * 1000.0
out = {
    "target_radius_um": rad,
    "n_target_pixels": int(np.count_nonzero(scene.target_mask)),
    "method": mname,
    "mode": mode,
    "threads_fixed_to_1": True,
    "verdict": verdict,
}
if mode == "TIMING_ONLY":
    out["wall_ms_no_tracemalloc"] = round(dt_ms, 2)
else:
    _, pk_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    out["tracemalloc_peak_mb"] = round(pk_b / (1024.0 * 1024.0), 3)
    out["fresh_subprocess_peak_rss_mb"] = round(r6._peak_rss_mb(), 2)
print(json.dumps(out))
"""
    env = dict(os.environ)
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"

    rows: list[dict[str, Any]] = []
    for rad in radii_um:
        for mname in methods:
            out_t = subprocess.check_output(
                [sys.executable, "-B", "-c", worker_code, str(REPO_ROOT), str(rad), str(mname), "TIMING_ONLY", str(n_null)],
                text=True, env=env, timeout=180,
            ).strip()
            rec_t = json.loads(out_t.splitlines()[-1])
            out_m = subprocess.check_output(
                [sys.executable, "-B", "-c", worker_code, str(REPO_ROOT), str(rad), str(mname), "MEMORY_ONLY", str(n_null)],
                text=True, env=env, timeout=180,
            ).strip()
            rec_m = json.loads(out_m.splitlines()[-1])
            assert rec_t["verdict"] == rec_m["verdict"], f"Timing/memory verdict drift for {mname}@{rad}"
            rows.append({
                "target_radius_um": float(rad),
                "n_target_pixels": rec_t["n_target_pixels"],
                "method": mname,
                "threads_env": "OPENBLAS=1,MKL=1,OMP=1,NUMEXPR=1",
                "wall_ms_no_tracemalloc": rec_t["wall_ms_no_tracemalloc"],
                "tracemalloc_peak_mb": rec_m["tracemalloc_peak_mb"],
                "fresh_subprocess_peak_rss_mb": rec_m["fresh_subprocess_peak_rss_mb"],
                "verdict": rec_t["verdict"],
            })
    return {
        "measurement_mode": "SEPARATED_TIMING_AND_MEMORY_FRESH_SUBPROCESS_SINGLE_THREAD",
        "n_null_draws": int(n_null),
        "threads_fixed": {"OPENBLAS_NUM_THREADS": 1, "MKL_NUM_THREADS": 1, "OMP_NUM_THREADS": 1, "NUMEXPR_NUM_THREADS": 1},
        "timing_separated_from_tracemalloc": True,
        "rows": rows,
    }


def build_updated_proposed_validation_design_v107() -> dict[str, Any]:
    """Emit the updated UNSCORED 24-parent validation design (`1070000` still untouched!),
    incorporating every statistical, balanced-design, and runtime correction from Ada's 10.6 review.
    """
    return {
        "schema_version": "round10_7_proposed_validation_design_v2",
        "status": "PROPOSED_UNSCORED_HELD_AWAITING_FREEZE_APPROVAL",
        "partition_when_executed": "FUTURE_FRESH_SYNTHETIC_VALIDATION_ONCE",
        "reserved_seed_sequence_root": RESERVED_UNSPENT_VALIDATION_ROOT,
        "reserved_root_spent_in_10_7": False,
        "disjoint_from_all_dev_namespaces": [
            1060000,
            EXPERIMENT_NAMESPACE_ROOT_10_7,
            EXP_NS_10_7_REGRESSION_AND_BRANCH,
            EXP_NS_10_7_ADVERSE_FALSIFIERS,
            EXP_NS_10_7_THRESHOLD_LADDER,
            EXP_NS_10_7_CONTINUOUS_PARENTS,
            EXP_NS_10_7_REALCT_SHADOW,
            EXP_NS_10_7_TIMING_PROFILE,
            EXP_NS_10_7_UNIT_TESTS,
        ],
        "source_unit": {
            "n_independent_continuous_parents": 24,
            "master_carrier_pitch_um": 2.0,
            "master_half_extent_um": 820.0,
            "texture_families_balanced": ["F3_voronoi_cellular", "F4_bandpass_warped", "F5_periodic_ribbed", "F6_low_snr_faint"],
            "primary_acquisition_distribution": "single_acquisition_common_noise_volume_only",
            "independent_noise_and_signal_only_role": "diagnostic_sensitivity_strata_not_pooled_into_primary_precision",
        },
        "balanced_within_parent_design_replacing_55296_full_cross": {
            "rationale": (
                "Replaces the unfeasible 4,608-base / 55,296-observation full factorial (which included 4,608 "
                "structurally unavailable pure_noise x signal_only zero fields) with a predeclared balanced "
                "16-cell within-parent design (384 primary single-acquisition instances across 24 parents) plus "
                "named adverse stress strata."
            ),
            "cells_per_parent_primary": 16,
            "total_primary_single_acquisition_instances": 24 * 16,
            "direction_pairs_preserved": ["A_to_B", "B_to_A"],
            "pitches_balanced": [8.640, 9.362],
            "fractional_phases_crossed_independently": [0.0, 0.25, 0.50, 0.75],
            "overlap_geometries_reported_separately": [
                "separated_dz2p50",
                "tilted_partial_overlap",
                "asymmetric_pinch_fold_plus",
                "asymmetric_pinch_fold_minus",
                "flat_subvoxel_dz0p25_thin_and_slab",
            ],
            "boundary_error_targets_included_um": [18.0, 23.0, 24.5, 25.0, 25.5, 27.0, 34.0],
            "pure_noise_x_signal_only_status": "STRUCTURALLY_UNAVAILABLE_FOR_EFFICACY_ONE_CELL_SANITY_CHECK_ONLY",
            "adverse_stress_strata_separate": [
                "copied_outer_layer_borrow_A_and_B",
                "third_sheet_interception",
                "empty_or_clipped_outer_depth",
                "constant_common_structure",
                "psf_mismatch",
                "correlated_3d_reconstruction_noise",
            ],
        },
        "statistical_bounds_and_honest_power_framing": {
            "parent_level_zero_failure_upper_95_bound_n24": round(1.0 - (0.05 ** (1.0 / 24.0)), 6),  # 0.117347
            "iid_zero_failure_trials_needed_for_3pct_upper_95": int(math.ceil(math.log(0.05) / math.log(0.97))),  # 99
            "paired_sign_test_two_sided_4_unanimous_discordant": 0.125,
            "paired_sign_test_two_sided_6_unanimous_discordant": 0.03125,
            "study_classification": (
                "24-parent screen with paired whole-parent cluster resampling and in-replicate native-only ranking; "
                "a 24-parent zero-failure event yields an 11.73% upper 95% parent-level bound (not 3%, which "
                "requires 99 iid zero-failure units). Errors per accepted match uses a cluster-valid ratio estimator "
                "on the prespecified single-acquisition distribution and is reported as undefined when 0 accepts occur."
            ),
            "retention_target_definitions": {
                "separated_dz2p50_80pct": "descriptive_point_rate_target_with_whole_parent_95pct_CI",
                "tilted_partial_overlap_60pct": "descriptive_point_rate_target_reported_separately_from_pinch",
                "asymmetric_pinch_fold": "reported_separately_both_sides_no_pooling_with_tilted",
                "zero_unique_thin_merged_sheets": "applicability_explicitly_narrowed_to_ABSTAIN_UNKNOWN",
            },
            "intra_segment_embargo_preserved": "scale-0 spatial embargo >= max(256 px, max XY patch extent) + hard-negative blocks",
            "cloud_compute_policy": "0.00 CU until method passes all local falsifiers AND a verified batched/parity acceleration path exists",
        },
    }
