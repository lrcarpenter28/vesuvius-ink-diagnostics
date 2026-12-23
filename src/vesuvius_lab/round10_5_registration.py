"""Round 10.5 Zero-CU Registration Method Comparison & Shared-Input Mechanism Study.

Implements all Section 3 Weaver corrections, Section 4 Co-Scientist pre-import repairs,
and Section 5 unified comparison experiments from `reports/round10_4_ada_review/ADA_ROUND10_4_REVIEW.md`
strictly in new versioned code with zero mutations to any historical file or Co-Scientist return.
"""

from __future__ import annotations

from collections import Counter
import csv
import dataclasses
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse, stats

from vesuvius_lab import turn10a_operators as op10a
from vesuvius_lab import turn10b_operators as op10b
from vesuvius_lab.round10_1_b1_b2 import (
    B2_MIN_HELDOUT_ZNCC,
    DOG_MIN_WEIGHT_COARSE,
    DOG_MIN_WEIGHT_FINE,
    DOG_SIGMA_COARSE_UM,
    DOG_SIGMA_FINE_UM,
    DOG_TRUNCATE,
    SYNTH_TRUTH_TOL_UM,
    _make_textured_sheet,
    _shift_image,
    compute_mask_normalized_dog_2d,
)
from vesuvius_lab.round10_3_registration import (
    _build_verified_disjoint_two_sheet_domains,
    _unique_corner_ids_checked,
    pullback_positive_bilinear_corners,
)
from vesuvius_lab.round10_4_registration import (
    _empty_6state,
    _empty_nomatch_6state,
    _run_2d_pair_three_paths,
    _shifted_bilinear_pullback_on_a,
    _tally_6state,
    _tally_nomatch,
    _wrap_2d_pair_as_planar_surfaces,
    compute_exact_finite_reserve_radii_px,
    evaluate_target_local_consistency_check_v2,
)
from vesuvius_lab.round10_integration import (
    _batch_trilinear_corner_ids,
    _bilinear_interp_strict_2d,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
COSCI_10_3_RETURN_DIR = (
    REPO_ROOT
    / "scratch/coscientist_round10_3_local_registration_launch"
    / "Round_10_3_Local_Registration_Co_Scientist/Return"
)
ADA_10_4_CHECK_COMMISSION_JSON = REPO_ROOT / "reports/round10_4_ada_review/check_commission.json"

COSCI_10_3_EXPECTED_FILES: Tuple[str, ...] = (
    "abstention_reasons.csv",
    "ct_alignment_report.md",
    "ct_alignment_verifier.py",
    "fig1_risk_coverage.png",
    "fig2_shared_voxels.png",
    "fig3_indistinguishability.png",
    "fig4_scenario_and_calibration.png",
    "frozen_config.json",
    "heldout_audit.csv",
    "indistinguishability_boundary.csv",
    "matched_coverage_summary.csv",
    "native_bootstrap_cis.csv",
    "native_operating_summary.csv",
    "run_benchmark.py",
    "runtime_memory_profile.csv",
    "shared_voxel_experiment.csv",
    "smallest_separating_tests.csv",
    "test_ct_alignment_verifier.py",
    "Validating Frozen CT Patch Displacements.md",
)

# Pre-declared frozen comparison configuration (verified on dev F1/F2 only before fresh sources)
FROZEN_ROUND10_5_COMPARISON_CONFIG: dict[str, Any] = {
    "min_joint_pixels": 64,
    "proposal_min_corr": B2_MIN_HELDOUT_ZNCC,
    "tolerance_um": SYNTH_TRUTH_TOL_UM,
    "dog_sigma_fine_um": DOG_SIGMA_FINE_UM,
    "dog_sigma_coarse_um": DOG_SIGMA_COARSE_UM,
    "dog_truncate": DOG_TRUNCATE,
    "dog_min_weight_fine": DOG_MIN_WEIGHT_FINE,
    "dog_min_weight_coarse": DOG_MIN_WEIGHT_COARSE,
    "exp_search_radius_um": 65.0,
    "exp_search_lag_px_weaver": 14,
    "n_phase_surrogates": 79,  # min empirical p = 1/80 = 0.0125 < 0.025, pure phase only (flips separate)
    "alpha_exist": 0.025,
    "min_n_eff": 10.0,
    "exp_a3_min_p_in": 0.80,
    "exp_a3_contradict_max_p_in": 0.05,
    "exp_a3_min_sidelobe_ll": 2.2,
    "exp_a3_max_crlb_um": 22.0,
    "exp_a4_min_r_warp": 0.24,
    "exp_a4_min_sidelobe_ll": 1.8,
    "exp_a4_max_crlb_um": 23.0,
    "exp_a4_min_p_in_rigid": 0.72,
    "exp_a4_affine_max_iters": 10,
    "exp_a4_affine_n_starts": 2,
    "exp_a4_ci_floor_pitch_frac": 0.35,
    "exp_a4_ci_n_draws": 250,
    "exp_a4_ci_bartlett_max_lag_px": 8,
    "exp_a4_ci_envelope_bic_lift_ll": 1.0,
    "fresh_grid_half_um": 680.0,
    "fresh_vol_extent_um": 1520.0,
    "fresh_n_groups": 20,
    "fresh_triples_per_group": 8,
}

METHOD_ARMS_ORDER: Tuple[str, ...] = (
    "ref_weaver_strict_dog_sub",
    "ref_weaver_buffered_dog_sub",
    "ref_weaver_raw_at_dog_sub",
    "ref_cosci_c3b_quad_dog",
    "ref_cosci_a3_ambiguity",
    "ref_cosci_a4_joint_affine",
    "exp_raw_quad_pcentered",
    "exp_c3b_buffered_quad_pcentered",
    "exp_a3_calibrated",
    "exp_a4_calibrated",
    "exp_a3_a4_consensus",
)

_COSCI_MOD_CACHE: dict[str, Any] = {}


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_coscientist_verifier_readonly(return_dir: Path = COSCI_10_3_RETURN_DIR) -> Any:
    """Import untouched `ct_alignment_verifier.py` without writing `__pycache__` into `Return/`."""
    rdir = Path(return_dir).resolve()
    key = str(rdir)
    if key in _COSCI_MOD_CACHE:
        return _COSCI_MOD_CACHE[key]
    vpath = rdir / "ct_alignment_verifier.py"
    if not vpath.exists():
        raise FileNotFoundError(f"Missing untouched Co-Scientist verifier at {vpath}")
    prev_dwb = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("cosci10_3_verifier", str(vpath))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not create module spec for {vpath}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["cosci10_3_verifier"] = mod
        spec.loader.exec_module(mod)
        _COSCI_MOD_CACHE[key] = mod
        return mod
    finally:
        sys.dont_write_bytecode = prev_dwb


def _parse_csv_typed(path: Path) -> list[dict[str, Any]]:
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


def verify_coscientist_10_3_commission_tables(
    return_dir: Path = COSCI_10_3_RETURN_DIR,
    expected_json_path: Path = ADA_10_4_CHECK_COMMISSION_JSON,
) -> dict[str, Any]:
    """Pure-Python equivalent of `check_commission.cjs`; asserts exact parity with `check_commission.json`."""
    rdir = Path(return_dir)
    missing = [f for f in COSCI_10_3_EXPECTED_FILES if not (rdir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing Co-Scientist 10.3 return files in {rdir}: {missing}")
    if (rdir / "__pycache__").exists():
        raise AssertionError(f"Unexpected __pycache__ inside untouched Return directory: {rdir}")

    expected = json.loads(Path(expected_json_path).read_text(encoding="utf-8-sig"))
    cases = _parse_csv_typed(rdir / "heldout_audit.csv")
    metrics = _parse_csv_typed(rdir / "native_operating_summary.csv")
    matched = _parse_csv_typed(rdir / "matched_coverage_summary.csv")
    sh = _parse_csv_typed(rdir / "shared_voxel_experiment.csv")
    small = _parse_csv_typed(rdir / "smallest_separating_tests.csv")
    boundary = _parse_csv_typed(rdir / "indistinguishability_boundary.csv")

    assert len(cases) == 3240 and len(metrics) == 10

    def _supports(x: Mapping[str, Any]) -> bool:
        return x["verdict"] == "SUPPORT"

    def _correct(x: Mapping[str, Any]) -> bool:
        return x["truth_type"] == "CORRECT"

    def _wrong(x: Mapping[str, Any]) -> bool:
        return x["truth_type"] == "WRONG"

    def _unrel(x: Mapping[str, Any]) -> bool:
        return x["truth_type"] == "NO_CORRESPONDENCE"

    def _totals(rs: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        return {
            "n": len(rs),
            "correct": sum(1 for x in rs if _correct(x)),
            "wrong": sum(1 for x in rs if _wrong(x)),
            "unrelated": sum(1 for x in rs if _unrel(x)),
        }

    def _freq(rs: Sequence[Mapping[str, Any]], fn: Any) -> dict[str, int]:
        out: dict[str, int] = {}
        for x in rs:
            k = fn(x)
            out[k] = out.get(k, 0) + 1
        return out

    ref = [t for t in cases if t["method"] == "alt4_joint_calibrated"]
    refs = {t["case_id"]: t for t in ref}
    assert len(refs) == 324
    assert all(t["v_fit_target_overlap"] == 0 and t["shared_target_voxel_count"] == 0 for t in cases)

    methods_out: dict[str, Any] = {}
    for m in metrics:
        mname = str(m["method"])
        rows = [t for t in cases if t["method"] == mname]
        assert len(rows) == 324 and len({t["case_id"] for t in rows}) == 324
        assert all(refs[t["case_id"]]["truth_type"] == t["truth_type"] for t in rows)
        kept = [x for x in rows if _supports(x)]
        tot = _totals(kept)
        assert (
            tot["n"] == m["n_accept_all"]
            and tot["correct"] == m["n_correct_accept"]
            and tot["wrong"] == m["n_wrong_accept"]
            and tot["unrelated"] == m["n_unrelated_accept"]
        )
        intervals = [
            x
            for x in rows
            if (not _unrel(x)) and x["error_ci_low_um"] is not None and x["error_ci_high_um"] is not None
        ]
        ranking = sorted(rows, key=lambda a: -(float(a["calibrated_score"]) if a["calibrated_score"] is not None else 0.0))
        top: dict[str, Any] = {}
        for k in (76, 81, 97):
            sel = ranking[:k]
            tied = ranking[k]["calibrated_score"] == ranking[k - 1]["calibrated_score"]
            tk = _totals(sel)
            tk["outside_native_support"] = sum(1 for x in sel if not _supports(x))
            tk["tied"] = bool(tied)
            top[str(k)] = tk
            if k == 81 and not tied:
                mrow = next(t for t in matched if t["method"] == mname and t["k_accepted"] == k)
                assert abs(float(mrow["total_bad_per_accept_all"]) * k - (k - tk["correct"])) < 1e-6

        methods_out[mname] = {
            "native": tot,
            "abstained": sum(1 for t in rows if t["verdict"] == "ABSTAIN"),
            "top": top,
            "accepts_failing_proposal_corr": _totals(
                [x for x in kept if x["corr_at_proposal"] is None or float(x["corr_at_proposal"]) < 0.15]
            ),
            "n_intervals": len(intervals),
            "covered": sum(
                1
                for x in intervals
                if float(x["error_ci_low_um"]) <= float(x["true_median_error_um"]) <= float(x["error_ci_high_um"])
            ),
            "supports_under_ncp_3p2": sum(
                1 for x in kept if float(x["r_ceiling"]) * math.sqrt(float(x["n_eff"])) < 3.2
            ),
            "ci_straddles_but_displaced": _totals(
                [
                    x
                    for x in rows
                    if x["error_ci_low_um"] is not None
                    and float(x["error_ci_low_um"]) <= 25.0
                    and float(x["error_ci_high_um"]) >= 25.0
                    and x["reason"] == "CONTRADICT_DISPLACED_CORRESPONDENCE"
                ]
            ),
            "absent_reason": _totals([x for x in rows if x["reason"] == "CONTRADICT_ABSENT_CORRESPONDENCE"]),
            "error_case_ids": None if len(kept) > 120 else [x["case_id"] for x in kept if not _correct(x)],
            "also_supported_by_a4": _totals([x for x in kept if _supports(refs[x["case_id"]])]),
        }

    shared_out: dict[str, Any] = {}
    for kind in ("pure_noise", "unrelated_target", "true_corresp"):
        shared_out[kind] = {}
        for dz in ("<=0.5", "1", "1.5", "2.5"):
            v = [
                x
                for x in sh
                if x["regime"] == kind
                and (float(x["delta_z_voxels"]) <= 0.5 if dz == "<=0.5" else float(x["delta_z_voxels"]) == float(dz))
            ]
            shared_out[kind][dz] = {
                "n": len(v),
                "a4": sum(1 for x in v if int(x["alt4_accept"]) != 0),
                "a4_abstentions": sum(1 for x in v if x["alt4_verdict"] == "ABSTAIN"),
                "quad_dog": sum(1 for x in v if int(x["ctrl_quad_dog_accept"]) != 0),
            }

    weak_aucs = [float(x["empirical_auroc_r0"]) for x in boundary if float(x["ncp_sqrtNeff_rceil"]) < 1.5]
    recomputed = {
        "truth": _totals(ref),
        "groups": len({x["source_group"] for x in ref}),
        "triples": len({x["pair_id"] for x in ref}),
        "min_overlap": min(int(x["n_valid_overlap"]) for x in ref),
        "scenario_pitch": _freq(ref, lambda x: f"{x['scenario']} {x['pitch_um']}"),
        "family_pitch": _freq(ref, lambda x: f"{x['texture_family']} {x['pitch_um']}"),
        "methods": methods_out,
        "shared": shared_out,
        "separating": _freq(small, lambda x: f"{x['test_id']} {x['truth_type']}"),
        "weak_ncp_auc_range": [min(weak_aucs), max(weak_aucs)],
    }

    for k in (
        "truth",
        "groups",
        "triples",
        "min_overlap",
        "scenario_pitch",
        "family_pitch",
        "methods",
        "shared",
        "separating",
    ):
        assert recomputed[k] == expected[k], f"Mismatch vs check_commission.json on key={k}"
    assert all(abs(a - b) < 1e-12 for a, b in zip(recomputed["weak_ncp_auc_range"], expected["weak_ncp_auc_range"]))

    file_hashes = {fname: _sha256_file(rdir / fname) for fname in COSCI_10_3_EXPECTED_FILES}
    return {
        "verified_exact_parity_with_check_commission_json": True,
        "n_return_files_verified": len(file_hashes),
        "return_file_sha256": file_hashes,
        "summary_counts": {
            "truth": recomputed["truth"],
            "groups": recomputed["groups"],
            "triples": recomputed["triples"],
            "min_overlap": recomputed["min_overlap"],
        },
    }


# =============================================================================
# 1. SECTION 3 WEAVER CORRECTIONS (AVAILABILITY, BOUNDARY, DECOY, CANVAS, BORROWED)
# =============================================================================


def compute_repaired_availability_audit(
    dom: Mapping[str, Any],
    comp_mask_a: np.ndarray,
    req_res_a: np.ndarray,
    req_res_b_on_a: np.ndarray,
    *,
    r_a_px: int,
    r_b_on_a_px: int,
) -> dict[str, Any]:
    """Fix M114/M123: numerator strictly intersects `req_res_b_on_a`, surplus logged, 0-denom unavailable."""
    cm = np.asarray(comp_mask_a, dtype=bool)
    req_a = np.asarray(req_res_a, dtype=bool)
    req_b = np.asarray(req_res_b_on_a, dtype=bool)
    res_a = np.asarray(dom["res_a"], dtype=bool)
    mba_res = np.asarray(dom["mba_res"], dtype=bool)

    req_ext_a_mask = req_a & (~cm)
    req_ext_a_px = int(np.count_nonzero(req_ext_a_mask))
    avl_ext_a_in_req_px = int(np.count_nonzero(res_a & req_ext_a_mask))
    surplus_ext_a_px = int(np.count_nonzero(res_a & (~req_a)))
    if req_ext_a_px > 0:
        frac_a = avl_ext_a_in_req_px / req_ext_a_px
        assert 0.0 <= frac_a <= 1.0 + 1e-12, f"context_ext_completeness_a out of [0,1]: {frac_a}"
        ctx_a_comp: Optional[float] = round(float(frac_a), 6)
        ctx_a_avail = True
    else:
        ctx_a_comp = None
        ctx_a_avail = False

    req_res_b_px = int(np.count_nonzero(req_b))
    avl_mba_in_req_px = int(np.count_nonzero(mba_res & req_b))
    surplus_mba_outside_req_px = int(np.count_nonzero(mba_res & (~req_b)))
    total_mba_res_px = int(np.count_nonzero(mba_res))
    assert avl_mba_in_req_px + surplus_mba_outside_req_px == total_mba_res_px

    if req_res_b_px > 0:
        frac_b = avl_mba_in_req_px / req_res_b_px
        assert 0.0 <= frac_b <= 1.0 + 1e-12, f"mba_res_completeness out of [0,1]: {frac_b}"
        mba_comp: Optional[float] = round(float(frac_b), 6)
        mba_avail = True
    else:
        mba_comp = None
        mba_avail = False

    return {
        "theoretical_r_a_px": int(r_a_px),
        "theoretical_r_b_on_a_px": int(r_b_on_a_px),
        "requested_context_ext_a_px": req_ext_a_px,
        "available_context_ext_a_in_req_px": avl_ext_a_in_req_px,
        "surplus_context_ext_a_outside_req_px": surplus_ext_a_px,
        "context_ext_available_a": ctx_a_avail,
        "context_ext_completeness_a": ctx_a_comp,
        "requested_res_b_on_a_px": req_res_b_px,
        "available_mba_res_in_req_px": avl_mba_in_req_px,
        "surplus_mba_res_outside_req_px": surplus_mba_outside_req_px,
        "total_mba_res_px": total_mba_res_px,
        "mba_res_available": mba_avail,
        "mba_res_completeness": mba_comp,
        "fit_a_px": int(np.count_nonzero(dom["fit_a"])),
        "fit_b_px": int(np.count_nonzero(dom["fit_b"])),
        "mba_fit_px": int(np.count_nonzero(dom["mba_fit"])),
        "mab_fit_px": int(np.count_nonzero(dom["mab_fit"])),
    }


def build_locality_domain_with_availability_audit_v2(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    proj_ba: Mapping[str, Any],
    comp_mask_a: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    *,
    r_a_px: int,
    r_b_on_a_px: int,
    min_3d_sep_vx: float = 2.5,
) -> dict[str, Any]:
    """Reserve target (+ context radius) strictly disjoint from fitting with `[0,1]` availability audit."""
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)
    ma = surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"]) & np.isfinite(surf_a.ct_stack[:, :, 0])
    mb = surf_b.valid_surface_2d & (~gb["degenerate_normal_mask"]) & np.isfinite(surf_b.ct_stack[:, :, 0])
    mba = proj_ab["proj_valid_mask"] & np.isfinite(proj_ab["ct_b_on_a"])
    cm = np.asarray(comp_mask_a, dtype=bool) & ma

    if np.any(cm):
        cheb = ndi.distance_transform_cdt(~cm, metric="chessboard")
        req_res_a = cm.copy() if int(r_a_px) == 0 else (cheb <= int(r_a_px))
        req_res_b_on_a = cheb <= int(r_b_on_a_px)
    else:
        req_res_a = np.zeros_like(ma, dtype=bool)
        req_res_b_on_a = np.zeros_like(ma, dtype=bool)

    res_a_init = ma & req_res_a
    res_b_init = mb & pullback_positive_bilinear_corners(proj_ab, mba & req_res_b_on_a, mb.shape)
    fit_a_init = ma & (~res_a_init)
    fit_b_init = mb & (~res_b_init)

    dom = _build_verified_disjoint_two_sheet_domains(
        surf_a,
        surf_b,
        proj_ab,
        proj_ba,
        fit_a_init,
        res_a_init,
        fit_b_init,
        res_b_init,
        vol_shape_zyx,
        min_3d_sep_vx=min_3d_sep_vx,
    )
    dom["req_res_a"] = req_res_a
    dom["req_res_b_on_a"] = req_res_b_on_a
    dom["availability_audit"] = compute_repaired_availability_audit(
        dom, cm, req_res_a, req_res_b_on_a, r_a_px=r_a_px, r_b_on_a_px=r_b_on_a_px
    )
    return dom


def _masked_zncc_shift_grid_around_origin(
    img_a: np.ndarray,
    mask_a: np.ndarray,
    img_b: np.ndarray,
    mask_b: np.ndarray,
    origin_u: float,
    origin_v: float,
    max_lag_px: int,
    *,
    min_joint_pixels: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact masked ZNCC on `[origin_u - L..origin_u + L] x [origin_v - L..origin_v + L]`.

    When `origin_u == origin_v == 0.0`, delegates identically to `op10a._masked_zncc_shift_grid`.
    For arbitrary continuous `(origin_u, origin_v)`, pre-interpolates `(img_b, mask_b)` by the
    fractional part `(fu, fv)` once and evaluates exact integer offsets via fast slicing (exact match
    to `op10a._evaluate_shifted_zncc` at every grid point!).
    """
    L = int(max_lag_px)
    if abs(origin_u) < 1e-12 and abs(origin_v) < 1e-12:
        zf, nj, lu, lv = op10a._masked_zncc_shift_grid(
            img_a, mask_a, img_b, mask_b, L, L, min_joint_pixels=int(min_joint_pixels)
        )
        return zf, nj, lu.astype(np.float64), lv.astype(np.float64)

    h, w = img_a.shape
    ma = np.asarray(mask_a, dtype=bool) & np.isfinite(img_a)
    mb = np.asarray(mask_b, dtype=bool) & np.isfinite(img_b)
    ia = np.where(ma, np.asarray(img_a, dtype=np.float64), 0.0)
    ib = np.where(mb, np.asarray(img_b, dtype=np.float64), 0.0)

    ou_int = int(math.floor(origin_u))
    ov_int = int(math.floor(origin_v))
    fu = float(origin_u - ou_int)
    fv = float(origin_v - ov_int)

    if fu > 1e-12 or fv > 1e-12:
        uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
        su, sv = uu + fu, vv + fv
        in_f = (su >= 0.0) & (su <= h - 1.0) & (sv >= 0.0) & (sv <= w - 1.0)
        ib_f = ndi.map_coordinates(ib, [su, sv], order=1, mode="constant", cval=0.0)
        mb_f = in_f & (ndi.map_coordinates(mb.astype(np.float64), [su, sv], order=1, mode="constant", cval=0.0) >= 0.99)
    else:
        ib_f = ib
        mb_f = mb

    # Restrict to tight bounding box of mask_a for fast slicing
    au, av = np.where(ma)
    n_grid = 2 * L + 1
    lu = np.arange(-L, L + 1, dtype=np.float64) + float(origin_u)
    lv = np.arange(-L, L + 1, dtype=np.float64) + float(origin_v)
    zf = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
    nj = np.zeros((n_grid, n_grid), dtype=np.int64)
    if au.size < int(min_joint_pixels):
        return zf, nj, lu, lv

    # Pre-extract target pixel coordinates and intensities
    va_all = ia[au, av]
    for iu_i, du_step in enumerate(range(-L, L + 1)):
        qu = au + (ou_int + du_step)
        u_ok = (qu >= 0) & (qu < h)
        if int(np.count_nonzero(u_ok)) < int(min_joint_pixels):
            continue
        qu_u = qu[u_ok]
        av_u = av[u_ok]
        va_u = va_all[u_ok]
        for iv_i, dv_step in enumerate(range(-L, L + 1)):
            qv = av_u + (ov_int + dv_step)
            v_ok = (qv >= 0) & (qv < w)
            if int(np.count_nonzero(v_ok)) < int(min_joint_pixels):
                continue
            qu_v = qu_u[v_ok]
            qv_v = qv[v_ok]
            ok_b = mb_f[qu_v, qv_v]
            n_j = int(np.count_nonzero(ok_b))
            nj[iu_i, iv_i] = n_j
            if n_j < int(min_joint_pixels):
                continue
            va = va_u[v_ok][ok_b]
            vb = ib_f[qu_v[ok_b], qv_v[ok_b]]
            ma_m = va - np.mean(va)
            mb_m = vb - np.mean(vb)
            da = float(np.dot(ma_m, ma_m))
            db = float(np.dot(mb_m, mb_m))
            if da > 1e-12 and db > 1e-12:
                zf[iu_i, iv_i] = float(np.clip(np.dot(ma_m, mb_m) / math.sqrt(da * db), -1.0, 1.0))
    return zf, nj, lu, lv


def evaluate_target_local_consistency_check_v3(
    img_a: np.ndarray,
    mask_a: np.ndarray,
    img_b: np.ndarray,
    mask_b: np.ndarray,
    target_mask: np.ndarray,
    s_patch_uv: Optional[Sequence[float]],
    pitch_um: float,
    *,
    refine_subpixel: bool = True,
    search_lag_px: int = 14,
    min_joint_pixels: int = 64,
    center_on_proposal: bool = False,
) -> dict[str, Any]:
    """Fix M244: preserve orthogonal boundary censoring + log search origin & proposal/tolerance containment."""
    L = int(search_lag_px)
    tol_px = float(SYNTH_TRUTH_TOL_UM) / float(pitch_um)
    if s_patch_uv is None:
        return {
            "outcome": "early_refusal",
            "detailed_outcome": "early_refusal",
            "verdict": "early_patch_refusal",
            "reason": "patch_not_accepted",
            "flagged_by_local_check": False,
            "early_patch_refusal": True,
            "search_origin_uv_px": None,
            "search_lag_px": L,
            "search_contains_proposal": False,
            "search_contains_full_tolerance_neighborhood": False,
            "finite_tolerance_neighborhood_frac": 0.0,
            "search_box_edge_peak": False,
            "nan_support_edge_peak": False,
            "peak_censored": False,
            "refine_subpixel": bool(refine_subpixel),
            "target_zncc_at_proposal": None,
            "target_joint_px_at_proposal": 0,
            "local_shift_uv_px": None,
            "local_peak_zncc": None,
            "local_vs_proposal_offset_um": None,
        }

    su, sv = float(s_patch_uv[0]), float(s_patch_uv[1])
    orig_u, orig_v = (su, sv) if center_on_proposal else (0.0, 0.0)
    contains_prop = bool(abs(su - orig_u) <= L + 1e-9 and abs(sv - orig_v) <= L + 1e-9)
    contains_full_tol = bool((abs(su - orig_u) + tol_px <= L + 1e-9) and (abs(sv - orig_v) + tol_px <= L + 1e-9))

    ma = np.asarray(mask_a, dtype=bool) & np.isfinite(img_a)
    mb = np.asarray(mask_b, dtype=bool) & np.isfinite(img_b)
    tar = ma & np.asarray(target_mask, dtype=bool)
    if int(np.count_nonzero(tar)) < int(min_joint_pixels):
        return {
            "outcome": "absent_support",
            "detailed_outcome": "absent_support",
            "verdict": "insufficient_evidence",
            "reason": "insufficient_target_support",
            "flagged_by_local_check": True,
            "early_patch_refusal": False,
            "search_origin_uv_px": [round(orig_u, 4), round(orig_v, 4)],
            "search_lag_px": L,
            "search_contains_proposal": contains_prop,
            "search_contains_full_tolerance_neighborhood": contains_full_tol,
            "finite_tolerance_neighborhood_frac": 0.0,
            "search_box_edge_peak": False,
            "nan_support_edge_peak": False,
            "peak_censored": False,
            "refine_subpixel": bool(refine_subpixel),
            "target_zncc_at_proposal": None,
            "target_joint_px_at_proposal": int(np.count_nonzero(tar)),
            "local_shift_uv_px": None,
            "local_peak_zncc": None,
            "local_vs_proposal_offset_um": None,
        }

    ia0 = np.where(ma, np.asarray(img_a, dtype=np.float64), 0.0)
    ib0 = np.where(mb, np.asarray(img_b, dtype=np.float64), 0.0)
    tz, tn, _ = op10a._evaluate_shifted_zncc(ia0, tar, ib0, mb, su, sv, min_joint_pixels=int(min_joint_pixels))
    zf_t, _, lu_t, lv_t = _masked_zncc_shift_grid_around_origin(
        ia0, tar, ib0, mb, orig_u, orig_v, L, min_joint_pixels=int(min_joint_pixels)
    )
    corr_out = None if (tz is None or not math.isfinite(float(tz))) else round(float(tz), 6)

    # Tolerance neighborhood finite-cell fraction inside the searched grid
    gu_g, gv_g = np.meshgrid(lu_t, lv_t, indexing="ij")
    in_tol_cells = np.hypot(gu_g - su, gv_g - sv) * float(pitch_um) <= SYNTH_TRUTH_TOL_UM + 1e-9
    n_tol_cells = int(np.count_nonzero(in_tol_cells))
    fin_tol_frac = float(np.count_nonzero(in_tol_cells & np.isfinite(zf_t)) / n_tol_cells) if n_tol_cells > 0 else 0.0

    if corr_out is None or (not np.any(np.isfinite(zf_t))):
        return {
            "outcome": "absent_support",
            "detailed_outcome": "absent_support",
            "verdict": "insufficient_evidence",
            "reason": "missing_target_zncc_at_proposal" if corr_out is None else "missing_local_maximum",
            "flagged_by_local_check": True,
            "early_patch_refusal": False,
            "search_origin_uv_px": [round(orig_u, 4), round(orig_v, 4)],
            "search_lag_px": L,
            "search_contains_proposal": contains_prop,
            "search_contains_full_tolerance_neighborhood": contains_full_tol,
            "finite_tolerance_neighborhood_frac": round(fin_tol_frac, 4),
            "search_box_edge_peak": False,
            "nan_support_edge_peak": False,
            "peak_censored": False,
            "refine_subpixel": bool(refine_subpixel),
            "target_zncc_at_proposal": corr_out,
            "target_joint_px_at_proposal": int(tn),
            "local_shift_uv_px": None,
            "local_peak_zncc": None,
            "local_vs_proposal_offset_um": None,
        }

    iu_t, iv_t = np.unravel_index(int(np.nanargmax(zf_t)), zf_t.shape)
    hu_z, hv_z = zf_t.shape
    search_edge = bool(iu_t == 0 or iu_t == hu_z - 1 or iv_t == 0 or iv_t == hv_z - 1)
    nan_edge = False
    for du_n, dv_n in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nu_n, nv_n = int(iu_t) + du_n, int(iv_t) + dv_n
        if 0 <= nu_n < hu_z and 0 <= nv_n < hv_z and (not np.isfinite(zf_t[nu_n, nv_n])):
            nan_edge = True
    peak_censored = bool(search_edge or nan_edge)

    loc_u, loc_v = float(lu_t[iu_t]), float(lv_t[iv_t])
    peak_z = float(zf_t[iu_t, iv_t])
    if refine_subpixel:
        du_sub, dv_sub, pk_sub = op10a._subpixel_quadratic_refine(zf_t, int(iu_t), int(iv_t))
        loc_u += float(du_sub)
        loc_v += float(dv_sub)
        if math.isfinite(float(pk_sub)):
            peak_z = float(np.clip(pk_sub, -1.0, 1.0))
    offset_um = round(float(math.hypot(loc_u - su, loc_v - sv) * float(pitch_um)), 4)

    # Separate legacy outcome AND orthogonal detailed_outcome so edge peaks are never masked!
    if float(tz) < B2_MIN_HELDOUT_ZNCC:
        legacy_oc = "weak_evidence"
        detailed_oc = "weak_evidence_censored_edge" if peak_censored else "weak_evidence_uncensored"
        verdict = "weak_local_evidence"
        reason = "target_zncc_below_0p15_on_censored_edge" if peak_censored else "target_zncc_below_0p15"
        flagged = True
    elif offset_um > SYNTH_TRUTH_TOL_UM:
        legacy_oc = "contradiction"
        detailed_oc = "contradiction_censored_edge" if peak_censored else "contradiction_uncensored"
        verdict = "contradictory_local_maximum"
        reason = "local_peak_disagrees_gt_25um_on_censored_edge" if peak_censored else "local_peak_disagrees_gt_25um"
        flagged = True
    elif peak_censored:
        legacy_oc = "censored_boundary"
        detailed_oc = "in_tolerance_censored_edge"
        verdict = "censored_boundary_peak"
        reason = "peak_on_search_or_support_boundary"
        flagged = True
    else:
        legacy_oc = "agreement"
        detailed_oc = "agreement"
        verdict = "locally_consistent"
        reason = "passed_zncc_and_local_peak_consistency"
        flagged = False

    return {
        "outcome": legacy_oc,
        "detailed_outcome": detailed_oc,
        "verdict": verdict,
        "reason": reason,
        "flagged_by_local_check": flagged,
        "early_patch_refusal": False,
        "search_origin_uv_px": [round(orig_u, 4), round(orig_v, 4)],
        "search_lag_px": L,
        "search_contains_proposal": contains_prop,
        "search_contains_full_tolerance_neighborhood": contains_full_tol,
        "finite_tolerance_neighborhood_frac": round(fin_tol_frac, 4),
        "search_box_edge_peak": search_edge,
        "nan_support_edge_peak": nan_edge,
        "peak_censored": peak_censored,
        "refine_subpixel": bool(refine_subpixel),
        "target_zncc_at_proposal": corr_out,
        "target_joint_px_at_proposal": int(tn),
        "local_shift_uv_px": [round(loc_u, 4), round(loc_v, 4)],
        "local_peak_zncc": round(peak_z, 6),
        "local_vs_proposal_offset_um": offset_um,
    }


def _shifted_bilinear_corner_mask_2d(
    target_mask: np.ndarray,
    shift_uv: Tuple[float, float],
    shape: Tuple[int, int],
) -> np.ndarray:
    """Boolean mask of all pixels on B with positive bilinear weight for `target_mask` shifted by `shift_uv`."""
    h, w = int(shape[0]), int(shape[1])
    out = np.zeros((h, w), dtype=bool)
    au, av = np.where(np.asarray(target_mask, dtype=bool))
    if au.size == 0:
        return out
    qu = au.astype(np.float64) + float(shift_uv[0])
    qv = av.astype(np.float64) + float(shift_uv[1])
    i0 = np.floor(qu).astype(np.int64)
    j0 = np.floor(qv).astype(np.int64)
    fu = qu - i0
    fv = qv - j0
    for di, wu in ((0, 1.0 - fu), (1, fu)):
        for dj, wv in ((0, 1.0 - fv), (1, fv)):
            pos = (wu * wv) > 1e-12
            rr = i0[pos] + di
            cc = j0[pos] + dj
            ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            out[rr[ok], cc[ok]] = True
    return out


def build_union_shifted_bilinear_replacement_mask(
    target_mask: np.ndarray,
    shifts_uv: Sequence[Tuple[float, float]],
    shape: Tuple[int, int],
    *,
    interp_pad_px: int = 1,
) -> np.ndarray:
    """Fix M972/M1000: union of shifted bilinear support masks plus interpolation margin."""
    union_m = np.zeros(shape, dtype=bool)
    for sh in shifts_uv:
        union_m |= _shifted_bilinear_corner_mask_2d(target_mask, sh, shape)
    if int(interp_pad_px) > 0:
        union_m = ndi.binary_dilation(union_m, structure=np.ones((2 * int(interp_pad_px) + 1,) * 2, dtype=bool))
    return union_m


def valid_bilinear_truth_centers(
    target_mask: np.ndarray,
    replacement_mask: np.ndarray,
    shift_uv: Tuple[float, float],
) -> np.ndarray:
    """Return subset of `target_mask` whose positive bilinear destination corners all lie in `replacement_mask`."""
    h, w = replacement_mask.shape
    rm = np.asarray(replacement_mask, dtype=bool)
    tm = np.asarray(target_mask, dtype=bool)
    out = np.zeros_like(tm, dtype=bool)
    au, av = np.where(tm)
    if au.size == 0:
        return out
    qu = au.astype(np.float64) + float(shift_uv[0])
    qv = av.astype(np.float64) + float(shift_uv[1])
    i0 = np.floor(qu).astype(np.int64)
    j0 = np.floor(qv).astype(np.int64)
    fu = qu - i0
    fv = qv - j0
    all_ok = np.ones(au.size, dtype=bool)
    for di, wu in ((0, 1.0 - fu), (1, fu)):
        for dj, wv in ((0, 1.0 - fv), (1, fv)):
            pos = (wu * wv) > 1e-12
            rr = i0 + di
            cc = j0 + dj
            in_b = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            inside = np.zeros(au.size, dtype=bool)
            inside[in_b] = rm[rr[in_b], cc[in_b]]
            all_ok &= (~pos) | inside
    out[au[all_ok], av[all_ok]] = True
    return out


def replay_family9_union_and_mixed_boundary(
    *,
    seed: int = 42,
    pitch_um: float = 8.640,
    h: int = 128,
    w: int = 128,
) -> dict[str, Any]:
    """Fix M972/M1000: clean union-footprint replacement + separate legacy 40x40 mixed-boundary audit."""
    rng = np.random.default_rng(seed)
    ones = np.ones((h, w), dtype=bool)
    # Match exact RNG advance of Round 10.3/10.4 Family 3
    for _ in range(12):
        _ = rng.uniform(-8.0, 8.0)
        _ = rng.uniform(-8.0, 8.0)
        _ = rng.uniform(1.5, 3.0)
        _ = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
        _ = rng.normal(0.0, 2.0, (h, w))
        _ = rng.normal(0.0, 2.0, (h, w))

    decoy_shift = (4.25, -3.50)
    discord_shift = (-7.50, 6.25)
    target_mask = np.zeros((h, w), dtype=bool)
    target_mask[68:100, 68:100] = True
    legacy_box = np.zeros((h, w), dtype=bool)
    legacy_box[64:104, 64:104] = True
    union_box = build_union_shifted_bilinear_replacement_mask(
        target_mask, (decoy_shift, discord_shift), (h, w), interp_pad_px=1
    )

    valid_union_disc = valid_bilinear_truth_centers(target_mask, union_box, discord_shift)
    valid_union_flank = valid_bilinear_truth_centers(target_mask, union_box, decoy_shift)
    valid_leg_disc = valid_bilinear_truth_centers(target_mask, legacy_box, discord_shift)
    valid_leg_flank = valid_bilinear_truth_centers(target_mask, legacy_box, decoy_shift)
    assert int(np.count_nonzero(valid_union_disc)) == 1024
    assert int(np.count_nonzero(valid_union_flank)) == 1024
    assert int(np.count_nonzero(valid_leg_disc)) == 812
    assert int(np.count_nonzero(valid_leg_flank)) == 992

    paths_arms = (
        ("full_patch_reference", "Raw_CT"),
        ("full_patch_reference", "MaskNorm_DoG"),
        ("strict_target_only_flank", "Raw_CT"),
        ("strict_target_only_flank", "MaskNorm_DoG"),
        ("full_context_buffered_flank", "MaskNorm_DoG"),
        ("full_context_buffered_flank", "Raw_CT_at_same_DoG_proposal"),
    )

    out_modes: dict[str, Any] = {}
    # Pre-draw all 12 realizations identically so union and legacy compare identical textures/noise
    draws: list[dict[str, Any]] = []
    for k in range(12):
        mode = "unrelated_target" if k < 6 else "discordant_shift_target"
        base = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
        ia = base + rng.normal(0.0, 2.0, (h, w))
        flank = _shift_image(base, decoy_shift[0], decoy_shift[1])
        right = (
            _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
            if mode == "unrelated_target"
            else _shift_image(base, discord_shift[0], discord_shift[1])
        )
        n_b = rng.normal(0.0, 2.0, (h, w))
        draws.append({"k": k, "mode": mode, "ia": ia, "flank": flank, "right": right, "n_b": n_b})

    for box_name, repl_mask, v_disc_n, v_flank_n in (
        ("union_footprint_clean", union_box, 1024, 1024),
        ("mixed_boundary_legacy_40x40", legacy_box, 812, 992),
    ):
        unrel_agg = {f"{p}::{a}": _empty_nomatch_6state() for p, a in paths_arms}
        disc_agg = {f"{p}::{a}": _empty_6state() for p, a in paths_arms}
        ctrl_agg = {f"{p}::{a}": _empty_6state() for p, a in paths_arms}
        per_case: list[dict[str, Any]] = []
        for dr in draws:
            ib_dec = np.where(repl_mask, dr["right"], dr["flank"]) + dr["n_b"]
            ib_ctl = dr["flank"] + dr["n_b"]
            r_dec = _run_2d_pair_three_paths(dr["ia"], ones, ib_dec, ones, target_mask, pitch_um, run_full_patch=True)
            r_ctl = _run_2d_pair_three_paths(dr["ia"], ones, ib_ctl, ones, target_mask, pitch_um, run_full_patch=True)
            case_rec: dict[str, Any] = {
                "draw_k": dr["k"],
                "mode": dr["mode"],
                "replacement_footprint": box_name,
                "valid_truth_mask_px": None if dr["mode"] == "unrelated_target" else v_disc_n,
                "control_valid_truth_mask_px": v_flank_n,
                "arms": {},
            }
            for pname, aname in paths_arms:
                key = f"{pname}::{aname}"
                dd = r_dec[pname][aname]
                dc = r_ctl[pname][aname]
                if dr["mode"] == "unrelated_target":
                    unrel_agg[key]["n"] += 1
                    _tally_nomatch(unrel_agg[key], dd["sub_local"])
                    dec_err = None
                else:
                    disc_agg[key]["n"] += 1
                    if dd["fit_two_dir_pass"] and dd["frozen_shift_ab_uv_px"] is not None:
                        dec_err = round(
                            math.hypot(
                                dd["frozen_shift_ab_uv_px"][0] - discord_shift[0],
                                dd["frozen_shift_ab_uv_px"][1] - discord_shift[1],
                            )
                            * pitch_um,
                            4,
                        )
                        iw = dec_err > SYNTH_TRUTH_TOL_UM
                        disc_agg[key]["wrong_n" if iw else "correct_n"] += 1
                        _tally_6state(disc_agg[key], dd["sub_local"], iw)
                    else:
                        dec_err = None
                        disc_agg[key]["early_refusal"] += 1

                ctrl_agg[key]["n"] += 1
                if dc["fit_two_dir_pass"] and dc["frozen_shift_ab_uv_px"] is not None:
                    ctl_err = round(
                        math.hypot(
                            dc["frozen_shift_ab_uv_px"][0] - decoy_shift[0],
                            dc["frozen_shift_ab_uv_px"][1] - decoy_shift[1],
                        )
                        * pitch_um,
                        4,
                    )
                    iwc = ctl_err > SYNTH_TRUTH_TOL_UM
                    ctrl_agg[key]["wrong_n" if iwc else "correct_n"] += 1
                    _tally_6state(ctrl_agg[key], dc["sub_local"], iwc)
                else:
                    ctl_err = None
                    ctrl_agg[key]["early_refusal"] += 1

                case_rec["arms"][key] = {
                    "decoy_fit_pass": bool(dd["fit_two_dir_pass"]),
                    "decoy_true_err_um": dec_err,  # strictly None for unrelated_target
                    "decoy_sub_outcome": dd["sub_local"]["outcome"],
                    "control_fit_pass": bool(dc["fit_two_dir_pass"]),
                    "control_true_err_um": ctl_err,
                    "control_sub_outcome": dc["sub_local"]["outcome"],
                }
            per_case.append(case_rec)

        out_modes[box_name] = {
            "replacement_px": int(np.count_nonzero(repl_mask)),
            "valid_truth_centers_discordant": v_disc_n,
            "valid_truth_centers_flank": v_flank_n,
            "total_target_centers": 1024,
            "unrelated_no_correspondence_n6": unrel_agg,
            "discordant_shift_known_truth_n6": disc_agg,
            "paired_correct_controls_n12": ctrl_agg,
            "per_case_records": per_case,
        }
    return {"seed": seed, "pitch_um": pitch_um, "modes": out_modes}


def run_parent224_cropped128_paired_canvas_stress(
    *,
    seed: int = 42105,
    n_textures_per_pitch: int = 4,
    radii: Sequence[float] = (0.0, 20.0, 28.0, 40.0),
) -> dict[str, Any]:
    """Fix M1083/M1087: single 224^2 parent cropped to 128^2 center; direction crossed with texture."""
    w_big, w_sm = 224, 128
    off = (w_big - w_sm) // 2  # 48 -> [48:176, 48:176]
    ctr = w_big // 2
    ones_big = np.ones((w_big, w_big), dtype=bool)
    ones_sm = np.ones((w_sm, w_sm), dtype=bool)
    flank_s = np.array([4.25, -3.50], dtype=np.float64)
    thetas = [math.pi / 8.0 + k * (math.pi / 2.0) for k in range(4)]
    radii_t = tuple(float(r) for r in radii)
    sizes = (16, 32)
    arm_keys = (
        ("strict_target_only_flank", "MaskNorm_DoG"),
        ("strict_target_only_flank", "Raw_CT"),
        ("full_context_buffered_flank", "MaskNorm_DoG"),
        ("full_context_buffered_flank", "Raw_CT_at_same_DoG_proposal"),
    )

    def _fit_and_score_planar_cached(
        ia: np.ndarray,
        ib: np.ndarray,
        cm: np.ndarray,
        pitch_um: float,
        plain_fit_cache: dict[str, Any],
        sup_mask: np.ndarray,
    ) -> dict[str, Any]:
        # Build domain masks once per (canvas, pitch, size) and reuse exact fit if sup_mask is disjoint from mba_fit!
        if "domains" not in plain_fit_cache:
            ones = np.ones(ia.shape, dtype=bool)
            sa0, sb0, pab0, pba0, vshp0 = _wrap_2d_pair_as_planar_surfaces(ia, ones, plain_fit_cache["plain_b"], ones, pitch_um)
            rad_d = compute_exact_finite_reserve_radii_px(pitch_um, use_dog_context=True)
            rad_r = compute_exact_finite_reserve_radii_px(pitch_um, use_dog_context=False)
            d_sd = build_locality_domain_with_availability_audit_v2(sa0, sb0, pab0, pba0, cm, vshp0, r_a_px=rad_d["strict_r_a_px"], r_b_on_a_px=rad_d["strict_r_b_on_a_px"])
            d_sr = build_locality_domain_with_availability_audit_v2(sa0, sb0, pab0, pba0, cm, vshp0, r_a_px=rad_r["strict_r_a_px"], r_b_on_a_px=rad_r["strict_r_b_on_a_px"])
            d_fc = build_locality_domain_with_availability_audit_v2(sa0, sb0, pab0, pba0, cm, vshp0, r_a_px=rad_d["full_context_r_a_px"], r_b_on_a_px=rad_d["full_context_r_b_on_a_px"])
            base_fit = _run_2d_pair_three_paths(ia, ones, plain_fit_cache["plain_b"], ones, cm, pitch_um, run_full_patch=False)
            plain_fit_cache["domains"] = {"sd": d_sd, "sr": d_sr, "fc": d_fc}
            plain_fit_cache["base_fit"] = base_fit
            plain_fit_cache["da_sd"] = compute_mask_normalized_dog_2d(ia, d_sd["res_a"], pitch_um)
            plain_fit_cache["da_fc"] = compute_mask_normalized_dog_2d(ia, d_fc["res_a"], pitch_um)

        doms = plain_fit_cache["domains"]
        # Exact bit-for-bit verification: only reuse cached surrounding proposal if sup_mask touches ZERO fit pixels!
        if (
            np.any(sup_mask & doms["sd"]["mba_fit"])
            or np.any(sup_mask & doms["sr"]["mba_fit"])
            or np.any(sup_mask & doms["fc"]["mba_fit"])
        ):
            return _run_2d_pair_three_paths(ia, np.ones(ia.shape, dtype=bool), ib, np.ones(ib.shape, dtype=bool), cm, pitch_um, run_full_patch=False)

        bf = plain_fit_cache["base_fit"]
        out_p: dict[str, Any] = {"strict_target_only_flank": {}, "full_context_buffered_flank": {}}
        # Strict DoG
        s_sd = bf["strict_target_only_flank"]["MaskNorm_DoG"]["frozen_shift_ab_uv_px"]
        fp_sd = bool(bf["strict_target_only_flank"]["MaskNorm_DoG"]["fit_two_dir_pass"] and s_sd is not None)
        if fp_sd:
            ia_r, ma_r = plain_fit_cache["da_sd"]
            ib_r, mb_r = compute_mask_normalized_dog_2d(ib, doms["sd"]["mba_res"], pitch_um)
            sub_l = evaluate_target_local_consistency_check_v2(ia_r, ma_r, ib_r, mb_r, cm, s_sd, pitch_um, refine_subpixel=True)
        else:
            sub_l = evaluate_target_local_consistency_check_v2(ia, doms["sd"]["res_a"], ib, doms["sd"]["mba_res"], cm, None, pitch_um, refine_subpixel=True)
        out_p["strict_target_only_flank"]["MaskNorm_DoG"] = {"fit_two_dir_pass": fp_sd, "frozen_shift_ab_uv_px": s_sd, "sub_local": sub_l}

        # Strict Raw
        s_sr = bf["strict_target_only_flank"]["Raw_CT"]["frozen_shift_ab_uv_px"]
        fp_sr = bool(bf["strict_target_only_flank"]["Raw_CT"]["fit_two_dir_pass"] and s_sr is not None)
        sub_sr = evaluate_target_local_consistency_check_v2(
            ia, doms["sr"]["res_a"], ib, doms["sr"]["mba_res"], cm, s_sr if fp_sr else None, pitch_um, refine_subpixel=True
        )
        out_p["strict_target_only_flank"]["Raw_CT"] = {"fit_two_dir_pass": fp_sr, "frozen_shift_ab_uv_px": s_sr, "sub_local": sub_sr}

        # Full-Context Buffered DoG + Raw@DoG
        s_fc = bf["full_context_buffered_flank"]["MaskNorm_DoG"]["frozen_shift_ab_uv_px"]
        fp_fc = bool(bf["full_context_buffered_flank"]["MaskNorm_DoG"]["fit_two_dir_pass"] and s_fc is not None)
        if fp_fc:
            ia_fc, ma_fc = plain_fit_cache["da_fc"]
            ib_fc, mb_fc = compute_mask_normalized_dog_2d(ib, doms["fc"]["mba_res"], pitch_um)
            sub_fc = evaluate_target_local_consistency_check_v2(ia_fc, ma_fc, ib_fc, mb_fc, cm, s_fc, pitch_um, refine_subpixel=True)
            sub_rd = evaluate_target_local_consistency_check_v2(ia, doms["fc"]["res_a"], ib, doms["fc"]["mba_res"], cm, s_fc, pitch_um, refine_subpixel=True)
        else:
            sub_fc = evaluate_target_local_consistency_check_v2(ia, doms["fc"]["res_a"], ib, doms["fc"]["mba_res"], cm, None, pitch_um, refine_subpixel=True)
            sub_rd = sub_fc
        out_p["full_context_buffered_flank"]["MaskNorm_DoG"] = {"fit_two_dir_pass": fp_fc, "frozen_shift_ab_uv_px": s_fc, "sub_local": sub_fc}
        out_p["full_context_buffered_flank"]["Raw_CT_at_same_DoG_proposal"] = {"fit_two_dir_pass": fp_fc, "frozen_shift_ab_uv_px": s_fc, "sub_local": sub_rd}
        return out_p

    records: list[dict[str, Any]] = []
    attempt_id = 0
    for p_cur in (8.640, 9.362):
        rng = np.random.default_rng(seed + (0 if p_cur < 9.0 else 1000))
        for t_idx in range(n_textures_per_pitch):
            base_224 = _make_textured_sheet(rng, w_big, w_big, p_cur)
            na_224 = rng.normal(0.0, 2.0, (w_big, w_big))
            nb_224 = rng.normal(0.0, 2.0, (w_big, w_big))
            ia_224 = base_224 + na_224
            ia_128 = ia_224[off : off + w_sm, off : off + w_sm]
            plain_224 = _shift_image(base_224, float(flank_s[0]), float(flank_s[1]))
            plain_b_224 = plain_224 + nb_224
            plain_b_128 = plain_b_224[off : off + w_sm, off : off + w_sm]
            fit_caches: dict[tuple[str, int], dict[str, Any]] = {
                ("c224", sz): {"plain_b": plain_b_224} for sz in sizes
            }
            fit_caches.update({("c128", sz): {"plain_b": plain_b_128} for sz in sizes})
            for d_idx, theta in enumerate(thetas):
                for rad in radii_t:
                    true_shift = flank_s + rad * np.array([math.sin(theta), math.cos(theta)]) / p_cur
                    local_224 = _shift_image(base_224, float(true_shift[0]), float(true_shift[1]))
                    for sz in sizes:
                        half = sz // 2
                        cm_224 = np.zeros((w_big, w_big), dtype=bool)
                        cm_224[ctr - half : ctr + half, ctr - half : ctr + half] = True
                        sup_224 = build_union_shifted_bilinear_replacement_mask(
                            cm_224,
                            ((float(flank_s[0]), float(flank_s[1])), (float(true_shift[0]), float(true_shift[1]))),
                            (w_big, w_big),
                            interp_pad_px=2,
                        )
                        ib_224 = np.where(sup_224, local_224, plain_224) + nb_224
                        ib_128 = ib_224[off : off + w_sm, off : off + w_sm]
                        cm_128 = cm_224[off : off + w_sm, off : off + w_sm]
                        sup_128 = sup_224[off : off + w_sm, off : off + w_sm]
                        assert np.array_equal(ia_224[off : off + w_sm, off : off + w_sm], ia_128)
                        assert np.array_equal(ib_224[off : off + w_sm, off : off + w_sm], ib_128)

                        r224 = _fit_and_score_planar_cached(ia_224, ib_224, cm_224, p_cur, fit_caches[("c224", sz)], sup_224)
                        r128 = _fit_and_score_planar_cached(ia_128, ib_128, cm_128, p_cur, fit_caches[("c128", sz)], sup_128)

                        rec: dict[str, Any] = {
                            "attempt_id": attempt_id,
                            "pitch_um": p_cur,
                            "texture_idx": t_idx,
                            "direction_idx": d_idx,
                            "theta_rad": round(theta, 4),
                            "radius_um": rad,
                            "target_size_px": sz,
                            "c224": {},
                            "c128": {},
                        }
                        for tag, rmap in (("c224", r224), ("c128", r128)):
                            for pname, aname in arm_keys:
                                ak = f"{pname}::{aname}"
                                d = rmap[pname][aname]
                                fp = bool(d["fit_two_dir_pass"] and d["frozen_shift_ab_uv_px"] is not None)
                                if fp:
                                    sh = np.asarray(d["frozen_shift_ab_uv_px"], dtype=np.float64)
                                    err_um = round(float(np.linalg.norm(true_shift - sh) * p_cur), 4)
                                    iw = err_um > SYNTH_TRUTH_TOL_UM
                                else:
                                    err_um, iw = None, None
                                rec[tag][ak] = {
                                    "fit_pass": fp,
                                    "early_refusal": not fp,
                                    "err_um": err_um,
                                    "is_wrong": iw,
                                    "sub_outcome": d["sub_local"]["outcome"],
                                }
                        records.append(rec)
                        attempt_id += 1

    # Aggregate full-attempt tables AND strictly paired common-attempt comparisons
    full_summary: dict[str, Any] = {}
    paired_common_summary: dict[str, Any] = {}
    for pname, aname in arm_keys:
        ak = f"{pname}::{aname}"
        full_summary[ak] = {}
        for tag in ("c224", "c128"):
            by_r = {}
            for rad in radii_t:
                rk = f"{int(rad)}um"
                sub = [r[tag][ak] for r in records if r["radius_um"] == rad]
                st = _empty_6state()
                for x in sub:
                    st["n"] += 1
                    if x["early_refusal"]:
                        st["early_refusal"] += 1
                    else:
                        st["wrong_n" if x["is_wrong"] else "correct_n"] += 1
                        _tally_6state(st, {"outcome": x["sub_outcome"]}, bool(x["is_wrong"]))
                by_r[rk] = st
            full_summary[ak][tag] = by_r

        # Common non-refused attempts between 224 and 128 for this arm
        common_recs = [r for r in records if (not r["c224"][ak]["early_refusal"]) and (not r["c128"][ak]["early_refusal"])]
        paired_common_summary[ak] = {
            "n_total_attempts": len(records),
            "n_evaluated_224": sum(1 for r in records if not r["c224"][ak]["early_refusal"]),
            "n_evaluated_128": sum(1 for r in records if not r["c128"][ak]["early_refusal"]),
            "n_common_evaluated": len(common_recs),
            "common_224_wrong_kept": sum(
                1 for r in common_recs if r["c224"][ak]["is_wrong"] and r["c224"][ak]["sub_outcome"] == "agreement"
            ),
            "common_128_wrong_kept": sum(
                1 for r in common_recs if r["c128"][ak]["is_wrong"] and r["c128"][ak]["sub_outcome"] == "agreement"
            ),
            "common_224_correct_kept": sum(
                1 for r in common_recs if (not r["c224"][ak]["is_wrong"]) and r["c224"][ak]["sub_outcome"] == "agreement"
            ),
            "common_128_correct_kept": sum(
                1 for r in common_recs if (not r["c128"][ak]["is_wrong"]) and r["c128"][ak]["sub_outcome"] == "agreement"
            ),
            "common_exact_outcome_match": sum(
                1 for r in common_recs if r["c224"][ak]["sub_outcome"] == r["c128"][ak]["sub_outcome"]
            ),
        }

    return {
        "seed": seed,
        "parent_canvas_px": w_big,
        "cropped_canvas_px": w_sm,
        "crop_slice": [off, off + w_sm],
        "n_textures_per_pitch": n_textures_per_pitch,
        "n_directions_per_texture": len(thetas),
        "n_total_attempts": len(records),
        "full_attempt_summary": full_summary,
        "paired_common_attempt_summary": paired_common_summary,
        "records": records,
    }


# =============================================================================
# 2. EXACT SIGNED LINEAR-OPERATOR SHARED-NOISE CORRELATION & ADAPTER (V421 FIX)
# =============================================================================


def _exact_scipy_gaussian_kernel_1d(sigma_px: float, truncate: float = DOG_TRUNCATE) -> np.ndarray:
    """Return the exact 1D impulse kernel used by `scipy.ndimage.gaussian_filter`."""
    r = int(truncate * float(sigma_px) + 0.5)
    imp = np.zeros(2 * r + 1, dtype=np.float64)
    imp[r] = 1.0
    return ndi.gaussian_filter1d(imp, sigma=float(sigma_px), mode="constant", cval=0.0, truncate=truncate)


def _sparse_dog_eval_rows(
    mask_2d: np.ndarray,
    eval_points_rc: Tuple[np.ndarray, np.ndarray],
    pitch_um: float,
    *,
    use_dog: bool,
    sigma_fine_um: float = DOG_SIGMA_FINE_UM,
    sigma_coarse_um: float = DOG_SIGMA_COARSE_UM,
    truncate: float = DOG_TRUNCATE,
) -> Tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Build exact sparse matrix `H` `(M_eval, N_mask)` mapping valid mask pixels -> filtered values at `eval_points_rc`."""
    h, w = mask_2d.shape
    m_bool = np.asarray(mask_2d, dtype=bool)
    mu, mv = np.where(m_bool)
    n_mask = int(mu.size)
    eu = np.asarray(eval_points_rc[0], dtype=np.int64)
    ev = np.asarray(eval_points_rc[1], dtype=np.int64)
    m_eval = int(eu.size)
    if m_eval == 0 or n_mask == 0:
        return sparse.csr_matrix((m_eval, n_mask), dtype=np.float64), mu, mv

    idx_grid = np.full((h, w), -1, dtype=np.int64)
    idx_grid[mu, mv] = np.arange(n_mask, dtype=np.int64)

    if not use_dog:
        cols = idx_grid[eu, ev]
        ok = cols >= 0
        rows_i = np.nonzero(ok)[0]
        return (
            sparse.csr_matrix((np.ones(rows_i.size, dtype=np.float64), (rows_i, cols[ok])), shape=(m_eval, n_mask)),
            mu,
            mv,
        )

    sig_f = float(sigma_fine_um) / float(pitch_um)
    sig_c = float(sigma_coarse_um) / float(pitch_um)
    kf = _exact_scipy_gaussian_kernel_1d(sig_f, truncate=truncate)
    kc = _exact_scipy_gaussian_kernel_1d(sig_c, truncate=truncate)
    rf = len(kf) // 2
    rc = len(kc) // 2
    mf = m_bool.astype(np.float64)
    den_f = ndi.gaussian_filter(mf, sigma=sig_f, mode="constant", cval=0.0, truncate=truncate)
    den_c = ndi.gaussian_filter(mf, sigma=sig_c, mode="constant", cval=0.0, truncate=truncate)

    # Embed kf into coarse 2D kernel grid of side 2*rc + 1
    kf_pad = np.zeros_like(kc)
    kf_pad[rc - rf : rc + rf + 1] = kf
    K_f2 = np.outer(kf_pad, kf_pad)
    K_c2 = np.outer(kc, kc)

    # Assemble sparse rows for each evaluation point (exact signed mask-normalized DoG coefficients!)
    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for m_idx in range(m_eval):
        r0_p, c0_p = int(eu[m_idx]), int(ev[m_idx])
        df_v = float(den_f[r0_p, c0_p])
        dc_v = float(den_c[r0_p, c0_p])
        if df_v <= 1e-12 or dc_v <= 1e-12:
            continue
        r_lo, r_hi = max(0, r0_p - rc), min(h, r0_p + rc + 1)
        c_lo, c_hi = max(0, c0_p - rc), min(w, c0_p + rc + 1)
        kr_lo, kr_hi = r_lo - (r0_p - rc), r_hi - (r0_p - rc)
        kc_lo, kc_hi = c_lo - (c0_p - rc), c_hi - (c0_p - rc)
        sub_idx = idx_grid[r_lo:r_hi, c_lo:c_hi]
        valid_sub = sub_idx >= 0
        if not np.any(valid_sub):
            continue
        w_patch = (K_f2[kr_lo:kr_hi, kc_lo:kc_hi] / df_v) - (K_c2[kr_lo:kr_hi, kc_lo:kc_hi] / dc_v)
        cols_m = sub_idx[valid_sub]
        vals_m = w_patch[valid_sub]
        nz = np.abs(vals_m) > 1e-14
        if np.any(nz):
            row_parts.append(np.full(int(np.count_nonzero(nz)), m_idx, dtype=np.int64))
            col_parts.append(cols_m[nz])
            val_parts.append(vals_m[nz])
    if not row_parts:
        return sparse.csr_matrix((m_eval, n_mask), dtype=np.float64), mu, mv
    H = sparse.csr_matrix(
        (np.concatenate(val_parts), (np.concatenate(row_parts), np.concatenate(col_parts))),
        shape=(m_eval, n_mask),
    )
    return H, mu, mv


def _trilinear_sparse_matrix(
    voxel_ids_2d: np.ndarray,
    weights_2d: np.ndarray,
    pts_rc: Tuple[np.ndarray, np.ndarray],
    vox_to_col: Mapping[int, int],
    n_vox: int,
) -> sparse.csr_matrix:
    """Build sparse `(N_pts, N_vox)` matrix mapping unique 3D voxels -> sampled surface pixels."""
    pu, pv = pts_rc
    n_pts = int(pu.size)
    if n_pts == 0 or n_vox == 0:
        return sparse.csr_matrix((n_pts, n_vox), dtype=np.float64)
    ids = voxel_ids_2d[pu, pv]  # (N_pts, K)
    wts = weights_2d[pu, pv].astype(np.float64)
    pos = (ids >= 0) & (wts > 1e-12)
    ri, ki = np.where(pos)
    if ri.size == 0:
        return sparse.csr_matrix((n_pts, n_vox), dtype=np.float64)
    vids = ids[ri, ki]
    cols = np.array([vox_to_col[int(v)] for v in vids.tolist()], dtype=np.int64)
    return sparse.csr_matrix((wts[ri, ki], (ri, cols)), shape=(n_pts, n_vox))


def compute_exact_signed_operator_noise_rho(
    fp_a_ids: np.ndarray,
    fp_a_wts: np.ndarray,
    res_a_mask: np.ndarray,
    fp_b_ids: np.ndarray,
    fp_b_wts: np.ndarray,
    res_b_mask: np.ndarray,
    joint_a_rc: Tuple[np.ndarray, np.ndarray],
    b_query_rc: Tuple[np.ndarray, np.ndarray],
    pitch_a_um: float,
    pitch_b_um: float,
    *,
    use_dog: bool = True,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Fix V421/V1502: exact expected noise ZNCC through trilinear + signed mask-norm DoG + bilinear + zero-mean."""
    au = np.asarray(joint_a_rc[0], dtype=np.int64)
    av = np.asarray(joint_a_rc[1], dtype=np.int64)
    m_pts = int(au.size)
    if m_pts < 2:
        return {"rho_signed_op_exact": 0.0, "n_joint_centers": m_pts, "n_shared_operator_voxels": 0}

    qu = np.asarray(b_query_rc[0], dtype=np.float64)
    qv = np.asarray(b_query_rc[1], dtype=np.float64)
    hb, wb = res_b_mask.shape

    # Build sparse bilinear resampling matrix S_b (M, K_b_nodes) at query coordinates (qu, qv)
    i0 = np.floor(np.clip(qu, 0.0, hb - 2.0)).astype(np.int64)
    j0 = np.floor(np.clip(qv, 0.0, wb - 2.0)).astype(np.int64)
    fu = np.clip(qu - i0, 0.0, 1.0)
    fv = np.clip(qv - j0, 0.0, 1.0)
    node_map: dict[Tuple[int, int], int] = {}
    node_u: list[int] = []
    node_v: list[int] = []
    s_rows: list[int] = []
    s_cols: list[int] = []
    s_vals: list[float] = []
    for idx_m in range(m_pts):
        for di, wu in ((0, 1.0 - float(fu[idx_m])), (1, float(fu[idx_m]))):
            for dj, wv in ((0, 1.0 - float(fv[idx_m])), (1, float(fv[idx_m]))):
                wt = wu * wv
                if wt > 1e-12:
                    key = (int(i0[idx_m] + di), int(j0[idx_m] + dj))
                    ci = node_map.get(key)
                    if ci is None:
                        ci = len(node_u)
                        node_map[key] = ci
                        node_u.append(key[0])
                        node_v.append(key[1])
                    s_rows.append(idx_m)
                    s_cols.append(ci)
                    s_vals.append(wt)
    n_b_nodes = len(node_u)
    S_b = sparse.csr_matrix((s_vals, (s_rows, s_cols)), shape=(m_pts, n_b_nodes))

    # Restrict DoG support masks to bounding box + R_dog around evaluated centers for speed
    r_dog_a = int(DOG_TRUNCATE * (DOG_SIGMA_COARSE_UM / float(pitch_a_um)) + 0.5) if use_dog else 0
    r_dog_b = int(DOG_TRUNCATE * (DOG_SIGMA_COARSE_UM / float(pitch_b_um)) + 0.5) if use_dog else 0
    ha, wa = res_a_mask.shape
    mask_a_local = np.zeros((ha, wa), dtype=bool)
    mask_a_local[
        max(0, int(au.min()) - r_dog_a) : min(ha, int(au.max()) + r_dog_a + 1),
        max(0, int(av.min()) - r_dog_a) : min(wa, int(av.max()) + r_dog_a + 1),
    ] = True
    mask_a_local &= np.asarray(res_a_mask, dtype=bool)

    bu_arr = np.asarray(node_u, dtype=np.int64)
    bv_arr = np.asarray(node_v, dtype=np.int64)
    mask_b_local = np.zeros((hb, wb), dtype=bool)
    if n_b_nodes > 0:
        mask_b_local[
            max(0, int(bu_arr.min()) - r_dog_b) : min(hb, int(bu_arr.max()) + r_dog_b + 1),
            max(0, int(bv_arr.min()) - r_dog_b) : min(wb, int(bv_arr.max()) + r_dog_b + 1),
        ] = True
        mask_b_local &= np.asarray(res_b_mask, dtype=bool)

    mu_a0, mv_a0 = np.where(mask_a_local)
    mu_b0, mv_b0 = np.where(mask_b_local)
    ids_a_all = fp_a_ids[mu_a0, mv_a0]
    wts_a_all = fp_a_wts[mu_a0, mv_a0]
    va_u = np.unique(ids_a_all[(ids_a_all >= 0) & (wts_a_all > 1e-12)])
    ids_b_all = fp_b_ids[mu_b0, mv_b0]
    wts_b_all = fp_b_wts[mu_b0, mv_b0]
    vb_u = np.unique(ids_b_all[(ids_b_all >= 0) & (wts_b_all > 1e-12)])
    shared_v = np.intersect1d(va_u, vb_u, assume_unique=True)
    if shared_v.size == 0:
        return {"rho_signed_op_exact": 0.0, "n_joint_centers": m_pts, "n_shared_operator_voxels": 0}

    H_a, mu_a, mv_a = _sparse_dog_eval_rows(mask_a_local, (au, av), pitch_a_um, use_dog=use_dog)
    H_b_nodes, mu_b, mv_b = _sparse_dog_eval_rows(mask_b_local, (bu_arr, bv_arr), pitch_b_um, use_dog=use_dog)
    H_b = S_b @ H_b_nodes

    all_v = np.union1d(va_u, vb_u)
    vox_to_col = {int(v): i for i, v in enumerate(all_v.tolist())}
    n_vox = int(all_v.size)
    T_a = _trilinear_sparse_matrix(fp_a_ids, fp_a_wts, (mu_a, mv_a), vox_to_col, n_vox)
    T_b = _trilinear_sparse_matrix(fp_b_ids, fp_b_wts, (mu_b, mv_b), vox_to_col, n_vox)

    # Exact linear operator matrices C_A = H_a @ T_a, C_B = H_b @ T_b (chunked column-mean centered Frobenius inner product!)
    C_a = (H_a @ T_a).tocsr()
    C_b = (H_b @ T_b).tocsr()
    mean_a = np.asarray(C_a.mean(axis=0)).ravel()  # (n_vox,)
    mean_b = np.asarray(C_b.mean(axis=0)).ravel()  # (n_vox,)

    # ||C_a - 1*mean_a^T||_F^2 = ||C_a||_F^2 - M * ||mean_a||_2^2
    # <C_a - 1*mean_a^T, C_b - 1*mean_b^T>_F = <C_a, C_b>_F - M * <mean_a, mean_b>
    norm_a2 = float(C_a.multiply(C_a).sum()) - float(m_pts) * float(np.dot(mean_a, mean_a))
    norm_b2 = float(C_b.multiply(C_b).sum()) - float(m_pts) * float(np.dot(mean_b, mean_b))
    if norm_a2 <= 1e-15 or norm_b2 <= 1e-15:
        return {
            "rho_signed_op_exact": 0.0,
            "n_joint_centers": m_pts,
            "n_shared_operator_voxels": int(shared_v.size),
        }
    dot_ab = 0.0
    for s0 in range(0, m_pts, int(chunk_size)):
        s1 = min(m_pts, s0 + int(chunk_size))
        dot_ab += float(C_a[s0:s1].multiply(C_b[s0:s1]).sum())
    cov_ab = dot_ab - float(m_pts) * float(np.dot(mean_a, mean_b))
    rho = float(np.clip(cov_ab / math.sqrt(norm_a2 * norm_b2), -1.0, 1.0))
    return {
        "rho_signed_op_exact": round(rho, 6),
        "n_joint_centers": m_pts,
        "n_shared_operator_voxels": int(shared_v.size),
    }


def _surface_trilinear_ids_and_weights(
    mid_pos_zyx: np.ndarray,
    valid_mask_2d: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact `(H, W, 8)` packed voxel IDs and positive trilinear weights for a Weaver `TrackSurface`."""
    h, w = valid_mask_2d.shape
    nz, ny, nx = int(vol_shape_zyx[0]), int(vol_shape_zyx[1]), int(vol_shape_zyx[2])
    ids = np.full((h, w, 8), -1, dtype=np.int64)
    wts = np.zeros((h, w, 8), dtype=np.float32)
    m = np.asarray(valid_mask_2d, dtype=bool) & np.all(np.isfinite(mid_pos_zyx), axis=-1)
    if not np.any(m):
        return ids, wts
    pz = mid_pos_zyx[..., 0]
    py = mid_pos_zyx[..., 1]
    px = mid_pos_zyx[..., 2]
    in_b = m & (pz >= 0.0) & (pz <= nz - 1.0 - 1e-9) & (py >= 0.0) & (py <= ny - 1.0 - 1e-9) & (px >= 0.0) & (px <= nx - 1.0 - 1e-9)
    pz_s = np.where(in_b, pz, 0.0)
    py_s = np.where(in_b, py, 0.0)
    px_s = np.where(in_b, px, 0.0)
    iz0 = np.floor(np.clip(pz_s, 0.0, nz - 2.0)).astype(np.int64)
    iy0 = np.floor(np.clip(py_s, 0.0, ny - 2.0)).astype(np.int64)
    ix0 = np.floor(np.clip(px_s, 0.0, nx - 2.0)).astype(np.int64)
    fz = np.clip(pz_s - iz0, 0.0, 1.0)
    fy = np.clip(py_s - iy0, 0.0, 1.0)
    fx = np.clip(px_s - ix0, 0.0, 1.0)
    ci = 0
    for dz, wz in ((0, 1.0 - fz), (1, fz)):
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            for dx, wx in ((0, 1.0 - fx), (1, fx)):
                wt = np.where(in_b, wz * wy * wx, 0.0)
                pos = wt > 1e-12
                vid = ((iz0 + dz) * ny + (iy0 + dy)) * nx + (ix0 + dx)
                ids[..., ci] = np.where(pos, vid, -1)
                wts[..., ci] = np.where(pos, wt.astype(np.float32), 0.0)
                ci += 1
    return ids, wts


def _compose_projected_trilinear_footprint(
    proj_ab: Mapping[str, Any],
    mba_mask: np.ndarray,
    ids_b: np.ndarray,
    wts_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compose projection bilinear weights on `A`-grid with native `B` 8-corner trilinear weights (`H, W, 32`)."""
    ha, wa = mba_mask.shape
    hb, wb = ids_b.shape[:2]
    out_ids = np.full((ha, wa, 32), -1, dtype=np.int64)
    out_wts = np.zeros((ha, wa, 32), dtype=np.float32)
    m = np.asarray(mba_mask, dtype=bool) & proj_ab["proj_valid_mask"]
    au, av = np.where(m)
    if au.size == 0:
        return out_ids, out_wts
    ub = np.asarray(proj_ab["ub0_map"], dtype=np.float64)[au, av]
    vb = np.asarray(proj_ab["vb0_map"], dtype=np.float64)[au, av]
    ok = np.isfinite(ub) & np.isfinite(vb) & (ub >= 0.0) & (ub <= hb - 1.0) & (vb >= 0.0) & (vb <= wb - 1.0)
    au, av, ub, vb = au[ok], av[ok], ub[ok], vb[ok]
    bi = np.floor(np.clip(ub, 0.0, hb - 2.0)).astype(np.int64)
    bj = np.floor(np.clip(vb, 0.0, wb - 2.0)).astype(np.int64)
    fu = np.clip(ub - bi, 0.0, 1.0)
    fv = np.clip(vb - bj, 0.0, 1.0)
    slot = 0
    for di, wu in ((0, 1.0 - fu), (1, fu)):
        for dj, wv in ((0, 1.0 - fv), (1, fv)):
            wb_c = wu * wv
            rr = np.minimum(bi + di, hb - 1)
            cc = np.minimum(bj + dj, wb - 1)
            c_ids = ids_b[rr, cc]  # (N, 8)
            c_wts = wts_b[rr, cc].astype(np.float64) * wb_c[:, None]
            pos = (c_ids >= 0) & (c_wts > 1e-12)
            out_ids[au, av, slot : slot + 8] = np.where(pos, c_ids, -1)
            out_wts[au, av, slot : slot + 8] = np.where(pos, c_wts.astype(np.float32), 0.0)
            slot += 8
    return out_ids, out_wts


def adapt_weaver_pair_to_verifier_inputs(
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
    *,
    return_dir: Path = COSCI_10_3_RETURN_DIR,
) -> dict[str, Any]:
    """Adapt a Weaver `(row=u, col=v)` pair to Co-Scientist `(col=u_um, row=v_um)` `SampledSurface` + `ProposalFit`."""
    cv = load_coscientist_verifier_readonly(return_dir)
    pitch = float(surf_a.pitch_um)
    ha, wa = ct_a.shape
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)
    ids_a, wts_a = _surface_trilinear_ids_and_weights(ga["mid_pos_zyx"], res_a, vol_shape_zyx)
    ids_b_nat, wts_b_nat = _surface_trilinear_ids_and_weights(gb["mid_pos_zyx"], surf_b.valid_surface_2d, vol_shape_zyx)
    ids_ba, wts_ba = _compose_projected_trilinear_footprint(proj_ab, mba_res, ids_b_nat, wts_b_nat)

    # Co-Scientist uv_to_rc maps uv[..., 0] -> col (Weaver v), uv[..., 1] -> row (Weaver u)
    cols_um = np.arange(wa, dtype=np.float64) * pitch
    rows_um = np.arange(ha, dtype=np.float64) * pitch
    U_col, V_row = np.meshgrid(cols_um, rows_um, indexing="xy")  # (ha, wa)
    uv_coords = np.stack([U_col, V_row], axis=-1)
    dummy_pos = np.stack([U_col, V_row, np.zeros_like(U_col)], axis=-1)
    tu = np.broadcast_to(np.array([1.0, 0.0, 0.0]), (ha, wa, 3)).copy()
    tv = np.broadcast_to(np.array([0.0, 1.0, 0.0]), (ha, wa, 3)).copy()
    tn = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (ha, wa, 3)).copy()

    fp_a = cv.TrilinearFootprint(voxel_ids=ids_a, weights=wts_a, volume_shape=vol_shape_zyx)
    fp_ba = cv.TrilinearFootprint(voxel_ids=ids_ba, weights=wts_ba, volume_shape=vol_shape_zyx)

    s_src = cv.SampledSurface(
        name="weaver_a",
        pitch_um=pitch,
        sample_pitch_um=pitch,
        origin_uv_um=(0.0, 0.0),
        positions_um=dummy_pos,
        tangents_u=tu,
        tangents_v=tv,
        normals=tn,
        valid_mask=np.asarray(res_a, dtype=bool) & np.isfinite(ct_a),
        footprint=fp_a,
        intensities=np.where(np.asarray(res_a, dtype=bool) & np.isfinite(ct_a), np.asarray(ct_a, dtype=np.float64), 0.0),
        uv_coords_um=uv_coords,
    )
    s_dst = cv.SampledSurface(
        name="weaver_ba_res",
        pitch_um=pitch,
        sample_pitch_um=pitch,
        origin_uv_um=(0.0, 0.0),
        positions_um=dummy_pos,
        tangents_u=tu,
        tangents_v=tv,
        normals=tn,
        valid_mask=np.asarray(mba_res, dtype=bool) & np.isfinite(ct_ba_res),
        footprint=fp_ba,
        intensities=np.where(
            np.asarray(mba_res, dtype=bool) & np.isfinite(ct_ba_res), np.asarray(ct_ba_res, dtype=np.float64), 0.0
        ),
        uv_coords_um=uv_coords,
    )
    # Weaver shift (su_row, sv_col) -> Co-Scientist trans_um = [sv_col * pitch, su_row * pitch]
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
        "ids_a": ids_a,
        "wts_a": wts_a,
        "ids_ba": ids_ba,
        "wts_ba": wts_ba,
    }


# =============================================================================
# 3. HARMONIZED REFERENCE VS REPAIRED EXPERIMENTAL ARMS (SECTION 4 & 5.1)
# =============================================================================


def _top8_renormalized_footprint(cv: Any, ids: np.ndarray, wts: np.ndarray, vol_shape: Tuple[int, int, int]) -> Any:
    """Compact a `(H, W, K)` composite footprint to `(H, W, 8)` for unmodified `ct_alignment_verifier.py`."""
    if ids.shape[-1] == 8:
        return cv.TrilinearFootprint(voxel_ids=ids, weights=wts, volume_shape=vol_shape)
    order = np.argsort(-wts, axis=-1)[..., :8]
    top_ids = np.take_along_axis(ids, order, axis=-1)
    top_wts = np.take_along_axis(wts, order, axis=-1).astype(np.float64)
    wsum = np.sum(top_wts, axis=-1, keepdims=True)
    top_wts = np.where(wsum > 1e-12, top_wts / np.maximum(wsum, 1e-12), 0.0).astype(np.float32)
    return cv.TrilinearFootprint(voxel_ids=top_ids, weights=top_wts, volume_shape=vol_shape)


def _fast_bilinear_sample_triple(
    f0: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    valid: np.ndarray,
    rr: np.ndarray,
    cc: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized bilinear sampling of 3 aligned 2D arrays simultaneously without allocating mask grids."""
    h, w = f0.shape
    in_b = (rr >= 0.0) & (rr <= h - 1.0 - 1e-9) & (cc >= 0.0) & (cc <= w - 1.0 - 1e-9)
    r0 = np.floor(np.clip(rr, 0.0, h - 2.0)).astype(np.int64)
    c0 = np.floor(np.clip(cc, 0.0, w - 2.0)).astype(np.int64)
    fr = np.clip(rr - r0, 0.0, 1.0)
    fc = np.clip(cc - c0, 0.0, 1.0)

    r1 = r0 + 1
    c1 = c0 + 1
    w00 = (1.0 - fr) * (1.0 - fc)
    w01 = (1.0 - fr) * fc
    w10 = fr * (1.0 - fc)
    w11 = fr * fc

    ok = in_b.copy()
    ok &= (w00 <= 1e-12) | valid[r0, c0]
    ok &= (w01 <= 1e-12) | valid[r0, c1]
    ok &= (w10 <= 1e-12) | valid[r1, c0]
    ok &= (w11 <= 1e-12) | valid[r1, c1]

    v0 = w00 * f0[r0, c0] + w01 * f0[r0, c1] + w10 * f0[r1, c0] + w11 * f0[r1, c1]
    v1 = w00 * f1[r0, c0] + w01 * f1[r0, c1] + w10 * f1[r1, c0] + w11 * f1[r1, c1]
    v2 = w00 * f2[r0, c0] + w01 * f2[r0, c1] + w10 * f2[r1, c0] + w11 * f2[r1, c1]
    return v0, v1, v2, ok


def _fast_bilinear_sample_single(
    f0: np.ndarray,
    valid: np.ndarray,
    rr: np.ndarray,
    cc: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = f0.shape
    in_b = (rr >= 0.0) & (rr <= h - 1.0 - 1e-9) & (cc >= 0.0) & (cc <= w - 1.0 - 1e-9)
    r0 = np.floor(np.clip(rr, 0.0, h - 2.0)).astype(np.int64)
    c0 = np.floor(np.clip(cc, 0.0, w - 2.0)).astype(np.int64)
    fr = np.clip(rr - r0, 0.0, 1.0)
    fc = np.clip(cc - c0, 0.0, 1.0)
    r1 = r0 + 1
    c1 = c0 + 1
    w00 = (1.0 - fr) * (1.0 - fc)
    w01 = (1.0 - fr) * fc
    w10 = fr * (1.0 - fc)
    w11 = fr * fc
    ok = in_b.copy()
    ok &= (w00 <= 1e-12) | valid[r0, c0]
    ok &= (w01 <= 1e-12) | valid[r0, c1]
    ok &= (w10 <= 1e-12) | valid[r1, c0]
    ok &= (w11 <= 1e-12) | valid[r1, c1]
    v0 = w00 * f0[r0, c0] + w01 * f0[r0, c1] + w10 * f0[r1, c0] + w11 * f0[r1, c1]
    return v0, ok


def _extract_quad_peak_with_edge_audit(
    cv: Any,
    zncc_grid: np.ndarray,
    offsets_1d: np.ndarray,
    step_um: float,
    center_idx: int,
    n_ov_grid: np.ndarray,
) -> dict[str, Any]:
    """Extract integer + quadratic peak with explicit boundary/NaN edge censorship flags."""
    r0 = float(zncc_grid[center_idx, center_idx])
    n_ov0 = int(n_ov_grid[center_idx, center_idx])
    valid_cells = np.isfinite(zncc_grid)
    if not np.any(valid_cells):
        return {"missing": True, "r0": np.nan, "n_ov0": n_ov0, "peak_censored": False}

    masked_g = np.where(valid_cells, zncc_grid, -np.inf)
    iu, iv = np.unravel_index(int(np.argmax(masked_g)), zncc_grid.shape)
    r_int = float(zncc_grid[iu, iv])
    du_int, dv_int = float(offsets_1d[iu]), float(offsets_1d[iv])
    shift_int = math.hypot(du_int, dv_int)
    ng = len(offsets_1d)
    search_edge = bool(iu == 0 or iu == ng - 1 or iv == 0 or iv == ng - 1)
    nan_edge = False
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ni, nj = int(iu) + di, int(iv) + dj
        if 0 <= ni < ng and 0 <= nj < ng and (not np.isfinite(zncc_grid[ni, nj])):
            nan_edge = True
    peak_censored = bool(search_edge or nan_edge)

    r_quad, du_quad, dv_quad, quad_valid = r_int, du_int, dv_int, False
    H_r: Any = np.nan
    if 0 < iu < ng - 1 and 0 < iv < ng - 1:
        p3 = zncc_grid[iu - 1 : iu + 2, iv - 1 : iv + 2]
        if np.all(np.isfinite(p3)):
            dq_u, dq_v = cv._quad_subpixel_offset(p3)
            if np.isfinite(dq_u) and np.isfinite(dq_v) and abs(dq_u) <= 1.0 and abs(dq_v) <= 1.0:
                du_quad = du_int + dq_u * step_um
                dv_quad = dv_int + dq_v * step_um
                r_quad = float(np.clip(cv._quad_eval_value(p3, dq_u, dq_v), -1.0, 1.0))
                quad_valid = True
            c3 = (p3[0, :].sum() - 2.0 * p3[1, :].sum() + p3[2, :].sum()) / 6.0
            c5 = (p3[:, 0].sum() - 2.0 * p3[:, 1].sum() + p3[:, 2].sum()) / 6.0
            c4 = (p3[2, 2] - p3[2, 0] - p3[0, 2] + p3[0, 0]) / 4.0
            H_r = np.array([[2.0 * c3, c4], [c4, 2.0 * c5]], dtype=np.float64) / (step_um ** 2)

    loc_max = (zncc_grid == ndi.maximum_filter(np.where(valid_cells, zncc_grid, -2.0), size=3)) & valid_cells
    peaks = [(float(zncc_grid[py, px]), float(offsets_1d[py]), float(offsets_1d[px])) for py, px in np.argwhere(loc_max)]
    peaks.sort(key=lambda x: x[0], reverse=True)
    return {
        "missing": False,
        "r0": r0,
        "n_ov0": n_ov0,
        "r_int": r_int,
        "du_int": du_int,
        "dv_int": dv_int,
        "shift_int": shift_int,
        "r_quad": r_quad,
        "du_quad": du_quad,
        "dv_quad": dv_quad,
        "shift_quad": math.hypot(du_quad, dv_quad),
        "quad_valid": quad_valid,
        "peaks": peaks,
        "H_r": H_r,
        "search_box_edge_peak": search_edge,
        "nan_support_edge_peak": nan_edge,
        "peak_censored": peak_censored,
    }


def _fast_constrained_affine_fit(
    a_vals_raw: np.ndarray,
    un: np.ndarray,
    uv_scale: float,
    base_dst_uv: np.ndarray,
    dst: Any,
    field_dst: np.ndarray,
    gx_um: np.ndarray,
    gy_um: np.ndarray,
    valid_dst: np.ndarray,
    init_shifts_um: Sequence[Tuple[float, float]],
    *,
    min_joint_pixels: int = 64,
    max_trans_um: float = 65.0,
    max_lin_frob: float = 0.28,
    reg_lin: float = 0.08,
    max_iters: int = 10,
) -> dict[str, Any]:
    """Fast vectorized multi-start damped Gauss-Newton affine fit (run identically on observed & null)."""
    a_std = float(np.std(a_vals_raw))
    if a_std <= 1e-9 or a_vals_raw.size < int(min_joint_pixels):
        return {"valid": False, "r_warp": 0.0}
    a_norm = (a_vals_raw - float(np.mean(a_vals_raw))) / a_std
    reg_l = reg_lin / (uv_scale ** 2)
    Lambda = np.diag([1e-6, 1e-6, reg_l, reg_l, reg_l, reg_l])
    u0_v, u1_v = un[:, 0], un[:, 1]
    u0_o, v0_o = dst.origin_uv_um
    inv_sp = 1.0 / float(dst.sample_pitch_um)

    best_obj = 1e18
    best_pack: Optional[dict[str, Any]] = None
    for iu, iv in init_shifts_um:
        theta = np.array([float(iu), float(iv), 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        for _ in range(int(max_iters)):
            wu = theta[0] + theta[2] * u0_v + theta[3] * u1_v
            wv = theta[1] + theta[4] * u0_v + theta[5] * u1_v
            cc = (base_dst_uv[:, 0] + wu - u0_o) * inv_sp
            rr = (base_dst_uv[:, 1] + wv - v0_o) * inv_sp
            bv, gxu, gyu, bok = _fast_bilinear_sample_triple(field_dst, gx_um, gy_um, valid_dst, rr, cc)
            n_ok = int(np.count_nonzero(bok))
            if n_ok < int(min_joint_pixels):
                break
            b_sub = bv[bok]
            b_std = float(np.std(b_sub))
            if b_std <= 1e-9:
                break
            b_norm = (b_sub - float(np.mean(b_sub))) / b_std
            resid = b_norm - a_norm[bok]
            gx_s = gxu[bok] / b_std
            gy_s = gyu[bok] / b_std
            ub0 = u0_v[bok]
            ub1 = u1_v[bok]
            J = np.column_stack([gx_s, gy_s, gx_s * ub0, gx_s * ub1, gy_s * ub0, gy_s * ub1])
            H_gn = (J.T @ J) / n_ok
            g_gn = (J.T @ resid) / n_ok + Lambda @ theta
            try:
                delta = -np.linalg.solve(H_gn + Lambda + 1e-4 * np.eye(6), g_gn)
            except np.linalg.LinAlgError:
                break

            cur_loss = 0.5 * float(np.mean(resid ** 2)) + 0.5 * float(theta @ Lambda @ theta)
            improved = False
            for alpha in (1.0, 0.5, 0.25):
                th_try = theta + alpha * delta
                tn = math.hypot(float(th_try[0]), float(th_try[1]))
                if tn > max_trans_um:
                    th_try[0] *= max_trans_um / tn
                    th_try[1] *= max_trans_um / tn
                lf = float(np.linalg.norm(th_try[2:] / uv_scale))
                if lf > max_lin_frob:
                    th_try[2:] *= max_lin_frob / lf
                wu_t = th_try[0] + th_try[2] * u0_v + th_try[3] * u1_v
                wv_t = th_try[1] + th_try[4] * u0_v + th_try[5] * u1_v
                bv_t, bok_t = _fast_bilinear_sample_single(
                    field_dst, valid_dst, (base_dst_uv[:, 1] + wv_t - v0_o) * inv_sp, (base_dst_uv[:, 0] + wu_t - u0_o) * inv_sp
                )
                if int(np.count_nonzero(bok_t)) < int(min_joint_pixels):
                    continue
                bs_t = float(np.std(bv_t[bok_t]))
                if bs_t <= 1e-9:
                    continue
                bn_t = (bv_t[bok_t] - float(np.mean(bv_t[bok_t]))) / bs_t
                loss_t = 0.5 * float(np.mean((bn_t - a_norm[bok_t]) ** 2)) + 0.5 * float(th_try @ Lambda @ th_try)
                if loss_t < cur_loss - 1e-6:
                    theta = th_try
                    improved = True
                    break
            if (not improved) or float(np.linalg.norm(delta[:2])) < 0.08:
                break

        wu = theta[0] + theta[2] * u0_v + theta[3] * u1_v
        wv = theta[1] + theta[4] * u0_v + theta[5] * u1_v
        cc = (base_dst_uv[:, 0] + wu - u0_o) * inv_sp
        rr = (base_dst_uv[:, 1] + wv - v0_o) * inv_sp
        bv, gxu, gyu, bok = _fast_bilinear_sample_triple(field_dst, gx_um, gy_um, valid_dst, rr, cc)
        n_ok = int(np.count_nonzero(bok))
        if n_ok < int(min_joint_pixels):
            continue
        b_sub = bv[bok]
        b_std = float(np.std(b_sub))
        if b_std <= 1e-9:
            continue
        b_norm = (b_sub - float(np.mean(b_sub))) / b_std
        a_sub = a_norm[bok]
        a_sub_std = float(np.std(a_sub))
        if a_sub_std <= 1e-9:
            continue
        r_warp = float(np.clip(np.mean(((a_sub - np.mean(a_sub)) / a_sub_std) * b_norm), -1.0, 1.0))
        resid = b_norm - a_sub
        obj = 0.5 * float(np.mean(resid ** 2)) + 0.5 * float(theta @ Lambda @ theta)
        if obj < best_obj:
            best_obj = obj
            best_pack = {
                "valid": True,
                "theta": theta.copy(),
                "r_warp": r_warp,
                "n_ok": n_ok,
                "bok": bok,
                "wu": wu,
                "wv": wv,
                "resid": resid,
                "gx_s": gxu[bok] / b_std,
                "gy_s": gyu[bok] / b_std,
                "lin_frob": float(np.linalg.norm(theta[2:] / uv_scale)),
                "Lambda": Lambda,
            }
    if best_pack is None:
        return {"valid": False, "r_warp": 0.0}
    return best_pack


def _compute_calibrated_affine_ci(
    fit_pack: Mapping[str, Any],
    eval_mask_src: np.ndarray,
    un: np.ndarray,
    n_eff: float,
    sample_pitch_um: float,
    *,
    ci_post_lo: float,
    ci_post_hi: float,
    ell_max: float,
    r_warp_bic: float,
) -> dict[str, Any]:
    """Spatial Bartlett score-sandwich + Student-t 95% error CI fixing A4's 80.1% undercoverage."""
    bok = fit_pack["bok"]
    theta = fit_pack["theta"]
    resid = fit_pack["resid"]
    gx_s = fit_pack["gx_s"]
    gy_s = fit_pack["gy_s"]
    Lambda = fit_pack["Lambda"]
    n_ok = int(fit_pack["n_ok"])
    ub0, ub1 = un[bok, 0], un[bok, 1]
    J = np.column_stack([gx_s, gy_s, gx_s * ub0, gx_s * ub1, gy_s * ub0, gy_s * ub1])  # (n_ok, 6)
    scores = J * resid[:, None]  # (n_ok, 6)

    # Spatial Bartlett lag-window covariance of 6D score vectors on the 2D target mask!
    ys_all, xs_all = np.where(eval_mask_src)
    ys, xs = ys_all[bok], xs_all[bok]
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh, bw = y1 - y0, x1 - x0
    L = min(int(FROZEN_ROUND10_5_COMPARISON_CONFIG["exp_a4_ci_bartlett_max_lag_px"]), max(2, min(bh, bw) // 2))
    ph = 1 << int(math.ceil(math.log2(bh + L + 1)))
    pw = 1 << int(math.ceil(math.log2(bw + L + 1)))

    # FFT cross-covariances of score channels (6 channels -> fast!)
    S_fft = []
    for k in range(6):
        grid_k = np.zeros((bh, bw), dtype=np.float64)
        grid_k[ys - y0, xs - x0] = scores[:, k]
        S_fft.append(np.fft.rfft2(grid_k, s=(ph, pw)))

    # Precompute Bartlett lag taper mask in wrap-around FFT coordinates
    dy_idx = np.concatenate([np.arange(0, L + 1), np.arange(ph - L, ph)])
    dx_idx = np.concatenate([np.arange(0, L + 1), np.arange(pw - L, pw)])
    dy_val = np.concatenate([np.arange(0, L + 1), np.arange(-L, 0)])
    dx_val = np.concatenate([np.arange(0, L + 1), np.arange(-L, 0)])
    DY, DX = np.meshgrid(dy_val, dx_val, indexing="ij")
    R_lag = np.hypot(DY, DX)
    W_lag = np.where(R_lag <= L, np.maximum(0.0, 1.0 - R_lag / (L + 1.0)), 0.0)

    M_bart = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        for j in range(i, 6):
            cc_ij = np.fft.irfft2(S_fft[i] * np.conj(S_fft[j]), s=(ph, pw))
            sub_cc = cc_ij[np.ix_(dy_idx, dx_idx)]
            val = float(np.sum(W_lag * sub_cc))
            M_bart[i, j] = val
            M_bart[j, i] = val

    # Also compute autocorrelation-scaled iid meat so PSD floor never shrinks below iid*(n_ok/n_eff)
    eff_n = max(8.0, min(float(n_eff), float(n_ok)))
    sigma_res2 = float(np.mean(resid ** 2))
    H_raw = J.T @ J
    M_iid_eff = H_raw * (sigma_res2 * (n_ok / eff_n))

    # Symmetrize & project Bartlett meat to PSD floored by iid autocorrelation meat
    M_bart = 0.5 * (M_bart + M_bart.T)
    ev_b, vec_b = np.linalg.eigh(M_bart)
    M_bart_psd = (vec_b * np.maximum(ev_b, 0.0)) @ vec_b.T
    # Take the more conservative (larger variance) envelope of Bartlett score sandwich and N_eff-scaled sandwich
    M_comb = 0.5 * (M_bart_psd + M_iid_eff) + 0.5 * np.maximum(M_bart_psd - M_iid_eff, 0.0)
    ev_c, vec_c = np.linalg.eigh(0.5 * (M_comb + M_comb.T))
    M_psd = (vec_c * np.maximum(ev_c, 1e-12)) @ vec_c.T

    df_t = max(float(eff_n) - 6.0, 4.0)
    dof_scale = float(eff_n) / df_t
    H_reg = H_raw + float(n_ok) * Lambda + 1e-3 * np.eye(6)
    try:
        H_inv = np.linalg.inv(H_reg)
        # Small-sample Student-t quantile inflation relative to Gaussian 1.96
        t_mult = float(stats.t.ppf(0.975, df=df_t) / 1.959963984540054)
        cov_theta = (dof_scale * (t_mult ** 2)) * (H_inv @ M_psd @ H_inv)
        # Ensure at least the N_eff-scaled Gauss-Newton floor + discretization PSF floor
        cov_gn_floor = (2.0 * dof_scale * sigma_res2 * (n_ok / eff_n)) * (H_inv @ H_raw @ H_inv)
        diff_ev, diff_vec = np.linalg.eigh(0.5 * ((cov_theta - cov_gn_floor) + (cov_theta - cov_gn_floor).T))
        cov_theta = cov_gn_floor + (diff_vec * np.maximum(diff_ev, 0.0)) @ diff_vec.T
        floor_v = (float(FROZEN_ROUND10_5_COMPARISON_CONFIG["exp_a4_ci_floor_pitch_frac"]) * float(sample_pitch_um)) ** 2
        cov_theta[0, 0] += floor_v
        cov_theta[1, 1] += floor_v
    except np.linalg.LinAlgError:
        cov_theta = np.eye(6) * (50.0 ** 2)

    eig_t = np.linalg.eigvalsh(0.5 * (cov_theta[:2, :2] + cov_theta[:2, :2].T))
    crlb_max_um = float(math.sqrt(max(float(eig_t[-1]), 1e-9)))
    w_norms = np.hypot(fit_pack["wu"][bok], fit_pack["wv"][bok])
    e_med = float(np.median(w_norms))

    ev_p, evec_p = np.linalg.eigh(0.5 * (cov_theta + cov_theta.T))
    cov_psd = (evec_p * np.maximum(ev_p, 1e-9)) @ evec_p.T
    rng_ci = np.random.default_rng(10512345)
    n_draws = int(FROZEN_ROUND10_5_COMPARISON_CONFIG["exp_a4_ci_n_draws"])
    # Multivariate Student-t draws for calibrated finite-DoF tails
    z_draws = rng_ci.multivariate_normal(np.zeros(6), cov_psd, size=n_draws)
    chi_draws = rng_ci.chisquare(df_t, size=n_draws)
    t_scale = np.sqrt(df_t / np.maximum(chi_draws, 1e-6))
    # Remove double-counting of t_mult since we draw directly from Student-t with scale cov_psd / t_mult^2
    t_mult_norm = float(stats.t.ppf(0.975, df=df_t) / 1.959963984540054)
    draws = theta[None, :] + (z_draws / max(t_mult_norm, 1.0)) * t_scale[:, None]

    un_ok = un[bok]
    un_sub = un_ok[:: max(1, len(un_ok) // 120)] if len(un_ok) > 120 else un_ok
    wu_d = draws[:, 0:1] + draws[:, 2:3] * un_sub[None, :, 0] + draws[:, 3:4] * un_sub[None, :, 1]
    wv_d = draws[:, 1:2] + draws[:, 4:5] * un_sub[None, :, 0] + draws[:, 5:6] * un_sub[None, :, 1]
    med_draws = np.median(np.hypot(wu_d, wv_d), axis=1)
    ci_lo = float(np.percentile(med_draws, 2.5))
    ci_hi = float(np.percentile(med_draws, 97.5))

    # Conservative envelope with rigid posterior credible interval when affine lift over rigid is small
    ell_warp = -0.5 * float(n_eff) * math.log(max(1.0 - r_warp_bic ** 2, 0.01))
    if (
        math.isfinite(ci_post_lo)
        and math.isfinite(ci_post_hi)
        and ell_warp <= float(ell_max) + float(FROZEN_ROUND10_5_COMPARISON_CONFIG["exp_a4_ci_envelope_bic_lift_ll"])
    ):
        ci_lo = min(ci_lo, float(ci_post_lo))
        ci_hi = max(ci_hi, float(ci_post_hi))

    return {
        "e_med_um": e_med,
        "ci_lo_um": ci_lo,
        "ci_hi_um": ci_hi,
        "crlb_max_um": crlb_max_um,
        "ell_warp": ell_warp,
    }


def _evaluate_buffered_zncc_surface_harmonized(
    cv: Any,
    src: Any,
    dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    use_dog: bool,
    search_radius_um: float = 65.0,
    min_joint_pixels: int = 64,
    src_filter_mask: Optional[np.ndarray] = None,
    dst_filter_mask: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Harmonized proposal-centered target ZNCC surface using Weaver's `w>=0.50/0.35` DoG & `min_joint=64`."""
    fmask_src = (src.valid_mask if src_filter_mask is None else (np.asarray(src_filter_mask, dtype=bool) & src.valid_mask))
    fmask_dst = (dst.valid_mask if dst_filter_mask is None else (np.asarray(dst_filter_mask, dtype=bool) & dst.valid_mask))
    if use_dog:
        field_src, valid_src = compute_mask_normalized_dog_2d(src.intensities, fmask_src, float(src.sample_pitch_um))
        field_dst, valid_dst = compute_mask_normalized_dog_2d(dst.intensities, fmask_dst, float(dst.sample_pitch_um))
        field_src = np.where(valid_src, field_src, 0.0)
        field_dst = np.where(valid_dst, field_dst, 0.0)
    else:
        valid_src = fmask_src & np.isfinite(src.intensities)
        valid_dst = fmask_dst & np.isfinite(dst.intensities)
        field_src = np.where(valid_src, src.intensities, 0.0)
        field_dst = np.where(valid_dst, dst.intensities, 0.0)

    eval_mask_src = np.asarray(target_mask, dtype=bool) & valid_src
    step_um = float(dst.sample_pitch_um)
    n_rad = int(math.ceil(float(search_radius_um) / step_um))
    offsets_1d = np.arange(-n_rad, n_rad + 1, dtype=np.float64) * step_um
    n_grid = len(offsets_1d)
    if int(np.count_nonzero(eval_mask_src)) < int(min_joint_pixels):
        return {
            "valid": False,
            "n_postfilter_src": int(np.count_nonzero(eval_mask_src)),
            "n_ov0": 0,
            "field_src": field_src,
            "field_dst": field_dst,
            "valid_src": valid_src,
            "valid_dst": valid_dst,
            "eval_mask_src": eval_mask_src,
        }

    src_uv = src.uv_coords_um[eval_mask_src]
    base_dst_uv = proposal.predict_partner_uv(src_uv)
    src_vals = field_src[eval_mask_src]
    u0_o, v0_o = dst.origin_uv_um
    inv_sp = 1.0 / step_um

    zncc_grid = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
    n_ov_grid = np.zeros((n_grid, n_grid), dtype=np.int64)
    dst_at_0_2d = np.zeros(src.shape, dtype=np.float64)
    ov_at_0_2d = np.zeros(src.shape, dtype=bool)
    shift_vecs: list[np.ndarray] = []
    shift_masks: list[np.ndarray] = []
    shift_grid_coords: list[Tuple[int, int]] = []

    max_r2 = (float(search_radius_um) + 0.5 * step_um) ** 2
    for iu, du in enumerate(offsets_1d):
        for iv, dv in enumerate(offsets_1d):
            if du * du + dv * dv > max_r2:
                continue
            cc = (base_dst_uv[:, 0] + du - u0_o) * inv_sp
            rr = (base_dst_uv[:, 1] + dv - v0_o) * inv_sp
            bv, bok = _fast_bilinear_sample_single(field_dst, valid_dst, rr, cc)
            n_ok = int(np.count_nonzero(bok))
            n_ov_grid[iu, iv] = n_ok
            if iu == n_rad and iv == n_rad:
                dst_at_0_2d[eval_mask_src] = np.where(bok, bv, 0.0)
                ov_at_0_2d[eval_mask_src] = bok
            if n_ok < int(min_joint_pixels):
                continue
            va = src_vals[bok]
            vb = bv[bok]
            ma = va - np.mean(va)
            mb = vb - np.mean(vb)
            da = float(np.dot(ma, ma))
            db = float(np.dot(mb, mb))
            if da <= 1e-12 or db <= 1e-12:
                continue
            zncc_grid[iu, iv] = float(np.clip(np.dot(ma, mb) / math.sqrt(da * db), -1.0, 1.0))
            b_full = np.zeros(src_vals.size, dtype=np.float64)
            b_full[bok] = mb / math.sqrt(db)
            shift_vecs.append(b_full)
            shift_masks.append(bok)
            shift_grid_coords.append((iu, iv))

    return {
        "valid": True,
        "n_postfilter_src": int(np.count_nonzero(eval_mask_src)),
        "offsets_1d": offsets_1d,
        "step_um": step_um,
        "center_idx": n_rad,
        "zncc_grid": zncc_grid,
        "n_ov_grid": n_ov_grid,
        "field_src": field_src,
        "field_dst": field_dst,
        "valid_src": valid_src,
        "valid_dst": valid_dst,
        "fmask_src": fmask_src,
        "fmask_dst": fmask_dst,
        "eval_mask_src": eval_mask_src,
        "base_dst_uv": base_dst_uv,
        "dst_at_0_2d": dst_at_0_2d,
        "ov_at_0_2d": ov_at_0_2d,
        "n_ov0": int(n_ov_grid[n_rad, n_rad]),
        "shift_vecs": shift_vecs,
        "shift_masks": shift_masks,
        "shift_grid_coords": shift_grid_coords,
    }


def _evaluate_exp_a3_a4_with_matched_null_search(
    cv: Any,
    src: Any,
    dst: Any,
    dog_surf: Mapping[str, Any],
    pk_dog: Mapping[str, Any],
    *,
    surrogate_seed: int,
    rho_signed_op: float,
    shared_voxels: int,
) -> dict[str, Any]:
    """Run repaired `exp_a3_calibrated`, `exp_a4_calibrated`, and prospective `exp_a3_a4_consensus`."""
    cfg = FROZEN_ROUND10_5_COMPARISON_CONFIG
    min_j = int(cfg["min_joint_pixels"])
    alpha = float(cfg["alpha_exist"])
    n_surr = int(cfg["n_phase_surrogates"])

    def _abstain(method: str, reason: str, n_ov0: int = 0, **extra: Any) -> dict[str, Any]:
        rec = {
            "method": method,
            "verdict": "ABSTAIN",
            "reason": reason,
            "calibrated_score": 0.0,
            "error_estimate_um": None,
            "error_ci_low_um": None,
            "error_ci_high_um": None,
            "corr_at_proposal": None,
            "corr_peak": None,
            "peak_shift_um": None,
            "n_valid_overlap": int(n_ov0),
            "n_eff": None,
            "ncp_diagnostic": None,
            "p_null_exist": None,
            "flip_max_r_quad_diag": None,
            "posterior_p_in": None,
            "sidelobe_delta_ll": None,
            "crlb_max_um": None,
            "peak_censored": False,
            "rho_signed_op_exact": float(rho_signed_op),
            "shared_operator_voxels": int(shared_voxels),
        }
        rec.update(extra)
        return rec

    if (not dog_surf.get("valid", False)) or pk_dog.get("missing", True) or int(dog_surf["n_ov0"]) < min_j:
        n0 = int(dog_surf.get("n_ov0", 0))
        a3 = _abstain("exp_a3_calibrated", "ABSTAIN_INSUFFICIENT_SUPPORT_LT64", n_ov0=n0)
        a4 = _abstain("exp_a4_calibrated", "ABSTAIN_INSUFFICIENT_SUPPORT_LT64", n_ov0=n0)
        ac = _abstain("exp_a3_a4_consensus", "ABSTAIN_INSUFFICIENT_SUPPORT_LT64", n_ov0=n0)
        return {"exp_a3_calibrated": a3, "exp_a4_calibrated": a4, "exp_a3_a4_consensus": ac}

    eval_mask_src = dog_surf["eval_mask_src"]
    field_src = dog_surf["field_src"]
    field_dst = dog_surf["field_dst"]
    valid_dst = dog_surf["valid_dst"]
    ov0 = dog_surf["ov_at_0_2d"]
    n_ov0 = int(dog_surf["n_ov0"])
    offsets_1d = dog_surf["offsets_1d"]
    step_um = float(dog_surf["step_um"])
    n_grid = len(offsets_1d)
    grid = dog_surf["zncc_grid"]
    n_ov_grid = dog_surf["n_ov_grid"]
    cidx = int(dog_surf["center_idx"])

    n_eff = float(cv.estimate_effective_dof(field_src, dog_surf["dst_at_0_2d"], ov0))
    # Diagnostic-only SNR / NCP (never a hard absence or refusal gate!)
    snr_a, _, _ = cv.estimate_single_sheet_snr(src.intensities, field_src, ov0, 1.0)
    snr_b, _, _ = cv.estimate_single_sheet_snr(dog_surf["dst_at_0_2d"], dog_surf["dst_at_0_2d"], ov0, 1.0)
    r_ceil_diag = math.sqrt((snr_a / (1.0 + snr_a)) * (snr_b / (1.0 + snr_b)))
    ncp_diag = math.sqrt(max(n_eff, 1.0)) * r_ceil_diag

    # Build pure phase-randomized surrogates (M = 79) + 3 SEPARATE geometric flip diagnostics!
    ys, xs = np.where(eval_mask_src)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    m_crop = eval_mask_src[y0:y1, x0:x1]
    a_crop = np.where(m_crop, field_src[y0:y1, x0:x1], 0.0)
    a_zero = np.where(m_crop, a_crop - float(a_crop[m_crop].mean()), 0.0)
    hc, wc = a_zero.shape
    amp = np.abs(np.fft.rfft2(a_zero))
    rng = np.random.default_rng(int(surrogate_seed))

    phase_rows = np.empty((n_surr, int(ys.size)), dtype=np.float64)
    for m in range(n_surr):
        fw = np.fft.rfft2(rng.standard_normal((hc, wc)))
        s_img = np.fft.irfft2(amp * (fw / (np.abs(fw) + 1e-12)), s=(hc, wc))
        phase_rows[m] = s_img[m_crop]

    flip_rows = np.asarray(
        [a_zero[::-1, ::-1][m_crop], a_zero[:, ::-1][m_crop], a_zero[::-1, :][m_crop]],
        dtype=np.float64,
    )

    # Vectorized exact ZNCC across all searched shifts for pure phase surrogates & flips separately
    shift_vecs = dog_surf["shift_vecs"]
    shift_masks = dog_surf["shift_masks"]
    shift_coords = dog_surf["shift_grid_coords"]
    if not shift_vecs:
        a3 = _abstain("exp_a3_calibrated", "ABSTAIN_MISSING_SHIFT_GRID", n_ov0=n_ov0)
        a4 = _abstain("exp_a4_calibrated", "ABSTAIN_MISSING_SHIFT_GRID", n_ov0=n_ov0)
        ac = _abstain("exp_a3_a4_consensus", "ABSTAIN_MISSING_SHIFT_GRID", n_ov0=n_ov0)
        return {"exp_a3_calibrated": a3, "exp_a4_calibrated": a4, "exp_a3_a4_consensus": ac}

    B_mat = np.asarray(shift_vecs, dtype=np.float64)  # (S, N_pix)
    M_mat = np.asarray(shift_masks, dtype=np.float64)  # (S, N_pix)
    n_s = np.sum(M_mat, axis=1, keepdims=True)  # (S, 1)

    def _zncc_matrix(S_mat: np.ndarray) -> np.ndarray:
        sum_a = S_mat @ M_mat.T
        mean_a = sum_a / np.maximum(n_s.T, 1.0)
        var_a = np.maximum((S_mat ** 2) @ M_mat.T - n_s.T * (mean_a ** 2), 1e-12)
        return np.clip((S_mat @ B_mat.T) / np.sqrt(var_a), -1.0, 1.0)

    R_phase = _zncc_matrix(phase_rows)  # (n_surr, S)
    R_flips = _zncc_matrix(flip_rows)   # (3, S)

    # Precompute affine helper structures ONCE so observed & all 79 null surrogates run identical search!
    src_uv = src.uv_coords_um[eval_mask_src]
    uv_rel = src_uv - np.mean(src_uv, axis=0)
    uv_scale = max(float(np.std(uv_rel)), 20.0)
    un = uv_rel / uv_scale
    base_dst_uv = dog_surf["base_dst_uv"]
    gy_px, gx_px = np.gradient(field_dst)
    gx_um = gx_px / step_um
    gy_um = gy_px / step_um
    coord_iu = np.array([c[0] for c in shift_coords], dtype=np.int64)
    coord_iv = np.array([c[1] for c in shift_coords], dtype=np.int64)

    def _null_grid_and_starts(r_vec: np.ndarray) -> Tuple[float, list[Tuple[float, float]]]:
        g_m = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
        g_m[coord_iu, coord_iv] = r_vec
        pk_m = _extract_quad_peak_with_edge_audit(cv, g_m, offsets_1d, step_um, cidx, n_ov_grid)
        rq_m = float(pk_m["r_quad"]) if (not pk_m.get("missing", True)) and np.isfinite(pk_m["r_quad"]) else 0.0
        starts: list[Tuple[float, float]] = [(0.0, 0.0)]
        for _, pu, pv in pk_m.get("peaks", []):
            if math.hypot(pu, pv) > 12.0:
                starts.append((pu, pv))
                break
        return rq_m, starts

    # Run EXACT SAME quadratic refinement & multi-start affine search on observed AND every pure phase surrogate!
    obs_starts: list[Tuple[float, float]] = [(0.0, 0.0)]
    for _, pu, pv in pk_dog.get("peaks", []):
        if math.hypot(pu, pv) > 12.0:
            obs_starts.append((pu, pv))
            break

    aff_obs = _fast_constrained_affine_fit(
        field_src[eval_mask_src],
        un,
        uv_scale,
        base_dst_uv,
        dst,
        field_dst,
        gx_um,
        gy_um,
        valid_dst,
        obs_starts,
        min_joint_pixels=min_j,
        max_iters=int(cfg["exp_a4_affine_max_iters"]),
    )
    r0 = float(pk_dog["r0"])
    r_quad_obs = float(pk_dog["r_quad"])
    rw_obs = float(aff_obs["r_warp"]) if aff_obs.get("valid", False) else 0.0
    r_warp_bic_obs = math.sqrt(max(0.0, rw_obs * rw_obs - 4.0 / max(n_eff, 8.0)))
    t_joint_obs = max(r_quad_obs, r_warp_bic_obs)

    null_r_quad = np.empty(n_surr, dtype=np.float64)
    null_t_joint = np.empty(n_surr, dtype=np.float64)
    for m in range(n_surr):
        rq_m, st_m = _null_grid_and_starts(R_phase[m])
        null_r_quad[m] = rq_m
        aff_m = _fast_constrained_affine_fit(
            phase_rows[m],
            un,
            uv_scale,
            base_dst_uv,
            dst,
            field_dst,
            gx_um,
            gy_um,
            valid_dst,
            st_m,
            min_joint_pixels=min_j,
            max_iters=int(cfg["exp_a4_affine_max_iters"]),
        )
        rw_m = float(aff_m["r_warp"]) if aff_m.get("valid", False) else 0.0
        rw_bic_m = math.sqrt(max(0.0, rw_m * rw_m - 4.0 / max(n_eff, 8.0)))
        null_t_joint[m] = max(rq_m, rw_bic_m)

    flip_r_quads = [_null_grid_and_starts(R_flips[i])[0] for i in range(3)]
    flip_max_rq = float(max(flip_r_quads))

    # Pure empirical p-values from search-matched null (ZERO unadjusted min(p1, p2), ZERO Gaussian tail extrapolation!)
    p_exist_a3 = float((1 + int(np.count_nonzero(null_r_quad >= r_quad_obs))) / (n_surr + 1))
    p_joint_a4 = float((1 + int(np.count_nonzero(null_t_joint >= t_joint_obs))) / (n_surr + 1))

    # Rigid profile-likelihood posterior (A3)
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
    e_post_mean = float(np.sum(post_flat * dist_flat))
    half_bin = 0.55 * step_um
    ci_lo_post = max(0.0, float(dist_flat[order][min(len(order) - 1, int(np.searchsorted(cdf_d, 0.025)))]) - half_bin)
    ci_hi_post = float(dist_flat[order][min(len(order) - 1, int(np.searchsorted(cdf_d, 0.975)))]) + half_bin

    primary_u, primary_v = float(pk_dog["du_int"]), float(pk_dog["dv_int"])
    out_basin = (np.hypot(UU - primary_u, VV - primary_v) > max(SYNTH_TRUTH_TOL_UM, 2.5 * step_um)) & np.isfinite(grid)
    ell_second = float(np.max(ell[out_basin])) if np.any(out_basin) else (ell_max - 10.0)
    sidelobe_dll_a3 = float(ell_max - ell_second) if np.any(out_basin) else 10.0

    if isinstance(pk_dog["H_r"], np.ndarray) and r_quad_obs > 0.05:
        scale_ll = n_eff * max(r_quad_obs, 0.05) / max(1.0 - r_quad_obs * r_quad_obs, 0.05)
        info_m = -scale_ll * pk_dog["H_r"]
        lam_min = float(np.linalg.eigvalsh(0.5 * (info_m + info_m.T))[0])
        crlb_a3 = float(1.0 / math.sqrt(lam_min)) if lam_min > 1e-6 else 999.0
    else:
        crlb_a3 = 999.0

    # --- Repaired exp_a3_calibrated decision rule (NO CONTRADICT_ABSENT, NO point-est contradict when CI straddles!) ---
    peak_cens = bool(pk_dog["peak_censored"])
    if n_eff < float(cfg["min_n_eff"]):
        v3, rsn3 = "ABSTAIN", "ABSTAIN_LOW_EFFECTIVE_DOF"
    elif p_exist_a3 > alpha:
        v3, rsn3 = "ABSTAIN", "ABSTAIN_INSUFFICIENT_EVIDENCE_UNRESOLVED"
    elif sidelobe_dll_a3 < float(cfg["exp_a3_min_sidelobe_ll"]) or crlb_a3 > float(cfg["exp_a3_max_crlb_um"]):
        v3, rsn3 = "ABSTAIN", "ABSTAIN_PERIODIC_OR_APERTURE_AMBIGUITY"
    elif ci_lo_post > SYNTH_TRUTH_TOL_UM and p_in_post < float(cfg["exp_a3_contradict_max_p_in"]):
        v3, rsn3 = "CONTRADICT", "CONTRADICT_DISPLACED_CORRESPONDENCE"
    elif (
        ci_hi_post <= SYNTH_TRUTH_TOL_UM
        and p_in_post >= float(cfg["exp_a3_min_p_in"])
        and math.isfinite(r0)
        and r0 >= B2_MIN_HELDOUT_ZNCC
        and (not peak_cens)
    ):
        v3, rsn3 = "SUPPORT", "SUPPORTED_IN_TOLERANCE"
    elif peak_cens:
        v3, rsn3 = "ABSTAIN", "ABSTAIN_CENSORED_BOUNDARY_PEAK"
    else:
        v3, rsn3 = "ABSTAIN", "ABSTAIN_CI_STRADDLES_OR_LOW_PROPOSAL_CORR"

    a3_score = float(
        (1.0 - p_exist_a3)
        * p_in_post
        * (1.0 - math.exp(-max(0.0, sidelobe_dll_a3) / 2.0))
        * (1.0 if crlb_a3 <= float(cfg["exp_a3_max_crlb_um"]) else 0.35)
        * (1.0 if n_eff >= float(cfg["min_n_eff"]) else 0.2)
    )

    exp_a3 = {
        "method": "exp_a3_calibrated",
        "verdict": v3,
        "reason": rsn3,
        "calibrated_score": round(float(np.clip(a3_score, 0.0, 1.0)), 6),
        "error_estimate_um": round(e_post_mean, 4),
        "error_ci_low_um": round(ci_lo_post, 4),
        "error_ci_high_um": round(ci_hi_post, 4),
        "corr_at_proposal": round(r0, 6) if math.isfinite(r0) else None,
        "corr_peak": round(r_quad_obs, 6),
        "peak_shift_um": round(float(pk_dog["shift_quad"]), 4),
        "n_valid_overlap": n_ov0,
        "n_eff": round(n_eff, 4),
        "ncp_diagnostic": round(ncp_diag, 4),
        "p_null_exist": round(p_exist_a3, 6),
        "flip_max_r_quad_diag": round(flip_max_rq, 6),
        "posterior_p_in": round(p_in_post, 6),
        "sidelobe_delta_ll": round(sidelobe_dll_a3, 4),
        "crlb_max_um": round(crlb_a3, 4),
        "peak_censored": peak_cens,
        "rho_signed_op_exact": float(rho_signed_op),
        "shared_operator_voxels": int(shared_voxels),
    }

    # --- Repaired exp_a4_calibrated decision rule (Bartlett+Student-t CI, unified null, no absent/straddle faults) ---
    if not aff_obs.get("valid", False):
        exp_a4 = _abstain("exp_a4_calibrated", "ABSTAIN_AFFINE_FIT_INVALID", n_ov0=n_ov0)
    else:
        ci_pack = _compute_calibrated_affine_ci(
            aff_obs,
            eval_mask_src,
            un,
            n_eff,
            step_um,
            ci_post_lo=ci_lo_post,
            ci_post_hi=ci_hi_post,
            ell_max=ell_max,
            r_warp_bic=r_warp_bic_obs,
        )
        e4 = float(ci_pack["e_med_um"])
        lo4 = float(ci_pack["ci_lo_um"])
        hi4 = float(ci_pack["ci_hi_um"])
        crlb4 = float(ci_pack["crlb_max_um"])
        ell_best = max(ell_max, float(ci_pack["ell_warp"]))
        sidelobe_dll_a4 = float(ell_best - ell_second) if np.any(out_basin) else 10.0
        ambig4 = (sidelobe_dll_a4 < float(cfg["exp_a4_min_sidelobe_ll"])) or (crlb4 > float(cfg["exp_a4_max_crlb_um"]))
        if aff_obs["lin_frob"] < 0.04 and p_in_post < float(cfg["exp_a4_min_p_in_rigid"]) and e4 <= SYNTH_TRUTH_TOL_UM:
            ambig4 = True

        if n_eff < float(cfg["min_n_eff"]):
            v4, rsn4 = "ABSTAIN", "ABSTAIN_LOW_EFFECTIVE_DOF"
        elif p_joint_a4 > alpha or max(rw_obs, r_quad_obs) < float(cfg["exp_a4_min_r_warp"]):
            v4, rsn4 = "ABSTAIN", "ABSTAIN_INSUFFICIENT_EVIDENCE_UNRESOLVED"
        elif ambig4:
            v4, rsn4 = "ABSTAIN", "ABSTAIN_PERIODIC_OR_APERTURE_AMBIGUITY"
        elif lo4 > SYNTH_TRUTH_TOL_UM:
            v4, rsn4 = "CONTRADICT", "CONTRADICT_DISPLACED_CORRESPONDENCE"
        elif hi4 <= SYNTH_TRUTH_TOL_UM and (not peak_cens):
            v4, rsn4 = "SUPPORT", "SUPPORTED_IN_TOLERANCE"
        elif peak_cens:
            v4, rsn4 = "ABSTAIN", "ABSTAIN_CENSORED_BOUNDARY_PEAK"
        else:
            v4, rsn4 = "ABSTAIN", "ABSTAIN_CI_STRADDLES_TOLERANCE"

        z_m4 = (SYNTH_TRUTH_TOL_UM - e4) / max(0.5 * (hi4 - lo4) / 1.96, 3.0)
        p_in_j = float(stats.norm.cdf(z_m4))
        if aff_obs["lin_frob"] < 0.04:
            p_in_j = min(p_in_j, 0.5 * (p_in_j + p_in_post))
        a4_score = float(
            (1.0 - p_joint_a4)
            * p_in_j
            * (1.0 - math.exp(-max(0.0, sidelobe_dll_a4) / 1.8))
            * (1.0 if crlb4 <= float(cfg["exp_a4_max_crlb_um"]) else 0.3)
            * (1.0 if n_eff >= float(cfg["min_n_eff"]) else 0.2)
        )
        exp_a4 = {
            "method": "exp_a4_calibrated",
            "verdict": v4,
            "reason": rsn4,
            "calibrated_score": round(float(np.clip(a4_score, 0.0, 1.0)), 6),
            "error_estimate_um": round(e4, 4),
            "error_ci_low_um": round(lo4, 4),
            "error_ci_high_um": round(hi4, 4),
            "corr_at_proposal": round(r0, 6) if math.isfinite(r0) else None,
            "corr_peak": round(rw_obs, 6),
            "peak_shift_um": round(e4, 4),
            "n_valid_overlap": n_ov0,
            "n_eff": round(n_eff, 4),
            "ncp_diagnostic": round(ncp_diag, 4),
            "p_null_exist": round(p_joint_a4, 6),
            "flip_max_r_quad_diag": round(flip_max_rq, 6),
            "posterior_p_in": round(p_in_post, 6),
            "sidelobe_delta_ll": round(sidelobe_dll_a4, 4),
            "crlb_max_um": round(crlb4, 4),
            "peak_censored": peak_cens,
            "rho_signed_op_exact": float(rho_signed_op),
            "shared_operator_voxels": int(shared_voxels),
        }

    # --- Prospective consensus arm: SUPPORT iff BOTH exp_a3 and exp_a4 SUPPORT ---
    if exp_a3["verdict"] == "SUPPORT" and exp_a4["verdict"] == "SUPPORT":
        vc, rsnc = "SUPPORT", "CONSENSUS_A3_AND_A4_SUPPORT"
    elif (exp_a3["verdict"] == "CONTRADICT" or exp_a4["verdict"] == "CONTRADICT") and (
        exp_a3["verdict"] != "SUPPORT" and exp_a4["verdict"] != "SUPPORT"
    ):
        vc, rsnc = "CONTRADICT", "CONSENSUS_DISPLACED_NO_CONFLICT"
    else:
        vc, rsnc = "ABSTAIN", f"CONSENSUS_ABSTAIN_A3_{exp_a3['verdict']}_A4_{exp_a4['verdict']}"

    exp_cons = {
        "method": "exp_a3_a4_consensus",
        "verdict": vc,
        "reason": rsnc,
        "calibrated_score": round(0.5 * (exp_a3["calibrated_score"] + exp_a4["calibrated_score"]), 6),
        "error_estimate_um": exp_a4["error_estimate_um"],
        "error_ci_low_um": exp_a4["error_ci_low_um"],
        "error_ci_high_um": exp_a4["error_ci_high_um"],
        "corr_at_proposal": exp_a3["corr_at_proposal"],
        "corr_peak": exp_a4["corr_peak"],
        "peak_shift_um": exp_a4["peak_shift_um"],
        "n_valid_overlap": n_ov0,
        "n_eff": exp_a3["n_eff"],
        "ncp_diagnostic": exp_a3["ncp_diagnostic"],
        "p_null_exist": max(
            float(exp_a3["p_null_exist"] or 1.0),
            float(exp_a4["p_null_exist"] or 1.0),
        ),
        "flip_max_r_quad_diag": exp_a3["flip_max_r_quad_diag"],
        "posterior_p_in": exp_a3["posterior_p_in"],
        "sidelobe_delta_ll": exp_a4["sidelobe_delta_ll"],
        "crlb_max_um": exp_a4["crlb_max_um"],
        "peak_censored": peak_cens,
        "rho_signed_op_exact": float(rho_signed_op),
        "shared_operator_voxels": int(shared_voxels),
    }
    return {"exp_a3_calibrated": exp_a3, "exp_a4_calibrated": exp_a4, "exp_a3_a4_consensus": exp_cons}


def _pack_exp_quad_arm(
    method_name: str,
    surf_data: Mapping[str, Any],
    pk: Mapping[str, Any],
    *,
    rho_signed_op: float,
    shared_voxels: int,
) -> dict[str, Any]:
    """Pack repaired `exp_raw_quad_pcentered` or `exp_c3b_buffered_quad_pcentered` (enforces r0>=0.15 & n>=64)."""
    min_j = int(FROZEN_ROUND10_5_COMPARISON_CONFIG["min_joint_pixels"])
    if (not surf_data.get("valid", False)) or pk.get("missing", True) or int(surf_data.get("n_ov0", 0)) < min_j:
        return {
            "method": method_name,
            "verdict": "ABSTAIN",
            "reason": "ABSTAIN_INSUFFICIENT_SUPPORT_LT64",
            "calibrated_score": 0.0,
            "error_estimate_um": None,
            "error_ci_low_um": None,
            "error_ci_high_um": None,
            "corr_at_proposal": None,
            "corr_peak": None,
            "peak_shift_um": None,
            "n_valid_overlap": int(surf_data.get("n_ov0", 0)),
            "peak_censored": False,
            "rho_signed_op_exact": float(rho_signed_op),
            "shared_operator_voxels": int(shared_voxels),
        }
    r0 = float(pk["r0"])
    r_pk = float(pk["r_quad"])
    sh_pk = float(pk["shift_quad"])
    cens = bool(pk["peak_censored"])
    if (not math.isfinite(r0)) or r0 < B2_MIN_HELDOUT_ZNCC:
        v, rsn = "ABSTAIN", ("WEAK_PROPOSAL_CORR_CENSORED_EDGE" if cens else "WEAK_PROPOSAL_CORR_LT_0P15")
    elif sh_pk > SYNTH_TRUTH_TOL_UM:
        v, rsn = "CONTRADICT", ("CONTRADICT_DISPLACED_CENSORED_EDGE" if cens else "CONTRADICT_DISPLACED_GT_25UM")
    elif cens:
        v, rsn = "ABSTAIN", "ABSTAIN_CENSORED_BOUNDARY_PEAK"
    else:
        v, rsn = "SUPPORT", "SUPPORTED_IN_TOLERANCE"
    sc = float(
        np.clip(r0 if math.isfinite(r0) else 0.0, 0.0, 1.0)
        * math.exp(-max(0.0, sh_pk - 0.5 * SYNTH_TRUTH_TOL_UM) / SYNTH_TRUTH_TOL_UM)
    )
    if sh_pk > SYNTH_TRUTH_TOL_UM or (not math.isfinite(r0)) or r0 < B2_MIN_HELDOUT_ZNCC:
        sc *= 0.25
    return {
        "method": method_name,
        "verdict": v,
        "reason": rsn,
        "calibrated_score": round(sc, 6),
        "error_estimate_um": round(sh_pk, 4),
        "error_ci_low_um": None,
        "error_ci_high_um": None,
        "corr_at_proposal": round(r0, 6) if math.isfinite(r0) else None,
        "corr_peak": round(r_pk, 6),
        "peak_shift_um": round(sh_pk, 4),
        "n_valid_overlap": int(surf_data["n_ov0"]),
        "peak_censored": cens,
        "rho_signed_op_exact": float(rho_signed_op),
        "shared_operator_voxels": int(shared_voxels),
    }


def _weaver_check_to_tristate(method: str, chk: Mapping[str, Any], rho_signed_op: float, shared_voxels: int) -> dict[str, Any]:
    oc = str(chk["outcome"])
    tz = chk.get("target_zncc_at_proposal")
    sh = chk.get("local_vs_proposal_offset_um")
    if oc == "agreement":
        v = "SUPPORT"
    elif oc == "contradiction":
        v = "CONTRADICT"
    else:
        v = "ABSTAIN"
    sc = 0.0
    if tz is not None and sh is not None:
        sc = float(np.clip(float(tz), 0.0, 1.0) * math.exp(-max(0.0, float(sh) - 0.5 * SYNTH_TRUTH_TOL_UM) / SYNTH_TRUTH_TOL_UM))
        if float(sh) > SYNTH_TRUTH_TOL_UM or float(tz) < B2_MIN_HELDOUT_ZNCC:
            sc *= 0.25
    return {
        "method": method,
        "verdict": v,
        "reason": str(chk.get("detailed_outcome", chk["reason"])),
        "legacy_outcome": oc,
        "calibrated_score": round(sc, 6),
        "error_estimate_um": sh,
        "error_ci_low_um": None,
        "error_ci_high_um": None,
        "corr_at_proposal": tz,
        "corr_peak": chk.get("local_peak_zncc"),
        "peak_shift_um": sh,
        "n_valid_overlap": int(chk.get("target_joint_px_at_proposal", 0)),
        "peak_censored": bool(chk.get("peak_censored", False)),
        "search_contains_proposal": bool(chk.get("search_contains_proposal", False)),
        "search_contains_full_tolerance_neighborhood": bool(chk.get("search_contains_full_tolerance_neighborhood", False)),
        "rho_signed_op_exact": float(rho_signed_op),
        "shared_operator_voxels": int(shared_voxels),
    }


def _cosci_dec_to_dict(method_alias: str, dec: Any, rho_signed_op: float, shared_voxels: int) -> dict[str, Any]:
    def _clean(val: Any) -> Optional[float]:
        if val is None:
            return None
        fv = float(val)
        return round(fv, 6) if math.isfinite(fv) else None

    return {
        "method": method_alias,
        "verdict": str(dec.verdict),
        "reason": str(dec.reason),
        "calibrated_score": round(float(dec.calibrated_score), 6),
        "error_estimate_um": _clean(dec.error_estimate_um),
        "error_ci_low_um": _clean(dec.error_ci_low_um),
        "error_ci_high_um": _clean(dec.error_ci_high_um),
        "corr_at_proposal": _clean(dec.corr_at_proposal),
        "corr_peak": _clean(dec.corr_peak),
        "peak_shift_um": _clean(dec.peak_shift_um),
        "n_valid_overlap": int(dec.n_valid_overlap),
        "n_eff": _clean(dec.n_eff),
        "r_ceiling": _clean(dec.r_ceiling),
        "p_null_exist": _clean(dec.p_null_exist),
        "posterior_p_in": _clean(dec.posterior_p_in),
        "sidelobe_delta_ll": _clean(dec.sidelobe_delta_ll),
        "crlb_max_um": _clean(dec.crlb_max_um),
        "v421_unsigned_agg_cosine": _clean(dec.shared_voxel_overlap_rho),
        "rho_signed_op_exact": float(rho_signed_op),
        "shared_operator_voxels": int(shared_voxels),
    }


def evaluate_all_arms_on_sampled_surfaces(
    surface_src: Any,
    surface_dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    weaver_raw_pair: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Sequence[float], float]] = None,
    cosci_case_for_ref: Optional[Any] = None,
    include_ref_arms: bool = True,
    return_dir: Path = COSCI_10_3_RETURN_DIR,
) -> dict[str, Any]:
    """Evaluate all 11 frozen reference (`ref_*`) and repaired experimental (`exp_*`) arms on one frozen proposal."""
    cv = load_coscientist_verifier_readonly(return_dir)
    cfg_ref = cv.FrozenVerifierConfig()

    # 1. Exact buffered DoG proposal-centered harmonized surface (`min_joint=64`, `w>=0.50/0.35`)
    fmask_s = surface_src.valid_mask if src_buffered_mask is None else (np.asarray(src_buffered_mask, dtype=bool) & surface_src.valid_mask)
    fmask_d = surface_dst.valid_mask if dst_buffered_mask is None else (np.asarray(dst_buffered_mask, dtype=bool) & surface_dst.valid_mask)

    dog_surf = _evaluate_buffered_zncc_surface_harmonized(
        cv, surface_src, surface_dst, target_mask, proposal,
        use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
        src_filter_mask=fmask_s, dst_filter_mask=fmask_d,
    )

    # 2. Exact end-to-end signed linear-operator shared-noise correlation at proposal
    if dog_surf.get("valid", False) and int(dog_surf["n_ov0"]) >= 2:
        ov0 = dog_surf["ov_at_0_2d"]
        au0, av0 = np.where(ov0)
        q_uv0 = proposal.predict_partner_uv(surface_src.uv_coords_um[au0, av0])
        qr0, qc0 = surface_dst.uv_to_rc(q_uv0)
        rho_dog_pack = compute_exact_signed_operator_noise_rho(
            surface_src.footprint.voxel_ids,
            surface_src.footprint.weights,
            fmask_s,
            surface_dst.footprint.voxel_ids,
            surface_dst.footprint.weights,
            fmask_d,
            (au0, av0),
            (qr0, qc0),
            float(surface_src.sample_pitch_um),
            float(surface_dst.sample_pitch_um),
            use_dog=True,
        )
    else:
        rho_dog_pack = {"rho_signed_op_exact": 0.0, "n_joint_centers": 0, "n_shared_operator_voxels": 0}
    rho_exact = float(rho_dog_pack["rho_signed_op_exact"])
    sh_op_vox = int(rho_dog_pack["n_shared_operator_voxels"])

    # Fast exact experimental-only DoG path (bit-for-bit identical on exp_c3b/exp_a3/exp_a4/exp_consensus & rho_exact)
    pk_dog_h = (
        _extract_quad_peak_with_edge_audit(
            cv, dog_surf["zncc_grid"], dog_surf["offsets_1d"], dog_surf["step_um"], dog_surf["center_idx"], dog_surf["n_ov_grid"]
        )
        if dog_surf.get("valid", False)
        else {"missing": True}
    )
    exp_c3b = _pack_exp_quad_arm("exp_c3b_buffered_quad_pcentered", dog_surf, pk_dog_h, rho_signed_op=rho_exact, shared_voxels=sh_op_vox)
    exp_a3_a4 = _evaluate_exp_a3_a4_with_matched_null_search(
        cv, surface_src, surface_dst, dog_surf, pk_dog_h,
        surrogate_seed=int(surrogate_seed) + 100000,
        rho_signed_op=rho_exact,
        shared_voxels=sh_op_vox,
    )
    if not include_ref_arms:
        return {
            "arms": {
                "exp_c3b_buffered_quad_pcentered": exp_c3b,
                "exp_a3_calibrated": exp_a3_a4["exp_a3_calibrated"],
                "exp_a4_calibrated": exp_a3_a4["exp_a4_calibrated"],
                "exp_a3_a4_consensus": exp_a3_a4["exp_a3_a4_consensus"],
            },
            "rho_signed_op_exact": rho_exact,
            "v421_unsigned_agg_cosine": None,
            "shared_operator_voxels": sh_op_vox,
            "buffered_postfilter_px": int(dog_surf.get("n_postfilter_src", 0)),
            "buffered_joint_px_at_proposal": int(dog_surf.get("n_ov0", 0)),
        }

    raw_surf = _evaluate_buffered_zncc_surface_harmonized(
        cv, surface_src, surface_dst, target_mask, proposal,
        use_dog=False, search_radius_um=65.0, min_joint_pixels=64,
        src_filter_mask=fmask_s, dst_filter_mask=fmask_d,
    )

    # 3. Unmodified Co-Scientist Reference Arms (`ref_cosci_c3b_quad_dog`, `ref_cosci_a3_ambiguity`, `ref_cosci_a4_joint_affine`)
    if cosci_case_for_ref is not None:
        ref_case = cosci_case_for_ref
    else:
        s_dst_ref = dataclasses.replace(
            surface_dst,
            footprint=_top8_renormalized_footprint(
                cv, surface_dst.footprint.voxel_ids, surface_dst.footprint.weights, surface_dst.footprint.volume_shape
            ),
        )
        ref_case = cv.SyntheticCase(
            case_id="adapted_case",
            source_group="ADAPTED",
            pair_id="ADAPTED",
            split="test",
            texture_family="adapted",
            scenario="adapted",
            direction=proposal.direction,
            pitch_um=float(surface_src.pitch_um),
            delta_z_voxels=0.0,
            target_shape="custom",
            target_radius_um=0.0,
            surface_src=surface_src,
            surface_dst=s_dst_ref,
            target_mask=np.asarray(target_mask, dtype=bool),
            proposal=proposal,
            truth=cv.TruthSummary("NO_CORRESPONDENCE", np.nan, np.nan, int(np.count_nonzero(target_mask)), 0, 0, 0.0, 0.0, 0.0, 0.0, np.nan, 1.0),
            v_target_ids=np.empty(0, dtype=np.int64),
            v_fit_target_intersection=0,
            shared_voxel_count_at_proposal=0,
            shared_voxel_rho_at_proposal=0.0,
            reserved_ring_zncc=np.nan,
            reserved_ring_shift_um=np.nan,
        )
    decs_ref = cv.run_all_methods_on_case(ref_case, cfg_ref, n_surrogates=64, surrogate_seed=int(surrogate_seed))

    # 4. Weaver Reference Arms (`ref_weaver_strict_dog_sub`, `ref_weaver_buffered_dog_sub`, `ref_weaver_raw_at_dog_sub`)
    if weaver_raw_pair is not None:
        ct_a, res_a_m, ct_ba, mba_m, s_ab_px, pitch_w = weaver_raw_pair
        # Strict target-only DoG (r_a=0 on target_mask)
        da_st, ma_st = compute_mask_normalized_dog_2d(ct_a, res_a_m & target_mask, pitch_w)
        db_buf, mb_buf = compute_mask_normalized_dog_2d(ct_ba, mba_m, pitch_w)
        da_buf, ma_buf = compute_mask_normalized_dog_2d(ct_a, res_a_m, pitch_w)
        chk_st = evaluate_target_local_consistency_check_v3(da_st, ma_st, db_buf, mb_buf, target_mask, s_ab_px, pitch_w, refine_subpixel=True, center_on_proposal=False)
        chk_buf = evaluate_target_local_consistency_check_v3(da_buf, ma_buf, db_buf, mb_buf, target_mask, s_ab_px, pitch_w, refine_subpixel=True, center_on_proposal=False)
        chk_raw = evaluate_target_local_consistency_check_v3(ct_a, res_a_m, ct_ba, mba_m, target_mask, s_ab_px, pitch_w, refine_subpixel=True, center_on_proposal=False)
        arm_w_st = _weaver_check_to_tristate("ref_weaver_strict_dog_sub", chk_st, rho_exact, sh_op_vox)
        arm_w_buf = _weaver_check_to_tristate("ref_weaver_buffered_dog_sub", chk_buf, rho_exact, sh_op_vox)
        arm_w_raw = _weaver_check_to_tristate("ref_weaver_raw_at_dog_sub", chk_raw, rho_exact, sh_op_vox)
    else:
        # On 3D SyntheticCases with affine proposals, evaluate Weaver strict/buffered/raw on the exact proposal-centered grid
        strict_surf = _evaluate_buffered_zncc_surface_harmonized(
            cv, surface_src, surface_dst, target_mask, proposal,
            use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
            src_filter_mask=np.asarray(target_mask, dtype=bool) & surface_src.valid_mask,
            dst_filter_mask=fmask_d,
        )
        pk_st = _extract_quad_peak_with_edge_audit(
            cv, strict_surf["zncc_grid"], strict_surf["offsets_1d"], strict_surf["step_um"], strict_surf["center_idx"], strict_surf["n_ov_grid"]
        ) if strict_surf.get("valid", False) else {"missing": True}
        pk_buf = _extract_quad_peak_with_edge_audit(
            cv, dog_surf["zncc_grid"], dog_surf["offsets_1d"], dog_surf["step_um"], dog_surf["center_idx"], dog_surf["n_ov_grid"]
        ) if dog_surf.get("valid", False) else {"missing": True}
        pk_raw = _extract_quad_peak_with_edge_audit(
            cv, raw_surf["zncc_grid"], raw_surf["offsets_1d"], raw_surf["step_um"], raw_surf["center_idx"], raw_surf["n_ov_grid"]
        ) if raw_surf.get("valid", False) else {"missing": True}
        arm_w_st = _pack_exp_quad_arm("ref_weaver_strict_dog_sub", strict_surf, pk_st, rho_signed_op=rho_exact, shared_voxels=sh_op_vox)
        arm_w_buf = _pack_exp_quad_arm("ref_weaver_buffered_dog_sub", dog_surf, pk_buf, rho_signed_op=rho_exact, shared_voxels=sh_op_vox)
        arm_w_raw = _pack_exp_quad_arm("ref_weaver_raw_at_dog_sub", raw_surf, pk_raw, rho_signed_op=rho_exact, shared_voxels=sh_op_vox)

    # 5. Repaired Experimental Raw Arm (exp_c3b & exp_a3_a4 already computed identically above)
    pk_raw_h = (
        _extract_quad_peak_with_edge_audit(
            cv, raw_surf["zncc_grid"], raw_surf["offsets_1d"], raw_surf["step_um"], raw_surf["center_idx"], raw_surf["n_ov_grid"]
        )
        if raw_surf.get("valid", False)
        else {"missing": True}
    )
    exp_raw = _pack_exp_quad_arm("exp_raw_quad_pcentered", raw_surf, pk_raw_h, rho_signed_op=rho_exact, shared_voxels=sh_op_vox)

    arms = {
        "ref_weaver_strict_dog_sub": arm_w_st,
        "ref_weaver_buffered_dog_sub": arm_w_buf,
        "ref_weaver_raw_at_dog_sub": arm_w_raw,
        "ref_cosci_c3b_quad_dog": _cosci_dec_to_dict("ref_cosci_c3b_quad_dog", decs_ref["ctrl_quad_peak_dog"], rho_exact, sh_op_vox),
        "ref_cosci_a3_ambiguity": _cosci_dec_to_dict("ref_cosci_a3_ambiguity", decs_ref["alt3_ambiguity_absent"], rho_exact, sh_op_vox),
        "ref_cosci_a4_joint_affine": _cosci_dec_to_dict("ref_cosci_a4_joint_affine", decs_ref["alt4_joint_calibrated"], rho_exact, sh_op_vox),
        "exp_raw_quad_pcentered": exp_raw,
        "exp_c3b_buffered_quad_pcentered": exp_c3b,
        "exp_a3_calibrated": exp_a3_a4["exp_a3_calibrated"],
        "exp_a4_calibrated": exp_a3_a4["exp_a4_calibrated"],
        "exp_a3_a4_consensus": exp_a3_a4["exp_a3_a4_consensus"],
    }
    return {
        "arms": arms,
        "rho_signed_op_exact": rho_exact,
        "v421_unsigned_agg_cosine": arms["ref_cosci_a4_joint_affine"].get("v421_unsigned_agg_cosine"),
        "shared_operator_voxels": sh_op_vox,
        "buffered_postfilter_px": int(dog_surf.get("n_postfilter_src", 0)),
        "buffered_joint_px_at_proposal": int(dog_surf.get("n_ov0", 0)),
    }


def run_borrowed_context_draw_ledger_and_disagreements(
    *,
    seed: int = 42104,
    canvas_size: int = 224,
    draws_per_cell: int = 16,
) -> dict[str, Any]:
    """Fix M1166/M1188: save draw-level Seed-42104 outcomes across Weaver + Co-Scientist arms & disagreement tables."""
    w = int(canvas_size)
    ctr = w // 2
    ones = np.ones((w, w), dtype=bool)
    flank_s = (4.25, -3.50)
    rng = np.random.default_rng(seed)

    draws_ledger: list[dict[str, Any]] = []
    draw_global_idx = 0
    for p_cur in (8.640, 9.362):
        r_dog = int(DOG_TRUNCATE * (DOG_SIGMA_COARSE_UM / p_cur) + 0.5)
        rad_d = compute_exact_finite_reserve_radii_px(p_cur, use_dog_context=True)
        for side in (14, 24):
            ckey = f"p{str(p_cur).replace('.', 'p')}_s{side}"
            half = side // 2
            u0, u1 = ctr - half, ctr + half
            cm = np.zeros((w, w), dtype=bool)
            cm[u0:u1, u0:u1] = True
            du0, du1 = int(math.floor(u0 + flank_s[0])) - 1, int(math.ceil(u1 + flank_s[0])) + 1
            dv0, dv1 = int(math.floor(u0 + flank_s[1])) - 1, int(math.ceil(u1 + flank_s[1])) + 1
            dest_tight = np.zeros((w, w), dtype=bool)
            dest_tight[du0:du1, dv0:dv1] = True
            dest_wide = np.zeros((w, w), dtype=bool)
            dest_wide[max(0, du0 - r_dog) : min(w, du1 + r_dog), max(0, dv0 - r_dog) : min(w, dv1 + r_dog)] = True

            sa_tmpl, sb_tmpl, pab_tmpl, pba_tmpl, vshp_tmpl = _wrap_2d_pair_as_planar_surfaces(
                np.zeros((w, w)), ones, np.zeros((w, w)), ones, p_cur
            )
            dom_fc_tmpl = build_locality_domain_with_availability_audit_v2(
                sa_tmpl, sb_tmpl, pab_tmpl, pba_tmpl, cm, vshp_tmpl,
                r_a_px=rad_d["full_context_r_a_px"],
                r_b_on_a_px=rad_d["full_context_r_b_on_a_px"],
            )
            dom_sd_tmpl = build_locality_domain_with_availability_audit_v2(
                sa_tmpl, sb_tmpl, pab_tmpl, pba_tmpl, cm, vshp_tmpl,
                r_a_px=rad_d["strict_r_a_px"],
                r_b_on_a_px=rad_d["strict_r_b_on_a_px"],
            )
            disjoint_tight = (not np.any(dest_tight & dom_fc_tmpl["mba_fit"])) and (not np.any(dest_tight & dom_sd_tmpl["mba_fit"]))
            disjoint_wide = (not np.any(dest_wide & dom_fc_tmpl["mba_fit"])) and (not np.any(dest_wide & dom_sd_tmpl["mba_fit"]))

            for d_rep in range(draws_per_cell):
                base = _make_textured_sheet(rng, w, w, p_cur)
                unrel = _make_textured_sheet(rng, w, w, p_cur)
                na = rng.normal(0.0, 2.0, (w, w))
                nb = rng.normal(0.0, 2.0, (w, w))
                ia = base + na
                flank = _shift_image(base, flank_s[0], flank_s[1])
                ib_true = flank + nb
                res_true = _run_2d_pair_three_paths(ia, ones, ib_true, ones, cm, p_cur, run_full_patch=False)
                da_fc_a, ma_fc_a = compute_mask_normalized_dog_2d(ia, dom_fc_tmpl["res_a"], p_cur)
                da_sd_a, ma_sd_a = compute_mask_normalized_dog_2d(ia, dom_sd_tmpl["res_a"], p_cur)
                conds = (
                    ("paired_true_match", ib_true, True),
                    ("unrelated_target_matching_context", np.where(dest_tight, unrel, flank) + nb, disjoint_tight),
                    ("unrelated_target_and_unrelated_context", np.where(dest_wide, unrel, flank) + nb, disjoint_wide),
                )
                row_draw: dict[str, Any] = {
                    "draw_id": f"{ckey}_d{d_rep:02d}",
                    "cell": ckey,
                    "pitch_um": p_cur,
                    "target_side_px": side,
                    "draw_rep": d_rep,
                    "conditions": {},
                }
                for cond_name, ib_c, can_reuse_fit in conds:
                    if cond_name == "paired_true_match":
                        fc_dog = res_true["full_context_buffered_flank"]["MaskNorm_DoG"]
                        fc_raw = res_true["full_context_buffered_flank"]["Raw_CT_at_same_DoG_proposal"]
                        st_dog = res_true["strict_target_only_flank"]["MaskNorm_DoG"]
                        s_ab = fc_dog["frozen_shift_ab_uv_px"]
                        arm_verdicts: dict[str, Any] = {
                            "strict_dog_sub_outcome": st_dog["sub_local"]["outcome"],
                            "buffered_dog_sub_outcome": fc_dog["sub_local"]["outcome"],
                            "buffered_raw_at_dog_sub_outcome": fc_raw["sub_local"]["outcome"],
                            "buffered_dog_zncc": fc_dog["target_zncc_min64"],
                            "buffered_raw_zncc": fc_raw["target_zncc_min64"],
                            "proposal_shift_uv_px": s_ab,
                        }
                    elif can_reuse_fit:
                        s_ab = res_true["full_context_buffered_flank"]["MaskNorm_DoG"]["frozen_shift_ab_uv_px"]
                        s_sd = res_true["strict_target_only_flank"]["MaskNorm_DoG"]["frozen_shift_ab_uv_px"]
                        db_fc, mb_fc = compute_mask_normalized_dog_2d(ib_c, dom_fc_tmpl["mba_res"], p_cur)
                        db_sd, mb_sd = compute_mask_normalized_dog_2d(ib_c, dom_sd_tmpl["mba_res"], p_cur)
                        chk_fc = evaluate_target_local_consistency_check_v2(da_fc_a, ma_fc_a, db_fc, mb_fc, cm, s_ab, p_cur, refine_subpixel=True)
                        chk_rd = evaluate_target_local_consistency_check_v2(ia, dom_fc_tmpl["res_a"], ib_c, dom_fc_tmpl["mba_res"], cm, s_ab, p_cur, refine_subpixel=True)
                        chk_sd = evaluate_target_local_consistency_check_v2(da_sd_a, ma_sd_a, db_sd, mb_sd, cm, s_sd, p_cur, refine_subpixel=True)
                        arm_verdicts = {
                            "strict_dog_sub_outcome": chk_sd["outcome"],
                            "buffered_dog_sub_outcome": chk_fc["outcome"],
                            "buffered_raw_at_dog_sub_outcome": chk_rd["outcome"],
                            "buffered_dog_zncc": chk_fc["target_zncc_at_proposal"],
                            "buffered_raw_zncc": chk_rd["target_zncc_at_proposal"],
                            "proposal_shift_uv_px": s_ab,
                        }
                    else:
                        res3 = _run_2d_pair_three_paths(ia, ones, ib_c, ones, cm, p_cur, run_full_patch=False)
                        fc_dog = res3["full_context_buffered_flank"]["MaskNorm_DoG"]
                        fc_raw = res3["full_context_buffered_flank"]["Raw_CT_at_same_DoG_proposal"]
                        st_dog = res3["strict_target_only_flank"]["MaskNorm_DoG"]
                        s_ab = fc_dog["frozen_shift_ab_uv_px"]
                        arm_verdicts = {
                            "strict_dog_sub_outcome": st_dog["sub_local"]["outcome"],
                            "buffered_dog_sub_outcome": fc_dog["sub_local"]["outcome"],
                            "buffered_raw_at_dog_sub_outcome": fc_raw["sub_local"]["outcome"],
                            "buffered_dog_zncc": fc_dog["target_zncc_min64"],
                            "buffered_raw_zncc": fc_raw["target_zncc_min64"],
                            "proposal_shift_uv_px": s_ab,
                        }
                    if s_ab is not None:
                        sa, sb, p_ab, _, vshp = _wrap_2d_pair_as_planar_surfaces(ia, ones, ib_c, ones, p_cur)
                        ad = adapt_weaver_pair_to_verifier_inputs(
                            sa, sb, p_ab, ia, dom_fc_tmpl["res_a"], ib_c, dom_fc_tmpl["mba_res"], cm, s_ab, vshp
                        )
                        ev = evaluate_all_arms_on_sampled_surfaces(
                            ad["surface_src"], ad["surface_dst"], cm, ad["proposal"],
                            surrogate_seed=421040 + draw_global_idx,
                            src_buffered_mask=dom_fc_tmpl["res_a"],
                            dst_buffered_mask=dom_fc_tmpl["mba_res"],
                            weaver_raw_pair=(ia, dom_fc_tmpl["res_a"], ib_c, dom_fc_tmpl["mba_res"], s_ab, p_cur),
                        )
                        for m_k in METHOD_ARMS_ORDER:
                            arm_verdicts[m_k] = {
                                "verdict": ev["arms"][m_k]["verdict"],
                                "reason": ev["arms"][m_k]["reason"],
                                "corr_at_proposal": ev["arms"][m_k]["corr_at_proposal"],
                            }
                    row_draw["conditions"][cond_name] = arm_verdicts
                    draw_global_idx += 1
                draws_ledger.append(row_draw)

    # Disagreement tables (matching_context vs unrelated_context per method, plus Buffered_DoG vs Raw@DoG vs exp_a3/a4)
    summary_counts: dict[str, Any] = {}
    ctx_disagreements: dict[str, Any] = {}
    for m_k in METHOD_ARMS_ORDER:
        summary_counts[m_k] = {
            c: dict(Counter(d["conditions"][c][m_k]["verdict"] for d in draws_ledger if m_k in d["conditions"][c]))
            for c in ("paired_true_match", "unrelated_target_matching_context", "unrelated_target_and_unrelated_context")
        }
        pair_tab = Counter(
            (
                d["conditions"]["unrelated_target_matching_context"][m_k]["verdict"] == "SUPPORT",
                d["conditions"]["unrelated_target_and_unrelated_context"][m_k]["verdict"] == "SUPPORT",
            )
            for d in draws_ledger
            if m_k in d["conditions"]["unrelated_target_matching_context"]
        )
        ctx_disagreements[m_k] = {
            "both_support": int(pair_tab.get((True, True), 0)),
            "matching_ctx_only_support": int(pair_tab.get((True, False), 0)),
            "unrelated_ctx_only_support": int(pair_tab.get((False, True), 0)),
            "neither_support": int(pair_tab.get((False, False), 0)),
            "matching_ctx_support_draw_ids": [
                d["draw_id"]
                for d in draws_ledger
                if d["conditions"]["unrelated_target_matching_context"].get(m_k, {}).get("verdict") == "SUPPORT"
            ],
            "unrelated_ctx_support_draw_ids": [
                d["draw_id"]
                for d in draws_ledger
                if d["conditions"]["unrelated_target_and_unrelated_context"].get(m_k, {}).get("verdict") == "SUPPORT"
            ],
        }

    # Verify exact reproduction of Round 10.4 legacy buffered DoG & Raw@DoG counts (64/64, 4/64, 3/64, 2/64, 2/64)
    repro_10_4 = {
        "buffered_dog_true_agree": sum(1 for d in draws_ledger if d["conditions"]["paired_true_match"]["buffered_dog_sub_outcome"] == "agreement"),
        "buffered_dog_match_ctx_fa": sum(1 for d in draws_ledger if d["conditions"]["unrelated_target_matching_context"]["buffered_dog_sub_outcome"] == "agreement"),
        "buffered_dog_unrel_ctx_fa": sum(1 for d in draws_ledger if d["conditions"]["unrelated_target_and_unrelated_context"]["buffered_dog_sub_outcome"] == "agreement"),
        "raw_at_dog_match_ctx_fa": sum(1 for d in draws_ledger if d["conditions"]["unrelated_target_matching_context"]["buffered_raw_at_dog_sub_outcome"] == "agreement"),
        "raw_at_dog_unrel_ctx_fa": sum(1 for d in draws_ledger if d["conditions"]["unrelated_target_and_unrelated_context"]["buffered_raw_at_dog_sub_outcome"] == "agreement"),
    }
    return {
        "seed": seed,
        "canvas_size": w,
        "n_draws": len(draws_ledger),
        "reproduction_of_round10_4_counts": repro_10_4,
        "method_verdict_counts": summary_counts,
        "matching_vs_unrelated_context_disagreement_tables": ctx_disagreements,
        "draws": draws_ledger,
    }


# =============================================================================
# 4. DISJOINT RING FITTER (V1207/1235/1322), POST-OVERRIDE RETRACE (R556) & 3D GEN
# =============================================================================


def trace_buffered_target_evaluation_voxels(
    src: Any,
    dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    search_radius_um: float = 65.0,
    include_dog_buffer: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trace ALL 3D voxels touched by buffered DoG reserves on `src` and `dst` across searched shifts."""
    cv = load_coscientist_verifier_readonly()
    v_strict, eval_src_strict, eval_dst_strict = cv.trace_target_evaluation_voxels(
        src, dst, target_mask, proposal, search_radius_um=float(search_radius_um), search_step_um=float(dst.sample_pitch_um)
    )
    if not include_dog_buffer:
        return v_strict, eval_src_strict, eval_dst_strict
    r_src_px = int(DOG_TRUNCATE * (DOG_SIGMA_COARSE_UM / float(src.sample_pitch_um)) + 0.5)
    r_dst_px = int(DOG_TRUNCATE * (DOG_SIGMA_COARSE_UM / float(dst.sample_pitch_um)) + 0.5)
    buf_src = (
        src.valid_mask & (ndi.distance_transform_cdt(~eval_src_strict, metric="chessboard") <= r_src_px)
        if np.any(eval_src_strict)
        else np.zeros_like(src.valid_mask, dtype=bool)
    )
    buf_dst = (
        dst.valid_mask & (ndi.distance_transform_cdt(~eval_dst_strict, metric="chessboard") <= r_dst_px)
        if np.any(eval_dst_strict)
        else np.zeros_like(dst.valid_mask, dtype=bool)
    )
    v_all = np.union1d(src.footprint.voxels_for_mask(buf_src), dst.footprint.voxels_for_mask(buf_dst))
    return v_all, buf_src, buf_dst


def fit_surrounding_proposal_bidirectional_v2(
    surf_a: Any,
    surf_b: Any,
    direction: str,
    target_voxels_exclude: np.ndarray,
    *,
    search_radius_um: float = 55.0,
    surr_r_min_um: float = 430.0,
    surr_r_max_um: float = 660.0,
) -> Tuple[Any, float, float, dict[str, Any]]:
    """Fix V1207/V1235/V1322: carve complete reserved-ring DoG + shift footprint out of BOTH fitting directions."""
    cv = load_coscientist_verifier_readonly()
    ra = np.hypot(surf_a.uv_coords_um[..., 0], surf_a.uv_coords_um[..., 1])
    ang_a = np.arctan2(surf_a.uv_coords_um[..., 1], surf_a.uv_coords_um[..., 0])
    rb = np.hypot(surf_b.uv_coords_um[..., 0], surf_b.uv_coords_um[..., 1])
    ang_b = np.arctan2(surf_b.uv_coords_um[..., 1], surf_b.uv_coords_um[..., 0])

    # Reserved non-target negative-control sector in outer annulus: r in [455, 625] um, |angle| <= pi/10
    ring_core_a = surf_a.valid_mask & (ra >= (surr_r_min_um + 25.0)) & (ra <= (surr_r_max_um - 35.0)) & (np.abs(ang_a) <= math.pi / 10.0)
    r_dog_a_px = int(DOG_TRUNCATE * (DOG_SIGMA_COARSE_UM / float(surf_a.sample_pitch_um)) + 0.5)
    r_dog_b_px = int(DOG_TRUNCATE * (DOG_SIGMA_COARSE_UM / float(surf_b.sample_pitch_um)) + 0.5)
    ring_filt_a = (
        surf_a.valid_mask & (ndi.distance_transform_cdt(~ring_core_a, metric="chessboard") <= min(r_dog_a_px, 12))
        if np.any(ring_core_a)
        else np.zeros_like(surf_a.valid_mask, dtype=bool)
    )
    # Conservative B-side ring exclusion covering full search_radius_um + 30 um ring check + ring DoG margin
    ring_b_cand = (
        surf_b.valid_mask
        & (rb >= max(0.0, surr_r_min_um - search_radius_um - 35.0))
        & (rb <= (surr_r_max_um + search_radius_um + 35.0))
        & (np.abs(ang_b) <= (math.pi / 10.0 + 0.25))
    )
    ring_filt_b = (
        surf_b.valid_mask & (ndi.distance_transform_cdt(~ring_b_cand, metric="chessboard") <= min(r_dog_b_px, 12))
        if np.any(ring_b_cand)
        else np.zeros_like(surf_b.valid_mask, dtype=bool)
    )
    # Reserve strict-core DoG voxels on A and shifted evaluation voxels on B strictly OUT of fitting!
    v_ring_excl = np.union1d(
        surf_a.footprint.voxels_for_mask(ring_filt_a),
        surf_b.footprint.voxels_for_mask(ring_filt_b),
    )
    full_excl = np.union1d(np.asarray(target_voxels_exclude, dtype=np.int64), v_ring_excl)

    def _disjoint_mask(surf: Any, excl_arr: np.ndarray) -> np.ndarray:
        if excl_arr.size == 0:
            return surf.valid_mask.copy()
        ids = surf.footprint.voxel_ids
        wts = surf.footprint.weights
        touches = np.isin(ids, excl_arr) & (ids >= 0) & (wts > 0.0)
        return surf.valid_mask & (~np.any(touches, axis=-1))

    fit_mask_a = _disjoint_mask(surf_a, full_excl)
    fit_mask_b = _disjoint_mask(surf_b, full_excl)
    dog_a, _, _ = cv.mask_normalized_dog(surf_a.intensities, fit_mask_a, surf_a.sample_pitch_um)
    dog_b, _, _ = cv.mask_normalized_dog(surf_b.intensities, fit_mask_b, surf_b.sample_pitch_um)

    def _fit_one(s_src: Any, s_dst: Any, d_src: np.ndarray, d_dst: np.ndarray, m_src: np.ndarray, m_dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, int]:
        u_s, v_s = s_src.uv_coords_um[..., 0], s_src.uv_coords_um[..., 1]
        r_s = np.hypot(u_s, v_s)
        ang_s = np.arctan2(v_s, u_s)
        step_c = max(float(s_dst.sample_pitch_um), 9.0)
        n_c = int(math.ceil(search_radius_um / step_c))
        offs_c = np.linspace(-n_c * step_c, n_c * step_c, 2 * n_c + 1)
        surr_ring = m_src & (r_s >= surr_r_min_um) & (r_s <= surr_r_max_um)
        pts_idx = np.argwhere(surr_ring)
        if len(pts_idx) < 40:
            return np.eye(2), np.zeros(2), 0.0, 0
        sel = pts_idx[:: max(1, len(pts_idx) // 1100)] if len(pts_idx) > 1100 else pts_idx
        sub_uv = s_src.uv_coords_um[sel[:, 0], sel[:, 1]]
        sub_val = d_src[sel[:, 0], sel[:, 1]]
        u0_o, v0_o = s_dst.origin_uv_um
        inv_sp = 1.0 / float(s_dst.sample_pitch_um)
        best_r, best_t = -2.0, np.zeros(2, dtype=np.float64)
        for du in offs_c:
            for dv in offs_c:
                if du * du + dv * dv > (search_radius_um + step_c) ** 2:
                    continue
                bv, bok = _fast_bilinear_sample_single(
                    d_dst, m_dst, (sub_uv[:, 1] + dv - v0_o) * inv_sp, (sub_uv[:, 0] + du - u0_o) * inv_sp
                )
                rv, _ = cv.masked_zncc(sub_val, bv, bok, min_valid=40)
                if np.isfinite(rv) and rv > best_r:
                    best_r, best_t = float(rv), np.array([du, dv], dtype=np.float64)

        oct_c, oct_d, oct_w = [], [], []
        step_f = float(s_dst.sample_pitch_um) * 0.75
        offs_f = np.linspace(-3.0 * step_f, 3.0 * step_f, 7)
        for k in range(8):
            a0 = -math.pi + k * (math.pi / 4.0)
            omask = surr_ring & (ang_s >= a0) & (ang_s < a0 + math.pi / 4.0)
            if int(np.count_nonzero(omask)) < 40:
                continue
            ouv = s_src.uv_coords_um[omask]
            oval = d_src[omask]
            grid_r = np.full((len(offs_f), len(offs_f)), -2.0)
            for iu, du in enumerate(offs_f):
                for iv, dv in enumerate(offs_f):
                    bv, bok = _fast_bilinear_sample_single(
                        d_dst, m_dst, (ouv[:, 1] + best_t[1] + dv - v0_o) * inv_sp, (ouv[:, 0] + best_t[0] + du - u0_o) * inv_sp
                    )
                    rv, _ = cv.masked_zncc(oval, bv, bok, min_valid=30)
                    if np.isfinite(rv):
                        grid_r[iu, iv] = float(rv)
            imax = np.unravel_index(int(np.argmax(grid_r)), grid_r.shape)
            rmax = float(grid_r[imax])
            if rmax < 0.08:
                continue
            du_ref, dv_ref = float(offs_f[imax[0]]), float(offs_f[imax[1]])
            if 0 < imax[0] < len(offs_f) - 1 and 0 < imax[1] < len(offs_f) - 1:
                p3 = grid_r[imax[0] - 1 : imax[0] + 2, imax[1] - 1 : imax[1] + 2]
                if np.all(p3 > -1.5):
                    du_q, dv_q = cv._quad_subpixel_offset(p3)
                    if np.isfinite(du_q) and np.isfinite(dv_q) and abs(du_q) <= 1.0 and abs(dv_q) <= 1.0:
                        du_ref += du_q * step_f
                        dv_ref += dv_q * step_f
            oct_c.append(np.mean(ouv, axis=0))
            oct_d.append(best_t + np.array([du_ref, dv_ref]))
            oct_w.append(max(rmax, 0.05))

        if len(oct_c) >= 4:
            Phi = np.column_stack([np.asarray(oct_c), np.ones(len(oct_c))])
            W_m = np.diag(np.asarray(oct_w))
            sol = np.linalg.solve(Phi.T @ W_m @ Phi + np.diag([1e-6, 1e-6, 0.0]), Phi.T @ W_m @ np.asarray(oct_d))
            A_mat, t_vec = np.eye(2) + sol[:2, :].T, sol[2, :]
        else:
            A_mat, t_vec = np.eye(2), best_t
        pred_uv = sub_uv + np.einsum("ij,nj->ni", A_mat - np.eye(2), sub_uv) + t_vec
        bv, bok = _fast_bilinear_sample_single(
            d_dst, m_dst, (pred_uv[:, 1] - v0_o) * inv_sp, (pred_uv[:, 0] - u0_o) * inv_sp
        )
        sr, _ = cv.masked_zncc(sub_val, bv, bok, min_valid=30)
        return A_mat, t_vec, float(0.0 if np.isnan(sr) else sr), len(oct_c)

    A_ab, t_ab, r_ab, k_ab = _fit_one(surf_a, surf_b, dog_a, dog_b, fit_mask_a, fit_mask_b)
    A_ba, t_ba, r_ba, k_ba = _fit_one(surf_b, surf_a, dog_b, dog_a, fit_mask_b, fit_mask_a)

    ring_pts = surf_a.uv_coords_um[fit_mask_a & (ra >= surr_r_min_um) & (ra <= surr_r_max_um - 40.0)]
    if len(ring_pts) > 500:
        ring_pts = ring_pts[:: max(1, len(ring_pts) // 500)]
    if len(ring_pts) > 0:
        x_back = np.einsum("ij,nj->ni", A_ba, np.einsum("ij,nj->ni", A_ab, ring_pts) + t_ab) + t_ba
        fb_err = float(np.median(np.linalg.norm(x_back - ring_pts, axis=-1)))
    else:
        fb_err = float("nan")

    v_fit_all = np.union1d(
        surf_a.footprint.voxels_for_mask(fit_mask_a),
        surf_b.footprint.voxels_for_mask(fit_mask_b),
    )

    # Evaluate the INDEPENDENT reserved ring negative control strictly on (ring_filt_a, ring_filt_b) disjoint from fit!
    res_zncc, res_shift = float("nan"), float("nan")
    v_ring_eval = np.empty(0, dtype=np.int64)
    if int(np.count_nonzero(ring_core_a)) >= 30 and np.any(ring_filt_b):
        rdog_a, _, _ = cv.mask_normalized_dog(surf_a.intensities, ring_filt_a, surf_a.sample_pitch_um)
        rdog_b, _, _ = cv.mask_normalized_dog(surf_b.intensities, ring_filt_b, surf_b.sample_pitch_um)
        ruv = surf_a.uv_coords_um[ring_core_a]
        rval = rdog_a[ring_core_a]
        base_uv = np.einsum("ij,nj->ni", A_ab, ruv) + t_ab
        offs_r = np.linspace(-30.0, 30.0, 9)
        best_rr, best_sh = -2.0, float("nan")
        touched_rb = np.zeros(surf_b.shape, dtype=bool)
        for du in offs_r:
            for dv in offs_r:
                rr, cc = surf_b.uv_to_rc(base_uv + np.array([du, dv]))
                bv, bok, tch = cv.bilinear_sample_and_support(rdog_b, ring_filt_b, rr, cc)
                touched_rb |= tch & ring_filt_b
                rv, _ = cv.masked_zncc(rval, bv, bok, min_valid=25)
                if np.isfinite(rv) and rv > best_rr:
                    best_rr, best_sh = float(rv), math.hypot(du, dv)
        if best_rr > -1.5:
            res_zncc, res_shift = best_rr, best_sh
        v_ring_eval = np.union1d(
            surf_a.footprint.voxels_for_mask(ring_filt_a),
            surf_b.footprint.voxels_for_mask(ring_filt_b),
        )

    fit_ring_overlap = int(np.intersect1d(v_fit_all, v_ring_eval, assume_unique=True).size)
    assert fit_ring_overlap == 0, f"Reserved ring leaked {fit_ring_overlap} voxels into surrounding fit!"

    if direction == "A_to_B":
        prop = cv.ProposalFit("A_to_B", A_ab, t_ab, r_ab, fb_err, k_ab, v_fit_all)
    elif direction == "B_to_A":
        prop = cv.ProposalFit("B_to_A", A_ba, t_ba, r_ba, fb_err, k_ba, v_fit_all)
    else:
        raise ValueError(f"Invalid direction: {direction}")
    ring_audit = {
        "v_fit_ring_overlap": fit_ring_overlap,
        "ring_core_px": int(np.count_nonzero(ring_core_a)),
        "ring_filt_a_px": int(np.count_nonzero(ring_filt_a)),
        "ring_filt_b_px": int(np.count_nonzero(ring_filt_b)),
    }
    return prop, res_zncc, res_shift, ring_audit


def retrace_case_after_proposal_override(
    case_pack: dict[str, Any],
    new_affine_A: np.ndarray,
    new_trans_um: np.ndarray,
) -> dict[str, Any]:
    """Fix R556: recompute exact target voxel trace, fit/target disjointness, and shared-voxel metrics after override."""
    cv = load_coscientist_verifier_readonly()
    c = case_pack["case"]
    c.proposal.affine_A = np.asarray(new_affine_A, dtype=np.float64).copy()
    c.proposal.trans_um = np.asarray(new_trans_um, dtype=np.float64).copy()
    v_buf, buf_src, buf_dst = trace_buffered_target_evaluation_voxels(
        c.surface_src, c.surface_dst, c.target_mask, c.proposal, search_radius_um=65.0, include_dog_buffer=True
    )
    v_strict, eval_src, _ = cv.trace_target_evaluation_voxels(
        c.surface_src, c.surface_dst, c.target_mask, c.proposal, search_radius_um=65.0, search_step_um=c.surface_dst.sample_pitch_um
    )
    ov_ft = int(np.intersect1d(c.proposal.v_fit_ids, v_buf, assume_unique=True).size)
    c.v_target_ids = v_strict
    c.v_fit_target_intersection = int(np.intersect1d(c.proposal.v_fit_ids, v_strict, assume_unique=True).size)

    src_uv_t = c.surface_src.uv_coords_um[eval_src]
    rr0, cc0 = c.surface_dst.uv_to_rc(c.proposal.predict_partner_uv(src_uv_t))
    _, bok0, touched0 = cv.bilinear_sample_and_support(c.surface_dst.intensities, c.surface_dst.valid_mask, rr0, cc0)
    ov0_mask = np.zeros(c.surface_src.shape, dtype=bool)
    ov0_mask[eval_src] = bok0
    sh_cnt, sh_rho = cv.compute_shared_voxel_overlap(c.surface_src.footprint, ov0_mask, c.surface_dst.footprint, touched0)
    c.shared_voxel_count_at_proposal = int(sh_cnt)
    c.shared_voxel_rho_at_proposal = float(sh_rho)
    case_pack["buffered_src_mask"] = buf_src
    case_pack["buffered_dst_mask"] = buf_dst
    case_pack["v_fit_buffered_target_overlap"] = ov_ft
    return case_pack


def generate_balanced_3d_paired_cases(
    *,
    seed: int,
    source_group: str,
    pair_id: str,
    split: str,
    texture_family: str,
    scenario: str,
    direction: str,
    pitch_um: float,
    target_shape: str = "disk",
    target_radius_um: float = 95.0,
    correct_jump_um: float = 0.0,
    wrong_jump_um: float = 28.0,
    include_unrelated: bool = True,
    delta_z_voxels: float = 2.5,
    noise_std: float = 0.45,
    contrast_scale: float = 1.0,
    bg_rot_rad: float = 0.0,
    bg_warp_amp_um: float = 0.0,
    tgt_local_rot_rad: float = 0.0,
    tgt_local_shear: float = 0.0,
    wrong_local_rot_rad: Optional[float] = None,
    wrong_local_shear: Optional[float] = None,
    sample_pitch_b_factor: float = 1.0,
    gap_frac: float = 0.0,
    fold_z_amp_um: float = 0.0,
    fold_lat_amp_um: float = 0.0,
    period_um: float = 60.0,
    grid_half_um: float = 680.0,
    vol_extent_um: float = 1520.0,
    noise_mode: str = "common_noise_volume",
    forced_proposal: Optional[Any] = None,
) -> list[dict[str, Any]]:
    """Generate paired 3D CT cases on `grid_half_um=680` with zero fit/buffered-target & zero fit/ring overlap."""
    cv = load_coscientist_verifier_readonly()
    rng = np.random.default_rng(int(seed))
    Nx = int(math.ceil(float(vol_extent_um) / float(pitch_um)))
    Ny = Nx
    Nz = 24
    vol_cx = 0.5 * (Nx - 1) * float(pitch_um)
    vol_cy = 0.5 * (Ny - 1) * float(pitch_um)
    z_mid = 0.5 * (Nz - 1) * float(pitch_um)

    fiber_angle = float(rng.uniform(0.0, math.pi))
    tex_A = cv._generate_2d_texture_field(
        rng, texture_family, Ny, Nx, pitch_um, fiber_angle_rad=fiber_angle, period_um=period_um, contrast_scale=contrast_scale
    )
    tex_unrel = cv._generate_2d_texture_field(
        rng, texture_family, Ny, Nx, pitch_um, fiber_angle_rad=float(rng.uniform(0.0, math.pi)), period_um=period_um, contrast_scale=contrast_scale
    )
    noise_vol_1 = rng.normal(0.0, noise_std, size=(Nz, Ny, Nx)) if noise_mode != "shared_signal_only" else np.zeros((Nz, Ny, Nx))
    noise_vol_2 = (
        rng.normal(0.0, noise_std, size=(Nz, Ny, Nx))
        if noise_mode == "independent_second_noise"
        else noise_vol_1
    )

    bg_trans = rng.uniform(-18.0, 18.0, size=2)
    jump_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    jump_dir = np.array([math.cos(jump_ang), math.sin(jump_ang)])
    shape_ang = float(rng.uniform(0.0, math.pi))

    n_side_a = int(round(2.0 * grid_half_um / pitch_um)) + 1
    gap_mask_a = np.ones((n_side_a, n_side_a), dtype=bool)
    if gap_frac > 0.0:
        gf = ndi.gaussian_filter(rng.standard_normal((n_side_a, n_side_a)), sigma=2.2)
        gap_mask_a = gf > np.quantile(gf, gap_frac)
    sample_pitch_b = float(pitch_um) * float(sample_pitch_b_factor)
    n_side_b = int(round(2.0 * grid_half_um / sample_pitch_b)) + 1
    gap_mask_b = np.ones((n_side_b, n_side_b), dtype=bool)
    if gap_frac > 0.0:
        gfb = ndi.gaussian_filter(rng.standard_normal((n_side_b, n_side_b)), sigma=2.0)
        gap_mask_b = gfb > np.quantile(gfb, gap_frac * 0.65)

    z_A = z_mid - 0.5 * float(delta_z_voxels) * float(pitch_um)
    z_B = z_mid + 0.5 * float(delta_z_voxels) * float(pitch_um)
    vx = (np.arange(Nx) * pitch_um) - vol_cx
    vy = (np.arange(Ny) * pitch_um) - vol_cy
    VX, VY = np.meshgrid(vx, vy)
    V_uv = np.stack([VX, VY], axis=-1)
    r_vol = np.hypot(VX, VY)
    shape_ext = 1.65 if target_shape == "strip" else (1.45 if target_shape == "l_shape" else 1.05)
    max_shape_r = target_radius_um * shape_ext
    core_r = min(max_shape_r + 35.0, 235.0)
    outer_r = min(core_r + 35.0, 280.0)
    t_bl = np.clip((r_vol - core_r) / max(outer_r - core_r, 1.0), 0.0, 1.0)
    unrel_blend = 1.0 - (6.0 * t_bl ** 5 - 15.0 * t_bl ** 4 + 10.0 * t_bl ** 3)
    vz = np.arange(Nz) * float(pitch_um)
    z_mid_2d = (
        z_mid + fold_z_amp_um * np.exp(-0.5 * (VX / 90.0) ** 2) * np.cos(VY / 220.0)
        if fold_z_amp_um != 0.0
        else np.full_like(VX, z_mid)
    )

    variants = [
        ("CORRECT", correct_jump_um, False, tgt_local_rot_rad, tgt_local_shear),
        (
            "WRONG",
            wrong_jump_um,
            False,
            tgt_local_rot_rad if wrong_local_rot_rad is None else float(wrong_local_rot_rad),
            tgt_local_shear if wrong_local_shear is None else float(wrong_local_shear),
        ),
    ]
    if include_unrelated:
        variants.append(("NO_CORRESPONDENCE", np.nan, True, 0.0, 0.0))

    cached_prop = forced_proposal
    cached_res_z = float("nan")
    cached_res_s = float("nan")
    cached_ring_aud: dict[str, Any] = {"v_fit_ring_overlap": 0}
    packs: list[dict[str, Any]] = []

    for v_label, jump_mag, is_unrel, l_rot, l_shr in variants:
        if is_unrel:
            dfield = cv.DisplacementField(
                bg_trans_um=bg_trans, bg_rot_rad=bg_rot_rad, warp_amp_um=bg_warp_amp_um,
                tgt_jump_um=np.zeros(2), tgt_core_radius_um=core_r, tgt_outer_radius_um=outer_r,
            )
        else:
            dfield = cv.DisplacementField(
                bg_trans_um=bg_trans, bg_rot_rad=bg_rot_rad, warp_amp_um=bg_warp_amp_um,
                tgt_jump_um=jump_mag * jump_dir, tgt_core_radius_um=core_r, tgt_outer_radius_um=outer_r,
                tgt_local_rot_rad=l_rot, tgt_local_shear=l_shr, fold_amp_um=fold_lat_amp_um,
            )
        x_pull = dfield.eval_F(V_uv)
        tex_B = ndi.map_coordinates(
            tex_A, [(x_pull[..., 1] + vol_cy) / pitch_um, (x_pull[..., 0] + vol_cx) / pitch_um], order=3, mode="reflect"
        )
        tex_B = ndi.gaussian_filter(tex_B, sigma=0.35)
        if is_unrel:
            tex_B = (1.0 - unrel_blend) * tex_B + unrel_blend * tex_unrel

        sig_vol = np.zeros((Nz, Ny, Nx), dtype=np.float64)
        if delta_z_voxels < 0.25:
            same_t = (not is_unrel) and (jump_mag == 0.0 and bg_rot_rad == 0.0 and float(np.linalg.norm(bg_trans)) < 1e-6)
            for iz in range(Nz):
                if same_t:
                    sig_vol[iz] = tex_A
                else:
                    wb = (vz[iz] > z_mid_2d).astype(np.float64)
                    sig_vol[iz] = (1.0 - wb) * tex_A + wb * tex_B
        else:
            for iz in range(Nz):
                az = 1.0 / (1.0 + np.exp(-np.clip((vz[iz] - z_mid_2d) / (0.25 * pitch_um), -40.0, 40.0)))
                sig_vol[iz] = (1.0 - az) * tex_A + az * tex_B

        vol_A = sig_vol + noise_vol_1
        vol_B = sig_vol + noise_vol_2
        surf_A = cv._build_surface_grid(
            "A", vol_A, pitch_um, pitch_um, grid_half_um, z_A, fold_z_amp_um=fold_z_amp_um, valid_mask_override=gap_mask_a
        )
        surf_B = cv._build_surface_grid(
            "B", vol_B, pitch_um, sample_pitch_b, grid_half_um, z_B, fold_z_amp_um=fold_z_amp_um, valid_mask_override=gap_mask_b
        )
        surf_src, surf_dst = (surf_A, surf_B) if direction == "A_to_B" else (surf_B, surf_A)
        target_mask = cv._make_target_mask(surf_src.uv_coords_um, target_shape, target_radius_um, angle_rad=shape_ang)

        r_src = np.hypot(surf_src.uv_coords_um[..., 0], surf_src.uv_coords_um[..., 1])
        r_dst = np.hypot(surf_dst.uv_coords_um[..., 0], surf_dst.uv_coords_um[..., 1])
        actual_r = float(np.max(r_src[target_mask])) if np.any(target_mask) else max_shape_r
        # Reserve full buffered DoG radius (+235 um) + search (+95 um) cleanly inside surrounding annulus [430, 660] um!
        r_excl_s = min(actual_r + 245.0, 415.0)
        r_excl_d = min(actual_r + 310.0, 425.0)
        exact_excl = np.union1d(
            surf_src.footprint.voxels_for_mask(r_src <= r_excl_s),
            surf_dst.footprint.voxels_for_mask(r_dst <= r_excl_d),
        )

        if cached_prop is None:
            prop, res_z, res_s, ring_aud = fit_surrounding_proposal_bidirectional_v2(
                surf_A, surf_B, direction=direction, target_voxels_exclude=exact_excl
            )
            cached_prop, cached_res_z, cached_res_s, cached_ring_aud = prop, res_z, res_s, ring_aud
        else:
            prop, res_z, res_s, ring_aud = cached_prop, cached_res_z, cached_res_s, cached_ring_aud

        v_buf, buf_src, buf_dst = trace_buffered_target_evaluation_voxels(
            surf_src, surf_dst, target_mask, prop, search_radius_um=65.0, include_dog_buffer=True
        )
        ov_buf = np.intersect1d(prop.v_fit_ids, v_buf, assume_unique=True)
        n_refits = 0
        while ov_buf.size > 0 and n_refits < 3 and forced_proposal is None:
            exact_excl = np.union1d(exact_excl, v_buf)
            prop, res_z, res_s, ring_aud = fit_surrounding_proposal_bidirectional_v2(
                surf_A, surf_B, direction=direction, target_voxels_exclude=exact_excl
            )
            if v_label == "CORRECT":
                cached_prop, cached_res_z, cached_res_s, cached_ring_aud = prop, res_z, res_s, ring_aud
            v_buf, buf_src, buf_dst = trace_buffered_target_evaluation_voxels(
                surf_src, surf_dst, target_mask, prop, search_radius_um=65.0, include_dog_buffer=True
            )
            ov_buf = np.intersect1d(prop.v_fit_ids, v_buf, assume_unique=True)
            n_refits += 1

        # Trim any remaining edge pixel of buffered reserve that still touches v_fit_ids (ensures strictly 0 overlap!)
        if ov_buf.size > 0 and prop.v_fit_ids.size > 0:
            t_s = np.any(np.isin(surf_src.footprint.voxel_ids, prop.v_fit_ids) & (surf_src.footprint.voxel_ids >= 0) & (surf_src.footprint.weights > 0), axis=-1)
            t_d = np.any(np.isin(surf_dst.footprint.voxel_ids, prop.v_fit_ids) & (surf_dst.footprint.voxel_ids >= 0) & (surf_dst.footprint.weights > 0), axis=-1)
            buf_src = buf_src & (~t_s)
            buf_dst = buf_dst & (~t_d)
            v_buf = np.union1d(surf_src.footprint.voxels_for_mask(buf_src), surf_dst.footprint.voxels_for_mask(buf_dst))
            ov_buf = np.intersect1d(prop.v_fit_ids, v_buf, assume_unique=True)
        assert ov_buf.size == 0, f"Fit/buffered-target overlap {ov_buf.size} in {pair_id}_{v_label}"

        v_strict, eval_src, _ = cv.trace_target_evaluation_voxels(
            surf_src, surf_dst, target_mask, prop, search_radius_um=65.0, search_step_um=surf_dst.sample_pitch_um
        )
        ov_strict = int(np.intersect1d(prop.v_fit_ids, v_strict, assume_unique=True).size)
        assert ov_strict == 0, f"Fit/strict-target overlap {ov_strict} in {pair_id}_{v_label}"

        src_uv_t = surf_src.uv_coords_um[eval_src]
        rr0, cc0 = surf_dst.uv_to_rc(prop.predict_partner_uv(src_uv_t))
        _, bok0, touched0 = cv.bilinear_sample_and_support(surf_dst.intensities, surf_dst.valid_mask, rr0, cc0)
        ov0_mask = np.zeros(surf_src.shape, dtype=bool)
        ov0_mask[eval_src] = bok0
        sh_cnt, sh_rho = cv.compute_shared_voxel_overlap(surf_src.footprint, ov0_mask, surf_dst.footprint, touched0)

        n_tgt = int(np.count_nonzero(target_mask))
        t_pts_uv = surf_src.uv_coords_um[eval_src]
        prop_dst_uv = prop.predict_partner_uv(t_pts_uv)
        if is_unrel:
            truth = cv.TruthSummary("NO_CORRESPONDENCE", np.nan, np.nan, n_tgt, 0, 0, 0.0, 0.0, 0.0, 0.0, np.nan, 1.0)
        else:
            if direction == "A_to_B":
                true_dst_uv, inv_res, det_J, invertible = dfield.invert_forward(t_pts_uv)
            else:
                true_dst_uv = dfield.eval_F(t_pts_uv)
                y_rt, inv_res, det_J, invertible = dfield.invert_forward(true_dst_uv)
                rt_err = np.linalg.norm(y_rt - t_pts_uv, axis=-1)
                inv_res = np.maximum(inv_res, rt_err)
                invertible = invertible & (rt_err < 1e-2)
            rr_t, cc_t = surf_dst.uv_to_rc(true_dst_uv)
            _, dst_valid_ok, _ = cv.bilinear_sample_and_support(surf_dst.intensities, surf_dst.valid_mask, rr_t, cc_t)
            obs_ok = invertible & dst_valid_ok
            n_obs = int(np.count_nonzero(obs_ok))
            n_lost = int(len(t_pts_uv) - n_obs) + int(n_tgt - len(t_pts_uv))
            if n_obs > 0:
                errs = np.linalg.norm(prop_dst_uv[obs_ok] - true_dst_uv[obs_ok], axis=-1)
                med_e, p95_e = float(np.median(errs)), float(np.percentile(errs, 95.0))
                act_lbl = "WRONG" if med_e > SYNTH_TRUTH_TOL_UM else "CORRECT"
            else:
                med_e, p95_e, act_lbl = np.nan, np.nan, "WRONG"
            truth = cv.TruthSummary(
                act_lbl, med_e, p95_e, n_tgt, n_obs, n_lost, float(n_lost / max(n_tgt, 1)),
                float(np.median(inv_res)) if len(inv_res) > 0 else 0.0,
                float(np.percentile(inv_res, 95.0)) if len(inv_res) > 0 else 0.0,
                float(np.max(inv_res)) if len(inv_res) > 0 else 0.0,
                float(jump_mag),
                float(np.min(det_J)) if len(det_J) > 0 else 1.0,
            )

        case_obj = cv.SyntheticCase(
            case_id=f"{pair_id}_{v_label}",
            source_group=source_group,
            pair_id=pair_id,
            split=split,
            texture_family=texture_family,
            scenario=scenario,
            direction=direction,
            pitch_um=pitch_um,
            delta_z_voxels=delta_z_voxels,
            target_shape=target_shape,
            target_radius_um=target_radius_um,
            surface_src=surf_src,
            surface_dst=surf_dst,
            target_mask=target_mask,
            proposal=prop,
            truth=truth,
            v_target_ids=v_strict,
            v_fit_target_intersection=ov_strict,
            shared_voxel_count_at_proposal=int(sh_cnt),
            shared_voxel_rho_at_proposal=float(sh_rho),
            reserved_ring_zncc=res_z,
            reserved_ring_shift_um=res_s,
        )
        packs.append({
            "case": case_obj,
            "buffered_src_mask": buf_src,
            "buffered_dst_mask": buf_dst,
            "v_fit_buffered_target_overlap": int(ov_buf.size),
            "ring_audit": ring_aud,
        })
    return packs


# =============================================================================
# 5. SECTION 5.2 SHARED-INPUT CAUSE-OF-AGREEMENT ISOLATION (SIMULATED FACTORIAL)
# =============================================================================


def _select_contiguous_sham_mask(
    base_mask: np.ndarray,
    k_drop: int,
    seed: int,
    *,
    eligible_pool: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Drop `k_drop` spatially contiguous pixels from `base_mask` independent of shared voxel IDs."""
    out = np.asarray(base_mask, dtype=bool).copy()
    if k_drop <= 0 or (not np.any(out)):
        return out
    pool = out if eligible_pool is None else (out & np.asarray(eligible_pool, dtype=bool))
    pu, pv = np.where(pool)
    if pu.size == 0:
        return out
    k_use = min(int(k_drop), int(pu.size))
    rng = np.random.default_rng(int(seed))
    s_idx = int(rng.integers(0, pu.size))
    # Contiguous spatial patch around a random anchor inside pool (independent of voxel sharing!)
    d2 = (pu - pu[s_idx]) ** 2 + (pv - pv[s_idx]) ** 2 + rng.uniform(0.0, 1e-4, size=pu.size)
    drop_idx = np.argpartition(d2, k_use - 1)[:k_use]
    out[pu[drop_idx], pv[drop_idx]] = False
    return out


def _eval_mask_intervention_on_3d_case(
    cv: Any,
    src: Any,
    dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    mask_a_in: np.ndarray,
    mask_b_in: np.ndarray,
    *,
    surrogate_seed: int,
    fixed_fields: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> dict[str, Any]:
    """Evaluate buffered DoG, Raw@DoG, exp_c3b, exp_a3, exp_a4 + lag coverage under an intervention mask."""
    if fixed_fields is None:
        dog_surf = _evaluate_buffered_zncc_surface_harmonized(
            cv, src, dst, target_mask, proposal,
            use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
            src_filter_mask=mask_a_in, dst_filter_mask=mask_b_in,
        )
    else:
        # Mask-only control: retain ORIGINAL full-data filtered values while imposing the exact postfilter masks!
        f_src0, f_dst0 = fixed_fields
        _, valid_src_new = compute_mask_normalized_dog_2d(src.intensities, mask_a_in & src.valid_mask, float(src.sample_pitch_um))
        _, valid_dst_new = compute_mask_normalized_dog_2d(dst.intensities, mask_b_in & dst.valid_mask, float(dst.sample_pitch_um))
        s_tmp = dataclasses.replace(src, intensities=np.where(valid_src_new, f_src0, 0.0), valid_mask=valid_src_new)
        d_tmp = dataclasses.replace(dst, intensities=np.where(valid_dst_new, f_dst0, 0.0), valid_mask=valid_dst_new)
        dog_surf = _evaluate_buffered_zncc_surface_harmonized(
            cv, s_tmp, d_tmp, target_mask, proposal,
            use_dog=False, search_radius_um=65.0, min_joint_pixels=64,
            src_filter_mask=valid_src_new, dst_filter_mask=valid_dst_new,
        )
        dog_surf["fmask_src"] = mask_a_in & src.valid_mask
        dog_surf["fmask_dst"] = mask_b_in & dst.valid_mask

    raw_surf = _evaluate_buffered_zncc_surface_harmonized(
        cv, src, dst, target_mask, proposal,
        use_dog=False, search_radius_um=65.0, min_joint_pixels=64,
        src_filter_mask=mask_a_in, dst_filter_mask=mask_b_in,
    )
    if dog_surf.get("valid", False) and int(dog_surf["n_ov0"]) >= 2:
        au0, av0 = np.where(dog_surf["ov_at_0_2d"])
        qr0, qc0 = dst.uv_to_rc(proposal.predict_partner_uv(src.uv_coords_um[au0, av0]))
        rho_p = compute_exact_signed_operator_noise_rho(
            src.footprint.voxel_ids, src.footprint.weights, mask_a_in & src.valid_mask,
            dst.footprint.voxel_ids, dst.footprint.weights, mask_b_in & dst.valid_mask,
            (au0, av0), (qr0, qc0), float(src.sample_pitch_um), float(dst.sample_pitch_um), use_dog=True,
        )
    else:
        rho_p = {"rho_signed_op_exact": 0.0, "n_shared_operator_voxels": 0}
    rho_v = float(rho_p["rho_signed_op_exact"])
    sh_v = int(rho_p["n_shared_operator_voxels"])

    pk_d = (
        _extract_quad_peak_with_edge_audit(
            cv, dog_surf["zncc_grid"], dog_surf["offsets_1d"], dog_surf["step_um"], dog_surf["center_idx"], dog_surf["n_ov_grid"]
        )
        if dog_surf.get("valid", False)
        else {"missing": True}
    )
    pk_r = (
        _extract_quad_peak_with_edge_audit(
            cv, raw_surf["zncc_grid"], raw_surf["offsets_1d"], raw_surf["step_um"], raw_surf["center_idx"], raw_surf["n_ov_grid"]
        )
        if raw_surf.get("valid", False)
        else {"missing": True}
    )
    exp_c3b = _pack_exp_quad_arm("exp_c3b_buffered_quad_pcentered", dog_surf, pk_d, rho_signed_op=rho_v, shared_voxels=sh_v)
    exp_raw = _pack_exp_quad_arm("exp_raw_quad_pcentered", raw_surf, pk_r, rho_signed_op=rho_v, shared_voxels=sh_v)
    a3_a4 = _evaluate_exp_a3_a4_with_matched_null_search(
        cv, src, dst, dog_surf, pk_d, surrogate_seed=surrogate_seed, rho_signed_op=rho_v, shared_voxels=sh_v
    )

    n_grid_arr = dog_surf.get("n_ov_grid")
    if isinstance(n_grid_arr, np.ndarray) and np.any(n_grid_arr > 0):
        pos_lags = n_grid_arr[n_grid_arr > 0]
        lag_cov = {"n_joint_at_0": int(dog_surf["n_ov0"]), "median_n_joint_over_lags": float(np.median(pos_lags)), "min_n_joint_nonzero_lag": int(np.min(pos_lags))}
    else:
        lag_cov = {"n_joint_at_0": int(dog_surf.get("n_ov0", 0)), "median_n_joint_over_lags": 0.0, "min_n_joint_nonzero_lag": 0}

    return {
        "lag_coverage": lag_cov,
        "rho_signed_op_exact": rho_v,
        "shared_operator_voxels": sh_v,
        "dog_r0": exp_c3b["corr_at_proposal"],
        "dog_peak_shift_um": exp_c3b["peak_shift_um"],
        "raw_r0": exp_raw["corr_at_proposal"],
        "exp_c3b_verdict": exp_c3b["verdict"],
        "exp_raw_verdict": exp_raw["verdict"],
        "exp_a3_verdict": a3_a4["exp_a3_calibrated"]["verdict"],
        "exp_a4_verdict": a3_a4["exp_a4_calibrated"]["verdict"],
        "exp_consensus_verdict": a3_a4["exp_a3_a4_consensus"]["verdict"],
        "field_src": dog_surf.get("field_src"),
        "field_dst": dog_surf.get("field_dst"),
    }


def run_simulated_cause_of_agreement_experiment(*, seed: int = 105500) -> dict[str, Any]:
    """Section 5.2: hold geometry, masks, signal & proposal fixed across common-noise, indep-noise & signal-only."""
    cv = load_coscientist_verifier_readonly()
    dz_list = (0.25, 0.75, 1.25, 2.50)
    # Regimes span pure noise, true corresp (incl irregular/gaps/folds), near-tolerance (21 & 29 um), & unrelated tissue
    regime_specs = (
        ("pure_zero_signal_noise", "F3_voronoi_cellular", dict(contrast_scale=0.0, noise_std=1.0, correct_jump_um=0.0, wrong_jump_um=30.0, target_shape="disk"), 0, True),
        ("true_corresp_0um_irreg_gap_fold", "F3_voronoi_cellular", dict(contrast_scale=0.85, noise_std=0.65, correct_jump_um=0.0, wrong_jump_um=30.0, target_shape="l_shape", gap_frac=0.18, fold_z_amp_um=16.0), 0, False),
        ("near_tol_21um_correct", "F4_bandpass_warped", dict(contrast_scale=0.85, noise_std=0.55, correct_jump_um=21.0, wrong_jump_um=29.0, target_shape="strip"), 0, False),
        ("near_tol_29um_wrong", "F4_bandpass_warped", dict(contrast_scale=0.85, noise_std=0.55, correct_jump_um=21.0, wrong_jump_um=29.0, target_shape="strip"), 1, False),
        ("genuinely_unrelated_tissue", "F3_voronoi_cellular", dict(contrast_scale=0.85, noise_std=0.75, correct_jump_um=0.0, wrong_jump_um=30.0, target_shape="l_shape"), 2, False),
    )
    records: list[dict[str, Any]] = []
    rec_i = 0

    for dz in dz_list:
        for reg_name, fam, rkw, var_idx, force_zero_prop in regime_specs:
            for rep, pitch in enumerate((8.640, 9.362)):
                base_seed = int(seed) + int(dz * 100) * 100 + rec_i * 7
                # First fit ONE frozen proposal on common_noise_volume so ALL 3 volume realizations share the EXACT proposal!
                packs_common = generate_balanced_3d_paired_cases(
                    seed=base_seed, source_group=f"CAUSE_{rep}", pair_id=f"CAUSE_dz{dz}_{reg_name}_{rep}",
                    split="test", texture_family=fam, scenario=reg_name, direction="A_to_B" if rep == 0 else "B_to_A",
                    pitch_um=pitch, delta_z_voxels=dz, include_unrelated=True, noise_mode="common_noise_volume", **rkw,
                )
                pk_c = packs_common[var_idx]
                if force_zero_prop:
                    pk_c = retrace_case_after_proposal_override(pk_c, np.eye(2), np.zeros(2))
                frozen_prop = dataclasses.replace(pk_c["case"].proposal)

                vol_modes = ("common_noise_volume", "independent_second_noise") if reg_name == "pure_zero_signal_noise" else (
                    "common_noise_volume", "independent_second_noise", "shared_signal_only"
                )
                for vmode in vol_modes:
                    if vmode == "common_noise_volume":
                        pk_v = pk_c
                    else:
                        packs_v = generate_balanced_3d_paired_cases(
                            seed=base_seed, source_group=f"CAUSE_{rep}", pair_id=f"CAUSE_dz{dz}_{reg_name}_{rep}_{vmode}",
                            split="test", texture_family=fam, scenario=reg_name, direction="A_to_B" if rep == 0 else "B_to_A",
                            pitch_um=pitch, delta_z_voxels=dz, include_unrelated=True, noise_mode=vmode,
                            forced_proposal=frozen_prop, **rkw,
                        )
                        pk_v = packs_v[var_idx]
                        if force_zero_prop:
                            pk_v = retrace_case_after_proposal_override(pk_v, np.eye(2), np.zeros(2))

                    c = pk_v["case"]
                    ra = pk_v["buffered_src_mask"] & c.surface_src.valid_mask
                    rb = pk_v["buffered_dst_mask"] & c.surface_dst.valid_mask
                    va = c.surface_src.footprint.voxels_for_mask(ra)
                    vb = c.surface_dst.footprint.voxels_for_mask(rb)
                    common_v = np.intersect1d(va, vb, assume_unique=True)

                    def _drop_common(surf: Any, m: np.ndarray) -> np.ndarray:
                        if common_v.size == 0:
                            return m.copy()
                        ids, wts = surf.footprint.voxel_ids, surf.footprint.weights
                        touch = np.any(np.isin(ids, common_v) & (ids >= 0) & (wts > 0.0), axis=-1)
                        return m & (~touch)

                    ra_excl = _drop_common(c.surface_src, ra)
                    rb_excl = _drop_common(c.surface_dst, rb)
                    k_drop_a = int(np.count_nonzero(ra) - np.count_nonzero(ra_excl))
                    k_drop_b = int(np.count_nonzero(rb) - np.count_nonzero(rb_excl))
                    ra_sham = _select_contiguous_sham_mask(ra, k_drop_a, base_seed + 11)
                    rb_sham = _select_contiguous_sham_mask(rb, k_drop_b, base_seed + 23)

                    ev_full = _eval_mask_intervention_on_3d_case(
                        cv, c.surface_src, c.surface_dst, c.target_mask, c.proposal, ra, rb, surrogate_seed=base_seed + 1
                    )
                    f0 = (ev_full["field_src"], ev_full["field_dst"])
                    interventions = {
                        "full_data": {k: v for k, v in ev_full.items() if k not in ("field_src", "field_dst")},
                        "exclude_shared_a": {
                            k: v for k, v in _eval_mask_intervention_on_3d_case(
                                cv, c.surface_src, c.surface_dst, c.target_mask, c.proposal, ra_excl, rb, surrogate_seed=base_seed + 2
                            ).items() if k not in ("field_src", "field_dst")
                        },
                        "exclude_shared_b": {
                            k: v for k, v in _eval_mask_intervention_on_3d_case(
                                cv, c.surface_src, c.surface_dst, c.target_mask, c.proposal, ra, rb_excl, surrogate_seed=base_seed + 3
                            ).items() if k not in ("field_src", "field_dst")
                        },
                        "mask_only_exclude_a": {
                            k: v for k, v in _eval_mask_intervention_on_3d_case(
                                cv, c.surface_src, c.surface_dst, c.target_mask, c.proposal, ra_excl, rb, surrogate_seed=base_seed + 4, fixed_fields=f0
                            ).items() if k not in ("field_src", "field_dst")
                        },
                        "mask_only_exclude_b": {
                            k: v for k, v in _eval_mask_intervention_on_3d_case(
                                cv, c.surface_src, c.surface_dst, c.target_mask, c.proposal, ra, rb_excl, surrogate_seed=base_seed + 5, fixed_fields=f0
                            ).items() if k not in ("field_src", "field_dst")
                        },
                        "sham_id_blind_a": {
                            k: v for k, v in _eval_mask_intervention_on_3d_case(
                                cv, c.surface_src, c.surface_dst, c.target_mask, c.proposal, ra_sham, rb, surrogate_seed=base_seed + 6
                            ).items() if k not in ("field_src", "field_dst")
                        },
                        "sham_id_blind_b": {
                            k: v for k, v in _eval_mask_intervention_on_3d_case(
                                cv, c.surface_src, c.surface_dst, c.target_mask, c.proposal, ra, rb_sham, surrogate_seed=base_seed + 7
                            ).items() if k not in ("field_src", "field_dst")
                        },
                    }
                    records.append({
                        "delta_z_voxels": dz,
                        "regime": reg_name,
                        "volume_mode": vmode,
                        "pitch_um": pitch,
                        "truth_type": c.truth.case_type,
                        "true_median_error_um": None if not np.isfinite(c.truth.true_median_error_um) else round(float(c.truth.true_median_error_um), 4),
                        "shared_reserve_voxels": int(common_v.size),
                        "k_drop_a": k_drop_a,
                        "k_drop_b": k_drop_b,
                        "interventions": interventions,
                    })
                rec_i += 1

    # Summarize by (regime, delta_z_voxels, volume_mode) across the 7 interventions
    summary_grid: dict[str, Any] = {}
    for reg_name, _, _, _, _ in regime_specs:
        summary_grid[reg_name] = {}
        for dz in dz_list:
            dk = f"dz_{dz:.2f}"
            summary_grid[reg_name][dk] = {}
            for vmode in ("common_noise_volume", "independent_second_noise", "shared_signal_only"):
                sub = [r for r in records if r["regime"] == reg_name and r["delta_z_voxels"] == dz and r["volume_mode"] == vmode]
                if not sub:
                    continue
                iv_sum = {}
                for iv_k in ("full_data", "exclude_shared_a", "exclude_shared_b", "mask_only_exclude_a", "mask_only_exclude_b", "sham_id_blind_a", "sham_id_blind_b"):
                    r0s = [x["interventions"][iv_k]["dog_r0"] for x in sub if x["interventions"][iv_k]["dog_r0"] is not None]
                    rhos = [x["interventions"][iv_k]["rho_signed_op_exact"] for x in sub]
                    iv_sum[iv_k] = {
                        "n": len(sub),
                        "mean_dog_r0": round(float(np.mean(r0s)), 4) if r0s else None,
                        "mean_rho_signed_op": round(float(np.mean(rhos)), 4),
                        "exp_c3b_support": sum(1 for x in sub if x["interventions"][iv_k]["exp_c3b_verdict"] == "SUPPORT"),
                        "exp_a3_support": sum(1 for x in sub if x["interventions"][iv_k]["exp_a3_verdict"] == "SUPPORT"),
                        "exp_a4_support": sum(1 for x in sub if x["interventions"][iv_k]["exp_a4_verdict"] == "SUPPORT"),
                        "mean_n_joint_at_0": round(float(np.mean([x["interventions"][iv_k]["lag_coverage"]["n_joint_at_0"] for x in sub])), 1),
                    }
                summary_grid[reg_name][dk][vmode] = iv_sum
    return {"seed": seed, "n_records": len(records), "summary_grid": summary_grid, "records": records}


# =============================================================================
# 6. SECTION 5.3 DEV PRE-FREEZE CHECK, FRESH 20-SOURCE BENCHMARK & PROFILING
# =============================================================================


def verify_dev_calibration_before_freeze(*, seed: int = 31000) -> dict[str, Any]:
    """Verify exp_a4_calibrated 95% CI coverage & 0-overlap strictly on dev families F1/F2 BEFORE fresh sources."""
    dev_fams = ("F1_aniso_fbm", "F2_gabor_lattice")
    n_int_a3 = cov_a3 = n_int_a4 = cov_a4 = 0
    max_ov_buf = max_ov_ring = 0
    idx = 0
    for k in range(12):
        fam = dev_fams[k % 2]
        pitch = (8.640, 9.362)[(k // 2) % 2]
        direction = ("A_to_B", "B_to_A")[(k // 4) % 2]
        packs = generate_balanced_3d_paired_cases(
            seed=seed + k * 19, source_group=f"DEV_{k:02d}", pair_id=f"DEV_{k:02d}", split="dev",
            texture_family=fam, scenario="dev_ci_check", direction=direction, pitch_um=pitch,
            correct_jump_um=(0.0, 14.0)[k % 2], wrong_jump_um=(29.0, 36.0)[k % 2],
            tgt_local_rot_rad=(0.0, 0.14)[k % 2], tgt_local_shear=(0.0, 0.08)[k % 2],
            include_unrelated=False, delta_z_voxels=2.5, noise_std=0.40,
        )
        for pk in packs:
            c = pk["case"]
            max_ov_buf = max(max_ov_buf, int(pk["v_fit_buffered_target_overlap"]))
            max_ov_ring = max(max_ov_ring, int(pk["ring_audit"]["v_fit_ring_overlap"]))
            ev = evaluate_all_arms_on_sampled_surfaces(
                c.surface_src, c.surface_dst, c.target_mask, c.proposal,
                surrogate_seed=seed + 500 + idx,
                src_buffered_mask=pk["buffered_src_mask"], dst_buffered_mask=pk["buffered_dst_mask"],
                cosci_case_for_ref=c,
            )
            te = float(c.truth.true_median_error_um)
            if math.isfinite(te):
                a3 = ev["arms"]["exp_a3_calibrated"]
                a4 = ev["arms"]["exp_a4_calibrated"]
                if a3["error_ci_low_um"] is not None and a3["error_ci_high_um"] is not None:
                    n_int_a3 += 1
                    if float(a3["error_ci_low_um"]) <= te <= float(a3["error_ci_high_um"]):
                        cov_a3 += 1
                if a4["error_ci_low_um"] is not None and a4["error_ci_high_um"] is not None:
                    n_int_a4 += 1
                    if float(a4["error_ci_low_um"]) <= te <= float(a4["error_ci_high_um"]):
                        cov_a4 += 1
            idx += 1
    assert max_ov_buf == 0 and max_ov_ring == 0
    return {
        "seed": seed,
        "dev_families": list(dev_fams),
        "n_dev_corresponding_cases": idx,
        "exp_a3_ci_covered": cov_a3,
        "exp_a3_ci_total": n_int_a3,
        "exp_a3_ci_coverage": round(cov_a3 / max(1, n_int_a3), 4),
        "exp_a4_ci_covered": cov_a4,
        "exp_a4_ci_total": n_int_a4,
        "exp_a4_ci_coverage": round(cov_a4 / max(1, n_int_a4), 4),
        "max_fit_buffered_overlap": max_ov_buf,
        "max_fit_ring_overlap": max_ov_ring,
    }


def _clopper_pearson_group_upper_95(g_events: int, n_groups: int) -> float:
    """Exact prespecified one-sided 95% Clopper-Pearson upper bound on independent source-group event probability."""
    if n_groups <= 0:
        return 1.0
    if g_events >= n_groups:
        return 1.0
    return round(float(stats.beta.ppf(0.95, float(g_events) + 1.0, float(n_groups - g_events))), 6)


def _clopper_pearson_two_sided_95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, float(k), float(n - k + 1)))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, float(k + 1), float(n - k)))
    return round(lo, 6), round(hi, 6)


def build_fresh_crossed_design_spec(n_groups: int = 20) -> list[dict[str, Any]]:
    """Construct exact orthogonally balanced `n_groups x 8` crossed design across pitch, dir, overlap, scenario, family."""
    scenario_pool = (
        ("clean_28um", dict(correct_jump_um=0.0, wrong_jump_um=28.0, noise_std=0.40)),
        ("near_tolerance", dict(correct_jump_um=17.0, wrong_jump_um=30.0, noise_std=0.38)),
        ("subpixel_shifts", dict(correct_jump_um=11.3, wrong_jump_um=29.4, noise_std=0.40)),
        ("rotations_warps", dict(correct_jump_um=0.0, wrong_jump_um=0.0, bg_rot_rad=0.10, tgt_local_rot_rad=math.radians(11.5), tgt_local_shear=0.09, wrong_local_rot_rad=math.radians(17.5), wrong_local_shear=0.14, bg_warp_amp_um=10.0, noise_std=0.34)),
        ("unequal_sampling", dict(correct_jump_um=6.0, wrong_jump_um=33.0, sample_pitch_b_factor=1.24, noise_std=0.38)),
        ("gaps", dict(correct_jump_um=5.0, wrong_jump_um=34.0, gap_frac=0.30, noise_std=0.38)),
        ("folds", dict(correct_jump_um=4.0, wrong_jump_um=34.0, fold_z_amp_um=24.0, fold_lat_amp_um=26.0, noise_std=0.38)),
        ("repeated_fibers", dict(correct_jump_um=0.0, wrong_jump_um=56.0, period_um=56.0, noise_std=0.35)),
        ("weak_texture", dict(correct_jump_um=0.0, wrong_jump_um=35.0, contrast_scale=0.28, noise_std=1.00)),
        ("small_target", dict(correct_jump_um=4.0, wrong_jump_um=31.0, noise_std=0.42)),
    )
    specs: list[dict[str, Any]] = []
    for g in range(int(n_groups)):
        sg = f"FRESH_R10_5_G{g:02d}"
        for c_idx in range(8):
            pitch = (8.640, 9.362)[c_idx & 1]
            direction = ("A_to_B", "B_to_A")[(c_idx >> 1) & 1]
            dz = (2.50, 0.85)[(c_idx >> 2) & 1]
            sc_idx = (g + 3 * c_idx) % 10
            sc_name, base_kw = scenario_pool[sc_idx]
            kw = dict(base_kw)
            if sc_name == "repeated_fibers":
                fam = "F5_periodic_ribbed"
                per = (48.0, 56.0)[(g // 10) % 2]
                kw["period_um"] = per
                kw["wrong_jump_um"] = per
            elif sc_name == "weak_texture":
                fam = "F6_low_snr_faint"
            else:
                fam = ("F3_voronoi_cellular", "F4_bandpass_warped")[((g // 10) + c_idx) % 2]
            t_shape = ("disk", "strip", "l_shape")[(g + 5 * c_idx) % 3]
            if sc_name == "small_target":
                t_radius = (56.0, 62.0)[(g // 10) % 2]
            elif sc_name == "rotations_warps":
                t_radius = 105.0
                sgn = 1.0 if ((g + c_idx) % 2 == 0) else -1.0
                kw["tgt_local_rot_rad"] = abs(float(kw["tgt_local_rot_rad"])) * sgn
                kw["wrong_local_rot_rad"] = abs(float(kw["wrong_local_rot_rad"])) * sgn
            else:
                t_radius = (85.0, 105.0)[(g + c_idx) % 2]
            specs.append({
                "source_group": sg,
                "g_idx": g,
                "c_idx": c_idx,
                "pair_id": f"{sg}_c{c_idx}_{sc_name}",
                "scenario": sc_name,
                "texture_family": fam,
                "pitch_um": pitch,
                "direction": direction,
                "delta_z_voxels": dz,
                "target_shape": t_shape,
                "target_radius_um": t_radius,
                "kwargs": kw,
            })
    return specs


def summarize_fresh_benchmark_with_group_bounds(
    draw_rows: Sequence[Mapping[str, Any]],
    *,
    stratum_name: str = "all",
) -> dict[str, Any]:
    """Report hard decisions, Clopper-Pearson group bounds, paired source diffs & SEPARATE ranking curves."""
    groups = sorted({str(r["source_group"]) for r in draw_rows})
    n_groups = len(groups)
    hard_decisions: dict[str, Any] = {}
    ranking_matched_cov: dict[str, Any] = {}

    for m in METHOD_ARMS_ORDER:
        sub = [r for r in draw_rows if r["method"] == m]
        n_tot = len(sub)
        corr = [r for r in sub if r["truth_type"] == "CORRECT"]
        wrong = [r for r in sub if r["truth_type"] == "WRONG"]
        unrel = [r for r in sub if r["truth_type"] == "NO_CORRESPONDENCE"]
        corresp = corr + wrong

        sup_all = [r for r in sub if r["verdict"] == "SUPPORT"]
        sup_corr = [r for r in corr if r["verdict"] == "SUPPORT"]
        sup_wrong = [r for r in wrong if r["verdict"] == "SUPPORT"]
        sup_unrel = [r for r in unrel if r["verdict"] == "SUPPORT"]
        sup_corresp = sup_corr + sup_wrong

        # Group-level binary indicators: did source group g have >=1 wrong support / >=1 unrel support / >=1 any bad?
        g_wrong = sum(1 for g in groups if any(r["verdict"] == "SUPPORT" for r in wrong if r["source_group"] == g))
        g_unrel = sum(1 for g in groups if any(r["verdict"] == "SUPPORT" for r in unrel if r["source_group"] == g))
        g_any_bad = sum(
            1 for g in groups if any(r["verdict"] == "SUPPORT" and r["truth_type"] != "CORRECT" for r in sub if r["source_group"] == g)
        )

        # Interval coverage & straddle audit on observable corresponding cases
        ci_rows = [
            r for r in corresp
            if r["error_ci_low_um"] is not None and r["error_ci_high_um"] is not None and r["true_median_error_um"] is not None
        ]
        ci_cov_n = sum(
            1 for r in ci_rows if float(r["error_ci_low_um"]) <= float(r["true_median_error_um"]) <= float(r["error_ci_high_um"])
        )
        straddle_contra = sum(
            1
            for r in sub
            if r["error_ci_low_um"] is not None
            and r["error_ci_high_um"] is not None
            and float(r["error_ci_low_um"]) <= SYNTH_TRUTH_TOL_UM <= float(r["error_ci_high_um"])
            and r["verdict"] == "CONTRADICT"
        )
        absent_calls = sum(1 for r in sub if "ABSENT" in str(r["reason"]))
        unavail = sum(1 for r in sub if int(r["n_valid_overlap"]) < 64)
        errs_acc = [float(r["true_median_error_um"]) for r in sup_corresp if r["true_median_error_um"] is not None]

        hard_decisions[m] = {
            "stratum": stratum_name,
            "n_total": n_tot,
            "n_groups": n_groups,
            "n_support_all": len(sup_all),
            "coverage_all": round(len(sup_all) / max(1, n_tot), 4),
            "n_correct": len(corr),
            "n_correct_supported": len(sup_corr),
            "correct_retention_rate": round(len(sup_corr) / max(1, len(corr)), 4),
            "n_wrong": len(wrong),
            "n_wrong_supported": len(sup_wrong),
            "wrong_support_rate": round(len(sup_wrong) / max(1, len(wrong)), 4),
            "wrong_groups_affected": g_wrong,
            "wrong_group_upper95_clopper_pearson": _clopper_pearson_group_upper_95(g_wrong, n_groups),
            "wrong_group_ci95_two_sided": list(_clopper_pearson_two_sided_95(g_wrong, n_groups)),
            "n_unrelated": len(unrel),
            "n_unrelated_supported": len(sup_unrel),
            "unrelated_support_rate": round(len(sup_unrel) / max(1, len(unrel)), 4),
            "unrelated_groups_affected": g_unrel,
            "unrelated_group_upper95_clopper_pearson": _clopper_pearson_group_upper_95(g_unrel, n_groups),
            "unrelated_group_ci95_two_sided": list(_clopper_pearson_two_sided_95(g_unrel, n_groups)),
            "any_bad_groups_affected": g_any_bad,
            "any_bad_group_upper95_clopper_pearson": _clopper_pearson_group_upper_95(g_any_bad, n_groups),
            "total_bad_per_support": round((len(sup_wrong) + len(sup_unrel)) / len(sup_all), 4) if sup_all else None,
            "n_contradict": sum(1 for r in sub if r["verdict"] == "CONTRADICT"),
            "n_abstain": sum(1 for r in sub if r["verdict"] == "ABSTAIN"),
            "n_unavailable_lt64": unavail,
            "abstain_reasons": dict(Counter(str(r["reason"]) for r in sub if r["verdict"] == "ABSTAIN")),
            "ci_n_intervals": len(ci_rows),
            "ci_covered": ci_cov_n,
            "ci_empirical_coverage": round(ci_cov_n / len(ci_rows), 4) if ci_rows else None,
            "ci_straddles_25um_but_contradict": straddle_contra,
            "absent_correspondence_calls": absent_calls,
            "accepted_med_err_um": round(float(np.median(errs_acc)), 4) if errs_acc else None,
            "accepted_p95_err_um": round(float(np.percentile(errs_acc, 95.0)), 4) if errs_acc else None,
        }

        # SEPARATE score-ranking / matched-coverage curves (never conflated with hard decisions!)
        ranked = sorted(sub, key=lambda r: -(float(r["calibrated_score"]) if r["calibrated_score"] is not None else 0.0))
        mc: dict[str, Any] = {}
        for cov_frac in (0.20, 0.25, 0.30):
            k = max(1, int(round(cov_frac * n_tot)))
            top_k = ranked[:k]
            mc[f"cov_{int(cov_frac * 100)}pct_k{k}"] = {
                "k": k,
                "correct": sum(1 for r in top_k if r["truth_type"] == "CORRECT"),
                "wrong": sum(1 for r in top_k if r["truth_type"] == "WRONG"),
                "unrelated": sum(1 for r in top_k if r["truth_type"] == "NO_CORRESPONDENCE"),
                "bad_per_k": round(sum(1 for r in top_k if r["truth_type"] != "CORRECT") / k, 4),
                "outside_native_support": sum(1 for r in top_k if r["verdict"] != "SUPPORT"),
                "tied_at_cutoff": bool(k < n_tot and ranked[k]["calibrated_score"] == ranked[k - 1]["calibrated_score"]),
            }
        ranking_matched_cov[m] = mc

    # Paired within-source uncertainty vs baseline `exp_c3b_buffered_quad_pcentered`
    paired_vs_exp_c3b: dict[str, Any] = {}
    base_m = "exp_c3b_buffered_quad_pcentered"
    for m in ("exp_raw_quad_pcentered", "exp_a3_calibrated", "exp_a4_calibrated", "exp_a3_a4_consensus", "ref_cosci_a3_ambiguity", "ref_cosci_a4_joint_affine"):
        d_bad: list[float] = []
        d_ret: list[float] = []
        for g in groups:
            sb = [r for r in draw_rows if r["method"] == base_m and r["source_group"] == g]
            sm = [r for r in draw_rows if r["method"] == m and r["source_group"] == g]
            bad_b = sum(1 for r in sb if r["verdict"] == "SUPPORT" and r["truth_type"] != "CORRECT")
            bad_m = sum(1 for r in sm if r["verdict"] == "SUPPORT" and r["truth_type"] != "CORRECT")
            ret_b = sum(1 for r in sb if r["verdict"] == "SUPPORT" and r["truth_type"] == "CORRECT")
            ret_m = sum(1 for r in sm if r["verdict"] == "SUPPORT" and r["truth_type"] == "CORRECT")
            d_bad.append(float(bad_m - bad_b))
            d_ret.append(float(ret_m - ret_b))
        mb, sb_sd = float(np.mean(d_bad)), float(np.std(d_bad, ddof=1)) if n_groups > 1 else 0.0
        mr, sr_sd = float(np.mean(d_ret)), float(np.std(d_ret, ddof=1)) if n_groups > 1 else 0.0
        t_crit = float(stats.t.ppf(0.975, df=max(1, n_groups - 1)))
        se_b = sb_sd / math.sqrt(max(1, n_groups))
        se_r = sr_sd / math.sqrt(max(1, n_groups))
        paired_vs_exp_c3b[m] = {
            "baseline": base_m,
            "mean_delta_bad_supports_per_group": round(mb, 4),
            "ci95_delta_bad_per_group": [round(mb - t_crit * se_b, 4), round(mb + t_crit * se_b, 4)],
            "mean_delta_correct_supports_per_group": round(mr, 4),
            "ci95_delta_correct_per_group": [round(mr - t_crit * se_r, 4), round(mr + t_crit * se_r, 4)],
        }

    return {
        "stratum": stratum_name,
        "n_groups": n_groups,
        "hard_decisions_operating_points": hard_decisions,
        "separate_score_ranking_matched_coverage": ranking_matched_cov,
        "paired_within_source_vs_exp_c3b": paired_vs_exp_c3b,
    }


def run_fresh_crossed_source_groups_once(
    *,
    base_seed: int = 105000,
    n_groups: int = 20,
) -> dict[str, Any]:
    """Section 5.3: evaluate frozen comparison ONCE on `n_groups` fresh orthogonally crossed source groups."""
    specs = build_fresh_crossed_design_spec(n_groups=n_groups)
    # Assert exact factorial balance BEFORE running (fixing R141/147/153!)
    sc_p = Counter((s["scenario"], s["pitch_um"]) for s in specs)
    fam_p = Counter((s["texture_family"], s["pitch_um"]) for s in specs)
    sc_d = Counter((s["scenario"], s["direction"]) for s in specs)
    sc_o = Counter((s["scenario"], s["delta_z_voxels"]) for s in specs)
    for sc in {s["scenario"] for s in specs}:
        assert sc_p[(sc, 8.640)] == sc_p[(sc, 9.362)] > 0, f"Unbalanced pitch for {sc}"
        assert sc_d[(sc, "A_to_B")] == sc_d[(sc, "B_to_A")] > 0, f"Unbalanced dir for {sc}"
        assert sc_o[(sc, 2.50)] == sc_o[(sc, 0.85)] > 0, f"Unbalanced overlap for {sc}"
    for fam in {s["texture_family"] for s in specs}:
        assert fam_p[(fam, 8.640)] == fam_p[(fam, 9.362)] > 0, f"Unbalanced pitch for {fam}"

    draw_rows: list[dict[str, Any]] = []
    ring_neg_ctrl_rows: list[dict[str, Any]] = []
    max_ov_buf = max_ov_ring = 0
    case_counter = 0
    t0 = time.perf_counter()

    for sp in specs:
        packs = generate_balanced_3d_paired_cases(
            seed=int(base_seed) + sp["g_idx"] * 1000 + sp["c_idx"] * 37,
            source_group=sp["source_group"],
            pair_id=sp["pair_id"],
            split="fresh_heldout_once",
            texture_family=sp["texture_family"],
            scenario=sp["scenario"],
            direction=sp["direction"],
            pitch_um=sp["pitch_um"],
            target_shape=sp["target_shape"],
            target_radius_um=sp["target_radius_um"],
            delta_z_voxels=sp["delta_z_voxels"],
            include_unrelated=True,
            **sp["kwargs"],
        )
        for pk in packs:
            c = pk["case"]
            max_ov_buf = max(max_ov_buf, int(pk["v_fit_buffered_target_overlap"]))
            max_ov_ring = max(max_ov_ring, int(pk["ring_audit"]["v_fit_ring_overlap"]))
            ev = evaluate_all_arms_on_sampled_surfaces(
                c.surface_src, c.surface_dst, c.target_mask, c.proposal,
                surrogate_seed=int(base_seed) + 500000 + case_counter,
                src_buffered_mask=pk["buffered_src_mask"],
                dst_buffered_mask=pk["buffered_dst_mask"],
                cosci_case_for_ref=c,
            )
            te = None if (not np.isfinite(c.truth.true_median_error_um)) else round(float(c.truth.true_median_error_um), 4)
            tp95 = None if (not np.isfinite(c.truth.true_p95_error_um)) else round(float(c.truth.true_p95_error_um), 4)
            ring_ok = bool(
                np.isfinite(c.reserved_ring_zncc)
                and c.reserved_ring_zncc >= B2_MIN_HELDOUT_ZNCC
                and np.isfinite(c.reserved_ring_shift_um)
                and c.reserved_ring_shift_um <= SYNTH_TRUTH_TOL_UM
            )
            ring_neg_ctrl_rows.append({
                "case_id": c.case_id,
                "source_group": c.source_group,
                "truth_type": c.truth.case_type,
                "v_fit_ring_overlap": int(pk["ring_audit"]["v_fit_ring_overlap"]),
                "reserved_ring_support": ring_ok,
            })
            for m in METHOD_ARMS_ORDER:
                a = ev["arms"][m]
                draw_rows.append({
                    "case_id": c.case_id,
                    "source_group": c.source_group,
                    "pair_id": c.pair_id,
                    "scenario": c.scenario,
                    "texture_family": c.texture_family,
                    "pitch_um": c.pitch_um,
                    "direction": c.direction,
                    "delta_z_voxels": c.delta_z_voxels,
                    "target_shape": c.target_shape,
                    "target_radius_um": c.target_radius_um,
                    "truth_type": c.truth.case_type,
                    "true_median_error_um": te,
                    "true_p95_error_um": tp95,
                    "n_target_pixels": int(c.truth.n_target_pixels),
                    "n_observable_landmarks": int(c.truth.n_observable_landmarks),
                    "lost_support_frac": round(float(c.truth.lost_support_frac), 4),
                    "inv_residual_max_um": round(float(c.truth.inv_residual_max_um), 8),
                    "v_fit_buffered_overlap": int(pk["v_fit_buffered_target_overlap"]),
                    "v_fit_ring_overlap": int(pk["ring_audit"]["v_fit_ring_overlap"]),
                    "method": m,
                    "verdict": a["verdict"],
                    "reason": a["reason"],
                    "calibrated_score": a["calibrated_score"],
                    "error_estimate_um": a["error_estimate_um"],
                    "error_ci_low_um": a["error_ci_low_um"],
                    "error_ci_high_um": a["error_ci_high_um"],
                    "corr_at_proposal": a["corr_at_proposal"],
                    "corr_peak": a["corr_peak"],
                    "peak_shift_um": a["peak_shift_um"],
                    "n_valid_overlap": int(a["n_valid_overlap"]),
                    "peak_censored": bool(a.get("peak_censored", False)),
                    "rho_signed_op_exact": float(a.get("rho_signed_op_exact", 0.0)),
                    "v421_unsigned_agg_cosine": a.get("v421_unsigned_agg_cosine"),
                    "shared_operator_voxels": int(a.get("shared_operator_voxels", 0)),
                })
            case_counter += 1
        if (sp["c_idx"] == 7) and ((sp["g_idx"] + 1) % 5 == 0):
            print(f"[r10.5] Fresh crossed sources: {sp['g_idx'] + 1}/{n_groups} groups ({case_counter} targets, {time.perf_counter() - t0:.1f}s)", flush=True)

    assert max_ov_buf == 0 and max_ov_ring == 0
    strata = {
        "all_480": summarize_fresh_benchmark_with_group_bounds(draw_rows, stratum_name="all_480"),
        "separated_dz2p5_240": summarize_fresh_benchmark_with_group_bounds(
            [r for r in draw_rows if float(r["delta_z_voxels"]) > 1.5], stratum_name="separated_dz2p5_240"
        ),
        "overlapping_dz0p85_240": summarize_fresh_benchmark_with_group_bounds(
            [r for r in draw_rows if float(r["delta_z_voxels"]) <= 1.5], stratum_name="overlapping_dz0p85_240"
        ),
    }
    ring_summary = {
        "max_v_fit_ring_overlap": max(r["v_fit_ring_overlap"] for r in ring_neg_ctrl_rows),
        "correct_support": sum(1 for r in ring_neg_ctrl_rows if r["truth_type"] == "CORRECT" and r["reserved_ring_support"]),
        "wrong_support": sum(1 for r in ring_neg_ctrl_rows if r["truth_type"] == "WRONG" and r["reserved_ring_support"]),
        "unrelated_support": sum(1 for r in ring_neg_ctrl_rows if r["truth_type"] == "NO_CORRESPONDENCE" and r["reserved_ring_support"]),
        "n_total": len(ring_neg_ctrl_rows),
    }
    return {
        "base_seed": base_seed,
        "n_groups": n_groups,
        "n_triples": len(specs),
        "n_unique_targets": case_counter,
        "max_fit_buffered_overlap": max_ov_buf,
        "max_fit_ring_overlap": max_ov_ring,
        "design_balance": {
            "scenario_pitch": {f"{k[0]}|{k[1]}": v for k, v in sorted(sc_p.items())},
            "family_pitch": {f"{k[0]}|{k[1]}": v for k, v in sorted(fam_p.items())},
        },
        "independent_reserved_ring_negative_control": ring_summary,
        "strata": strata,
        "draw_rows": draw_rows,
    }


def run_balanced_separating_tests_s1_s2(*, seed: int = 105900) -> dict[str, Any]:
    """Fix R716: score BOTH CORRECT and WRONG rotation/shear members across both pitches and both directions."""
    rows: list[dict[str, Any]] = []
    idx = 0
    for pitch in (8.640, 9.362):
        for direction in ("A_to_B", "B_to_A"):
            for rep in range(2):
                sgn = 1.0 if rep == 0 else -1.0
                packs = generate_balanced_3d_paired_cases(
                    seed=seed + idx * 17, source_group=f"SEP_S1_{idx}", pair_id=f"SEP_S1_{idx}",
                    split="fresh_separating", texture_family="F3_voronoi_cellular", scenario="s1_rot_shear_both",
                    direction=direction, pitch_um=pitch, target_shape="disk", target_radius_um=115.0,
                    correct_jump_um=0.0, wrong_jump_um=0.0,
                    tgt_local_rot_rad=math.radians(12.0) * sgn, tgt_local_shear=0.09,
                    wrong_local_rot_rad=math.radians(16.5) * sgn, wrong_local_shear=0.13,
                    noise_std=0.30, include_unrelated=False, delta_z_voxels=2.5,
                )
                for pk in packs:
                    c = pk["case"]
                    ev = evaluate_all_arms_on_sampled_surfaces(
                        c.surface_src, c.surface_dst, c.target_mask, c.proposal,
                        surrogate_seed=seed + 500 + idx * 3 + (0 if c.truth.case_type == "CORRECT" else 1),
                        src_buffered_mask=pk["buffered_src_mask"], dst_buffered_mask=pk["buffered_dst_mask"],
                        cosci_case_for_ref=c,
                    )
                    rows.append({
                        "test_id": "S1_rot_shear_balanced",
                        "pitch_um": pitch,
                        "direction": direction,
                        "rep": rep,
                        "truth_type": c.truth.case_type,
                        "true_median_error_um": round(float(c.truth.true_median_error_um), 4),
                        "verdicts": {m: ev["arms"][m]["verdict"] for m in ("ref_cosci_a3_ambiguity", "ref_cosci_a4_joint_affine", "exp_c3b_buffered_quad_pcentered", "exp_a3_calibrated", "exp_a4_calibrated", "exp_a3_a4_consensus")},
                    })
                idx += 1
    summary = {}
    for tt in ("CORRECT", "WRONG"):
        sub = [r for r in rows if r["truth_type"] == tt]
        summary[tt] = {
            "n": len(sub),
            "pitches": dict(Counter(r["pitch_um"] for r in sub)),
            "directions": dict(Counter(r["direction"] for r in sub)),
            "support_counts": {
                m: sum(1 for r in sub if r["verdicts"][m] == "SUPPORT")
                for m in ("ref_cosci_a3_ambiguity", "ref_cosci_a4_joint_affine", "exp_c3b_buffered_quad_pcentered", "exp_a3_calibrated", "exp_a4_calibrated", "exp_a3_a4_consensus")
            },
        }
    return {"seed": seed, "n_cases": len(rows), "summary": summary, "rows": rows}


def _peak_rss_mb() -> float:
    """Return OS process peak RSS in MiB, safely unpacking `(peak_rss_kib, succeeded)`."""
    res = op10b._collect_process_peak_rss_kb()
    if isinstance(res, tuple):
        kb, ok = res[0], bool(res[1])
        return float(kb) / 1024.0 if (ok and int(kb) > 0) else 0.0
    kb_val = float(res)
    return kb_val / 1024.0 if kb_val > 0.0 else 0.0


def measure_standalone_end_to_end_runtime_and_rss(*, seed: int = 105999) -> dict[str, Any]:
    """Fix R851: standalone end-to-end timing + tracemalloc + actual OS process peak RSS across target sizes."""
    cv = load_coscientist_verifier_readonly()
    cfg_ref = cv.FrozenVerifierConfig()
    rows: list[dict[str, Any]] = []
    for rad in (55.0, 95.0, 130.0):
        pk = generate_balanced_3d_paired_cases(
            seed=seed + int(rad), source_group="PROF", pair_id=f"PROF_{int(rad)}", split="profile",
            texture_family="F3_voronoi_cellular", scenario="profile", direction="A_to_B", pitch_um=8.640,
            target_radius_um=rad, include_unrelated=False, delta_z_voxels=2.5,
        )[0]
        c = pk["case"]
        b_src, b_dst = pk["buffered_src_mask"], pk["buffered_dst_mask"]

        def _bench_standalone(fn: Any, reps: int = 3) -> Tuple[float, float, float]:
            ms_list, tm_list, rss_list = [], [], []
            for _ in range(reps):
                tracemalloc.start()
                t0 = time.perf_counter()
                fn()
                dt = (time.perf_counter() - t0) * 1000.0
                _, pk_b = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                rss_mb = _peak_rss_mb()
                ms_list.append(dt)
                tm_list.append(pk_b / (1024.0 * 1024.0))
                rss_list.append(rss_mb)
            return round(float(np.median(ms_list)), 2), round(float(np.max(tm_list)), 3), round(float(np.max(rss_list)), 2)

        def _run_exp_raw() -> Any:
            s = _evaluate_buffered_zncc_surface_harmonized(cv, c.surface_src, c.surface_dst, c.target_mask, c.proposal, use_dog=False, src_filter_mask=b_src, dst_filter_mask=b_dst)
            pk_r = _extract_quad_peak_with_edge_audit(cv, s["zncc_grid"], s["offsets_1d"], s["step_um"], s["center_idx"], s["n_ov_grid"])
            return _pack_exp_quad_arm("exp_raw_quad_pcentered", s, pk_r, rho_signed_op=0.0, shared_voxels=0)

        def _run_exp_c3b() -> Any:
            s = _evaluate_buffered_zncc_surface_harmonized(cv, c.surface_src, c.surface_dst, c.target_mask, c.proposal, use_dog=True, src_filter_mask=b_src, dst_filter_mask=b_dst)
            pk_d = _extract_quad_peak_with_edge_audit(cv, s["zncc_grid"], s["offsets_1d"], s["step_um"], s["center_idx"], s["n_ov_grid"])
            return _pack_exp_quad_arm("exp_c3b_buffered_quad_pcentered", s, pk_d, rho_signed_op=0.0, shared_voxels=0)

        def _run_exp_a3_a4() -> Any:
            s = _evaluate_buffered_zncc_surface_harmonized(cv, c.surface_src, c.surface_dst, c.target_mask, c.proposal, use_dog=True, src_filter_mask=b_src, dst_filter_mask=b_dst)
            pk_d = _extract_quad_peak_with_edge_audit(cv, s["zncc_grid"], s["offsets_1d"], s["step_um"], s["center_idx"], s["n_ov_grid"])
            return _evaluate_exp_a3_a4_with_matched_null_search(cv, c.surface_src, c.surface_dst, s, pk_d, surrogate_seed=1, rho_signed_op=0.0, shared_voxels=0)

        for mname, fn in (
            ("exp_raw_quad_pcentered_standalone", _run_exp_raw),
            ("exp_c3b_buffered_quad_standalone", _run_exp_c3b),
            ("exp_a3_a4_matched_null_standalone", _run_exp_a3_a4),
            ("ref_cosci_all_methods_standalone", lambda: cv.run_all_methods_on_case(c, cfg_ref, n_surrogates=64, surrogate_seed=1)),
        ):
            med_ms, tm_mb, rss_mb = _bench_standalone(fn)
            rows.append({
                "target_radius_um": rad,
                "n_target_pixels": int(np.count_nonzero(c.target_mask)),
                "method": mname,
                "median_runtime_ms": med_ms,
                "tracemalloc_peak_mb": tm_mb,
                "process_peak_rss_mb": rss_mb,
            })
    return {"seed": seed, "rows": rows}
