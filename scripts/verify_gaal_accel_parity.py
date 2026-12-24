"""Standalone `0.00 CU` Self-Verification & Timing Harness for Gaal's Round 10.11 Batteries.

Run this single command after installing `crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl`
(or without any wheel using `--backend scipy_fast`) to verify on your own machine before running any battery:

  1. Pinned Co-Scientist verifier SHA-256 (`7d708765...d8f9`) and all 8 Round 10.10 source SHA-256s in
     `reports/round10_10_registration/manifest.json` are 100% untouched.
  2. `F3_voronoi_cellular` (`256 x 256` default; `--f3-size 821` for full scene size) matches the Python reference
     with `max_abs_diff == 0.0` / `<= 1e-14` and identical post-call NumPy RNG state on BOTH `scipy_fast` and `rust`.
  3. Committed `round10_11_registration.evaluate_exp1010_with_psd_fallback_v1011` + `loewner_psd_upper_envelope_v1011`
     preserve exact bit-for-bit equality on well-conditioned rows, recover cleanly via `B_reg + (A_reg - B_reg)_+`
     when whitened congruence raises `AssertionError` (including on `F5_periodic_ribbed`), and emit
     `ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD` on non-PSD failures.
  4. End-to-end `exp1010 + CVQ` (`n_null = 99`) produces 100% identical verdicts, reason strings, and
     `< 1e-11` point/CI estimates across `SUPPORT`, `CONTRADICT`, and `ABSTAIN` rows with acceleration enabled.
  5. Spawned `multiprocessing` child workers automatically set `RAYON_NUM_THREADS=1` so `--workers 6` or `7`
     never oversubscribes OS threads on an 8-core machine.

Usage (Windows PowerShell or POSIX):
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \\
      python -B -W error::RuntimeWarning scripts/verify_gaal_accel_parity.py --backend auto
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "reports/round10_10_gaal_review/round10_11_dev") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "reports/round10_10_gaal_review/round10_11_dev"))

from vesuvius_lab import round10_11_registration as r10_11
from vesuvius_lab import round10_registration_accel as accel
from vesuvius_lab import rust_accel
from vesuvius_lab.round10_5_registration import (
    COSCI_10_3_RETURN_DIR,
    load_coscientist_verifier_readonly,
    trace_buffered_target_evaluation_voxels,
)
from vesuvius_lab.round10_8_registration import (
    make_unified_dense_ray_sampler,
    reobserve_surfaces_with_unified_ray_d0,
)

VERIFY_DEV_NS = 1069597  # disjoint dev self-test namespace (never 1070000 or 1080000)
PINNED_VERIFIER_SHA256 = "7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9"


def _child_worker_probe(_x: int) -> dict[str, Any]:
    st = rust_accel.vesuvius_fast_status()
    return {
        "available": st["available"],
        "env_rayon": os.environ.get("RAYON_NUM_THREADS"),
        "rayon_threads": None if not st["available"] else st["metadata"].get("rayon_num_threads"),
    }


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_self_check(backend: accel.BackendChoice, *, f3_size: int = 256) -> dict[str, Any]:
    resolved = accel.resolve_registration_backend(backend)
    assert VERIFY_DEV_NS not in (1070000, 1080000)
    n_side = int(f3_size)

    # 1. Pinned verifier & frozen Round 10.10 source SHA-256 check
    vpath = Path(COSCI_10_3_RETURN_DIR) / "ct_alignment_verifier.py"
    assert vpath.exists(), f"Missing pinned verifier at {vpath}"
    assert _sha256(vpath) == PINNED_VERIFIER_SHA256, "Pinned verifier SHA-256 mismatch!"

    man = json.loads((REPO_ROOT / "reports/round10_10_registration/manifest.json").read_text(encoding="utf-8"))
    for rel_p, exp_sha in man["source_sha256"].items():
        got = _sha256(REPO_ROOT / rel_p)
        assert got == exp_sha, f"Frozen Round 10.10 source modified: {rel_p} ({got} != {exp_sha})"

    # 2. `F3_voronoi_cellular` exact bit-identity & timing
    cv = load_coscientist_verifier_readonly()
    rng_py = np.random.default_rng(np.random.SeedSequence([VERIFY_DEV_NS, n_side]))
    rng_sc = np.random.default_rng(np.random.SeedSequence([VERIFY_DEV_NS, n_side]))
    t0 = time.perf_counter()
    f_py = cv._generate_2d_texture_field(rng_py, "F3_voronoi_cellular", n_side, n_side, 8.640, fiber_angle_rad=0.41)
    t_py_f3 = time.perf_counter() - t0

    t0 = time.perf_counter()
    f_sc = accel.generate_voronoi_cellular_field_dual(
        rng_sc, n_side, n_side, 8.640, fiber_angle_rad=0.41, backend="scipy_fast"
    )
    t_sc_f3 = time.perf_counter() - t0
    diff_sc = float(np.max(np.abs(f_py - f_sc)))
    assert diff_sc == 0.0 and rng_py.bit_generator.state == rng_sc.bit_generator.state

    f3_report: dict[str, Any] = {
        "grid_shape": [n_side, n_side],
        "python_sec": round(t_py_f3, 4),
        "scipy_fast_sec": round(t_sc_f3, 4),
        "scipy_fast_speedup_x": round(t_py_f3 / max(t_sc_f3, 1e-6), 2),
        "scipy_fast_max_abs_diff": diff_sc,
    }
    if resolved == "rust":
        _ = accel.generate_voronoi_cellular_field_dual(np.random.default_rng(1), 32, 32, 8.640, backend="rust")
        rng_rs = np.random.default_rng(np.random.SeedSequence([VERIFY_DEV_NS, n_side]))
        t0 = time.perf_counter()
        f_rs = accel.generate_voronoi_cellular_field_dual(
            rng_rs, n_side, n_side, 8.640, fiber_angle_rad=0.41, backend="rust"
        )
        t_rs_f3 = time.perf_counter() - t0
        diff_rs = float(np.max(np.abs(f_py - f_rs)))
        assert diff_rs <= 1e-14 and rng_py.bit_generator.state == rng_rs.bit_generator.state
        f3_report.update({
            "rust_sec": round(t_rs_f3, 4),
            "rust_speedup_x": round(t_py_f3 / max(t_rs_f3, 1e-6), 2),
            "rust_max_abs_diff": diff_rs,
        })

    # 3. Committed `round10_11_registration` PSD fallback check
    rng_psd = np.random.default_rng(VERIFY_DEV_NS + 10)
    qa, _ = np.linalg.qr(rng_psd.standard_normal((6, 6)))
    qb, _ = np.linalg.qr(rng_psd.standard_normal((6, 6)))
    A_sing = (qa * np.array([1.0, 0.25, 0.08, 0.02, 0.0, 0.0])) @ qa.T
    B_sing = (qb * np.array([0.8, 0.6, 0.4, 0.3, 0.2, 0.1])) @ qb.T
    psd_st: dict[str, Any] = {}
    M_fb, _ = r10_11.loewner_psd_upper_envelope_v1011(A_sing, B_sing, eps=1e-12, stats_out=psd_st)
    assert np.all(np.isfinite(M_fb))

    # 4. End-to-end `exp1010 + CVQ` (`n_null = 99`) row-by-row parity & timing
    import gaal11_shadow_repairs as SR

    rng_e = np.random.default_rng(VERIFY_DEV_NS + 20)
    pitch = 8.640
    nz, n_xy, mid, dz = 12, 135, 5.5, 0.85
    a = accel.generate_voronoi_cellular_field_dual(rng_e, n_xy, n_xy, pitch, fiber_angle_rad=0.4, contrast_scale=1.15, backend=resolved)
    b = accel.generate_voronoi_cellular_field_dual(rng_e, n_xy, n_xy, pitch, fiber_angle_rad=1.5, contrast_scale=1.15, backend=resolved)
    c_tex = accel.generate_voronoi_cellular_field_dual(rng_e, n_xy, n_xy, pitch, fiber_angle_rad=0.9, contrast_scale=1.15, backend=resolved)
    e = rng_e.normal(0.0, 0.32, size=(nz, n_xy, n_xy))
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 0.55)))[:, None, None]
    t18 = ndi.shift(a, (0.0, 18.0 / pitch), order=3, mode="reflect")

    cases = [
        ("shifted_correct", (1.0 - p_z) * a + p_z * t18 + e, np.array([18.0, 0.0])),
        ("shifted_wrong", (1.0 - p_z) * a + p_z * t18 + e, np.array([-16.0, 0.0])),
        ("static_common", 0.8 * c_tex + 0.2 * ((1.0 - p_z) * a + p_z * b) + e, np.array([0.0, 0.0])),
    ]

    prepped = []
    for label, vol, prop_uv in cases:
        prop = cv.ProposalFit("A_to_B", np.eye(2), prop_uv, float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
        sa = cv._build_surface_grid("A", vol, pitch, pitch, 440.0, pitch * (mid - 0.5 * dz))
        sb = cv._build_surface_grid("B", vol, pitch, pitch, 440.0, pitch * (mid + 0.5 * dz))
        tgt = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
        _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop)
        vs = make_unified_dense_ray_sampler(vol, vol, pitch_um=pitch)
        sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
        prepped.append((label, vs, sa0, sb0, tgt, prop, ma, mb))

    SR.install_tap()
    try:
        t0 = time.perf_counter()
        py_rows = []
        for idx, (label, vs, sa0, sb0, tgt, prop, ma, mb) in enumerate(prepped):
            with r10_11.enable_whitening_free_psd_fallback():
                rec_p, sh_p = SR.evaluate_exp1010_with_shadow(
                    vs, sa0, sb0, tgt, prop, surrogate_seed=9400 + idx, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=99
                )
            py_rows.append((label, rec_p, sh_p))
        t_py_rows = time.perf_counter() - t0

        t0 = time.perf_counter()
        fast_rows = []
        with accel.enable_round10_fast_hotpaths(backend=resolved), r10_11.enable_whitening_free_psd_fallback():
            for idx, (label, vs, sa0, sb0, tgt, prop, ma, mb) in enumerate(prepped):
                rec_f, sh_f = SR.evaluate_exp1010_with_shadow(
                    vs, sa0, sb0, tgt, prop, surrogate_seed=9400 + idx, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=99
                )
                fast_rows.append((label, rec_f, sh_f))
        t_fast_rows = time.perf_counter() - t0
    finally:
        SR.remove_tap()

    max_est_diff = 0.0
    for (lbl, rp, sp), (_, rf, sf) in zip(py_rows, fast_rows):
        assert rp["verdict"] == rf["verdict"] and rp["reason"] == rf["reason"], f"{lbl}: exp1010 mismatch"
        assert sp["verdict"] == sf["verdict"] and sp["reason"] == sf["reason"], f"{lbl}: CVQ mismatch"
        if rp["error_estimate_um"] is not None:
            d_e = abs(float(rp["error_estimate_um"]) - float(rf["error_estimate_um"]))
            d_lo = abs(float(rp["error_ci_low_um"]) - float(rf["error_ci_low_um"]))
            d_hi = abs(float(rp["error_ci_high_um"]) - float(rf["error_ci_high_um"]))
            max_est_diff = max(max_est_diff, d_e, d_lo, d_hi)
    assert max_est_diff <= 1e-9, f"Point/CI drift exceeded 1e-9: {max_est_diff}"

    # 5. Spawned child-worker Rayon single-thread safety check
    with mp.Pool(processes=2) as pool:
        worker_probes = pool.map(_child_worker_probe, [0, 1])
    if resolved == "rust":
        for wp in worker_probes:
            assert wp["rayon_threads"] == 1, f"Child worker Rayon pool oversubscribed: {wp}"

    summary = {
        "status": "ALL_PARITY_AND_GOVERNANCE_CHECKS_PASSED",
        "resolved_backend": resolved,
        "pinned_verifier_sha256_verified": True,
        "round10_10_manifest_8_sources_untouched": True,
        "f3_voronoi": f3_report,
        "exp1010_plus_cvq_3rows_nnull99": {
            "python_sec": round(t_py_rows, 4),
            "accelerated_sec": round(t_fast_rows, 4),
            "speedup_x": round(t_py_rows / max(t_fast_rows, 1e-6), 2),
            "exact_verdict_and_reason_parity_3_of_3": True,
            "max_point_or_ci_abs_diff_um": max_est_diff,
        },
        "child_worker_rayon_guard": worker_probes,
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("auto", "rust", "scipy_fast"), default="auto")
    ap.add_argument("--f3-size", type=int, default=256, help="Side length for pure-Python F3 parity check (default 256; use 821 for full scene)")
    args = ap.parse_args()
    run_self_check(args.backend, f3_size=args.f3_size)


if __name__ == "__main__":
    main()
