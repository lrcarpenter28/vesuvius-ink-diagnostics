"""Post hoc diagnostic: how the chart-lag ratio of a REAL shift depends on the voxel noise, on ONE world already seen.

`0.00 CU`.  NO NEW ENTROPY: the world is the self-test world of Run S (audit root `1069600`, self-test namespace
`10696105`, world `1110`, family `F6_low_snr_faint`, 8.640 um), whose textures and noise draw the self-test of
`n11_faint_weak_scope_check.py` had already used before the design of Run S was frozen.  `weak_world` scales ONE noise
draw, so every noise level below is the same draw at another amplitude; nothing else changes between the levels.

WHY.  In that self-test the larger lag ratio of layer `x13c` on correct decisions sat near 0.11 at contrast 1.00 and
voxel noise 0.40 and near 0.23 at 0.90 and 0.55, against a limit of 0.25.  On a rigid shift the ratio should be zero.
Two things could push it up:
    noise      the two demixed images share noise, which correlates at zero lag and pulls the peak toward zero, more
               so when outer stations are dropped; the pull then falls to nothing as the noise does;
    the blend  the interface mixes the two sheets, so each demixed image carries a little of the other; the pull then
               stays when the noise is taken away.
This scan separates the two on one world: contrast fixed at 0.90, voxel noise from 0.05 to 0.70.

WHAT IS RUN.  The frozen scene code of Run S, `n11_faint_weak_scope_check.eval_world`, unchanged, on the material
`known_shift_valid18_w0.55` only, both directions, under the consistent noise estimate only.

A DESCRIPTION OF ONE SEEN WORLD.  Written after the self-tests of Run S.  No bar, no verdict on the method; the
frozen design of Run S and its predictions are not touched by it.

    python -B -W error::RuntimeWarning n11_posthoc_lag_ratio_noise_scan.py [--workers 6] [--backend auto]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import n11_faint_weak_scope_check as S  # noqa: E402  (frozen; its worker's set-up and scene code are reused unchanged)

A, G, C, P, G14, LU, V2 = S.A, S.G, S.C, S.P, S.G14, S.LU, S.V2
STEM = "n11_posthoc_lag_ratio_noise_scan"
WORLD = S.SELFTEST_WORLD
CONTRAST = 0.90
NOISE_LEVELS = (0.05, 0.10, 0.25, 0.40, 0.55, 0.70)
DEC = ("SUPPORT", "CONTRADICT")
LIMIT = 0.25


def _unit(args: tuple) -> dict[str, Any]:
    noise, backend = args
    ns = int(C.NS11_SELFTEST)
    G.assert_governed_runtime()
    A.refuse_reserved(ns, WORLD)
    import vesuvius_lab.round10_10_registration as R10

    _, prov = G.install_world_primitives()
    assert not bool(prov.get("is_standin", True)), "the real verifier is required"
    assert LU.load_spec() is not None and V2.load_spec() is not None and A.load_span_spec() is not None, "every guard must be frozen"
    layers = G14.install(psd="committed_v1011")
    F, D15 = S._libs()
    D15._assert_mirror(F, ns, WORLD)
    w = D15.weak_world(F, ns, WORLD, CONTRAST, float(noise))
    assert list(w["entropy_tuple"]) == [C.AUDIT_ROOT, ns, WORLD, D15.CELL], f"unexpected entropy tuple {w['entropy_tuple']}"
    vol_u = next(cs["vol"] for cs in w["cases"] if cs["material"] == S.MAT_UNRELATED)
    ratio = (float(np.var(vol_u[0])) - noise * noise) / (noise * noise)
    meta = {"battery": "posthoc_lag_ratio_noise_scan", "part": "D", "condition": f"scan_c{CONTRAST:.2f}_n{noise:.2f}", "contrast_scale": CONTRAST, "voxel_noise_std": float(noise),
            "texture_over_noise_variance_measured": round(ratio, 4), "mirror_cases_checked_bit_identical": None}
    t0 = time.perf_counter()
    with G14.accelerated(backend) as resolved:
        rows = S.eval_world(F, w, R10.FROZEN_N_NULL_10_10, meta, ("NX",), (S.MAT_SHIFT,))
    return {"rows": rows, "resolved_backend": resolved, "layers": layers, "seconds_rows": round(time.perf_counter() - t0, 2)}


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _q(v: list[float]) -> dict[str, Any] | None:
    if not v:
        return None
    a = np.asarray(v, dtype=np.float64)
    return {"n": int(a.size), "min": round(float(a.min()), 4), "q25": round(float(np.quantile(a, 0.25)), 4), "median": round(float(np.median(a)), 4),
            "q75": round(float(np.quantile(a, 0.75)), 4), "max": round(float(a.max()), 4)}


def level_block(sub: list[dict[str, Any]]) -> dict[str, Any]:
    dec = [r for r in sub if r["x11g_verdict"] in DEC]
    formed = [(r, _f(r.get("drop1_lagc_ratio")), _f(r.get("drop2_lagc_ratio"))) for r in dec]
    formed = [(r, a, b) for r, a, b in formed if a is not None and b is not None]
    big = [max(a, b) for _, a, b in formed]
    out = {
        "rows": len(sub), "texture_over_noise_variance_measured": sub[0]["texture_over_noise_variance_measured"],
        "decisions_of_x11g": len(dec), "of_which_correct": sum(1 for r in dec if not S._false_new(r["x11g_verdict"], r["truth_class"])),
        "kept_by_x13c": sum(1 for r in dec if r["x13c_verdict"] == r["x11g_verdict"]),
        "x13c_reasons_on_removed": {},
        "rows_with_both_ratios": len(formed), "larger_ratio": _q(big), "larger_ratio_above_the_limit": sum(1 for x in big if x > LIMIT),
        "drop1_ratio": _q([a for _, a, _ in formed]), "drop2_ratio": _q([b for _, _, b in formed]),
        "drop1_along_rel": _q([v for v in (_f(r.get("drop1_lagc_along_rel")) for r, _, _ in formed) if v is not None]),
        "drop2_along_rel": _q([v for v in (_f(r.get("drop2_lagc_along_rel")) for r, _, _ in formed) if v is not None]),
        "lag_norm_um": _q([v for v in (_f(r.get("lagc_norm_um")) for r, _, _ in formed) if v is not None]),
        "lag_correlation": _q([v for v in (_f(r.get("lagc_corr")) for r, _, _ in formed) if v is not None]),
        "larger_ratio_median_by_direction": {},
    }
    for r in dec:
        if r["x13c_verdict"] != r["x11g_verdict"]:
            out["x13c_reasons_on_removed"][r["x13c_reason"]] = out["x13c_reasons_on_removed"].get(r["x13c_reason"], 0) + 1
    for d in ("A_to_B", "B_to_A"):
        v = [max(a, b) for r, a, b in formed if r["direction"] == d]
        out["larger_ratio_median_by_direction"][d] = None if not v else [len(v), round(float(np.median(v)), 4)]
    return out


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--backend", default="auto")
    a = ap.parse_args()
    assert LU.SPEC_FILE.exists(), "the guard must be frozen first"
    _, prov = G.install_world_primitives()
    ns = int(C.NS11_SELFTEST)
    A.refuse_reserved(ns)
    tasks = [(float(n), a.backend) for n in NOISE_LEVELS]
    stamp = {"battery": STEM, "namespace": ns, "backend": a.backend, "modules": A.module_digests(S.MODULES), "spec_v3": G.sha256_file(LU.SPEC_FILE)}
    parts = HERE / f"{STEM}_parts"
    res, failed, ledger = P.run_units(_unit, tasks, workers=a.workers, parts_dir=parts, key_fn=(lambda t: f"noise_{t[0]:.2f}"), stamp=stamp)
    rows = [r for k in sorted(res) for r in res[k]["rows"]]
    rows.sort(key=lambda r: tuple(str(r.get(k)) for k in S.KEY))
    assert len({tuple(str(r.get(k)) for k in S.KEY) for r in rows}) == len(rows), "the row key is not unique"
    csv_sha = A.write_rows_csv(HERE / f"{STEM}_rows.csv", rows, S.COLS)
    levels = {}
    for n in NOISE_LEVELS:
        sub = [r for r in rows if abs(float(r["voxel_noise_std"]) - n) < 1e-12]
        if sub:
            levels[f"{n:.2f}"] = level_block(sub)
    xs = [(1.0 / float(v["texture_over_noise_variance_measured"]), v["larger_ratio"]["median"]) for v in levels.values() if v["larger_ratio"] and float(v["texture_over_noise_variance_measured"]) > 0]
    fit = None
    if len(xs) >= 3:
        X = np.asarray([[1.0, x] for x, _ in xs], dtype=np.float64)
        y = np.asarray([m for _, m in xs], dtype=np.float64)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        fit = {"model": "median of the larger ratio = a + b * (noise variance / texture variance)", "a": round(float(coef[0]), 4), "b": round(float(coef[1]), 4), "levels_used": len(xs),
               "largest_residual": round(float(np.max(np.abs(y - X @ coef))), 4),
               "variance_ratio_at_which_the_median_reaches_the_limit": None if coef[1] <= 0 or coef[0] >= LIMIT else round(float(coef[1] / (LIMIT - coef[0])), 3)}
    summary = {
        "script": STEM, "what": "post hoc scan of the voxel noise on one seen world; a description, no bar", "is_post_hoc_on_a_seen_world": True, "fresh_entropy_drawn": False,
        "runtime": rt, "world_primitives": prov, "world": WORLD, "family": S.FAMILY, "material": S.MAT_SHIFT, "noise_mode": "NX", "contrast_scale": CONTRAST, "voxel_noise_levels": list(NOISE_LEVELS),
        "seed_policy": C.seed_policy(ns, note="the self-test world of Run S (source id 1110, cell id 3); one noise draw at several amplitudes"),
        "span_guard_v3_spec_sha256": G.sha256_file(LU.SPEC_FILE), "module_sha256": stamp["modules"], "accel_backend_requested": a.backend,
        "accel_backend": sorted({res[k]["resolved_backend"] for k in res}), "layers_installed": (res[sorted(res)[0]]["layers"] if res else None), "units_failed_to_run": failed, "ledger": ledger,
        "rows_csv": f"{STEM}_rows.csv", "rows_csv_sha256": csv_sha, "n_rows": len(rows), "limit": LIMIT, "by_voxel_noise": levels, "line_through_the_medians": fit,
    }
    sha = G.write_json(HERE / f"{STEM}.json", summary)
    for k, v in levels.items():
        print("noise", k, "var ratio", v["texture_over_noise_variance_measured"], "decided", v["decisions_of_x11g"], "kept", v["kept_by_x13c"], "larger ratio", v["larger_ratio"],
              "above", v["larger_ratio_above_the_limit"], "by direction", v["larger_ratio_median_by_direction"])
    print("line", fit)
    print("failed", failed, "ledger", ledger)
    print(f"{STEM}.json sha256", sha)
    if not failed:
        P.remove_parts(parts)
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
