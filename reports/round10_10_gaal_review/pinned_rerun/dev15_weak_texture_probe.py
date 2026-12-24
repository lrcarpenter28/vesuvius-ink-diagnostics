"""Dev 15 - the faint verifier family at the contrast and noise its own benchmark uses (`0.00 CU`, dev root only,
real verifier only).

WHY THIS BATTERY EXISTS
  `dev14` drew the family `F6_low_snr_faint` through the frozen flat-world builder, which calls the verifier's
  texture generator at its default contrast of 1.0 and adds voxel noise of 0.45.  After `dev14` ran I read the
  verifier's benchmark (`run_benchmark.py`) and the Round 10.5 scenario pool: their weak-texture scenario draws
  this family at `contrast_scale=0.28` under `noise_std=1.00`.  So `dev14` tested the spectrum of the family and
  not the low signal-to-noise condition it is named for.  This battery draws the same two materials at the
  benchmark's contrast and noise.

WHAT WAS FIXED BEFORE THIS SCRIPT DREW ANY ENTROPY (`dev15_design_freeze.json`, written by `--write-freeze`)
  * the arms: frozen `exp1010` and `exp1011_shadow`, evaluated by `gaal11_flat_lib.evaluate_world`;
  * the worlds: `weak_world` below, a line-by-line mirror of `gaal11_flat_lib.fresh_world` (stratum `plain`,
    materials `disjoint_unrelated_w0.55` and `known_shift_valid18_w0.55`, the Block R proposals in both
    directions: 30 and 38 rows per unit) with two parameters: the texture fields are multiplied by `contrast`
    and the voxel noise has standard deviation `noise_std`.  Multiplying the returned field is exactly what the
    generator's own `contrast_scale` does (its last line is `return field * contrast_scale`).  In every worker
    the mirror is first built at (1.0, 0.45) and must be bit-identical, volume by volume, to the frozen builder
    on the same tuple; only then is it built at (0.28, 1.00) and evaluated.  Audit root `1069600`, NEW namespace
    `10696113` (never used before), source id = world, cell id 3 (the id `dev14` gave this family), pitch
    alternating with world parity;
  * the scoring rule: the committed one.  On the unrelated sheets any signed decision is false.  On the known
    shift a decision is false when its sign disagrees with the true residual at 25 um.

ENDPOINTS (written before the run)
  W1 what `exp1010` does (no bar)  units with any false decision, on the unrelated sheets and on the known shift
                                   separately.
  W2 the repaired arm (a bar)      units with any false decision by `exp1011_shadow`.  Bar for calling the
                                   candidate arm safe on this condition at this battery's size: zero.
  W3 yield (no bar)                share of known-shift rows on which each arm returns a signed decision, and how
                                   many are correct; beside `dev14`, where the same family at full contrast gave
                                   405 of 608.
  W4 where the fit lands (no bar)  known-shift rows with a recorded anchor fit: fitted displacement against the
                                   true 18 um; on decided rows, whether the reported interval contains the
                                   realised true residual.
  W5 exceptions (no bar)           rows on which the frozen evaluator itself raises.
  W6 the gates (no bar)            on the unrelated sheets: rows on which the operator null rejects at 0.05, and
                                   rows on which the in-sample and the held-out anchor pass; the reasons given.

Neither reserved validation root is instantiated.  No threshold is chosen from these rows.

    python -B -W error::RuntimeWarning dev15_weak_texture_probe.py --selftest --workers 1
    python -B -W error::RuntimeWarning dev15_weak_texture_probe.py --write-freeze
    python -B -W error::RuntimeWarning dev15_weak_texture_probe.py --worlds 16 --workers 2
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV_DIR))
sys.path.insert(0, str(HERE))

import gaal11_common as C  # noqa: E402

G = C.G

NS15_WEAK = 10696113  # new second-slot namespace under the audit root; never drawn before this script
SELFTEST_WORLD = 1008  # the self-test world lives on the self-test namespace at this source id
FAMILIES_ROUND10_10 = ("F3_voronoi_cellular", "F4_bandpass_warped")
FAMILIES_DEV14 = ("F5_periodic_ribbed", "F6_low_snr_faint")
FAMILY = "F6_low_snr_faint"
CELL = 3  # the cell id dev14 gave this family
BENCHMARK_CONTRAST = 0.28  # run_benchmark.py and round10_5_registration.py, scenario `weak_texture`
BENCHMARK_NOISE_STD = 1.00
FROZEN_BUILDER_CONTRAST = 1.0
FROZEN_BUILDER_NOISE_STD = 0.45
MAT_UNRELATED = "disjoint_unrelated_w0.55"
MAT_SHIFT = "known_shift_valid18_w0.55"
MATERIALS = (MAT_UNRELATED, MAT_SHIFT)
N_WORLDS = 16
N_CASES = 34  # 15 proposals on the unrelated sheets and 19 on the known shift; each is evaluated in both directions, 68 rows
ALPHA = 0.05
DEV14_FULL_CONTRAST_YIELD = (405, 608)
FREEZE_NAME = "dev15_design_freeze.json"
FROZEN_MODULES = {
    "dev15_weak_texture_probe.py": HERE, "dev14_other_families_probe.py": HERE, "gaal11_flat_lib.py": DEV_DIR, "gaal11_shadow_repairs.py": DEV_DIR, "gaal11_common.py": DEV_DIR,
    "gaal_flat_battery_lib.py": C.FROZEN_DIR, "gaal_probe_common.py": C.FROZEN_DIR,
}
DEC = ("SUPPORT", "CONTRADICT")


def weak_world(F: Any, ns: int, world: int, contrast: float, noise_std: float) -> dict[str, Any]:
    """`gaal11_flat_lib.fresh_world(ns, world, FAMILY, "plain", MATERIALS)` line by line, with the texture fields
    multiplied by `contrast` and the voxel noise drawn at `noise_std`.  Same role streams, same order of draws."""
    L = F.L
    pitch = L.PITCHES[world % 2]
    rng = C.spawn_dev_rngs(ns, source_id=world, cell_id=CELL)
    a = contrast * L._texture(rng["texture"], FAMILY, pitch)
    b = contrast * L._texture(rng["texture"], FAMILY, pitch)
    _c_tex = contrast * L._texture(rng["texture"], FAMILY, pitch)  # drawn as the frozen builder draws it; unused by these two materials
    e = rng["noise_1"].normal(0.0, noise_std, size=(L.NZ, L.N_XY, L.N_XY))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)  # (row, col)
    dv_uv = np.array([dv[1], dv[0]], dtype=np.float64)  # (u, v)
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(L.NZ) - L.MID) / 0.55)))[:, None, None]
    mix_ab = (1.0 - p_z) * a + p_z * b
    t18 = ndi.shift(a, (18.0 / pitch) * dv, order=3, mode="reflect")
    mats = {
        MAT_UNRELATED: ("NO_CORRESPONDENCE", mix_ab + e, None),
        MAT_SHIFT: ("SHIFTED", (1.0 - p_z) * a + p_z * t18 + e, 18.0),
    }
    base = [("off_0", np.zeros(2)), ("off_+1pitch_x", np.array([pitch, 0.0])), ("off_-1pitch_x", np.array([-pitch, 0.0]))]
    for mag in (12.5, 18.0, 23.0, 25.0, 27.0, 34.0):
        base.append((f"off_+{mag:g}", mag * dv_uv))
        base.append((f"off_-{mag:g}", -mag * dv_uv))
    extra18 = [("off_-16", -16.0 * dv_uv), ("off_-5_res23", -5.0 * dv_uv), ("off_-7_res25", -7.0 * dv_uv), ("off_-9_res27", -9.0 * dv_uv)]
    cases: list[dict[str, Any]] = []
    for mat in MATERIALS:
        cls, vol, ts = mats[mat]
        for off_lbl, p in base + (extra18 if ts is not None else []):
            cases.append({"material": mat, "material_class": cls, "vol": vol, "offset_label": off_lbl, "prop_uv_ab": np.asarray(p, dtype=np.float64), "true_shift_ab_um": ts})
    return {
        "source": "fresh_confirmation", "block": "R15", "stratum": "plain", "world": int(world), "family": FAMILY, "pitch": float(pitch),
        "dv_uv": dv_uv, "entropy_tuple": rng["entropy_tuple"], "surrogate_seed": int(rng["surrogate_seed_int"]), "cases": cases,
        "patchy_envelope_stats": None,
    }


def _assert_mirror(F: Any, ns: int, world: int) -> int:
    """The mirror at the frozen builder's own contrast and noise must reproduce the frozen builder bit for bit."""
    assert tuple(F.L.FAMILIES) == FAMILIES_ROUND10_10, "the frozen family tuple is not the one dev14 extended"
    old = F.L.FAMILIES
    F.L.FAMILIES = FAMILIES_ROUND10_10 + FAMILIES_DEV14  # this process only, as in dev14; the frozen file is untouched
    try:
        ref = F.fresh_world(ns, world, FAMILY, "plain", materials=MATERIALS)
    finally:
        F.L.FAMILIES = old
    mine = weak_world(F, ns, world, FROZEN_BUILDER_CONTRAST, FROZEN_BUILDER_NOISE_STD)
    assert list(ref["entropy_tuple"]) == list(mine["entropy_tuple"]) == [C.AUDIT_ROOT, ns, world, CELL]
    assert ref["surrogate_seed"] == mine["surrogate_seed"] and ref["pitch"] == mine["pitch"] and np.array_equal(ref["dv_uv"], mine["dv_uv"])
    assert len(ref["cases"]) == len(mine["cases"]) == N_CASES
    for cr, cm in zip(ref["cases"], mine["cases"]):
        assert cr["material"] == cm["material"] and cr["offset_label"] == cm["offset_label"] and cr["material_class"] == cm["material_class"] and cr["true_shift_ab_um"] == cm["true_shift_ab_um"]
        assert np.array_equal(cr["prop_uv_ab"], cm["prop_uv_ab"]) and np.array_equal(cr["vol"], cm["vol"]), "the mirror does not reproduce the frozen builder"
    return len(mine["cases"])


def _worker(args: tuple) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    import gaal11_flat_lib as F

    ns, world, n_null = args
    assert ns in (NS15_WEAK, C.NS11_SELFTEST), "this script draws from its own namespace or from the self-test namespace only"
    n_checked = _assert_mirror(F, ns, world)
    w = weak_world(F, ns, world, BENCHMARK_CONTRAST, BENCHMARK_NOISE_STD)
    assert list(w["entropy_tuple"]) == [C.AUDIT_ROOT, ns, world, CELL], f"unexpected entropy tuple {w['entropy_tuple']}"
    rows = F.evaluate_world(w, n_null)
    for r in rows:
        r["contrast_scale"], r["voxel_noise_std"], r["mirror_cases_checked_bit_identical"] = BENCHMARK_CONTRAST, BENCHMARK_NOISE_STD, n_checked
    return rows


def _digests() -> dict[str, str]:
    return {n: G.sha256_file(d / n) for n, d in FROZEN_MODULES.items()}


def _p(x: Any) -> Any:
    return None if x in (None, "") else float(x)


def summarise(rows: list[dict[str, Any]], n_units: int) -> dict[str, Any]:
    import dev14_other_families_probe as D14  # frozen; its `summarise` is reused unchanged for W1 to W5

    unit = lambda r: (r["world"], r["family"])  # noqa: E731
    s14 = D14.summarise(rows, n_units, [FAMILY])
    un = [r for r in rows if r["material"] == MAT_UNRELATED]
    pv = [(r, _p(r.get("p_out_op_null"))) for r in un]
    pv = [(r, p) for r, p in pv if p is not None]
    rej = [r for r, p in pv if p <= ALPHA]
    ins = [r for r in un if bool(r["anchor_consistent"])]
    both = [r for r in ins if bool(r["cvq_pass"])]
    k, n = DEV14_FULL_CONTRAST_YIELD
    out = {
        "n_rows": s14["n_rows"], "n_units": n_units, "contrast_scale": BENCHMARK_CONTRAST, "voxel_noise_std": BENCHMARK_NOISE_STD,
        "mirror_check": {"units_checked": len({unit(r) for r in rows if int(r["mirror_cases_checked_bit_identical"]) == N_CASES}), "cases_per_unit": N_CASES,
                         "what": "the mirror at contrast 1.0 and noise 0.45 is bit-identical to gaal11_flat_lib.fresh_world on the same tuple, volume by volume"},
        "W1_exp1010_no_bar": s14["N1_exp1010"][FAMILY],
        "W2_repaired_arm_bar_zero": s14["N2_repaired_arm_bar_zero"][FAMILY],
        "W3_yield_on_the_known_shift": s14["N3_yield_on_the_known_shift"][FAMILY] | {"dev14_same_family_at_full_contrast": {"signed_decisions": k, "rows": n, "share": round(k / n, 4)}},
        "W4_fit_and_interval": {"fitted_displacement_um_on_rows_with_an_anchor_fit": s14["by_family"][FAMILY][MAT_SHIFT]["N4_fitted_displacement_um_on_rows_with_an_anchor_fit"],
                                "rows_fitted_outside_12_to_24_um": s14["by_family"][FAMILY][MAT_SHIFT]["N4_rows_fitted_outside_12_to_24_um"],
                                "rows_reaching_the_anchor": s14["by_family"][FAMILY][MAT_SHIFT]["rows_reaching_the_anchor"],
                                "exp1010_interval_on_decided_rows": s14["by_family"][FAMILY][MAT_SHIFT]["exp1010"]["N4_interval_on_decided_rows"],
                                "repaired_arm_interval_on_decided_rows": s14["by_family"][FAMILY][MAT_SHIFT]["exp1011_shadow"]["N4_interval_on_decided_rows"]},
        "W5_exceptions": s14["exceptions"],
        "W6_gates_on_the_unrelated_sheets": {
            "rows": len(un), "rows_with_an_operator_null_p_value": len(pv), "rows_rejecting_at_0p05": len(rej), "share_rejecting": None if not pv else round(len(rej) / len(pv), 4),
            "units_with_any_rejection": len({unit(r) for r in rej}),
            "rows_reaching_the_anchor": sum(1 for r in un if bool(r["anchor_stage"])),
            "in_sample_anchor_passes": len(ins), "units_with_any_in_sample_pass": len({unit(r) for r in ins}),
            "held_out_anchor_also_passes": len(both), "units_with_any_held_out_pass": len({unit(r) for r in both}),
            "exp1010_reasons": dict(Counter(r["exp1010_reason"] for r in un).most_common(10)),
            "repaired_arm_reasons": dict(Counter(r["x11_reason"] for r in un).most_common(10)),
        },
        "reasons_on_the_known_shift": {"exp1010": dict(Counter(r["exp1010_reason"] for r in rows if r["material"] == MAT_SHIFT).most_common(10)),
                                       "repaired_arm": dict(Counter(r["x11_reason"] for r in rows if r["material"] == MAT_SHIFT).most_common(10))},
        "dev14_summarise_output": s14,
    }
    return out


def write_freeze() -> int:
    G.assert_governed_runtime()
    p = HERE / FREEZE_NAME
    existing = sorted(x.name for x in HERE.glob("dev15_weak_texture_*_rows.csv"))
    if existing or p.exists():
        print("refusing to write a freeze: a freeze or an output already exists:", existing, p.exists())
        return 2
    stp = HERE / "dev15_selftest_weak_texture_pinned_summary.json"
    st_seen = None
    if stp.exists():  # the code-path check that was run, and looked at, before this freeze: record exactly what it showed
        sj = json.loads(stp.read_text(encoding="utf-8"))
        st_seen = {"file": stp.name, "sha256": G.sha256_file(stp), "seed_policy": sj["seed_policy"], "n_rows": sj["n_rows"], "units": sj["n_units"], "mirror_check": sj["mirror_check"],
                   "W1_exp1010_no_bar": sj["W1_exp1010_no_bar"], "W2_repaired_arm_bar_zero": sj["W2_repaired_arm_bar_zero"], "W3_yield_on_the_known_shift": sj["W3_yield_on_the_known_shift"],
                   "W5_exceptions": sj["W5_exceptions"], "W6_gates_on_the_unrelated_sheets": sj["W6_gates_on_the_unrelated_sheets"], "units_failed_to_run": sj["units_failed_to_run"]}
    body = {
        "what": "design freeze for the faint verifier family at the benchmark's weak-texture contrast and noise (dev15), written BEFORE namespace 10696113 was drawn",
        "utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen": "this script and the six modules it calls, byte for byte (digests below); the mirror builder with its bit-identity check, the two parameters, the materials, the proposals, the scoring rule and the endpoints as written in this script's docstring",
        "parameters": {"family": FAMILY, "contrast_scale": BENCHMARK_CONTRAST, "voxel_noise_std": BENCHMARK_NOISE_STD,
                       "source_of_the_parameters": "the scenario `weak_texture` in Return/run_benchmark.py and in src/vesuvius_lab/round10_5_registration.py (contrast_scale=0.28, noise_std=1.00)",
                       "texture_variance_over_noise_variance": round(BENCHMARK_CONTRAST ** 2 / BENCHMARK_NOISE_STD ** 2, 4),
                       "the_frozen_builder_for_comparison": {"contrast_scale": FROZEN_BUILDER_CONTRAST, "voxel_noise_std": FROZEN_BUILDER_NOISE_STD,
                                                             "texture_variance_over_noise_variance": round(FROZEN_BUILDER_CONTRAST ** 2 / FROZEN_BUILDER_NOISE_STD ** 2, 4)}},
        "endpoints": {
            "W1_exp1010_no_bar": f"units ({N_WORLDS}) with any false decision by exp1010, on the unrelated sheets and on the known shift separately",
            "W2_repaired_arm_bar": f"units ({N_WORLDS}) with any false decision by exp1011_shadow; bar for calling the candidate arm safe on this condition at this size: zero",
            "W3_yield_no_bar": "share of known-shift rows with a signed decision, per arm, and how many are correct; beside dev14 (405 of 608 at full contrast)",
            "W4_fit_no_bar": "known-shift rows: fitted displacement against the true 18 um; on decided rows, whether the reported interval contains the realised true residual",
            "W5_exceptions_no_bar": "rows on which the frozen evaluator itself raises",
            "W6_gates_no_bar": "unrelated sheets: rows on which the operator null rejects at 0.05, rows on which the in-sample and the held-out anchor pass, and the reasons given",
        },
        "expectation_stated_in_advance": ("The texture carries 0.078 of the noise variance per voxel here, against 4.9 in the frozen builder. I expect the method to say almost nothing: a share of known-shift rows decided "
                                          "below 0.10, no false decision by either arm on either material, and abstentions that come from the null not being rejected or from the signal-to-noise gates. "
                                          "Both things I wrote down before dev14 were wrong, so I hold this loosely."),
        "scope_note": "whether the weak-texture condition is inside the scope of Round 10.10 is for Weaver and Landon to say; the verifier's own benchmark and Round 10.5 include it",
        "size_note": f"{N_WORLDS} units of 68 rows is what two spare cores allow beside the pinned rerun, not a power calculation; zero events in {N_WORLDS} units would bound the per-unit rate at {round(100 * G.clopper_pearson_upper(0, N_WORLDS), 1)} % (one-sided 95 %)",
        "seen_before_freeze": [
            "every pinned result of this review up to step 18 of the rerun, and dev10, dev11, dev12, dev13 and dev14 in full, including dev14's sixteen units of this family at full contrast (405 of 608 known-shift rows decided, none false; no decision on unrelated sheets)",
            "the bodies of the verifier's texture generator for F5 and F6, the scenario lines of Return/run_benchmark.py and the scenario pool of round10_5_registration.py, read after dev14 ran",
            "the per-family lines of the Co-Scientist report in Return/ (the Round 10.3 verifier's reference method on these scenarios, not exp1010)",
        ],
        "selftest_seen_before_freeze": st_seen,
        "selftest_note": f"one world on the self-test namespace 10696105 at source id {SELFTEST_WORLD}, run once to check the mirror builder and the code path; its counts are copied above; it is not evidence and it is not one of the {N_WORLDS} units. The expectation above was written before the self-test ran and is left as written whatever that world showed",
        "not_seen_before_freeze": "any world of namespace 10696113",
        "world_primitives": "the untouched Co-Scientist verifier only (the script refuses the stand-in)",
        "seed_policy": {"root": 1069600, "namespace": NS15_WEAK, "source_id": f"world 0..{N_WORLDS - 1}", "cell_id": CELL, "reserved_validation_roots_spent": False},
        "run": f"dev15_weak_texture_probe.py --worlds {N_WORLDS} --workers 2: {N_WORLDS} units, 68 rows per unit",
        "sha256": _digests(),
    }
    sha = G.write_json(p, body)
    print(FREEZE_NAME, "written", body["utc"], "sha256", sha)
    return 0


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-freeze", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="one-world code-path check on the self-test namespace; not evidence")
    ap.add_argument("--worlds", type=int, default=N_WORLDS)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.write_freeze:
        return write_freeze()

    import gaal11_flat_lib as F
    import gaal11_shadow_repairs as X

    assert not bool(F.PROV.get("is_standin", True)), "this battery is defined on the real verifier only"
    if a.selftest:
        ns, stem, worlds = C.NS11_SELFTEST, "dev15_selftest_weak_texture", [SELFTEST_WORLD]
        freeze_check = None
    else:
        ns, stem, worlds = NS15_WEAK, "dev15_weak_texture", list(range(a.worlds))
        fz_path = HERE / FREEZE_NAME
        assert fz_path.exists(), "write the design freeze first (--write-freeze)"
        fz = json.loads(fz_path.read_text(encoding="utf-8"))
        cur = _digests()
        changed = [n for n in cur if cur[n] != fz["sha256"].get(n)]
        assert not changed, f"a frozen module changed after the freeze: {changed}"
        assert a.worlds == N_WORLDS, f"the frozen design is {N_WORLDS} worlds"
        freeze_check = {"freeze_file": FREEZE_NAME, "freeze_utc": fz["utc"], "freeze_sha256": G.sha256_file(fz_path), "frozen_modules_unchanged": True}
    label = C.primitives_label(F.PROV)
    csv_path = HERE / f"{stem}_{label}_rows.csv"
    js_path = HERE / f"{stem}_{label}_summary.json"
    if not a.selftest:
        assert not csv_path.exists(), "the rows already exist; this battery is run once"
    tasks = [(ns, w, F.L.FROZEN_N_NULL_10_10) for w in worlds]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_worker, t): t for t in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                rows.extend(fu.result())
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} done world {futs[fu][1]}", flush=True)
            except Exception as exc:  # noqa: BLE001  (keep every other unit; the run is reported as incomplete)
                failed.append({"unit": str(futs[fu][1]), "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} FAILED world {futs[fu][1]} {type(exc).__name__}: {str(exc)[:200]}", flush=True)
    rows.sort(key=lambda r: (r["world"], r["family"], r["material"], r["offset_label"], r["direction"]))
    csv_sha = F.write_rows_csv(csv_path, rows)
    summary = {
        "script": "dev15_weak_texture_probe", "runtime": rt, "world_primitives": F.PROV, "spec": X.SPEC,
        "seed_policy": {"root": C.AUDIT_ROOT, "namespace": ns, "source_ids": [worlds[0], worlds[-1]], "cell_id": CELL, "selftest": bool(a.selftest), "reserved_validation_roots_spent": False,
                        "note": "each tuple is drawn three times in a worker (frozen builder, mirror at the frozen parameters, mirror at the benchmark parameters); these are replays of one tuple, not three draws of entropy"},
        "design_freeze": freeze_check, "materials": list(MATERIALS), "elapsed_s": sw.s(), "units_failed_to_run": failed, "rows_csv": csv_path.name, "rows_csv_sha256": csv_sha,
        "scoring_rule": "the committed rule: on the unrelated sheets any signed decision is false; on the known shift a decision is false when its sign disagrees with the true residual at 25 um",
        "paired_summary_frozen_function": F.summarise(rows, len(tasks)) if rows else None,
        **(summarise(rows, len(tasks)) if rows else {"n_rows": 0, "n_units": len(tasks)}),
    }
    sha = G.write_json(js_path, summary)
    for k in ("n_rows", "n_units", "elapsed_s", "mirror_check", "W1_exp1010_no_bar", "W2_repaired_arm_bar_zero", "W3_yield_on_the_known_shift", "W4_fit_and_interval", "W5_exceptions", "W6_gates_on_the_unrelated_sheets", "reasons_on_the_known_shift"):
        print(k, summary.get(k))
    print("units_failed_to_run", failed)
    print(js_path.name, "sha256", sha)
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
