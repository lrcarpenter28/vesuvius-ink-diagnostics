"""Probe 01 - flat-world batteries on FRESH audit worlds (blocks R / S / T; see `gaal_flat_battery_lib`).

    python -B -W error::RuntimeWarning probe01_flat_battery.py --block R --worlds 8
    python -B -W error::RuntimeWarning probe01_flat_battery.py --block S --worlds 6 --arms exp1010 m2veto
    python -B -W error::RuntimeWarning probe01_flat_battery.py --block T --worlds 8

Each (world, family) unit is an independent parent drawn under audit root `1069600` (never `1070000`).
Workers are separate single-threaded processes (the committed runner also used a process pool).
Outputs: `<prefix>_rows.csv` (one row per case x direction x arm) and `<prefix>_summary.json`.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import gaal_probe_common as G


def _worker(args: tuple) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    import gaal_flat_battery_lib as L

    return L.run_world(args)


ROW_COLS = (
    "block", "world", "family", "pitch_um", "material", "truth_class", "offset_label", "direction",
    "shear_um_per_vx", "surface_apparent_shift_um", "designed_residual_um",
    "true_error_um", "grid_realised_error_um", "method", "verdict", "reason",
    "signed_decision", "false_decision_by_committed_rule",
    "error_estimate_um", "error_ci_low_um", "error_ci_high_um", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um",
    "n_original_eligible", "n_final_fitted", "n_ray_continuity_kept", "lost_from_original_frac", "n_eff",
    "corr_at_proposal", "corr_peak", "p_out_op_null", "common_texture_only_flag", "pure_even_no_diff",
    "anchor_checked", "anchor_consistent", "anchor_outcome", "anchor_z_obs_odd", "anchor_odd_corr",
    "anchor_unexpl_frac", "anchor_direct_corr", "anchor_median_total_shift_um", "anchor_det_F", "anchor_cond_F",
    "volume_sha256_16", "entropy_tuple", "surrogate_seed",
)


def _flat(r: dict[str, Any]) -> dict[str, Any]:
    res = r["result"]
    pa = res.get("physical_anchor_audit") or {}
    out = {k: r.get(k) for k in ROW_COLS if k in r}
    out.update({
        "verdict": res["verdict"],
        "reason": res["reason"],
        "volume_sha256_16": r["volume_sha256"][:16],
        "entropy_tuple": "-".join(str(x) for x in r["entropy_tuple"]),
        "anchor_checked": pa.get("checked"),
        "anchor_consistent": pa.get("consistent"),
        "anchor_outcome": pa.get("outcome"),
        "anchor_z_obs_odd": pa.get("z_obs_odd"),
        "anchor_odd_corr": pa.get("odd_corr"),
        "anchor_unexpl_frac": pa.get("unexpl_frac"),
        "anchor_direct_corr": pa.get("direct_bg_afinv_corr"),
        "anchor_median_total_shift_um": pa.get("median_phys_total_shift_um"),
        "anchor_det_F": pa.get("det_F"),
        "anchor_cond_F": pa.get("cond_F"),
    })
    for k in ("error_estimate_um", "error_ci_low_um", "error_ci_high_um", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um",
              "n_original_eligible", "n_final_fitted", "n_ray_continuity_kept", "lost_from_original_frac", "n_eff",
              "corr_at_proposal", "corr_peak", "p_out_op_null", "common_texture_only_flag", "pure_even_no_diff", "surrogate_seed"):
        out[k] = res.get(k)
    return {k: out.get(k) for k in ROW_COLS}


def main() -> None:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True, choices=("R", "S", "T"))
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--world-start", type=int, default=0)
    ap.add_argument("--families", nargs="*", default=["F3_voronoi_cellular", "F4_bandpass_warped"])
    ap.add_argument("--arms", nargs="*", default=["exp1010"])
    ap.add_argument("--n-null", type=int, default=99)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--prefix", type=str, default=None)
    a = ap.parse_args()
    import gaal_flat_battery_lib as L

    assert a.n_null == L.FROZEN_N_NULL_10_10, "probes run at the frozen null draw count"
    prefix = a.prefix or f"probe01_block{a.block}"
    tasks = [(a.block, w, fam, a.n_null, tuple(a.arms)) for w in range(a.world_start, a.world_start + a.worlds) for fam in a.families]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_worker, t): t for t in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            rows.extend(fu.result())
            print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} done {futs[fu][:3]}", flush=True)
    rows.sort(key=lambda r: (r["world"], r["family"], r["material"], r["offset_label"], r["direction"], r["method"]))
    flat = [_flat(r) for r in rows]
    csv_path = G.HERE / f"{prefix}_rows.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(ROW_COLS), lineterminator="\n")
        wr.writeheader()
        for r in flat:
            wr.writerow({k: ("" if v is None else v) for k, v in r.items()})

    def _tab(keys: tuple[str, ...], sel=None) -> list[dict[str, Any]]:
        agg: dict[tuple, dict[str, int]] = {}
        for r in flat:
            if sel is not None and not sel(r):
                continue
            k = tuple(r[x] for x in keys)
            d = agg.setdefault(k, {"n": 0, "SUPPORT": 0, "CONTRADICT": 0, "ABSTAIN": 0, "false_decisions": 0})
            d["n"] += 1
            d[r["verdict"]] = d.get(r["verdict"], 0) + 1
            d["false_decisions"] += int(bool(r["false_decision_by_committed_rule"]))
        return [dict(zip(keys, k), **v) for k, v in sorted(agg.items(), key=lambda kv: tuple(str(x) for x in kv[0]))]

    units_with_false: dict[str, int] = {}
    for meth in sorted({r["method"] for r in flat}):
        bad_units = {(r["world"], r["family"]) for r in flat if r["method"] == meth and r["false_decision_by_committed_rule"]}
        units_with_false[meth] = len(bad_units)
    n_units = len(tasks)
    summary = {
        "probe": f"probe01_flat_battery_block_{a.block}",
        "runtime": rt,
        "world_primitives": L.PROV,
        "seed_policy": {"root": G.GAAL_AUDIT_ROOT, "namespace": L.BLOCK_NS[a.block], "reserved_root_1070000_spent": False},
        "block": a.block,
        "arms": list(a.arms),
        "n_null": a.n_null,
        "n_independent_units_world_x_family": n_units,
        "n_rows": len(flat),
        "elapsed_s": sw.s(),
        "rows_csv": csv_path.name,
        "rows_csv_sha256": G.sha256_file(csv_path),
        "verdicts_by_method": _tab(("method",)),
        "verdicts_by_method_material_truth": _tab(("method", "material", "truth_class")),
        "verdicts_by_method_family_truth": _tab(("method", "family", "truth_class")),
        "units_with_any_false_decision": units_with_false,
        "unit_level_false_decision_upper95_clopper_pearson": {m: (None if k > 0 else round(G.clopper_pearson_upper(0, n_units), 4)) for m, k in units_with_false.items()},
        "false_decision_rows": [r for r in flat if r["false_decision_by_committed_rule"]][:400],
    }
    if a.block == "S":
        summary["by_shear_offset"] = _tab(("method", "truth_class", "shear_um_per_vx", "offset_label"))
    if a.block == "T":
        summary["by_true_shift_residual"] = _tab(("method", "material", "designed_residual_um"))
    sha = G.write_json(G.HERE / f"{prefix}_summary.json", summary)
    print("rows", len(flat), "units", n_units, "elapsed_s", sw.s())
    print("verdicts_by_method", summary["verdicts_by_method"])
    print("units_with_any_false_decision", units_with_false)
    print("summary sha256", sha)


if __name__ == "__main__":
    main()
