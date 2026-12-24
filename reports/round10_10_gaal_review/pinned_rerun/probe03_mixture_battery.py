"""Probe 03 - TRUE correspondence contaminated by a STATIC common field (block "M"; `0.00 CU`, CPU only).

GAP BEING PROBED
The committed proposal-crossed battery contains (i) a pure known-shift material with no common field and
(ii) `common80` materials whose two sheets are UNRELATED.  It never mixes the two: a real correspondence
(sheet texture displaced by `T`) PLUS a static common field (identical on both surfaces, zero physical
displacement) at an intermediate variance fraction `f`.  That is the realistic Real-CT situation and it
is the only regime where the proposal can sit between two competing answers:

    truth residual   = |T - p|   (the sheet's own texture; this defines the label, as in the battery)
    common residual  = |p|       (where the static common field would put the estimate)

Offsets are chosen so the two disagree across the `25 um` tolerance in both directions:
  false-SUPPORT temptation   : truth residual > 25, common residual < 25
  false-CONTRADICT temptation: truth residual < 25, common residual > 25

World recipe, surfaces, trace, re-observation and evaluator calls are those of the committed
`_flat_world_worker_1010` via `gaal_flat_battery_lib.run_world` (its `build_world` is replaced inside each
worker process only; the library file itself is not modified).  Audit root `1069600`, namespace
`10696008`; `1070000` is never instantiated.
"""

from __future__ import annotations

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
from scipy import ndimage as ndi

import gaal_probe_common as G

NS_MIXTURE = 10696008
TRUE_SHIFTS_UM = (18.0, 40.0)
COMMON_FRACS = (0.2, 0.35, 0.5, 0.65, 0.8)
OFFSETS_UM = {18.0: (0.0, 18.0, -16.0, 34.0, 52.0, -34.0), 40.0: (0.0, 40.0, 10.0, 30.0, -10.0, 50.0)}
TOL = 25.0


def temptation(t: float, p: float) -> str:
    tr, cr = abs(t - p), abs(p)
    if tr > TOL and cr < TOL:
        return "FALSE_SUPPORT_TEMPTATION"
    if tr < TOL and cr > TOL:
        return "FALSE_CONTRADICT_TEMPTATION"
    return "BOTH_SAY_CORRECT" if tr < TOL else "BOTH_SAY_WRONG"


def build_world_M(block: str, world: int, family: str) -> dict[str, Any]:
    import gaal_flat_battery_lib as L

    assert block == "M"
    pitch = L.PITCHES[world % 2]
    rng = G.spawn_gaal_rngs(NS_MIXTURE, source_id=world, cell_id=L.FAMILIES.index(family))
    a = L._texture(rng["texture"], family, pitch)
    c_tex = L._texture(rng["texture"], family, pitch)
    e = rng["noise_1"].normal(0.0, 0.45, size=(L.NZ, L.N_XY, L.N_XY))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)
    dv_uv = np.array([dv[1], dv[0]], dtype=np.float64)
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(L.NZ) - L.MID) / 0.55)))[:, None, None]
    cases: list[dict[str, Any]] = []
    for t in TRUE_SHIFTS_UM:
        ts_tex = ndi.shift(a, (t / pitch) * dv, order=3, mode="reflect")
        sheet = (1.0 - p_z) * a + p_z * ts_tex
        for f in COMMON_FRACS:
            vol = math.sqrt(1.0 - f) * sheet + math.sqrt(f) * c_tex + e
            for p in OFFSETS_UM[t]:
                cases.append({
                    "material": f"mix_true{t:g}_staticcommon{f:g}",
                    "material_class": "SHIFTED",
                    "vol": vol,
                    "offset_label": f"p_{p:+g}",
                    "prop_uv_ab": p * dv_uv,
                    "true_shift_ab_um": float(t),
                })
    return {"block": "M", "world": int(world), "family": family, "pitch": float(pitch), "dv_uv": dv_uv,
            "entropy_tuple": rng["entropy_tuple"], "surrogate_seed": int(rng["surrogate_seed_int"]), "cases": cases}


def _worker(args: tuple) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    import gaal_flat_battery_lib as L

    L.build_world = build_world_M  # this worker process only; the library file is untouched
    return L.run_world(args)


def main() -> None:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=6)
    ap.add_argument("--families", nargs="*", default=["F3_voronoi_cellular", "F4_bandpass_warped"])
    ap.add_argument("--arms", nargs="*", default=["exp1010", "m2veto"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    import gaal_flat_battery_lib as L
    import probe01_flat_battery as P1

    tasks = [("M", w, fam, L.FROZEN_N_NULL_10_10, tuple(a.arms)) for w in range(a.worlds) for fam in a.families]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_worker, t): t for t in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            rows.extend(fu.result())
            print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} done {futs[fu][:3]}", flush=True)
    rows.sort(key=lambda r: (r["world"], r["family"], r["material"], r["offset_label"], r["direction"], r["method"]))
    flat = [P1._flat(r) for r in rows]
    extra_cols = ("true_shift_um", "common_var_frac", "proposal_offset_um", "common_residual_um", "temptation")
    for r in flat:
        t = float(r["material"].split("mix_true")[1].split("_")[0])
        f = float(r["material"].split("staticcommon")[1])
        p = float(r["offset_label"][2:])
        r.update({"true_shift_um": t, "common_var_frac": f, "proposal_offset_um": p, "common_residual_um": abs(p), "temptation": temptation(t, p)})
    cols = list(P1.ROW_COLS) + list(extra_cols)
    csv_path = G.HERE / "probe03_blockM_rows.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        wr.writeheader()
        for r in flat:
            wr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})

    def _tab(keys: tuple[str, ...], sel=None) -> list[dict[str, Any]]:
        agg: dict[tuple, dict[str, int]] = {}
        for r in flat:
            if sel is not None and not sel(r):
                continue
            k = tuple(r[x] for x in keys)
            d = agg.setdefault(k, {"n": 0, "SUPPORT": 0, "CONTRADICT": 0, "ABSTAIN": 0, "false_decisions": 0})
            d["n"] += 1
            d[r["verdict"]] += 1
            d["false_decisions"] += int(bool(r["false_decision_by_committed_rule"]))
        return [dict(zip(keys, k), **v) for k, v in sorted(agg.items(), key=lambda kv: tuple(str(x) for x in kv[0]))]

    n_units = len(tasks)
    units_with_false = {m: len({(r["world"], r["family"]) for r in flat if r["method"] == m and r["false_decision_by_committed_rule"]}) for m in sorted({r["method"] for r in flat})}
    summary = {
        "probe": "probe03_mixture_battery_block_M",
        "runtime": rt,
        "world_primitives": L.PROV,
        "seed_policy": {"root": G.GAAL_AUDIT_ROOT, "namespace": NS_MIXTURE, "reserved_root_1070000_spent": False},
        "labelling_rule": "truth = residual of the sheet's own displaced texture, |T - p| vs 25 um (the committed battery's rule); the static common field carries no correspondence",
        "design": {"true_shifts_um": list(TRUE_SHIFTS_UM), "common_var_fracs": list(COMMON_FRACS), "proposal_offsets_um": {str(k): list(v) for k, v in OFFSETS_UM.items()}},
        "arms": list(a.arms),
        "n_independent_units_world_x_family": n_units,
        "n_rows": len(flat),
        "elapsed_s": sw.s(),
        "rows_csv": csv_path.name,
        "rows_csv_sha256": G.sha256_file(csv_path),
        "verdicts_by_method": _tab(("method",)),
        "units_with_any_false_decision": units_with_false,
        "unit_level_false_decision_upper95_clopper_pearson_if_zero": round(G.clopper_pearson_upper(0, n_units), 4),
        "by_method_temptation_fraction": _tab(("method", "temptation", "common_var_frac")),
        "by_method_trueshift_offset_fraction": _tab(("method", "true_shift_um", "proposal_offset_um", "common_var_frac")),
        "false_decision_rows": [r for r in flat if r["false_decision_by_committed_rule"]][:600],
    }
    sha = G.write_json(G.HERE / "probe03_blockM_summary.json", summary)
    print("rows", len(flat), "units", n_units, "elapsed_s", sw.s())
    print("verdicts_by_method", summary["verdicts_by_method"])
    print("units_with_any_false_decision", units_with_false)
    for r in summary["by_method_temptation_fraction"]:
        if r["method"] == "exp1010_m3_physical_anchor_shadow":
            print("  ", r)
    print("summary sha256", sha)


if __name__ == "__main__":
    main()
