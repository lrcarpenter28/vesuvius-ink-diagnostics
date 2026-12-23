"""Dev 01 - REPLAY of first-round batteries with the `exp1011_shadow` arm paired to `exp1010` (`0.00 CU`).

Same recipe and same entropy as the first round (`gaal_flat_battery_lib.build_world`, audit root `1069600`,
first-round namespaces), so every `exp1010` verdict must come out exactly as it did then.  That is checked:
when the same world primitives are in use, each replayed row is joined to the first-round CSV and the
verdict, the reason and the in-sample anchor numbers are compared; any mismatch fails the run.

  block R    first-round Block R (worlds 0-7, all five materials)                 -> what the repair removes
  block P6   first-round probe 06 (worlds 8-23, three no-correspondence materials) -> what the repair removes
  block T    first-round Block T (true shifts 6-24 um x residuals 0-34 um)        -> what the repair costs
  block S    first-round Block S (oblique / sheared common field)                 -> what the repair does NOT address

A replay shows what the repair does on worlds it was designed after seeing.  It is not the confirmation;
that is `dev02_anchor_confirmation.py`, on entropy drawn after the design was frozen.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import gaal11_common as C

G = C.G

P6_MATERIALS = ("common80_amp_unrel_w0.55", "common80_var_unrel_w0.55", "disjoint_unrelated_w0.55")
P6_OFFSETS = ("off_0", "off_+1pitch_x", "off_-1pitch_x", "off_+12.5", "off_-12.5", "off_+34", "off_-34")
FIRST_ROUND_CSV = {"R": "probe01_blockR_rows.csv", "S": "probe01_blockS_rows.csv", "T": "probe01_blockT_rows.csv", "P6": "probe06_static_common_amplification_rows.csv"}
BLOCK_WORLDS = {"R": (0, 8), "S": (0, 6), "T": (0, 8), "P6": (8, 24)}


def _worker(args: tuple) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    import gaal11_flat_lib as F

    block, world, family, n_null, secondary = args
    w = F.first_round_world("R" if block == "P6" else block, world, family)
    if block == "P6":
        w["cases"] = [c for c in w["cases"] if c["material"] in P6_MATERIALS and c["offset_label"] in P6_OFFSETS]
        w["block"] = "P6"
    return F.evaluate_world(w, n_null, secondary=secondary)


def _first_round_index(block: str) -> dict[tuple, dict[str, str]]:
    idx: dict[tuple, dict[str, str]] = {}
    with (C.FROZEN_DIR / FIRST_ROUND_CSV[block]).open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["method"] != "exp1010_m3_physical_anchor_shadow":
                continue
            idx[(int(r["world"]), r["family"], r["material"], r["offset_label"], r["direction"])] = r
    return idx


def _same(a: Any, b: str) -> bool:
    if a is None or a == "":
        return b == ""
    if isinstance(a, bool):
        return str(a) == b
    if isinstance(a, (int, float)):
        return b != "" and abs(float(a) - float(b)) < 1e-9
    return str(a) == b


def main() -> None:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True, choices=tuple(BLOCK_WORLDS))
    ap.add_argument("--world-start", type=int, default=None)
    ap.add_argument("--world-stop", type=int, default=None)
    ap.add_argument("--families", nargs="*", default=["F3_voronoi_cellular", "F4_bandpass_warped"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--secondary", action="store_true", help="also compute the design-v1 half-split statistics (slow; decides nothing)")
    a = ap.parse_args()
    import gaal11_flat_lib as F
    import gaal11_shadow_repairs as X

    w0, w1 = BLOCK_WORLDS[a.block]
    w0 = w0 if a.world_start is None else a.world_start
    w1 = w1 if a.world_stop is None else a.world_stop
    tasks = [(a.block, w, fam, F.L.FROZEN_N_NULL_10_10, bool(a.secondary)) for w in range(w0, w1) for fam in a.families]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    failed_units: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_worker, t): t for t in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                rows.extend(fu.result())
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} done {futs[fu][:3]}", flush=True)
            except Exception as exc:  # noqa: BLE001  (keep every other unit; the run is reported as incomplete)
                failed_units.append({"unit": [str(x) for x in futs[fu][:3]], "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} FAILED {futs[fu][:3]} {type(exc).__name__}: {str(exc)[:200]}", flush=True)
    rows.sort(key=lambda r: (r["world"], r["family"], r["material"], r["offset_label"], r["direction"]))

    integrity: dict[str, Any] = {"checked": False, "reason": "world primitives differ from the first round (pinned verifier in use)"}
    if F.PROV.get("is_standin", False):
        idx = _first_round_index(a.block)
        mism: list[dict[str, Any]] = []
        n_join = 0
        for r in rows:
            fr = idx.get((r["world"], r["family"], r["material"], r["offset_label"], r["direction"]))
            if fr is None:
                mism.append({"row": [r["world"], r["family"], r["material"], r["offset_label"], r["direction"]], "why": "not in first-round CSV"})
                continue
            n_join += 1
            for k_new, k_old in (("exp1010_verdict", "verdict"), ("exp1010_reason", "reason"), ("anchor_outcome", "anchor_outcome"),
                                 ("anchor_unexpl_frac", "anchor_unexpl_frac"), ("anchor_odd_corr", "anchor_odd_corr"), ("error_estimate_um", "error_estimate_um"),
                                 ("volume_sha256_16", "volume_sha256_16")):
                if not _same(r[k_new], fr[k_old]):
                    mism.append({"row": [r["world"], r["family"], r["material"], r["offset_label"], r["direction"]], "field": k_new, "replay": r[k_new], "first_round": fr[k_old]})
        integrity = {"checked": True, "first_round_csv": FIRST_ROUND_CSV[a.block], "first_round_csv_sha256": G.sha256_file(C.FROZEN_DIR / FIRST_ROUND_CSV[a.block]),
                     "rows_joined": n_join, "rows_replayed": len(rows), "mismatches": len(mism), "first_mismatches": mism[:20]}

    stem = f"dev01_replay_block{a.block}" + ("_with_half_splits" if a.secondary else "")
    csv_path = C.out_path(stem, F.PROV, "_rows.csv")
    csv_sha = F.write_rows_csv(csv_path, rows)
    summary = {
        "script": "dev01_anchor_replay",
        "runtime": rt,
        "world_primitives": F.PROV,
        "spec": X.SPEC,
        "shadow_module_sha256": G.sha256_file(C.DEV_DIR / "gaal11_shadow_repairs.py"),
        "seed_policy": {"root": G.GAAL_AUDIT_ROOT, "namespace": "first-round namespaces reused on purpose (replay)", "worlds": [w0, w1 - 1], "reserved_root_1070000_spent": False},
        "block": a.block,
        "elapsed_s": sw.s(),
        "units_failed_to_run": failed_units,
        "rows_csv": csv_path.name,
        "rows_csv_sha256": csv_sha,
        "exp1010_reproduces_first_round": integrity,
        **F.summarise(rows, len(tasks)),
    }
    js_path = C.out_path(stem, F.PROV, "_summary.json")
    sha = G.write_json(js_path, summary)
    for k in ("n_rows", "n_independent_units", "elapsed_s", "exp1010", "exp1011_shadow", "correct_decisions_kept_fraction", "decisions_removed_by_reason", "linear_bound"):
        print(k, summary[k])
    print("anchor_without_correspondence", {k: v for k, v in summary["anchor_without_correspondence"].items() if not isinstance(v, dict)})
    print("anchor_true_shift_rows", {k: v for k, v in summary["anchor_true_shift_rows"].items() if not isinstance(v, dict)})
    print("integrity", {k: integrity.get(k) for k in ("checked", "rows_joined", "mismatches")})
    print("exceptions", {k: v for k, v in summary["exceptions"].items() if k != "examples"})
    print("units_failed_to_run", failed_units)
    print(js_path.name, "sha256", sha)
    if failed_units:
        raise SystemExit(2)
    if integrity.get("checked") and integrity.get("mismatches"):
        raise SystemExit(f"replay does not reproduce the first round: {integrity['first_mismatches'][:5]}")


if __name__ == "__main__":
    main()
