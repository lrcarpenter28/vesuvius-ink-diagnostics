"""Which stage of the outward ray filter removed the landmarks in `dev15` (`0.00 CU`; descriptive replay).

Written AFTER the `dev15` rows had been read.  Every one of the 1,088 rows of `dev15` abstains with
`ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS` and records `n_ray_continuity_kept = 0`.  The rows file does not hold
the loss counts of the filter's three stages, so it does not say which one removed the landmarks.  The committed
evaluator records those counts in `ray_filter_telemetry`; this script reads them.

No new entropy is drawn.  The sixteen tuples `[1069600, 10696113, world, 3]` are rebuilt with the frozen
`dev15_weak_texture_probe.weak_world` at the same contrast and noise, and each world is passed through the frozen
`gaal11_flat_lib.evaluate_world` unchanged.  The one thing added, in this process only, is a wrapper around
`gaal11_shadow_repairs.evaluate_exp1010_with_shadow` that keeps the record the frozen evaluator returns.  No file
is changed.

Self-check: every replayed row must carry the verdict and the reason of the row with the same world, material,
proposal and direction in `dev15_weak_texture_pinned_rows.csv`, for both arms, and the same volume digest.

The filter (`_ray_filt_with_telemetry` in `round10_10_registration.py`) has three stages, counted exclusively:
  1. trough: the mid-station local mean falls below both ends by more than a multiple of the background s.d.;
  2. local variance: the local variance at the outer station is below a floor times the estimated background
     variance, or the ratio of local s.d. between the stations is below a floor, or the window is too empty;
  3. step correlation: the local correlation between successive stations is below a floor.

Output: `dev15_ray_filter_replay.json`.  No bar is scored and no threshold is chosen.
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV_DIR))
sys.path.insert(0, str(HERE))

import dev15_weak_texture_probe as D15  # noqa: E402  (frozen; imported, not edited)

C = D15.C
G = C.G
ROWS = HERE / "dev15_weak_texture_pinned_rows.csv"
KEY = ("world", "material", "offset_label", "direction")
CMP = ("exp1010_verdict", "exp1010_reason", "x11_verdict", "x11_reason", "volume_sha256_16", "entropy_tuple")
STAGES = ("lost_trough", "lost_var_or_sdr", "lost_step_corr")


def _summ(xs: list[float]) -> Any:
    return None if not xs else {"n": len(xs), "min": round(min(xs), 4), "median": round(st.median(xs), 4), "max": round(max(xs), 4)}


def main() -> int:
    rt = G.assert_governed_runtime()
    import gaal11_flat_lib as F
    import gaal11_shadow_repairs as X
    import vesuvius_lab.round10_10_registration as R10

    assert not bool(F.PROV.get("is_standin", True)), "this replay is defined on the real verifier only"
    cfg = R10.FROZEN_ROUND10_10_CONFIG
    with open(ROWS, newline="", encoding="utf-8") as fh:
        ref = {tuple(r[k] for k in KEY): r for r in csv.DictReader(fh)}
    assert len(ref) == 1088

    kept: list[dict[str, Any]] = []
    orig = X.evaluate_exp1010_with_shadow

    def wrapped(*a: Any, **k: Any) -> Any:
        rec, sh = orig(*a, **k)
        kept.append(rec)
        return rec, sh

    X.evaluate_exp1010_with_shadow = wrapped  # this process only
    out_rows: list[dict[str, Any]] = []
    sw = G.Stopwatch()
    try:
        for world in range(D15.N_WORLDS):
            w = D15.weak_world(F, D15.NS15_WEAK, world, D15.BENCHMARK_CONTRAST, D15.BENCHMARK_NOISE_STD)
            assert list(w["entropy_tuple"]) == [C.AUDIT_ROOT, D15.NS15_WEAK, world, D15.CELL]
            kept.clear()
            rows = F.evaluate_world(w, 99)
            assert len(rows) == len(kept) == 2 * D15.N_CASES, (len(rows), len(kept))
            for r, rec in zip(rows, kept):
                k = tuple(str(r[x]) for x in KEY)
                rr = ref[k]
                for c in CMP:
                    assert str(r[c]) == rr[c], f"replay differs from the rows file at {k}: {c} {r[c]!r} != {rr[c]!r}"
                tel = rec.get("ray_filter_telemetry") or {}
                nu = rec.get("nuisance_audit") or {}
                s, d = tel.get("station_1_src_on_orig") or {}, tel.get("station_1_dst_all") or {}
                out_rows.append({"world": world, "pitch_um": w["pitch"], "material": r["material"], "offset_label": r["offset_label"], "direction": r["direction"],
                                 "reason": r["exp1010_reason"], "bg_var": nu.get("bg_var"), "bg_std": nu.get("bg_std"), "src": s, "dst": d})
            print(f"[{sw.s():7.1f}s] world {world} replayed, {len(rows)} rows match", flush=True)
    finally:
        X.evaluate_exp1010_with_shadow = orig

    def side(name: str) -> dict[str, Any]:
        recs = [r[name] for r in out_rows if r[name]]
        n_in = sum(int(t["n_in"]) for t in recs)
        tot = {k: sum(int(t[k]) for t in recs) for k in STAGES}
        first = Counter()
        for t in recs:
            lost = [(k, int(t[k])) for k in STAGES if int(t[k]) > 0]
            first["+".join(k for k, _ in lost) or "none lost"] += 1
        return {"rows_with_telemetry": len(recs), "landmarks_in": n_in, "landmarks_out": sum(int(t["n_out"]) for t in recs),
                "lost_by_stage": tot, "share_of_the_landmarks_in_lost_by_stage": {k: (None if not n_in else round(v / n_in, 4)) for k, v in tot.items()},
                "rows_by_the_stages_that_lost_any": dict(first),
                "rows_where_one_stage_lost_every_landmark": {k: sum(1 for t in recs if int(t["n_in"]) > 0 and int(t[k]) == int(t["n_in"])) for k in STAGES}}

    bgv = [float(r["bg_var"]) for r in out_rows if r["bg_var"] is not None]
    bgs = [float(r["bg_std"]) for r in out_rows if r["bg_std"] is not None]
    out = {
        "script": "dev15_ray_filter_replay", "runtime": rt, "world_primitives": F.PROV,
        "what": "which stage of the outward ray filter removed the landmarks in dev15; descriptive, written after the rows; replays the sixteen dev15 tuples, no new entropy",
        "seed_policy": {"root": C.AUDIT_ROOT, "namespace": D15.NS15_WEAK, "source_ids": [0, D15.N_WORLDS - 1], "cell_id": D15.CELL, "new_entropy_drawn": False,
                        "reserved_validation_roots_spent": False},
        "replay_check": {"rows_replayed": len(out_rows), "rows_in_the_rows_file": len(ref),
                         "every_replayed_row_matches_the_rows_file_on": list(CMP), "matched": True},
        "rows_csv_sha256": G.sha256_file(ROWS),
        "filter_thresholds_committed": {k: cfg[k] for k in ("m3_ray_trough_sigma_mult", "m3_local_var_snr_floor", "m3_local_sd_ratio_floor", "m3_local_step_corr_floor")},
        "world_parameters": {"contrast_scale": D15.BENCHMARK_CONTRAST, "voxel_noise_std": D15.BENCHMARK_NOISE_STD, "true_noise_variance": D15.BENCHMARK_NOISE_STD ** 2},
        "background_variance_estimated_by_the_evaluator": _summ(bgv), "background_sd_estimated_by_the_evaluator": _summ(bgs),
        "reasons": dict(Counter(r["reason"] for r in out_rows)),
        "station_1_source_side_counted_on_the_original_landmarks": side("src"),
        "station_1_destination_side_counted_on_all_pixels": side("dst"),
        "elapsed_s": round(sw.s(), 1),
    }
    op = HERE / "dev15_ray_filter_replay.json"
    G.write_json(op, out)
    for k in ("replay_check", "filter_thresholds_committed", "background_variance_estimated_by_the_evaluator", "reasons",
              "station_1_source_side_counted_on_the_original_landmarks", "station_1_destination_side_counted_on_all_pixels"):
        print(k, json.dumps(out[k])[:700])
    print(op.name, "sha256", G.sha256_file(op))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
