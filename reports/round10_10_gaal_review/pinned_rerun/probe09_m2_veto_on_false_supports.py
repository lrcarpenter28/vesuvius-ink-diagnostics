"""Probe 09 - would the committed `M2` veto have stopped the three false SUPPORTs? (`0.00 CU`, CPU only).

Blocks R and probe06 ran the `exp1010_m3_physical_anchor_shadow` arm alone.  The committed pack reports a
second arm, `exp1010_with_m2_veto`, which can only turn a signed decision into an abstention.  This probe
replays the two (world, texture family) units in which `exp1010` issued a false SUPPORT - with the same
builder, the same entropy and therefore the same volumes - and evaluates both arms on the three cases, in
both directions.  It doubles as a determinism check: the `exp1010` verdicts must reproduce the recorded rows.

No new random draw: namespace `10696001`, source ids 4 and 20, exactly as first drawn.
"""

from __future__ import annotations

import csv
from typing import Any

import gaal_probe_common as G

RT = G.assert_governed_runtime()

TARGETS = {
    4: ("common80_amp_unrel_w0.55", ("off_0", "off_-1pitch_x"), "probe01_blockR_rows.csv"),
    20: ("common80_var_unrel_w0.55", ("off_0",), "probe06_static_common_amplification_rows.csv"),
}
FAMILY = "F3_voronoi_cellular"
ARM = "exp1010_m3_physical_anchor_shadow"
VETO = "exp1010_with_m2_veto"


def main() -> None:
    import gaal_flat_battery_lib as L

    orig = L.build_world
    out_rows: list[dict[str, Any]] = []
    sw = G.Stopwatch()
    for world, (material, offsets, src_csv) in TARGETS.items():

        def _filtered(block: str, w: int, family: str, _m=material, _o=offsets) -> dict[str, Any]:
            built = orig(block, w, family)
            built["cases"] = [c for c in built["cases"] if c["material"] == _m and c["offset_label"] in _o]
            return built

        L.build_world = _filtered  # this process only; the library file is untouched
        rows = L.run_world(("R", world, FAMILY, L.FROZEN_N_NULL_10_10, ("exp1010", "m2veto")))
        L.build_world = orig

        with (G.HERE / src_csv).open(encoding="utf-8", newline="") as fh:
            recorded = {
                (r["offset_label"], r["direction"]): r
                for r in csv.DictReader(fh)
                if r["method"] == ARM and int(r["world"]) == world and r["family"] == FAMILY and r["material"] == material
            }
        by_key: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
        for r in rows:
            by_key.setdefault((r["offset_label"], r["direction"]), {})[r["method"]] = r
        for (off, d), arms in sorted(by_key.items()):
            a, v = arms[ARM]["result"], arms[VETO]["result"]
            rec = recorded[(off, d)]
            out_rows.append({
                "world": world,
                "family": FAMILY,
                "material": material,
                "offset_label": off,
                "direction": d,
                "volume_sha256_16": arms[ARM]["volume_sha256"][:16],
                "volume_matches_recorded_row": arms[ARM]["volume_sha256"][:16] == rec["volume_sha256_16"],
                "recorded_exp1010_verdict": rec["verdict"],
                "replayed_exp1010_verdict": a["verdict"],
                "replayed_exp1010_reason": a["reason"],
                "exp1010_replay_matches_record": a["verdict"] == rec["verdict"] and a["reason"] == rec["reason"],
                "m2_veto_arm_verdict": v["verdict"],
                "m2_veto_arm_reason": v["reason"],
                "false_decision_exp1010": bool(arms[ARM]["false_decision_by_committed_rule"]),
                "false_decision_m2_veto_arm": bool(arms[VETO]["false_decision_by_committed_rule"]),
            })
        print(f"[{sw.s():6.1f}s] world {world} done", flush=True)

    false_a = [r for r in out_rows if r["false_decision_exp1010"]]
    false_v = [r for r in out_rows if r["false_decision_m2_veto_arm"]]
    res = {
        "probe": "probe09_m2_veto_on_false_supports",
        "runtime": RT,
        "seed_policy": {"root": G.GAAL_AUDIT_ROOT, "namespace": 10696001, "source_ids": sorted(TARGETS), "new_random_draws": False, "reserved_root_1070000_spent": False},
        "question": "does the committed M2 veto arm turn the three false SUPPORTs of exp1010 into abstentions?",
        "n_rows": len(out_rows),
        "all_volumes_match_recorded_rows": all(r["volume_matches_recorded_row"] for r in out_rows),
        "all_exp1010_replays_match_recorded_rows": all(r["exp1010_replay_matches_record"] for r in out_rows),
        "false_supports_exp1010": len(false_a),
        "false_supports_surviving_the_m2_veto": len(false_v),
        "rows": out_rows,
        "elapsed_s": sw.s(),
    }
    sha = G.write_json(G.HERE / "probe09_m2_veto_on_false_supports.json", res)
    for r in out_rows:
        print(f"  w{r['world']:02d} {r['material']:26s} {r['offset_label']:14s} {r['direction']} | exp1010 {r['replayed_exp1010_verdict']:8s} (recorded {r['recorded_exp1010_verdict']:8s}) | m2 veto arm {r['m2_veto_arm_verdict']:8s} {r['m2_veto_arm_reason']}")
    print({k: res[k] for k in ("all_volumes_match_recorded_rows", "all_exp1010_replays_match_recorded_rows", "false_supports_exp1010", "false_supports_surviving_the_m2_veto")})
    print("sha256", sha)


if __name__ == "__main__":
    main()
