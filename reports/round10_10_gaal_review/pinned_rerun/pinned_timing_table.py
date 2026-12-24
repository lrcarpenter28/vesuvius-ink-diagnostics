"""Wall time of every step of the pinned rerun beside the stand-in run of the same step (`0.00 CU`; reads files).

Pinned times come from `pinned_steps_ledger.jsonl` (the resumable driver).  Stand-in times come from the
`elapsed_s` each frozen script wrote into its own stand-in summary.  The extra batteries that ran beside the
driver (the committed-table reproduction, the fresh-world confirmations, the replays) are listed after it with
the time their own summaries record.  Times are wall seconds on a machine that was running several of these
jobs at once, so they compare loads as much as code; nothing here is a benchmark.

    python -B -W error::RuntimeWarning pinned_timing_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
FIRST_DIR = HERE.parent
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402

G = C.G

STANDIN = {  # step id -> the stand-in summary that records its elapsed time
    "probe01_block_S": FIRST_DIR / "probe01_blockS_summary.json", "probe01_block_T": FIRST_DIR / "probe01_blockT_summary.json", "probe01_block_R": FIRST_DIR / "probe01_blockR_summary.json",
    "probe06_amplification": FIRST_DIR / "probe06_static_common_amplification_summary.json", "probe03_block_M": FIRST_DIR / "probe03_blockM_summary.json",
    "probe05_affine_proposals": FIRST_DIR / "probe05_affine_proposals.json", "probe02_context_verifier_F3": FIRST_DIR / "probe02_context_verifier_F3.json",
    "probe02_context_verifier_F4": FIRST_DIR / "probe02_context_verifier_F4.json", "probe04_lattice_phase": FIRST_DIR / "probe04_station1_lattice_phase.json",
    "probe08_pinch_fold_vs_lattice_phase": FIRST_DIR / "probe08_pinch_fold_vs_lattice_phase.json",
    "dev02_anchor_confirmation": DEV_DIR / "dev02_anchor_confirmation_standin_summary.json", "dev05_linear_bound": DEV_DIR / "dev05_linear_bound_standin_summary.json",
    "dev03_lattice_estimator": DEV_DIR / "dev03_lattice_estimator_standin_summary.json", "dev03_lattice_cross": DEV_DIR / "dev03_lattice_cross_standin_summary.json",
    "dev03b_package_confirmation": DEV_DIR / "dev03b_package_confirmation_standin_summary.json", "dev04_context_controls": DEV_DIR / "dev04_context_controls_standin_summary.json",
    "dev04b_context_followup": DEV_DIR / "dev04b_context_followup_standin_summary.json", "dev04c_context_confirmation": DEV_DIR / "dev04c_context_confirmation_standin_summary.json",
    "dev06_eight_cell_rehearsal": DEV_DIR / "dev06_eight_cell_rehearsal_simplified_standin_summary.json",
    "dev03c_replay_package_false_support": DEV_DIR / "dev03c_replay_package_false_support_standin.json",
    "dev06b_replay_unrelated_anchor": DEV_DIR / "dev06b_replay_unrelated_anchor_standin.json",
}
EXTRA = {  # batteries that ran beside the driver -> the file that records their elapsed time
    "committed-table reproduction (sum of twelve single-process tasks)": HERE / "pinned_reproduce_committed_table.json",
    "dev10 oblique structure, 32 units": HERE / "dev10_oblique_structure_pinned_summary.json",
    "dev11 unrelated sheets, 80 units": HERE / "dev11_unrelated_sheets_pinned_summary.json",
    "dev12 station-span counterfactual, 4 units": HERE / "dev12_station_span_counterfactual_summary.json",
    "dev13 mixtures, 32 units": HERE / "dev13_mixture_pinned_summary.json",
    "dev14 other families, 32 units": HERE / "dev14_other_families_pinned_summary.json",
    "dev15 weak texture, 16 units": HERE / "dev15_weak_texture_pinned_summary.json",
    "dev15 ray-filter replay, 16 units": HERE / "dev15_ray_filter_replay.json",
}


def _elapsed(p: Path) -> Optional[float]:
    if not p.exists():
        return None

    def walk(d: Any, depth: int = 0) -> Optional[float]:
        if isinstance(d, dict):
            for k, v in d.items():
                if "elapsed" in k.lower() and isinstance(v, (int, float)):
                    return float(v)
            if depth < 2:
                for v in d.values():
                    r = walk(v, depth + 1)
                    if r is not None:
                        return r
        return None

    return walk(json.loads(p.read_text(encoding="utf-8")))


def main() -> int:
    rt = G.assert_governed_runtime()
    led = [json.loads(ln) for ln in (HERE / "pinned_steps_ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    steps = []
    for j in led:
        s = _elapsed(STANDIN[j["id"]]) if j["id"] in STANDIN else None
        steps.append({"step": j["id"], "started_utc": j.get("started_utc"), "exit_code": j["exit_code"], "pinned_wall_s": round(float(j["elapsed_s"]), 1),
                      "standin_wall_s": None if s is None else round(s, 1), "ratio": None if not s else round(float(j["elapsed_s"]) / s, 2)})
    both = [x for x in steps if x["standin_wall_s"] is not None]
    unit_logs = sorted(HERE.glob("pinned_blockM_replay_unit_w*_summary.json"))
    extra = {k: _elapsed(p) for k, p in EXTRA.items()}
    extra["Block M replay, 12 units one at a time (sum)"] = round(sum(x for x in (_elapsed(p) for p in unit_logs) if x is not None), 1) if unit_logs else None
    body = {
        "script": "pinned_timing_table", "runtime": rt, "steps_in_ledger": len(steps), "steps_with_exit_code_zero": sum(1 for x in steps if x["exit_code"] == 0), "steps": steps,
        "driver_wall_s_sum_of_steps": round(sum(x["pinned_wall_s"] for x in steps), 1),
        "sum_over_steps_with_both_times": {"pinned_wall_s": round(sum(x["pinned_wall_s"] for x in both), 1), "standin_wall_s": round(sum(x["standin_wall_s"] for x in both), 1)},
        "first_step_started_utc": steps[0]["started_utc"] if steps else None,
        "extra_batteries_wall_s_from_their_own_summaries": {k: (None if v is None else round(v, 1)) for k, v in extra.items()},
        "caveat": ("wall time on one machine with 8 logical cores that ran several of these jobs at once: the driver used 6 workers; "
                   "one to three more processes of this review ran beside it until about 21:17Z, two to five more from then until 23:59Z "
                   "(dev13, dev14 and dev15 with two workers each, and two replays), and none after that"),
    }
    sha = G.write_json(HERE / "pinned_timing_table.json", body)
    for x in steps:
        print(f"{x['step']:40s} pinned {x['pinned_wall_s']:8.1f} s   stand-in {str(x['standin_wall_s']):>8s} s   ratio {x['ratio']}")
    print("sum of steps", body["driver_wall_s_sum_of_steps"], "| both", body["sum_over_steps_with_both_times"])
    for k, v in body["extra_batteries_wall_s_from_their_own_summaries"].items():
        print(f"   {k:70s} {v}")
    print("pinned_timing_table.json sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
