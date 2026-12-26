"""Note 017, the Part H proposal: its arithmetic.  Builds no world, draws nothing, evaluates nothing.

A proposal has sizes and costs, and they should come from a file and not from my head.  This script reads

  the committed row tables of Stage 3 (Notes 013 and 015)   how many rows and volumes a parent of Schedule B holds in each cell
  `n17_parth_basis.json`                                    the seconds a full evaluation of a row took, by cell
  the two run ledgers of Part D and `n17_partd_runlog.json`  the seconds of the station lags of a volume-direction and of building a volume,
                                                            and how many workers' worth of work seven workers did on this machine
  `n17_partd_analysis.json`                                 how often the two primaries of the freeze let oblique structure alone pass

and sizes the two stages of the proposal of Note 017, section 7:

  stage Y   the yield cells of Schedule B on fresh parents, every row with the full arm and the station lags
  stage K   oblique shared structure in bulk, the guard first: the station lags on every volume, the full arm only where the
            guard passes in a direction.  A guard that stands in place of the lag test abstains wherever it does not pass, so
            this gives that arm's decisions exactly, at the cost of the lags.

Stage K is counted in SLOTS, as the builder draws cell 14: one draw of textures and noise, eight volumes (two shares, four
slopes).  The slots of a rehearsal are independent draws by construction, the volumes of a slot are not, so a rate per slot
needs no assumption where a rate per volume does.  64 parents hold 512 slots of cell 14.  For a chance of a clean rehearsal
the script gives the rate of false slots that chance allows, how many slots without one bound the rate there (one-sided
95 %), and what that many cost guard first and with the full arm on every volume; and, the other way round, what a count of
0, 1 or 2 false slots in a number of blocks shows.

    python -B -W error::RuntimeWarning n17_parth_proposal.py

DESCRIPTIVE.  No bar, no selection, nothing drawn; `1069600|10696124` is named in the proposal and not instantiated here.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import n17_seen_rules_bothdir as RB  # noqa: E402  (the typed reader of the committed tables)
from n17_partd_select import sha, utc  # noqa: E402

OUT = HERE / "n17_parth_proposal.json"
CELLS_CORE = (0, 2, 3, 15)          # the cells the yield rules S2, S2b and S2c are read on
CELLS_MORE = (4, 5, 16, 19)         # folds, and real shifts on tilted sheets
PARENT_OPTIONS = (16, 32, 64)
SLOT_VOLUMES = 8                    # a slot of cell 14: one draw of textures and noise, two shares by four slopes
REHEARSAL_SLOTS = 512               # cell 14 in 64 parents of Schedule B: four families by two pitches
VALIDATION_SLOTS = 192              # the same in 24 parents
CHANCES = (0.5, 0.8, 0.9)
BLOCK_SLOTS = 1024                  # a block of stage K: two rehearsals' worth of cell 14
BLOCKS = (1, 2, 4, 7, 14)
POWER_CHANCES = (0.5, 0.8, 0.9, 0.95, 0.99)   # true rates, named by the chance they leave of a clean rehearsal of 64 parents
CALIBRATION_SLOTS = 256             # a stratum of stage K in which the full arm runs on every row
PEAKS_ALL, PEAKS_GUARD = 61, 33     # correlation peaks `tier1` forms for a volume-direction, and those the primaries of Part D use (25 cross-sheet, 8 inside a side)


def r4(x: float) -> float:
    return round(float(x), 4)


def upper95(k: int, n: int) -> float:
    """One-sided 95 % upper bound on a rate from k events in n trials (Clopper and Pearson)."""
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(0.95, k + 1, n - k))


def clean(rate: float, slots: int) -> float:
    return float((1.0 - rate) ** slots)


def main() -> None:
    rows: list[dict[str, Any]] = []
    for path, schema in RB.TABLES:
        rows.extend(RB.read_table(path, schema))
    parents = sorted({int(r["parent_idx"]) for r in rows})
    by_cell_rows: dict[int, int] = defaultdict(int)
    by_cell_vols: dict[int, set] = defaultdict(set)
    for r in rows:
        c = int(r["cell"])
        by_cell_rows[c] += 1
        by_cell_vols[c].add((int(r["parent_idx"]), r["family"], float(r["pitch_um"]), r["volume_sha256_16"]))
    basis = json.loads((HERE / "n17_parth_basis.json").read_text(encoding="utf-8"))
    sec_row = {int(c): float(v[0]) for c, v in basis["seconds_of_an_evaluation_[every layer, 99 surrogates; seven workers on eight logical processors]"]["by_cell_[mean, rows]"].items()}
    led = [json.loads((HERE / f"n17_partd_run_ledger_{h}.json").read_text(encoding="utf-8")) for h in ("H1", "H2")]
    sd = sum(x["scene_directions"] for x in led)
    vols = sum(x["volumes"] for x in led)
    sec_lags_sd = sum(x["core_seconds"]["station_lags"] for x in led) / sd
    sec_build = sum(x["core_seconds"]["build"] for x in led) / vols
    runlog = json.loads((HERE / "n17_partd_runlog.json").read_text(encoding="utf-8"))
    eff = float(runlog["unit_seconds_sum"]) / float(runlog["seconds_from_start_to_the_last_unit"])
    sec_lags_vol = 2.0 * sec_lags_sd
    sec_arm_vol_14 = 6.0 * sec_row[14]
    sec_build_slot = float(basis["seconds_of_building_cell_14"]["sum"]) / float(basis["seconds_of_building_cell_14"]["slots"])
    assert len(by_cell_vols[14]) == REHEARSAL_SLOTS * SLOT_VOLUMES and len(parents) == 64

    per_parent: dict[str, Any] = {}
    for c in CELLS_CORE + CELLS_MORE + (14,):
        n_rows, n_vols = by_cell_rows[c] / len(parents), len(by_cell_vols[c]) / len(parents)
        per_parent[str(c)] = {"rows": r4(n_rows), "volumes": r4(n_vols), "seconds_of_the_arm": r4(n_rows * sec_row[c]), "seconds_of_the_station_lags": r4(n_vols * sec_lags_vol)}

    def stage_y(cells: tuple[int, ...], n_parents: int) -> dict[str, Any]:
        arm = sum(per_parent[str(c)]["seconds_of_the_arm"] for c in cells) * n_parents
        lags = sum(per_parent[str(c)]["seconds_of_the_station_lags"] for c in cells) * n_parents
        return {"parents": n_parents, "rows": int(round(sum(per_parent[str(c)]["rows"] for c in cells) * n_parents)), "volumes": int(round(sum(per_parent[str(c)]["volumes"] for c in cells) * n_parents)),
                "core_hours_of_the_arm": round(arm / 3600.0, 2), "core_hours_of_the_station_lags": round(lags / 3600.0, 2), "core_hours": round((arm + lags) / 3600.0, 2),
                "hours_on_seven_workers": round((arm + lags) / 3600.0 / eff, 2)}

    an = json.loads((HERE / "n17_partd_analysis.json").read_text(encoding="utf-8"))
    pass_rates: dict[str, Any] = {}
    for fam, p in an["primary_operating_points"].items():
        k = sum(p[h]["K1_shares_0p50_to_0p80"]["k_vol"] for h in ("H1", "H2"))
        n = sum(p[h]["K1_shares_0p50_to_0p80"]["n_vol"] for h in ("H1", "H2"))
        k35 = sum(p[h]["K1_share_0p35"]["k_vol"] for h in ("H1", "H2"))
        n35 = sum(p[h]["K1_share_0p35"]["n_vol"] for h in ("H1", "H2"))
        pass_rates[fam] = {"name": p["name"], "K1_volumes_at_shares_0p50_to_0p80_in_which_a_direction_passes_[both halves]": [k, n, r4(k / n)], "upper95": r4(upper95(k, n)),
                           "K1_volumes_at_share_0p35_in_which_a_direction_passes_[both halves]": [k35, n35, r4(k35 / n35)]}
    # the arms with two ways through (section 7.4) need the full arm wherever the light intercept guard or a primary passes
    fu = json.loads((HERE / "n17_followup.json").read_text(encoding="utf-8"))["part_d_1069600_10696123"]

    def whatever(rule: str, key: str) -> tuple[int, int]:
        return (sum(fu[h][rule]["K1_passing_whatever_the_gates"][key]["k_vol"] for h in ("H1", "H2")), sum(fu[h][rule]["K1_passing_whatever_the_gates"][key]["n_vol"] for h in ("H1", "H2")))

    k_l, n_l = whatever("light", "shares_0p50_to_0p80")
    k_l35, n_l35 = whatever("light", "share_0p35")
    k_b, n_b = whatever("g14b", "shares_0p50_to_0p80")
    assert n_l == n_b
    light_pass = {"K1_volumes_at_shares_0p50_to_0p80_in_which_a_direction_passes_[both halves]": [k_l, n_l, r4(k_l / n_l)], "upper95": r4(upper95(k_l, n_l)),
                  "K1_volumes_at_share_0p35_in_which_a_direction_passes_[both halves]": [k_l35, n_l35, r4(k_l35 / n_l35)]}
    # a volume is counted once for the light guard and once for the wider primary: an upper count of "either passes"
    worst_pass = r4(upper95(k_l + k_b, n_l))
    # the side stratum (shares 0.35 and 0.65): at a share of 0.35 the light intercept guard passes far more often
    k_b35, n_b35 = whatever("g14b", "share_0p35")
    assert n_b35 == n_l35
    side_pass_035 = r4(upper95(k_l35 + k_b35, n_l35))

    def cost_k(n_slots: int) -> dict[str, Any]:
        n = n_slots * SLOT_VOLUMES
        guard_first = n_slots * sec_build_slot + n * sec_lags_vol + n * worst_pass * sec_arm_vol_14
        lean = n_slots * sec_build_slot + n * sec_lags_vol * PEAKS_GUARD / PEAKS_ALL + n * worst_pass * sec_arm_vol_14
        full = n_slots * sec_build_slot + n * (sec_lags_vol + sec_arm_vol_14)
        return {"core_hours_guard_first": round(guard_first / 3600.0, 1), "hours_on_seven_workers_guard_first": round(guard_first / 3600.0 / eff, 1),
                "core_hours_guard_first_with_a_lean_extraction_[an estimate by the count of peaks, not measured]": round(lean / 3600.0, 1),
                "core_hours_with_the_full_arm_on_every_volume": round(full / 3600.0, 1)}

    targets = []
    for label, s in (("a rehearsal of 64 parents", REHEARSAL_SLOTS), ("24 parents of Schedule B", VALIDATION_SLOTS)):
        for c in CHANCES:
            rate = 1.0 - c ** (1.0 / s)
            n0 = int(math.ceil(math.log(0.05) / math.log(1.0 - rate)))
            targets.append({"for": label, "slots_of_oblique_structure_in_it": s, "chance_of_no_false_slot": c, "rate_per_slot_at_most": float(f"{rate:.4g}"), "rate_per_10000_slots": round(rate * 1e4, 2),
                            "slots_without_a_false_SUPPORT_that_bound_the_rate_there_at_95": n0, "volumes": n0 * SLOT_VOLUMES, **cost_k(n0)})
    counts = []
    for b in BLOCKS:
        n = b * BLOCK_SLOTS
        for k in (0, 1, 2):
            u = upper95(k, n)
            counts.append({"blocks": b, "slots": n, "volumes": n * SLOT_VOLUMES, "false_slots_found": k, "rate_per_10000_slots_point": round(k / n * 1e4, 2), "rate_per_10000_slots_upper95": round(u * 1e4, 2),
                           "chance_of_a_clean_rehearsal_at_the_point_rate": r4(clean(k / n, REHEARSAL_SLOTS)), "chance_of_a_clean_rehearsal_at_the_bound": r4(clean(u, REHEARSAL_SLOTS)),
                           "chance_of_24_clean_parents_at_the_bound": r4(clean(u, VALIDATION_SLOTS)), **(cost_k(n) if k == 0 else {})})

    power = []
    for c in POWER_CHANCES:
        rate = 1.0 - c ** (1.0 / REHEARSAL_SLOTS)
        for b in BLOCKS:
            n = b * BLOCK_SLOTS
            p0 = (1.0 - rate) ** n
            p1 = n * rate * (1.0 - rate) ** (n - 1)
            power.append({"true_rate_leaves_a_rehearsal_clean_with_chance": c, "rate_per_10000_slots": round(rate * 1e4, 2), "blocks": b, "slots": n, "expected_false_slots": round(n * rate, 2),
                          "chance_of_no_false_slot": r4(p0), "chance_of_exactly_one": r4(p1), "chance_of_two_or_more": r4(1.0 - p0 - p1)})
    cal_seconds = CALIBRATION_SLOTS * (sec_build_slot + SLOT_VOLUMES * (sec_lags_vol + sec_arm_vol_14))
    seen14 = json.loads((HERE / "n17_seen_cell14.json").read_text(encoding="utf-8"))
    seen_false = {lay: sum(int(seen14["by_share"][sh][lay]["volumes_with_a_false_SUPPORT"]) for sh in seen14["by_share"]) for lay in ("exp1010_psdfb", "x11g", "x13c")}
    seen_vol = int(seen14["volumes"])
    calibration = {"slots": CALIBRATION_SLOTS, "volumes": CALIBRATION_SLOTS * SLOT_VOLUMES, "core_hours_with_the_full_arm_on_every_volume": round(cal_seconds / 3600.0, 1),
                   "hours_on_seven_workers": round(cal_seconds / 3600.0 / eff, 1),
                   "seen_rows_of_stage_3_[volumes of cell 14 with a false SUPPORT, of all]": {lay: [k, seen_vol] for lay, k in seen_false.items()},
                   "volumes_with_a_false_SUPPORT_expected_in_the_stratum_at_the_seen_rates": {lay: round(k / seen_vol * CALIBRATION_SLOTS * SLOT_VOLUMES, 1) for lay, k in seen_false.items()}}

    side_seconds = BLOCK_SLOTS * (sec_build_slot + SLOT_VOLUMES * (sec_lags_vol + 0.5 * (side_pass_035 + worst_pass) * sec_arm_vol_14))
    side = {"slots": BLOCK_SLOTS, "volumes": BLOCK_SLOTS * SLOT_VOLUMES, "shares_[half of the volumes at each]": [0.35, 0.65],
            "share_of_volumes_given_the_full_arm_at_a_share_of_0p35_[95 % bound on: a direction passes the light intercept guard or the wider primary]": side_pass_035,
            "share_of_volumes_given_the_full_arm_at_a_share_of_0p65_[the bound for the shares 0.50 to 0.80]": worst_pass,
            "seconds_of_a_slot_guard_first": r4(side_seconds / BLOCK_SLOTS),
            "core_hours_guard_first": round(side_seconds / 3600.0, 1), "hours_on_seven_workers": round(side_seconds / 3600.0 / eff, 1)}

    options = []
    for b in (4, 7, 14):
        n = b * BLOCK_SLOTS
        rest = n - CALIBRATION_SLOTS
        k_rest = rest * sec_build_slot + rest * SLOT_VOLUMES * sec_lags_vol + rest * SLOT_VOLUMES * worst_pass * sec_arm_vol_14
        y_seconds = sum(per_parent[str(c)]["seconds_of_the_arm"] + per_parent[str(c)]["seconds_of_the_station_lags"] for c in CELLS_CORE + CELLS_MORE) * 64
        total = y_seconds + cal_seconds + k_rest
        options.append({"blocks_of_stage_K": b, "slots_of_stage_K": n, "of_them_in_the_calibration_stratum": CALIBRATION_SLOTS,
                        "core_hours_stage_Y_[64 parents, the yield cells and the further cells]": round(y_seconds / 3600.0, 1),
                        "core_hours_calibration_stratum": round(cal_seconds / 3600.0, 1), "core_hours_rest_of_stage_K_guard_first": round(k_rest / 3600.0, 1),
                        "core_hours": round(total / 3600.0, 1), "hours_on_seven_workers": round(total / 3600.0 / eff, 1),
                        "chance_of_a_clean_rehearsal_at_the_bound_if_no_false_slot": r4(clean(upper95(0, n), REHEARSAL_SLOTS)),
                        "chance_of_a_clean_rehearsal_at_the_bound_if_one_false_slot": r4(clean(upper95(1, n), REHEARSAL_SLOTS))})

    doc = {"what": "Note 017, the Part H proposal: its arithmetic. Sizes and costs of the two stages from measured seconds and counts; builds no world and draws nothing; 1069600|10696124 is named in the proposal and not instantiated. "
                   "Descriptive: no bar and no selection.",
           "tables_read": {p.name: RB.sha_file(p) for p, _ in RB.TABLES}, "rows": len(rows), "parents_in_the_rows": len(parents),
           "inputs_sha256": {n: sha(HERE / n) for n in ("n17_parth_basis.json", "n17_seen_cell14.json", "n17_partd_run_ledger_H1.json", "n17_partd_run_ledger_H2.json", "n17_partd_runlog.json", "n17_partd_analysis.json", "n17_followup.json")},
           "measured": {"seconds_of_the_station_lags_of_a_volume_direction_[Part D, both halves]": r4(sec_lags_sd), "seconds_of_the_station_lags_of_a_volume_[two directions]": r4(sec_lags_vol),
                        "seconds_of_building_a_volume_[Part D]": r4(sec_build), "seconds_of_the_full_arm_on_a_volume_of_cell_14_[six rows]": r4(sec_arm_vol_14),
                        "seconds_of_an_evaluation_by_cell": {str(c): sec_row[c] for c in sorted(sec_row)},
                        "workers_worth_of_work_seven_workers_did_[Part D: core seconds of the units over wall seconds]": r4(eff),
                        "correlation_peaks_of_a_volume_direction_[all, those the primaries use]": [PEAKS_ALL, PEAKS_GUARD]},
           "a_parent_of_schedule_b_[by cell: rows, volumes, seconds]": per_parent,
           "stage_Y": {"cells_the_yield_rules_are_read_on": list(CELLS_CORE), "further_cells_[folds; real shifts on tilted sheets]": list(CELLS_MORE),
                       "yield_cells_alone": [stage_y(CELLS_CORE, n) for n in PARENT_OPTIONS], "with_the_further_cells": [stage_y(CELLS_CORE + CELLS_MORE, n) for n in PARENT_OPTIONS]},
           "stage_K": {"population": "oblique shared structure alone as cell 14 of Schedule B holds it: slots of eight volumes from one draw of textures and noise, shares 0.50 and 0.80, slopes 0.5 to 3 um per voxel",
                       "volumes_in_a_slot": SLOT_VOLUMES, "slots_in_a_rehearsal_of_64_parents": REHEARSAL_SLOTS, "slots_in_24_parents": VALIDATION_SLOTS, "seconds_of_building_a_slot_[Stage 3]": r4(sec_build_slot),
                       "seconds_of_a_slot_guard_first": r4(sec_build_slot + SLOT_VOLUMES * (sec_lags_vol + worst_pass * sec_arm_vol_14)), "seconds_of_a_slot_with_the_full_arm": r4(sec_build_slot + SLOT_VOLUMES * (sec_lags_vol + sec_arm_vol_14)),
                       "how_often_the_primaries_of_part_d_let_oblique_structure_pass": pass_rates,
                       "how_often_the_light_intercept_guard_lets_oblique_structure_pass": light_pass,
                       "share_of_volumes_given_the_full_arm_in_the_cost_[95 % bound on: a direction passes the light intercept guard or the wider primary]": worst_pass,
                       "what_a_target_asks_for": targets, "block_of_slots": BLOCK_SLOTS, "what_a_count_shows": counts,
                       "what_a_true_rate_gives_[early stop at the second false slot]": power, "calibration_stratum": calibration, "side_stratum": side},
           "options": options,
           "script_sha256": sha(Path(__file__)), "written_utc": utc()}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"measured": doc["measured"], "stage_Y": doc["stage_Y"], "targets": targets, "counts": counts[:9], "pass_rates": pass_rates}, indent=1)[:6000])


if __name__ == "__main__":
    main()
