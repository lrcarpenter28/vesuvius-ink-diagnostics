"""Two tabulations taken from COMMITTED bytes only (no simulation, no stand-in, `0.00 CU`).

1. Physical-anchor leak on no-correspondence material.
   How often did `check_physical_anchor_total_map_consistency` report `CONSISTENT_PHYSICAL_ANCHOR` on rows
   whose truth is NO_CORRESPONDENCE in the committed proposal-crossed battery, and which gate stopped them?

2. Pitch x landmark-loss in the committed curved rows, next to the chart's distance from the voxel lattice
   implied by the scene builder (`Nx = ceil(1520 / pitch)`, chart `linspace(-680, 680, round(1360/pitch)+1)`
   centred on the volume - `round10_6_registration.py` `_build_surface_from_z_profile` and
   `materialize_immutable_3d_scene`).

Reads `reports/round10_10_registration/round10_10_proposal_crossed_rows.csv` and
`round10_10_registration_summary.json`; writes `gaal_committed_rows_audit.json` next to this file.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict

import numpy as np

import gaal_probe_common as G

RT = G.assert_governed_runtime()
ARM = "exp1010_m3_physical_anchor_shadow"
PACK = G.REPO_ROOT / "reports" / "round10_10_registration"
LL = "ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS"


def chart_lattice_distance(pitch: float, n_vol: int, half_um: float, sample_pitch: float | None = None, radius_um: float = 95.0) -> float:
    sp = float(sample_pitch or pitch)
    n_side = int(round(2.0 * half_um / sp)) + 1
    u = np.linspace(-half_um, half_um, n_side)
    x_vx = 0.5 * (n_vol - 1) + u[np.abs(u) <= radius_um] / pitch
    return float(np.median(np.abs(x_vx - np.round(x_vx))))


def lag1_corr_of_bilinear_white_noise(pitch: float, n_vol: int, half_um: float, sample_pitch: float | None = None, radius_um: float = 95.0) -> float:
    """Lag-1 correlation between neighbouring chart samples of WHITE voxel noise, from the 1D linear-interpolation weights."""
    sp = float(sample_pitch or pitch)
    n_side = int(round(2.0 * half_um / sp)) + 1
    u = np.linspace(-half_um, half_um, n_side)
    x = 0.5 * (n_vol - 1) + u / pitch
    keep = np.where(np.abs(u) <= radius_um)[0]
    keep = keep[keep + 1 < n_side]
    out = []
    for i in keep:
        w = {}
        for j, xx in ((0, x[i]), (1, x[i + 1])):
            k = math.floor(xx)
            f = xx - k
            w[j] = {k: 1.0 - f, k + 1: f}
        cov = sum(w[0][k] * w[1].get(k, 0.0) for k in w[0])
        v0 = sum(v * v for v in w[0].values())
        v1 = sum(v * v for v in w[1].values())
        out.append(cov / math.sqrt(v0 * v1))
    return float(np.median(out))


def atten(r: float) -> float | None:
    """The `bg_var` divisor applied by `_estimate_defensible_3d_nuisances_v108` when `r_lat1 > 0.25`."""
    r = float(np.clip(r, 0.0, 0.95))
    return max(1.0 - (4.0 / 3.0) * r + (1.0 / 3.0) * r ** 4, 0.08) if r > 0.25 else None


def main() -> None:
    with (PACK / "round10_10_proposal_crossed_rows.csv").open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["method"] == ARM]
    summ = json.loads((PACK / "round10_10_registration_summary.json").read_text(encoding="utf-8"))

    # ---- 1. anchor leak --------------------------------------------------------------------------
    nc = [r for r in rows if r["realized_truth_type"] == "NO_CORRESPONDENCE"]
    reached = [r for r in nc if r["physical_anchor_outcome"]]
    leak = [r for r in nc if r["physical_anchor_outcome"] == "CONSISTENT_PHYSICAL_ANCHOR"]
    by_mat = {}
    for m in sorted({r["material"] for r in nc}):
        sub = [r for r in nc if r["material"] == m]
        lk = [r for r in sub if r["physical_anchor_outcome"] == "CONSISTENT_PHYSICAL_ANCHOR"]
        by_mat[m] = {
            "block": sorted({r["block"] for r in sub}),
            "n_rows": len(sub),
            "n_parents": len({r["parent_source_id"] for r in sub}),
            "anchor_outcomes": dict(sorted(Counter(r["physical_anchor_outcome"] or "NOT_REACHED" for r in sub).items())),
            "anchor_consistent_rows": len(lk),
            "anchor_consistent_parents": sorted({r["parent_source_id"] for r in lk}),
            "gate_that_stopped_the_anchor_consistent_rows": dict(sorted(Counter(r["reason"] for r in lk).items())),
            "signed_decisions": sum(1 for r in sub if r["verdict"] != "ABSTAIN"),
        }
    anchor_leak = {
        "no_correspondence_rows": len(nc),
        "rows_that_reached_the_anchor": len(reached),
        "anchor_reported_CONSISTENT": len(leak),
        "fraction_of_reached": round(len(leak) / max(len(reached), 1), 4),
        "flat_worlds_with_any_anchor_consistent_no_correspondence_row": sorted({r["parent_source_id"] for r in leak if r["block"].startswith("F1010")}),
        "n_flat_worlds": len({r["parent_source_id"] for r in nc if r["block"].startswith("F1010")}),
        "what_stopped_them": dict(sorted(Counter(r["reason"] for r in leak).items())),
        "signed_decisions_among_them": sum(1 for r in leak if r["verdict"] != "ABSTAIN"),
        "by_material": by_mat,
        "reading": "the anchor alone does not separate unrelated material from a correspondence; the committed zero rests on later gates (two-axis / competing-mode, censored peak, operator null, admissible-width envelope) stopping every such row",
    }

    # ---- 2. pitch x landmark loss in curved rows ----------------------------------------------------
    curved = [r for r in rows if r["block"].startswith("C1010")]
    tab = defaultdict(Counter)
    for r in curved:
        tab[(r["block"], r["pitch_um"], r["material"])][LL if r["reason"] == LL else "other_exit"] += 1
    geo = {
        "blockC_separated_CORRECT": 1.0, "blockC_separated_UNREL": 1.0, "blockC_pinch14_WRONG": 1.0,
        "gentle_pinch3p5_CORRECT": 1.0, "gentle_pinch3p5_WRONG": 1.0, "gentle_pinch7p0_CORRECT": 1.0, "gentle_pinch7p0_WRONG": 1.0,
        "blockC_tilted_spb108_CORRECT": 1.08, "curved_tilted_spb108_common80_var": 1.08,
    }
    curved_rows = []
    for (blk, p, mat), c in sorted(tab.items()):
        pitch = float(p)
        n_vol = int(math.ceil(1520.0 / pitch))
        spb = geo[mat]
        r_src = lag1_corr_of_bilinear_white_noise(pitch, n_vol, 680.0)
        r_dst = lag1_corr_of_bilinear_white_noise(pitch, n_vol, 680.0, sample_pitch=pitch * spb)
        r_med = float(np.median([r_src, r_dst]))
        a = atten(r_med)
        curved_rows.append({
            "block": blk, "pitch_um": pitch, "material": mat, "volume_side_vx": n_vol, "destination_sample_pitch_factor": spb,
            "n_rows": int(sum(c.values())), "landmark_loss_exits": int(c[LL]), "other_exits": int(c["other_exit"]),
            "source_chart_lattice_distance_vx": round(chart_lattice_distance(pitch, n_vol, 680.0), 4),
            "predicted_white_noise_lag1_corr_source": round(r_src, 4),
            "predicted_white_noise_lag1_corr_destination": round(r_dst, 4),
            "predicted_r_lat1_median_of_two_sides": round(r_med, 4),
            "predicted_bg_var_multiplier": (None if a is None else round(1.0 / a, 3)),
        })
    same_pitch = [r for r in curved_rows if r["destination_sample_pitch_factor"] == 1.0]
    pinch_tel = summ["proposal_crossed_battery"]["pinch_stage_telemetry"]
    tel = defaultdict(lambda: Counter())
    for t in pinch_tel:
        s, d = t["ray_filter_telemetry"]["station_1_src_on_orig"], t["ray_filter_telemetry"]["station_1_dst_all"]
        k = t["material"]
        tel[k]["n"] += 1
        tel[k]["src_in"] += s["n_in"]; tel[k]["src_var"] += s["lost_var_or_sdr"]; tel[k]["src_trough"] += s["lost_trough"]; tel[k]["src_corr"] += s["lost_step_corr"]
        tel[k]["dst_in"] += d["n_in"]; tel[k]["dst_var"] += d["lost_var_or_sdr"]
    telemetry = {k: {"n_records": v["n"], "station1_src_lost_var_or_sdr_frac": round(v["src_var"] / v["src_in"], 4), "station1_src_lost_trough": int(v["src_trough"]),
                     "station1_src_lost_step_corr_frac": round(v["src_corr"] / v["src_in"], 4), "station1_dst_all_lost_var_or_sdr_frac": round(v["dst_var"] / v["dst_in"], 4)} for k, v in sorted(tel.items())}
    pitch_table = {
        "rows": curved_rows,
        "same_pitch_charts_summary": {
            "at_8.640": {"rows": sum(r["n_rows"] for r in same_pitch if r["pitch_um"] < 9.0), "landmark_loss": sum(r["landmark_loss_exits"] for r in same_pitch if r["pitch_um"] < 9.0)},
            "at_9.362": {"rows": sum(r["n_rows"] for r in same_pitch if r["pitch_um"] > 9.0), "landmark_loss": sum(r["landmark_loss_exits"] for r in same_pitch if r["pitch_um"] > 9.0)},
        },
        "geometry_pitch_confound": "every pinch / fold cell and the UNRELATED cell are at 9.362; every separated-CORRECT and tilted-CORRECT cell is at 8.640",
        "committed_station1_telemetry_by_pinch_material": telemetry,
        "flat_battery_chart_lattice_distance_vx": {"8.640": round(chart_lattice_distance(8.640, 136, 480.0), 4), "9.362": round(chart_lattice_distance(9.362, 136, 480.0), 4)},
        "reading": "with same-pitch charts the landmark-loss exit tracks the chart's lattice phase (pitch), not the fold: it is total for the non-pinch UNRELATED cell too and does not vary with fold amplitude 3.5 / 7 / 14 um. See probe04 for the controlled test.",
    }

    out = {
        "probe": "gaal_committed_rows_audit",
        "runtime": RT,
        "source": "committed Round 10.10 CSV and summary JSON only",
        "arm": ARM,
        "anchor_leak_on_no_correspondence_rows": anchor_leak,
        "curved_pitch_vs_landmark_loss": pitch_table,
    }
    sha = G.write_json(G.HERE / "gaal_committed_rows_audit.json", out)
    print("anchor leak:", {k: anchor_leak[k] for k in ("no_correspondence_rows", "rows_that_reached_the_anchor", "anchor_reported_CONSISTENT", "fraction_of_reached", "flat_worlds_with_any_anchor_consistent_no_correspondence_row", "n_flat_worlds", "what_stopped_them", "signed_decisions_among_them")})
    for m, v in by_mat.items():
        print("  ", m, v["n_rows"], "consistent", v["anchor_consistent_rows"], v["anchor_consistent_parents"], v["gate_that_stopped_the_anchor_consistent_rows"])
    for r in curved_rows:
        print("  ", r)
    print(pitch_table["same_pitch_charts_summary"], pitch_table["flat_battery_chart_lattice_distance_vx"])
    for k, v in telemetry.items():
        print("  ", k, v)
    print("sha256", sha)


if __name__ == "__main__":
    main()
