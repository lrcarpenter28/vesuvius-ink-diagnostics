"""Figures cited in GAAL_ROUND10_10_REVIEW.md that no other output's summary block carries.

Everything here is a recount of COMMITTED bytes or of this directory's saved probe outputs.
No simulation, no stand-in call, no new random draw, `0.00 CU`. Aggregates only: no per-component
Real-CT record is written, and nothing here is a site attribution.

A. Committed Real-CT context JSON: the destination proposal flanks (which check failed, how many shared
   midplane voxels, how that compares with the size of the flank support and with wrap spacing).
B. Committed Real-CT context JSON: how many landmarks `exp1010` keeps at each stage of its waterfall.
C. Committed proposal-crossed CSV: interval coverage, the per-offset verdict table on the known-shift
   material, the Ada benchmark subset.
D. The physical anchor on the two static-common materials, committed rows against fresh worlds, by family.
E. The context verifier on the mirror of the committed switched-centre control: the false decisions.
F. Block S (a common field sheared along the normal): the total shift of the maps the anchor accepts.

Writes `gaal_review_figures.json` next to this file.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

import gaal_probe_common as G

RT = G.assert_governed_runtime()

from vesuvius_lab.round10_4_registration import compute_exact_finite_reserve_radii_px  # noqa: E402
from vesuvius_lab.round10_10_registration import FROZEN_ROUND10_10_CONFIG  # noqa: E402

ARM = "exp1010_m3_physical_anchor_shadow"
PACK = G.REPO_ROOT / "reports" / "round10_10_registration"
OVERLAP = "dst_raw_voxel_overlap_src_or_target"
TISSUE = "dst_tissue_lt75pct"
LL = "ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS"
STATIC_COMMON = ("common80_amp_unrel_w0.55", "common80_var_unrel_w0.55")
# Band voxel sizes as carried by the committed CSV's `pitch_um` column and the Fellowship notes.
BAND_VOXEL_UM = {"PHerc0800_B04": 8.64, "PHerc0813_B02": 9.362}


def q(values, probs=(0.0, 0.25, 0.5, 0.75, 1.0)) -> dict[str, float]:
    v = np.asarray(list(values), dtype=float)
    return {f"p{int(round(100 * p))}": round(float(np.quantile(v, p)), 4) for p in probs}


def part_a_and_b() -> tuple[dict, dict]:
    rc = json.loads((PACK / "round10_10_realct_context_feasibility_and_depth.json").read_text(encoding="utf-8"))
    recs = rc["records_50"]
    tile_px = int(FROZEN_ROUND10_10_CONFIG["context_tile_px"])
    support = {}
    for band, vox in BAND_VOXEL_UM.items():
        r_dog = int(compute_exact_finite_reserve_radii_px(vox, use_dog_context=True)["r_dog_px"])
        side = tile_px + 2 * r_dog
        support[band] = {"voxel_um": vox, "r_dog_px": r_dog, "support_side_px": side, "support_samples": side * side, "support_side_mm": round(side * vox / 1000.0, 3)}

    flanks = []
    per_pass = []
    for r in recs:
        sc = r["surrounded_context"]
        mine = []
        for side in ("dst_prop_L", "dst_prop_R"):
            fl = sc.get(side)
            if isinstance(fl, dict):
                mine.append({"band": r["band_id"], **fl})
        if mine:
            per_pass.append(tuple(sorted(str(f.get("stage_fail")) for f in mine)))
        flanks.extend(mine)
    verif = sum(1 for r in recs for side in ("dst_verif_L", "dst_verif_R") if isinstance(r["surrounded_context"].get(side), dict))
    ov_fl = [f for f in flanks if f.get("stage_fail") == OVERLAP]
    ti_fl = [f for f in flanks if f.get("stage_fail") == TISSUE]
    ov = np.array([f["ov_ab"] for f in ov_fl], dtype=float)
    sp = np.array([f["competing_wrap"]["dist_nb_um"] for f in ov_fl], dtype=float)
    sp_all = np.array([f["competing_wrap"]["dist_nb_um"] for f in flanks], dtype=float)
    share = np.array([f["ov_ab"] / support[f["band"]]["support_samples"] for f in ov_fl], dtype=float)
    rho = stats.spearmanr(ov, sp)
    thirds = []
    for name, idx in zip(("closest", "middle", "widest"), np.array_split(np.argsort(sp), 3)):
        thirds.append({"third": name, "n": int(idx.size), "spacing_um_min": float(sp[idx].min()), "spacing_um_max": float(sp[idx].max()), "ov_ab_median": float(np.median(ov[idx])), "ov_ab_min": float(ov[idx].min()), "ov_ab_max": float(ov[idx].max())})
    part_a = {
        "source": "committed round10_10_realct_context_feasibility_and_depth.json, records_50, aggregated",
        "flank_support_by_band": support,
        "support_rule": "A-side samples within chessboard distance r_dog_px of the tile, so (tile_px + 2 r_dog_px)^2 when unclipped; ov_ab counts trilinear corner voxel ids shared by the two midplanes over that support",
        "passes_with_destination_proposal_flanks": len(per_pass),
        "destination_proposal_flanks": len(flanks),
        "by_failed_check": dict(Counter(str(f.get("stage_fail")) for f in flanks)),
        "by_failed_check_and_band": {b: dict(Counter(str(f.get("stage_fail")) for f in flanks if f["band"] == b)) for b in BAND_VOXEL_UM},
        "passes_by_pair_of_failed_checks": {" + ".join(k): v for k, v in Counter(per_pass).items()},
        "flanks_carrying_ov_ab": sum(1 for f in flanks if "ov_ab" in f),
        "flanks_with_ov_ab_positive": int(np.count_nonzero(ov > 0)),
        "flanks_passed": sum(1 for f in flanks if f.get("passed")),
        "flanks_carrying_a_flank_match": sum(1 for f in flanks if "flank_match" in f),
        "destination_verification_flanks_evaluated": verif,
        "tissue_failed_flank_tissue_fraction": q([f["dst_tissue_frac"] for f in ti_fl], (0.0, 0.5, 1.0)),
        "ov_ab": {**q(ov), "n": int(ov.size), "at_most_100": int(np.count_nonzero(ov <= 100)), "at_most_300": int(np.count_nonzero(ov <= 300)), "at_most_1000": int(np.count_nonzero(ov <= 1000))},
        "ov_ab_as_share_of_support_samples_by_band": {b: {**q([s for s, f in zip(share, ov_fl) if f["band"] == b]), "ov_ab_median": float(np.median([f["ov_ab"] for f in ov_fl if f["band"] == b])), "n": sum(1 for f in ov_fl if f["band"] == b)} for b in BAND_VOXEL_UM},
        "spacing_um_all_flanks": {**q(sp_all, (0.0, 0.5, 1.0)), "n": int(sp_all.size)},
        "spacing_um_overlap_failed_flanks": {**q(sp, (0.0, 0.5, 1.0)), "n": int(sp.size)},
        "spacing_note": "dist_nb_um is the distance from the tile centre to the neighbouring wrap's midplane: one point per flank",
        "spearman_ov_ab_vs_spacing": {"rho": round(float(rho.statistic), 4), "p": round(float(rho.pvalue), 4)},
        "ov_ab_by_spacing_third": thirds,
        "ov_b_tgt_positive": sum(1 for f in flanks if (f.get("ov_b_tgt") or 0) > 0),
    }

    keys = ("n_direct_sign_kept", "n_geom0_kept", "n_s1_disjoint_proposal", "n_s1_disjoint_normal", "n_ray_continuity_kept", "n_final_fitted")
    ex = [r["exp1010"] for r in recs]
    tsp = np.array([r["surrounded_context"]["target_competing_wrap"]["dist_nb_um"] for r in recs], dtype=float)
    n0 = np.array([e["n_original_eligible"] for e in ex], dtype=float)
    g0 = np.array([e["n_geom0_kept"] for e in ex], dtype=float) / n0
    rho_g = stats.spearmanr(tsp, g0)

    def first_loss(e: dict) -> str:
        if e["n_original_eligible"] < 64:
            return "fewer_than_64_original_landmarks"
        for k in keys:
            if 2 * e[k] <= e["n_original_eligible"]:
                return k
        return "none"

    reached = [e for e in ex if e["n_s1_disjoint_normal"] > 0 or e["n_s1_disjoint_proposal"] > 0]
    widest = np.argsort(tsp)[::-1][:5]
    pa = [r["paired_12plane_availability"] for r in recs]
    n_st = len(pa[0]["normal_planes"])
    recount = {
        f"{pairing}_{flag}": [sum(1 for p in pa if p[f"{pairing}_planes"][k][flag]) for k in range(n_st)]
        for pairing in ("proposal", "normal")
        for flag in ("strict_majority_alive", "strict_majority_after_dog")
    }
    committed_summary = rc["paired_12plane_availability_summary_50"]
    paired = {
        "what": "per outward station, the number of the 50 passes that keep a strict majority of their original landmarks jointly alive on both surfaces",
        "outward_step_vx_by_station": [sorted({float(p["normal_planes"][k]["outward_step_vx"]) for p in pa}) for k in range(n_st)],
        "recount_from_records": recount,
        "committed_summary": {k: committed_summary[k] for k in ("proposal_strict_majority_alive", "normal_strict_majority_alive", "proposal_strict_majority_after_dog", "normal_strict_majority_after_dog")},
        "recount_matches_committed_summary": bool(
            recount["proposal_strict_majority_alive"] == committed_summary["proposal_strict_majority_alive"]
            and recount["normal_strict_majority_alive"] == committed_summary["normal_strict_majority_alive"]
            and recount["proposal_strict_majority_after_dog"] == committed_summary["proposal_strict_majority_after_dog"]
            and recount["normal_strict_majority_after_dog"] == committed_summary["normal_strict_majority_after_dog"]
        ),
        "committed_first_lost_majority_stage_hist": committed_summary["first_lost_majority_stage_hist"],
    }
    part_b = {
        "paired_plane_depth_availability": paired,
        "source": "committed round10_10_realct_context_feasibility_and_depth.json, records_50[].exp1010, aggregated",
        "passes": len(ex),
        "exit_reasons": dict(Counter(e["reason"] for e in ex)),
        "fit_executed": sum(1 for e in ex if e.get("fit_executed")),
        "passes_keeping_a_strict_majority_of_original_landmarks_after": {k: sum(1 for e in ex if e["n_original_eligible"] >= 64 and 2 * e[k] > e["n_original_eligible"]) for k in keys},
        "stage_at_which_the_majority_is_first_lost": dict(Counter(first_loss(e) for e in ex)),
        "passes_reaching_station_1": len(reached),
        "passes_stopping_before_station_1": len(ex) - len(reached),
        "exit_reasons_of_passes_reaching_station_1": dict(Counter(e["reason"] for e in reached)),
        "share_kept_through_station_1_ray_filter_among_those": q([e["n_ray_continuity_kept"] / e["n_original_eligible"] for e in reached], (0.0, 0.5, 1.0)),
        "share_kept_at_common_normal_geometry_gate": q(g0),
        "spearman_geometry_share_vs_target_neighbour_spacing": {"rho": round(float(rho_g.statistic), 4), "p": round(float(rho_g.pvalue), 4)},
        "target_neighbour_spacing_um": q(tsp, (0.0, 0.5, 1.0)),
        "five_widest_pairs": {"spacing_um_min": float(tsp[widest].min()), "spacing_um_max": float(tsp[widest].max()), "geometry_share_min": round(float(g0[widest].min()), 4), "geometry_share_max": round(float(g0[widest].max()), 4)},
    }
    return part_a, part_b


def part_c() -> dict:
    rows = [r for r in csv.DictReader(open(PACK / "round10_10_proposal_crossed_rows.csv", encoding="utf-8")) if r["method"] == ARM]

    def num(x: str):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    def covers(r: dict, lo: str, hi: str):
        t, a, b = num(r["true_median_error_um"]), num(r[lo]), num(r[hi])
        if t is None or a is None or b is None or not np.isfinite([t, a, b]).all():
            return None
        return bool(a <= t <= b)

    decided = [r for r in rows if r["verdict"] != "ABSTAIN"]
    cov = {}
    for label, lo, hi in (("error_interval", "error_ci_low_um", "error_ci_high_um"), ("nonrigid_interval", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um")):
        d = [covers(r, lo, hi) for r in decided]
        a = [c for c in (covers(r, lo, hi) for r in rows) if c is not None]
        cov[label] = {"decided_rows_with_interval_and_truth": sum(1 for c in d if c is not None), "of_which_cover": sum(1 for c in d if c), "all_rows_with_interval_and_truth": len(a), "of_which_cover_all": sum(1 for c in a if c)}
    ks = [r for r in rows if r["material"] == "known_shift_valid18_w0.55"]
    by_off = defaultdict(Counter)
    resid = {}
    for r in ks:
        by_off[r["offset_label"]][r["verdict"]] += 1
        t = num(r["true_median_error_um"])
        if t is not None:
            resid.setdefault(r["offset_label"], []).append(t)
    table = [{"offset_label": k, "true_error_um_median": round(float(np.median(resid[k])), 2), "n": sum(v.values()), **dict(v)} for k, v in by_off.items()]
    table.sort(key=lambda d: d["true_error_um_median"])
    ada = [r for r in ks if r["offset_label"] in ("off_0", "off_+18", "off_-16_ada_wrong34")]
    c80 = defaultdict(Counter)
    for r in rows:
        if r["material"] == "common80_var_unrel_w0.55":
            c80[r["offset_label"]][r["verdict"]] += 1
    return {
        "source": "committed round10_10_proposal_crossed_rows.csv, arm " + ARM,
        "rows": len(rows),
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
        "decided_rows": len(decided),
        "decided_by_block": dict(Counter(r["block"] for r in decided)),
        "decided_by_material": dict(Counter(r["material"] for r in decided)),
        "decided_by_pitch": dict(Counter(r["pitch_um"] for r in decided)),
        "interval_coverage_of_true_median_error": cov,
        "known_shift_material_by_proposal_offset_sorted_by_true_error": table,
        "ada_benchmark_subset_offsets_0_plus18_minus16": {"n": len(ada), **dict(Counter(r["verdict"] for r in ada))},
        "common80_var_rows_abstaining_at_every_offset": all(set(v) == {"ABSTAIN"} for v in c80.values()),
        "common80_var_offsets": len(c80),
        "common80_var_rows": sum(sum(v.values()) for v in c80.values()),
    }


def part_d() -> dict:
    out: dict = {"materials": list(STATIC_COMMON), "definition_of_reached": "the anchor returned an outcome other than NOT_REACHED"}
    committed = [r for r in csv.DictReader(open(PACK / "round10_10_proposal_crossed_rows.csv", encoding="utf-8")) if r["method"] == ARM and r["material"] in STATIC_COMMON]
    out["committed_pack_one_family_8_worlds"] = {
        "rows": len(committed),
        "reached_the_anchor": sum(1 for r in committed if r["physical_anchor_outcome"] not in ("NOT_REACHED", "")),
        "anchor_CONSISTENT": sum(1 for r in committed if r["physical_anchor_outcome"] == "CONSISTENT_PHYSICAL_ANCHOR"),
        "anchor_outcomes": dict(Counter(r["physical_anchor_outcome"] for r in committed)),
        "signed_decisions": sum(1 for r in committed if r["verdict"] != "ABSTAIN"),
    }
    fresh = []
    for src, fn in (("R", "probe01_blockR_rows.csv"), ("P06", "probe06_static_common_amplification_rows.csv")):
        for r in csv.DictReader(open(G.HERE / fn, encoding="utf-8")):
            if r["method"] == ARM and r["material"] in STATIC_COMMON:
                fresh.append({**r, "src": src})
    by_family = {}
    for fam in sorted({r["family"] for r in fresh}):
        fr = [r for r in fresh if r["family"] == fam]
        cons = [r for r in fr if r["anchor_outcome"] == "CONSISTENT_PHYSICAL_ANCHOR"]
        by_family[fam] = {
            "units": len({(r["src"], r["world"], r["pitch_um"]) for r in fr}),
            "rows": len(fr),
            "reached_the_anchor": sum(1 for r in fr if r["anchor_outcome"] not in ("NOT_REACHED", "")),
            "anchor_CONSISTENT": len(cons),
            "units_with_any_anchor_CONSISTENT": len({(r["src"], r["world"], r["pitch_um"]) for r in cons}),
            "anchor_CONSISTENT_by_world_pitch_material": {f"world {w} | pitch {p} | {m}": n for (w, p, m), n in sorted(Counter((r["world"], r["pitch_um"], r["material"]) for r in cons).items())},
            "what_happened_to_the_anchor_CONSISTENT_rows": dict(Counter(r["reason"] for r in cons)),
            "landmark_retention_of_the_anchor_CONSISTENT_rows": q([int(r["n_final_fitted"]) / int(r["n_original_eligible"]) for r in cons], (0.0, 0.5, 1.0)) if cons else None,
            "signed_decisions_all_false_by_the_committed_rule": sum(1 for r in fr if r["verdict"] != "ABSTAIN"),
        }
    out["fresh_worlds_blocks_R_and_probe06_by_standin_family"] = by_family
    return out


def part_e() -> dict:
    out = {}
    for fam in ("F3", "F4"):
        j = json.loads((G.HERE / f"probe02_context_verifier_{fam}.json").read_text(encoding="utf-8"))
        rows = [r for r in j["rows"] if r["regime"].startswith("sanity_switched_center_unrelated_no_common")]
        bad = [r for r in rows if r["false_support_committed_rule"] or r["false_contradict_committed_rule"]]
        out[fam] = {
            "family": j["family"],
            "parents": len(rows),
            "verdicts": dict(Counter(r["verdict"] for r in rows)),
            "false_decisions": [
                {
                    "parent": r["parent"],
                    "verdict": r["verdict"],
                    "centre_r_at_expected": r["local_target"]["r_at_expected"],
                    "centre_r_peak": r["local_target"]["r_peak"],
                    "centre_p_null": r["local_target"]["p_null"],
                    "local_vs_context_err_um": r["local_vs_context_err_um"],
                    "propagated_gap_uncertainty_um": r["propagated_gap_uncertainty_um"],
                }
                for r in bad
            ],
            "rows_carrying_raw_overlap_max": sum(1 for r in j["rows"] if r.get("raw_overlap_max") is not None),
            "rows_total": len(j["rows"]),
            "max_raw_overlap": max(int(r["raw_overlap_max"]) for r in j["rows"] if r.get("raw_overlap_max") is not None),
        }
    return out


def part_f() -> dict:
    """Block S (common field sheared along the normal): what total shift does the anchor accept?"""
    rows = [r for r in csv.DictReader(open(G.HERE / "probe01_blockS_rows.csv", encoding="utf-8")) if r["method"] == ARM]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["truth_class"], r["material"])].append(r)
    table = []
    for (truth, material), rs in sorted(groups.items()):
        cons = [r for r in rs if r["anchor_outcome"] == "CONSISTENT_PHYSICAL_ANCHOR"]
        shifts = [float(r["anchor_median_total_shift_um"]) for r in cons if r["anchor_median_total_shift_um"] not in ("", None)]
        table.append(
            {
                "truth_class": truth,
                "material": material,
                "rows": len(rs),
                "shear_um_per_vx": sorted({float(r["shear_um_per_vx"]) for r in rs}),
                "true_offset_between_the_two_surfaces_um": sorted({float(r["surface_apparent_shift_um"]) for r in rs}),
                "verdicts": dict(Counter(r["verdict"] for r in rs)),
                "anchor_outcomes": dict(Counter(r["anchor_outcome"] or "NOT_REACHED" for r in rs)),
                "anchor_CONSISTENT_rows": len(cons),
                "anchor_CONSISTENT_fitted_total_shift_um": q(shifts, (0.0, 0.5, 1.0)) if shifts else None,
                "what_stopped_the_anchor_CONSISTENT_rows": dict(Counter(r["reason"] for r in cons)),
            }
        )
    return {"source": "probe01_blockS_rows.csv, arm " + ARM, "rows": len(rows), "signed_decisions": sum(1 for r in rows if r["verdict"] != "ABSTAIN"), "by_truth_and_material": table}


def main() -> None:
    a, b = part_a_and_b()
    out = {
        "probe": "gaal_review_figures",
        "runtime": RT,
        "new_random_draws": False,
        "A_realct_destination_flanks_committed": a,
        "B_realct_exp1010_stage_counts_committed": b,
        "C_committed_csv_exp1010": part_c(),
        "D_anchor_on_static_common_material": part_d(),
        "E_context_switched_centre_mirror_false_decisions": part_e(),
        "F_sheared_common_field_block_S": part_f(),
    }
    sha = G.write_json(G.HERE / "gaal_review_figures.json", out)
    print(json.dumps(out["A_realct_destination_flanks_committed"], ensure_ascii=False)[:3800])
    print(json.dumps(out["B_realct_exp1010_stage_counts_committed"], ensure_ascii=False))
    print(json.dumps(out["C_committed_csv_exp1010"], ensure_ascii=False)[:3600])
    print(json.dumps(out["D_anchor_on_static_common_material"], ensure_ascii=False))
    print(json.dumps(out["E_context_switched_centre_mirror_false_decisions"], ensure_ascii=False))
    for row in out["F_sheared_common_field_block_S"]["by_truth_and_material"]:
        if row["anchor_CONSISTENT_rows"]:
            print(row["truth_class"], row["material"], row["true_offset_between_the_two_surfaces_um"], row["anchor_CONSISTENT_rows"], row["anchor_CONSISTENT_fitted_total_shift_um"], row["verdicts"])
    print("sha256", sha)


if __name__ == "__main__":
    main()
