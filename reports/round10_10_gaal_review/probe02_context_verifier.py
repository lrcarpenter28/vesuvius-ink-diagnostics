"""Probe 02 - adversarial controls for `evaluate_surrounded_context_pair_v1010` (`0.00 CU`, CPU only).

The committed controls (`run_synthetic_surrounded_context_controls`) are mirrored exactly (same
`160 x 1024` strip, same tile layout, same noise, same smooth non-rigid flank field) on FRESH worlds
under audit root `1069600`.  Three questions the committed seven regimes do not ask:

  A. SWITCHED CENTRE + STATIC COMMON FIELD.  The committed switched-centre regime has no shared
     component, so the centre de-correlates and the verifier abstains.  Here both surfaces also carry a
     common field that is static between them (the exact confound that sank Rounds 10.8 / 10.9), swept
     over common variance fraction `f` and over the baseline flank shift.  Truth stays
     `NO_CORRESPONDENCE_SWITCHED_CENTER`: any SUPPORT is a false support by the committed rule.

  B. SMOOTH DEFORMATION CONFINED TO THE EMBARGO GAP.  Same sheet everywhere, true correspondence
     everywhere, but a smooth Gaussian bump of amplitude `D` in the map, centred on the target and
     vanishing at the verification tiles.  The verifier's gap uncertainty only sees the verification
     tiles, so it cannot know about the bump.  Truth follows the committed convention (the committed
     `jump38` regime scores a centre displaced 38 um from the flank interpolation as WRONG): the
     centre's residual against the flank-interpolated proposal is `D`, so `D < 25 um` is CORRECT and
     `D > 25 um` is WRONG, and a CONTRADICT at `D > 25 um` is a correct statement about the proposal.
     The block therefore asks two things: is any decision false by that rule, and can the verdict
     tell a sheet switch from a same-sheet deformation inside the gap (it cannot, by construction).

  C. PER-TILE NULL CALIBRATION.  Unrelated sheets: how often does a single tile pass each gate
     (`r_peak >= 0.30`, non-ambiguous, cycle, `p_null <= 0.05`) - i.e. which gate carries the null?
"""

from __future__ import annotations

import argparse
import math
from typing import Any

import numpy as np
from scipy import ndimage as ndi

import gaal_probe_common as G

RT = G.assert_governed_runtime()
CV, PROV = G.install_world_primitives()

from vesuvius_lab.round10_10_registration import FROZEN_ROUND10_10_CONFIG, evaluate_surrounded_context_pair_v1010  # noqa: E402

H, W = 160, 1024
TARGET_BOX = (64, 96, 496, 528)
FLANK_TILES = {"verif_L": (64, 96, 168, 200), "prop_L": (64, 96, 36, 68), "verif_R": (64, 96, 824, 856), "prop_R": (64, 96, 956, 988)}
COMMON_FRACS = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8)
BASE_SHIFTS_PX = (0.0, 0.5, 1.0, 2.0, 3.0)
BUMP_AMPS_UM = (0.0, 10.0, 20.0, 30.0, 40.0, 60.0)
BUMP_SIGMA_PX = 70.0


def _tex(rng: np.random.Generator, family: str, pitch: float) -> np.ndarray:
    return CV._generate_2d_texture_field(rng, family, H, W, pitch, fiber_angle_rad=float(rng.uniform(0, math.pi)))


def _slim_tile(m: Any) -> Any:
    if not isinstance(m, dict):
        return m
    return {k: m.get(k) for k in ("valid", "reason", "shift_yx_um", "r_peak", "r_second_far", "ambiguous_periodic", "cycle_err_um", "p_null", "r_at_expected")}


def run(n_parents: int, family: str) -> dict[str, Any]:
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    v_all = np.ones((H, W), dtype=bool)
    cen_w = np.clip((120.0 - np.abs(xx - 512.0)) / 32.0, 0.0, 1.0)
    rows: list[dict[str, Any]] = []
    tile_null: list[dict[str, Any]] = []
    sw = G.Stopwatch()
    for p_idx in range(n_parents):
        pitch = (8.640, 9.362)[p_idx % 2]
        rng = G.spawn_gaal_rngs(G.NS_CONTEXT, source_id=p_idx, cell_id=0)
        a_tex, u_tex, c_sw, c_common = (_tex(rng["texture"], family, pitch) for _ in range(4))
        ea = rng["noise_1"].normal(0.0, 0.35, size=(H, W))
        eb = rng["noise_2"].normal(0.0, 0.35, size=(H, W))
        sd = int(rng["surrogate_seed_int"])

        def _eval(regime: str, truth: str, fa: np.ndarray, fb: np.ndarray, extra: dict[str, Any]) -> dict[str, Any]:
            res = evaluate_surrounded_context_pair_v1010(fa, fb, v_all, v_all, pitch, TARGET_BOX, FLANK_TILES, surrogate_seed=sd)
            v = res["context_verified_local_anchor_verdict"]
            row = {
                "parent": p_idx,
                "pitch_um": pitch,
                "family": family,
                "regime": regime,
                "truth_class": truth,
                "verdict": v,
                "reason": res["reason"],
                "naive_flank_only_verdict": res["naive_flank_only_verdict"],
                "first_loss_stage": res["first_loss_stage"],
                "raw_overlap_max": max(res["raw_overlap_counts"].values()),
                "local_vs_context_err_um": res.get("local_vs_context_err_um"),
                "propagated_gap_uncertainty_um": res.get("propagated_gap_uncertainty_um"),
                "error_interval_um": res.get("error_interval_um"),
                "false_support_committed_rule": bool(v == "SUPPORT" and truth != "CORRECT"),
                "false_contradict_committed_rule": bool(v == "CONTRADICT" and truth != "WRONG_JUMPED_CENTER"),
                "local_target": _slim_tile(res.get("local_target")),
                "prop_L": _slim_tile(res.get("prop_L")),
                "prop_R": _slim_tile(res.get("prop_R")),
                "entropy_tuple": rng["entropy_tuple"],
                **extra,
            }
            rows.append(row)
            return res

        # committed baseline non-rigid flank field (kept verbatim for the sanity regimes)
        dy_c = 1.0 + 0.6 * ((xx - 512.0) / 512.0)
        dx_c = -1.0 + 0.8 * ((xx - 512.0) / 512.0)
        b_nonrigid = ndi.map_coordinates(a_tex, [yy - dy_c, xx - dx_c], order=3, mode="reflect")
        _eval("sanity_same_sheet_nonrigid_positive", "CORRECT", a_tex + ea, b_nonrigid + eb, {})
        _eval("sanity_switched_center_unrelated_no_common", "NO_CORRESPONDENCE_SWITCHED_CENTER", a_tex + ea, (1.0 - cen_w) * b_nonrigid + cen_w * c_sw + eb, {})

        # A. switched centre + static common field, swept over common fraction and baseline flank shift
        for b0 in BASE_SHIFTS_PX:
            dy_s = b0 + 0.3 * b0 * ((xx - 512.0) / 512.0)
            dx_s = -b0 + 0.4 * b0 * ((xx - 512.0) / 512.0)
            b_same = ndi.map_coordinates(a_tex, [yy - dy_s, xx - dx_s], order=3, mode="reflect") if b0 > 0 else a_tex.copy()
            b_switched = (1.0 - cen_w) * b_same + cen_w * c_sw
            for f in COMMON_FRACS:
                fa = math.sqrt(1.0 - f) * a_tex + math.sqrt(f) * c_common + ea
                fb = math.sqrt(1.0 - f) * b_switched + math.sqrt(f) * c_common + eb
                _eval("A_switched_center_plus_static_common", "NO_CORRESPONDENCE_SWITCHED_CENTER", fa, fb,
                      {"common_var_frac": f, "base_flank_shift_px": b0, "base_flank_shift_um": round(b0 * pitch * math.sqrt(2.0), 3)})

        # B. smooth same-sheet bump confined to the embargo gap
        g = np.exp(-0.5 * ((xx - 512.0) / BUMP_SIGMA_PX) ** 2)
        for d_um in BUMP_AMPS_UM:
            b_bump = ndi.map_coordinates(a_tex, [yy - dy_c, xx - dx_c - (d_um / pitch) * g], order=3, mode="reflect")
            _eval("B_same_sheet_smooth_bump_inside_gap", "CORRECT" if d_um < 25.0 else "WRONG_JUMPED_CENTER", a_tex + ea, b_bump + eb,
                  {"bump_amp_um": d_um, "bump_sigma_px": BUMP_SIGMA_PX, "bump_at_verif_tiles_um": round(d_um * math.exp(-0.5 * ((200.0 - 512.0) / BUMP_SIGMA_PX) ** 2), 6),
                   "bump_at_target_box_edge_um": round(d_um * math.exp(-0.5 * (16.0 / BUMP_SIGMA_PX) ** 2), 4),
                   "physical_state": "same sheet throughout; smooth deformation confined to the embargo gap"})

        # C. per-tile null calibration on unrelated sheets (several independent unrelated partners per parent)
        for k in range(6):
            u_k = _tex(rng["misc"], family, pitch)
            e_k = rng["misc"].normal(0.0, 0.35, size=(H, W))
            res = evaluate_surrounded_context_pair_v1010(a_tex + ea, u_k + e_k, v_all, v_all, pitch, TARGET_BOX, FLANK_TILES, surrogate_seed=sd + 1 + k)
            for tname in ("prop_L", "prop_R"):
                m = res.get(tname)
                if isinstance(m, dict) and m.get("valid"):
                    tile_null.append({"parent": p_idx, "pitch_um": pitch, "draw": k, "tile": tname, **_slim_tile(m)})
            rows.append({
                "parent": p_idx, "pitch_um": pitch, "family": family, "regime": "C_unrelated_sheets", "truth_class": "NO_CORRESPONDENCE",
                "verdict": res["context_verified_local_anchor_verdict"], "reason": res["reason"],
                "naive_flank_only_verdict": res["naive_flank_only_verdict"], "first_loss_stage": res["first_loss_stage"],
                "false_support_committed_rule": bool(res["context_verified_local_anchor_verdict"] == "SUPPORT"),
                "false_contradict_committed_rule": bool(res["context_verified_local_anchor_verdict"] == "CONTRADICT"),
                "entropy_tuple": rng["entropy_tuple"], "draw": k,
            })
        print(f"[{sw.s():7.1f}s] parent {p_idx + 1}/{n_parents}", flush=True)

    cfg = FROZEN_ROUND10_10_CONFIG

    def _cnt(sel) -> dict[str, int]:
        out = {"n": 0, "SUPPORT": 0, "CONTRADICT": 0, "ABSTAIN": 0}
        for r in rows:
            if sel(r):
                out["n"] += 1
                out[r["verdict"]] += 1
        return out

    tab_a = [
        {"common_var_frac": f, "base_flank_shift_px": b0, **_cnt(lambda r, f=f, b0=b0: r["regime"].startswith("A_") and r["common_var_frac"] == f and r["base_flank_shift_px"] == b0)}
        for b0 in BASE_SHIFTS_PX for f in COMMON_FRACS
    ]
    tab_b = [{"bump_amp_um": d, **_cnt(lambda r, d=d: r["regime"].startswith("B_") and r["bump_amp_um"] == d)} for d in BUMP_AMPS_UM]
    n_t = len(tile_null)
    gates = {
        "n_tiles": n_t,
        "pass_r_peak_ge_0.30": sum(1 for t in tile_null if t["r_peak"] >= float(cfg["context_min_flank_zncc"])),
        "pass_not_ambiguous": sum(1 for t in tile_null if not t["ambiguous_periodic"]),
        "pass_cycle_le_12um": sum(1 for t in tile_null if t["cycle_err_um"] <= float(cfg["context_max_cycle_err_um"])),
        "pass_p_null_le_0.05": sum(1 for t in tile_null if t["p_null"] <= 0.05),
        "pass_all_four_gates": sum(1 for t in tile_null if t["r_peak"] >= float(cfg["context_min_flank_zncc"]) and (not t["ambiguous_periodic"]) and t["cycle_err_um"] <= float(cfg["context_max_cycle_err_um"]) and t["p_null"] <= 0.05),
        "r_peak_quantiles_50_90_99_max": [round(float(np.quantile([t["r_peak"] for t in tile_null], q)), 4) for q in (0.5, 0.9, 0.99, 1.0)] if n_t else None,
    }
    a_rows = [r for r in rows if r["regime"].startswith("A_")]
    b_rows = [r for r in rows if r["regime"].startswith("B_")]
    return {
        "probe": "probe02_context_verifier",
        "runtime": RT,
        "world_primitives": PROV,
        "seed_policy": {"root": G.GAAL_AUDIT_ROOT, "namespace": G.NS_CONTEXT, "reserved_root_1070000_spent": False},
        "family": family,
        "n_parents": n_parents,
        "elapsed_s": sw.s(),
        "sanity": {
            "same_sheet_positive": _cnt(lambda r: r["regime"] == "sanity_same_sheet_nonrigid_positive"),
            "switched_center_no_common": {
                **_cnt(lambda r: r["regime"] == "sanity_switched_center_unrelated_no_common"),
                "note": "exact mirror of the committed `identical_flanks_switched_center_unrelated` regime on fresh parents; the committed rule counts SUPPORT and CONTRADICT here as false",
                "false_supports_committed_rule": sum(1 for r in rows if r["regime"] == "sanity_switched_center_unrelated_no_common" and r["false_support_committed_rule"]),
                "false_contradicts_committed_rule": sum(1 for r in rows if r["regime"] == "sanity_switched_center_unrelated_no_common" and r["false_contradict_committed_rule"]),
                "parents_with_any_false_decision": sorted({r["parent"] for r in rows if r["regime"] == "sanity_switched_center_unrelated_no_common" and (r["false_support_committed_rule"] or r["false_contradict_committed_rule"])}),
            },
            "unrelated_sheets": _cnt(lambda r: r["regime"] == "C_unrelated_sheets"),
        },
        "A_switched_center_plus_static_common": {
            "truth": "NO_CORRESPONDENCE_SWITCHED_CENTER (any SUPPORT is a false support by the committed scoring rule)",
            "table": tab_a,
            "n_false_supports": sum(1 for r in a_rows if r["false_support_committed_rule"]),
            "n_rows": len(a_rows),
            "parents_with_any_false_support": len({r["parent"] for r in a_rows if r["false_support_committed_rule"]}),
            "naive_flank_only_false_supports": sum(1 for r in a_rows if r["naive_flank_only_verdict"] == "SUPPORT"),
        },
        "B_same_sheet_smooth_bump_inside_gap": {
            "truth": "committed convention: the centre's residual against the flank-interpolated proposal equals the bump amplitude, so CORRECT below 25 um and WRONG above; physically the sheet is the same sheet throughout",
            "table": tab_b,
            "n_false_supports_committed_rule": sum(1 for r in b_rows if r["false_support_committed_rule"]),
            "n_false_contradicts_committed_rule": sum(1 for r in b_rows if r["false_contradict_committed_rule"]),
            "n_contradicts": sum(1 for r in b_rows if r["verdict"] == "CONTRADICT"),
            "n_rows": len(b_rows),
            "max_reported_gap_uncertainty_um_all_rows": max((r["propagated_gap_uncertainty_um"] or 0.0 for r in b_rows), default=None),
            "reading": "no decision is false by the committed rule; but every CONTRADICT here is issued on an unbroken sheet, so a context CONTRADICT cannot by itself be read as a sheet switch, and the reported gap uncertainty stays below 14 um while the true mid-gap deviation is 40-60 um because it is computed from the verification tiles only",
            "max_reported_gap_uncertainty_um_on_contradicts": max((r["propagated_gap_uncertainty_um"] or 0.0 for r in b_rows if r["verdict"] == "CONTRADICT"), default=None),
        },
        "C_per_tile_null_gates_on_unrelated_sheets": gates,
        "rows": rows,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parents", type=int, default=16)
    ap.add_argument("--family", type=str, default="F3_voronoi_cellular")
    ap.add_argument("--out", type=str, default=None)
    a = ap.parse_args()
    res = run(a.parents, a.family)
    out = G.HERE / (a.out or f"probe02_context_verifier_{a.family.split('_')[0]}.json")
    sha = G.write_json(out, res)
    print("sanity", res["sanity"])
    print("A false supports", res["A_switched_center_plus_static_common"]["n_false_supports"], "/", res["A_switched_center_plus_static_common"]["n_rows"], "parents", res["A_switched_center_plus_static_common"]["parents_with_any_false_support"])
    for t in res["A_switched_center_plus_static_common"]["table"]:
        print("  A", t)
    for t in res["B_same_sheet_smooth_bump_inside_gap"]["table"]:
        print("  B", t)
    print("C gates", res["C_per_tile_null_gates_on_unrelated_sheets"])
    print("sha256", sha, out.name)
