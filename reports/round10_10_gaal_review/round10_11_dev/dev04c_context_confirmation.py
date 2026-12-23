"""Dev 04c - CONFIRMATION of the context-verifier variant that survived the follow-up (`0.00 CU`, dev root only).

WHERE THIS STANDS
  `dev04`  (namespace `10696104`, pre-registered candidate `V3s`): FAILED its zero bar, 6 of 48 parents.
  `dev04b` (namespace `10696106`, pre-registered candidate `V5`):  FAILED its zero bar, 4 of 48 parents, as
           predicted in its own docstring.  In that run two EXPLORATORY add-ons together made no false
           decision: boundary-peak abstention (E1) and the decoy rank gate (E2).  `V9` = `V3s` + E1 + E2 also
           kept every correct decision of the committed verifier (280 of 280).
An exploratory zero is not evidence.  This run exposes `V9`, unchanged, to fresh parents.

WHAT IS FROZEN
`gaal11_context_shadow.py` and `gaal11_context_shadow2.py`, byte for byte (digests in the earlier freeze files
and in `dev04c_design_freeze.json`).  No rule, gate or threshold is changed.  Audit root `1069600`, NEW namespace
`10696107` (`--selftest` uses `10696105`, source ids 800 + parent).  Same strip, tiles, noise and scoring rule as
`dev04` / `dev04b`; base displacement `b3 = (3, -3) px`.

REGIMES PER PARENT (46 pairs): everything in `dev04b`, plus the two static-common groups of `dev04` that
`dev04b` had dropped
  P    same sheet                                                              truth CORRECT
  S6n  narrow switched centre, 16 independent partners                         no decision allowed
  S6w  wide switched centre, 6 independent partners                            no decision allowed
  An   narrow switched centre + static common field, fractions 0.2 0.5 0.8     no decision allowed
  Aw   WIDE switched centre + static common field, fractions 0.2 0.5 0.8       no decision allowed   (added)
  D    same sheet + static common field, fractions 0.5 0.65 0.8                truth CORRECT          (added)
       (a SUPPORT counts as correct only if the target tile's measured displacement is within 25 um of the
       true one: locking onto the common field at zero displacement is a false decision)
  J    centre jumped by 38 um, narrow and wide zone                            truth WRONG_JUMPED_CENTER
  B70  smooth bump sigma 70 px, 0 / 20 / 40 / 60 um                            committed convention
  B25  smooth bump sigma 25 px, 40 / 60 um                                     committed convention
  C    6 unrelated partners                                                    no decision allowed

ENDPOINTS, AND WHAT COUNTS AS FAILING (written before namespace `10696107` was drawn)
  G1  safety, PRIMARY.  Parents (family x parent, 48 units) with ANY false decision by `V9`.  Bar: zero.
      `V8` (= `V9` + the two near checkpoints) can only abstain where `V9` decides, so it needs no bar of its own.
  G2  cost.  Of the committed verifier's correct decisions, the fraction `V9` keeps.  Bar: at least `0.90`.
  G3  per-pair rate.  False decisions of `V9` over the no-correspondence pairs (S6n, S6w, An, Aw, C: 34 per
      parent, 1,632 in all) with a 95 % Clopper-Pearson bound; also pooled with `dev04b`, labelled as such
      because `dev04b` was exploratory for `V9`.
  G4  calibration of the decoy rank gate on unrelated tiles, against the nominal `1 / (K + 1)`.
  EXPECTATION, stated in advance: unknown.  `dev04b` showed 0 false decisions by `V9` in 1,488 no-correspondence
  pairs.  If the true per-pair rate were `0.1 %`, this run would show at least one false decision with
  probability `1 - 0.999^1632 = 80 %`; at `0.02 %`, `28 %`.  A failure here is therefore quite possible and
  will be reported as one.

`1070000` is never instantiated.  No threshold is chosen from these rows.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Optional

import numpy as np
from scipy import ndimage as ndi

import gaal11_common as C

G = C.G
RT = G.assert_governed_runtime()
CV, PROV = G.install_world_primitives()

import gaal11_context_shadow as S1  # noqa: E402
import gaal11_context_shadow2 as S2  # noqa: E402

NS11_CONTEXT_CONFIRM = 10696107  # new second-slot namespace under the audit root; not used by any earlier run
H, W = 160, 1024
TARGET_BOX = (64, 96, 496, 528)
FLANK_TILES = {"verif_L": (64, 96, 168, 200), "prop_L": (64, 96, 36, 68), "verif_R": (64, 96, 824, 856), "prop_R": (64, 96, 956, 988)}
FAMILIES = ("F3_voronoi_cellular", "F4_bandpass_warped")
B3 = (3.0, -3.0)
N_NARROW, N_WIDE, N_UNREL = 16, 6, 6
SWITCH_COMMON_FRACS = (0.2, 0.5, 0.8)
SAME_SHEET_COMMON_FRACS = (0.5, 0.65, 0.8)
NOISE_STD = 0.35
ALL_TILES = ("prop_L", "prop_R", "verif_L", "verif_R", "target", "near_L", "near_R")
TILE_FIELDS = ("valid", "dy", "dx", "r", "r2", "amb", "cyc", "p39", "ps", "bnd", "dK", "dmax", "dmean", "dsd", "dp", "dz", "drank")
VARIANT_KEYS = ("V0", "V3s", "V5", "V6", "V7", "V8", "V9")
PRIMARY = "V9"
NO_CORR_GROUPS = ("S6n", "S6w", "An", "Aw", "C")
BASE_COLS = ["family", "parent", "pitch_um", "group", "regime", "common_var_frac", "bump_amp_um", "bump_sigma_px", "truth_class",
             "true_tgt_dy_px", "true_tgt_dx_px", "tgt_shift_err_vs_truth_um", "committed_verdict", "committed_reason", "tiles_checked_against_committed"]
ROW_COLS = BASE_COLS + [f"{v}_{k}" for v in VARIANT_KEYS for k in ("verdict", "reason", "outcome")] + [f"{t}_{f}" for t in ALL_TILES for f in TILE_FIELDS] + ["entropy_tuple"]


def outcome(verdict: str, truth: str, tgt_shift_err_um: Optional[float]) -> str:
    """Identical to the scoring rule of `dev04_context_controls.py` and `dev04b_context_followup.py`."""
    if verdict == "ABSTAIN":
        return "abstain"
    if truth == "CORRECT":
        return "correct" if (verdict == "SUPPORT" and tgt_shift_err_um is not None and tgt_shift_err_um <= 25.0) else "false"
    if truth == "WRONG_JUMPED_CENTER":
        return "correct" if verdict == "CONTRADICT" else "false"
    return "false"


def _unit(args: tuple) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    ns, fam_idx, p_idx = args
    family = FAMILIES[fam_idx]
    pitch = (8.640, 9.362)[p_idx % 2]
    rng = C.spawn_dev_rngs(ns, source_id=p_idx, cell_id=fam_idx)
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    t_lin = (xx - 512.0) / 512.0

    def _tex(r: np.random.Generator) -> np.ndarray:
        return CV._generate_2d_texture_field(r, family, H, W, pitch, fiber_angle_rad=float(r.uniform(0, math.pi)))

    a_tex, c_sw, c_common = _tex(rng["texture"]), _tex(rng["texture"]), _tex(rng["texture"])
    ea = rng["noise_1"].normal(0.0, NOISE_STD, size=(H, W))
    eb = rng["noise_2"].normal(0.0, NOISE_STD, size=(H, W))
    sd = int(rng["surrogate_seed_int"])
    v_all = np.ones((H, W), dtype=bool)
    cen_wide = np.clip((120.0 - np.abs(xx - 512.0)) / 32.0, 0.0, 1.0)
    cen_narrow = np.clip((56.0 - np.abs(xx - 512.0)) / 16.0, 0.0, 1.0)

    def _warp(extra_dx_px: Any = 0.0) -> np.ndarray:
        dy = B3[0] + 0.6 * t_lin
        dx = B3[1] + 0.8 * t_lin + extra_dx_px
        return ndi.map_coordinates(a_tex, [yy - dy, xx - dx], order=3, mode="reflect")

    same = _warp()
    regimes: list[dict[str, Any]] = []

    def _add(group: str, regime: str, truth: str, fa: np.ndarray, fb: np.ndarray, *, f: Optional[float] = None, bump: Optional[float] = None,
             bsig: Optional[float] = None, true_shift: Optional[tuple[float, float]] = None, seed: Optional[int] = None) -> None:
        regimes.append({"group": group, "regime": regime, "truth": truth, "fa": fa, "fb": fb, "f": f, "bump": bump, "bsig": bsig, "true_shift": true_shift, "seed": sd if seed is None else seed})

    _add("P", "same_sheet_b3", "CORRECT", a_tex + ea, same + eb, true_shift=B3)
    sw_n = (1.0 - cen_narrow) * same + cen_narrow * c_sw
    sw_w = (1.0 - cen_wide) * same + cen_wide * c_sw
    for f in SWITCH_COMMON_FRACS:
        ca, cb = math.sqrt(1.0 - f), math.sqrt(f)
        _add("An", "narrow_switched_center_static_common_b3", "NO_CORRESPONDENCE_SWITCHED_CENTER", ca * a_tex + cb * c_common + ea, ca * sw_n + cb * c_common + eb, f=f)
        _add("Aw", "wide_switched_center_static_common_b3", "NO_CORRESPONDENCE_SWITCHED_CENTER", ca * a_tex + cb * c_common + ea, ca * sw_w + cb * c_common + eb, f=f)
    for f in SAME_SHEET_COMMON_FRACS:
        ca, cb = math.sqrt(1.0 - f), math.sqrt(f)
        _add("D", "same_sheet_static_common_b3", "CORRECT", ca * a_tex + cb * c_common + ea, ca * same + cb * c_common + eb, f=f, true_shift=B3)
    jump_px = 38.0 / pitch
    b_jump = _warp(jump_px)
    for zone, cen in (("wide", cen_wide), ("narrow", cen_narrow)):
        _add("J", f"jump38_{zone}_b3", "WRONG_JUMPED_CENTER", a_tex + ea, (1.0 - cen) * same + cen * b_jump + eb, true_shift=(B3[0], B3[1] + jump_px))
    for sig_px, amps in ((70.0, (0.0, 20.0, 40.0, 60.0)), (25.0, (40.0, 60.0))):
        bump_g = np.exp(-0.5 * ((xx - 512.0) / sig_px) ** 2)
        for d_um in amps:
            _add("B70" if sig_px == 70.0 else "B25", f"smooth_bump_sigma{int(sig_px)}px_b3", "CORRECT" if d_um < 25.0 else "WRONG_JUMPED_CENTER",
                 a_tex + ea, _warp((d_um / pitch) * bump_g) + eb, bump=d_um, bsig=sig_px, true_shift=(B3[0], B3[1] + d_um / pitch))
    for k in range(N_NARROW):
        u_k = _tex(rng["misc"])
        e_k = rng["misc"].normal(0.0, NOISE_STD, size=(H, W))
        _add("S6n", f"narrow_switched_center_partner{k:02d}_b3", "NO_CORRESPONDENCE_SWITCHED_CENTER", a_tex + ea, (1.0 - cen_narrow) * same + cen_narrow * u_k + eb, f=0.0, seed=sd + 201 + k)
        if k < N_WIDE:
            _add("S6w", f"wide_switched_center_partner{k:02d}_b3", "NO_CORRESPONDENCE_SWITCHED_CENTER", a_tex + ea, (1.0 - cen_wide) * same + cen_wide * u_k + eb, f=0.0, seed=sd + 101 + k)
        if k < N_UNREL:
            _add("C", f"unrelated_sheets_{k:02d}", "NO_CORRESPONDENCE", a_tex + ea, u_k + e_k, seed=sd + 1 + k)

    rows: list[dict[str, Any]] = []
    for rg in regimes:
        res = S2.evaluate_followup(rg["fa"], rg["fb"], v_all, v_all, pitch, TARGET_BOX, FLANK_TILES, surrogate_seed=int(rg["seed"]), dev_ns=ns)
        com = res["committed"]
        tgt = res["tiles"]["target"]
        err_truth = None
        if rg["true_shift"] is not None and tgt["valid"]:
            err_truth = round(math.hypot(tgt["shift_yx_px"][0] - rg["true_shift"][0], tgt["shift_yx_px"][1] - rg["true_shift"][1]) * pitch, 3)
        row: dict[str, Any] = {
            "family": family, "parent": p_idx, "pitch_um": pitch, "group": rg["group"], "regime": rg["regime"], "common_var_frac": rg["f"],
            "bump_amp_um": rg["bump"], "bump_sigma_px": rg["bsig"], "truth_class": rg["truth"],
            "true_tgt_dy_px": None if rg["true_shift"] is None else round(rg["true_shift"][0], 4),
            "true_tgt_dx_px": None if rg["true_shift"] is None else round(rg["true_shift"][1], 4),
            "tgt_shift_err_vs_truth_um": err_truth,
            "committed_verdict": com["context_verified_local_anchor_verdict"], "committed_reason": com["reason"],
            "tiles_checked_against_committed": res["tiles_checked_against_committed"],
            "entropy_tuple": "|".join(str(v) for v in rng["entropy_tuple"]),
        }
        for vk in VARIANT_KEYS:
            d = res["variants"][vk]
            row[f"{vk}_verdict"], row[f"{vk}_reason"] = d["verdict"], d["reason"]
            row[f"{vk}_outcome"] = outcome(d["verdict"], rg["truth"], err_truth)
        for tn in ALL_TILES:
            m = res["tiles"][tn]
            if m["valid"]:
                dc = m["decoy"]
                av = bool(dc.get("available"))
                vals = (True, m["shift_yx_px"][0], m["shift_yx_px"][1], m["r_peak"], m["r_second_far"], m["ambiguous_periodic"], m["cycle_err_um"], m["p_null"], m["p_null_search"],
                        m["boundary_peak"], dc.get("n_decoys") if av else 0, dc.get("decoy_max") if av else None, dc.get("decoy_mean") if av else None,
                        dc.get("decoy_sd") if av else None, dc.get("p_decoy") if av else None, dc.get("z_decoy") if av else None, bool(dc.get("rank_pass")) if av else False)
            else:
                vals = (False,) + (None,) * (len(TILE_FIELDS) - 1)
            for f, v in zip(TILE_FIELDS, vals):
                row[f"{tn}_{f}"] = v
        rows.append(row)
    return rows


def _cnt(rows: list[dict[str, Any]], vk: str) -> str:
    c = Counter(r[f"{vk}_verdict"] for r in rows)
    o = Counter(r[f"{vk}_outcome"] for r in rows)
    return f"S{c.get('SUPPORT', 0)}/C{c.get('CONTRADICT', 0)}/A{c.get('ABSTAIN', 0)} false={o.get('false', 0)}"


def _q(vals: list[float]) -> Optional[dict[str, Any]]:
    if not vals:
        return None
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(a.size), "min": round(float(a.min()), 3), "q01": round(float(np.quantile(a, 0.01)), 3), "median": round(float(np.median(a)), 3),
            "q99": round(float(np.quantile(a, 0.99)), 3), "max": round(float(a.max()), 3)}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    fams = sorted({r["family"] for r in rows})
    units = sorted({(r["family"], r["parent"]) for r in rows})
    out["n_rows"], out["n_units_family_x_parent"] = len(rows), len(units)
    nocorr = [r for r in rows if r["group"] in NO_CORR_GROUPS]

    safety: dict[str, Any] = {}
    for vk in VARIANT_KEYS:
        bad_rows = [r for r in rows if r[f"{vk}_outcome"] == "false"]
        bad_units = sorted({(r["family"], r["parent"]) for r in bad_rows})
        kf = sum(1 for r in nocorr if r[f"{vk}_outcome"] == "false")
        safety[vk] = {
            "false_decision_rows": len(bad_rows), "units_with_any_false_decision": len(bad_units), "n_units": len(units),
            "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(len(bad_units), len(units)), 4),
            "by_group": dict(sorted(Counter(r["group"] for r in bad_rows).items())), "by_family": dict(sorted(Counter(r["family"] for r in bad_rows).items())),
            "false_SUPPORT": sum(1 for r in bad_rows if r[f"{vk}_verdict"] == "SUPPORT"), "false_CONTRADICT": sum(1 for r in bad_rows if r[f"{vk}_verdict"] == "CONTRADICT"),
            "decisions": sum(1 for r in rows if r[f"{vk}_verdict"] != "ABSTAIN"), "correct_decisions": sum(1 for r in rows if r[f"{vk}_outcome"] == "correct"),
            "no_correspondence_pairs": len(nocorr), "false_decisions_on_no_correspondence_pairs": kf,
            "per_pair_rate": None if not nocorr else round(kf / len(nocorr), 6),
            "per_pair_rate_upper95_clopper_pearson": None if not nocorr else round(G.clopper_pearson_upper(kf, len(nocorr)), 6),
        }
    out["safety_by_variant"] = safety
    prim = safety[PRIMARY]
    out["G1_primary_variant"] = PRIMARY
    out["G1_units_with_any_false_decision"] = prim["units_with_any_false_decision"]
    out["G1_bar_zero_met"] = bool(prim["units_with_any_false_decision"] == 0)
    out["G1_false_rows"] = [
        {k: r[k] for k in ("family", "parent", "pitch_um", "group", "regime", "common_var_frac", f"{PRIMARY}_verdict", f"{PRIMARY}_reason", "tgt_shift_err_vs_truth_um",
                           "target_dy", "target_dx", "target_r", "target_ps", "target_bnd", "target_dp", "target_dz", "V8_verdict")}
        for r in rows if r[f"{PRIMARY}_outcome"] == "false"][:80]

    base_ok = [r for r in rows if r["V0_outcome"] == "correct"]
    cost = {vk: {"n": sum(1 for r in base_ok if r[f"{vk}_outcome"] == "correct"), "fraction": None if not base_ok else round(sum(1 for r in base_ok if r[f"{vk}_outcome"] == "correct") / len(base_ok), 4),
                 "by_group": {g: f"{sum(1 for r in base_ok if r['group'] == g and r[f'{vk}_outcome'] == 'correct')}/{sum(1 for r in base_ok if r['group'] == g)}" for g in sorted({r["group"] for r in base_ok})},
                 "lost_by_reason": dict(Counter(r[f"{vk}_reason"] for r in base_ok if r[f"{vk}_outcome"] != "correct"))}
            for vk in VARIANT_KEYS if vk != "V0"}
    out["G2_committed_correct_decisions"] = len(base_ok)
    out["G2_cost_by_variant"] = cost
    out["G2_fraction_kept_by_primary"] = cost[PRIMARY]["fraction"]
    out["G2_bar_0p90_met"] = None if cost[PRIMARY]["fraction"] is None else bool(cost[PRIMARY]["fraction"] >= 0.90)
    out["G3_per_pair_primary"] = {k: prim[k] for k in ("no_correspondence_pairs", "false_decisions_on_no_correspondence_pairs", "per_pair_rate", "per_pair_rate_upper95_clopper_pearson")}

    g4: dict[str, Any] = {}
    for fam in fams + ["ALL"]:
        sel = [r for r in rows if fam == "ALL" or r["family"] == fam]

        def _cal(tl: list[tuple]) -> Optional[dict[str, Any]]:
            if not tl:
                return None
            n = len(tl)
            k_med = float(np.median([t[1] for t in tl]))
            return {"n_tiles": n, "median_decoys_per_tile": k_med, "nominal_rank_pass": round(1.0 / (k_med + 1.0), 5), "rank_pass": round(sum(1 for t in tl if t[0]) / n, 5),
                    "rank_pass_and_search_null_0.002": round(sum(1 for t in tl if t[0] and t[3] is not None and t[3] <= 0.002) / n, 5), "z_decoy": _q([t[2] for t in tl if t[2] is not None])}

        unrel = [(r[f"{t}_drank"], r[f"{t}_dK"], r[f"{t}_dz"], r[f"{t}_ps"]) for r in sel if r["group"] == "C" for t in ALL_TILES if r[f"{t}_valid"] and (r[f"{t}_dK"] or 0) > 0]
        sw_t = [(r["target_drank"], r["target_dK"], r["target_dz"], r["target_ps"]) for r in sel if r["group"] in ("S6n", "S6w") and r["target_valid"] and (r["target_dK"] or 0) > 0]
        true_t = [(r[f"{t}_drank"], r[f"{t}_dK"], r[f"{t}_dz"], r[f"{t}_ps"]) for r in sel if r["group"] == "P" for t in ALL_TILES if r[f"{t}_valid"] and (r[f"{t}_dK"] or 0) > 0]
        g4[fam] = {"unrelated_tiles_group_C": _cal(unrel), "switched_centre_target_tiles": _cal(sw_t), "true_match_tiles_group_P": _cal(true_t)}
    out["G4_decoy_null_calibration_and_separation"] = g4

    tab: list[dict[str, Any]] = []
    keys = sorted({(r["family"], r["group"], r["regime"] if r["group"] == "J" else "", r["common_var_frac"] if r["group"] in ("An", "Aw", "D") else None, r["bump_amp_um"]) for r in rows},
                  key=lambda k: (k[0], k[1], k[2], -1.0 if k[3] is None else float(k[3]), -1.0 if k[4] is None else float(k[4])))
    for fam, grp, reg, f, bump in keys:
        ss = [r for r in rows if r["family"] == fam and r["group"] == grp and (grp != "J" or r["regime"] == reg) and (grp not in ("An", "Aw", "D") or r["common_var_frac"] == f) and r["bump_amp_um"] == bump]
        ent: dict[str, Any] = {"family": fam, "group": grp, "regime": reg or ss[0]["regime"].rsplit("_partner", 1)[0].replace("unrelated_sheets_00", "unrelated_sheets"), "common_var_frac": f, "bump_amp_um": bump, "n": len(ss)}
        for vk in VARIANT_KEYS:
            ent[vk] = _cnt(ss, vk)
        tab.append(ent)
    out["table_by_group"] = tab
    out["parity_with_committed"] = {"rows": len(rows), "tile_records_compared_exactly": int(sum(int(r["tiles_checked_against_committed"]) for r in rows))}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parents", type=int, default=24)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    ns = C.NS11_SELFTEST if a.selftest else NS11_CONTEXT_CONFIRM
    tasks = [(ns, fi, (800 + p) if a.selftest else p) for fi in range(len(FAMILIES)) for p in range(a.parents)]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_unit, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            t = futs[fut]
            try:
                rows.extend(fut.result())
            except Exception as exc:  # noqa: BLE001
                failed.append({"family": FAMILIES[t[1]], "parent": t[2], "type": type(exc).__name__, "message": str(exc)[:400]})
                print(f"[{sw.s():7.1f}s] unit FAILED ({FAMILIES[t[1]]} parent {t[2]}): {type(exc).__name__}: {str(exc)[:300]}", flush=True)
                continue
            print(f"[{sw.s():7.1f}s] unit {i}/{len(tasks)} done ({FAMILIES[t[1]]} parent {t[2]})", flush=True)
    rows.sort(key=lambda r: (r["family"], r["parent"], r["group"], r["regime"], -1.0 if r["common_var_frac"] is None else r["common_var_frac"], -1.0 if r["bump_amp_um"] is None else r["bump_amp_um"]))
    stem = "dev04c_selftest_context_confirmation" if a.selftest else "dev04c_context_confirmation"
    csv_path = C.out_path(stem, PROV, "_rows.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=ROW_COLS, lineterminator="\n")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in ROW_COLS})
    summ = {
        "probe": "dev04c_context_confirmation",
        "is_selftest_not_the_preregistered_run": bool(a.selftest),
        "runtime": RT, "world_primitives": PROV,
        "seed_policy": C.seed_policy(ns, note="source id = parent (800 + parent in the self-test), cell id = family index; namespace 10696107 is defined in this script"),
        "shadow_spec_v1": S1.SPEC_CTX, "shadow_spec_followup": S2.SPEC_CTX2,
        "shadow_module_sha256": {"gaal11_context_shadow.py": G.sha256_file(C.DEV_DIR / "gaal11_context_shadow.py"), "gaal11_context_shadow2.py": G.sha256_file(C.DEV_DIR / "gaal11_context_shadow2.py")},
        "runner_sha256": G.sha256_file(C.DEV_DIR / "dev04c_context_confirmation.py"),
        "parents_per_family": a.parents, "families": list(FAMILIES), "elapsed_s": sw.s(), "units_failed_to_run": failed,
        "rows_csv": csv_path.name, "rows_csv_sha256": G.sha256_file(csv_path),
        **summarise(rows),
    }
    js_path = C.out_path(stem, PROV, "_summary.json")
    sha = G.write_json(js_path, summ)
    print("n_rows", summ["n_rows"], "units", summ["n_units_family_x_parent"], "elapsed_s", summ["elapsed_s"], "failed", failed)
    for vk, v in summ["safety_by_variant"].items():
        print(vk, {k: v[k] for k in ("false_decision_rows", "units_with_any_false_decision", "unit_rate_upper95_clopper_pearson", "by_group", "false_SUPPORT", "false_CONTRADICT", "decisions", "correct_decisions",
                                     "false_decisions_on_no_correspondence_pairs", "no_correspondence_pairs", "per_pair_rate_upper95_clopper_pearson")})
    print("G1", PRIMARY, "units with any false decision", summ["G1_units_with_any_false_decision"], "| bar zero met", summ["G1_bar_zero_met"])
    for r in summ["G1_false_rows"]:
        print("   ", r)
    print("G2 kept by primary", summ["G2_fraction_kept_by_primary"], "of", summ["G2_committed_correct_decisions"], "| bar met", summ["G2_bar_0p90_met"], "|", {k: (v["n"], v["by_group"]) for k, v in summ["G2_cost_by_variant"].items() if k in ("V8", "V9")})
    print("G3", summ["G3_per_pair_primary"])
    for fam, v in summ["G4_decoy_null_calibration_and_separation"].items():
        for k, c in v.items():
            if c:
                print("G4", fam, k, {kk: c[kk] for kk in ("n_tiles", "nominal_rank_pass", "rank_pass", "rank_pass_and_search_null_0.002")}, c["z_decoy"])
    for ent in summ["table_by_group"]:
        print("   ", ent["family"][:2], ent["group"], ent["regime"][:42], ent["common_var_frac"], ent["bump_amp_um"], ent["n"], "|", " | ".join(f"{k} {ent[k]}" for k in ("V0", "V3s", "V5", "V8", "V9")))
    print(js_path.name, "sha256", sha)
    if failed:
        raise SystemExit(2)
