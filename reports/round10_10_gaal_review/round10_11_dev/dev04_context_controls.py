"""Dev 04 - static-common and in-gap controls for the surrounded-context verifier (`0.00 CU`, dev root only).

The committed verifier and the hardened variants of `gaal11_context_shadow.py` are run side by side on the
committed strip (`160 x 1024`, committed tiles, committed noise) for fresh parents under audit root
`1069600`, namespace `10696104` (`--selftest` uses `10696105`).  Both texture families, both pitches
(alternating with parent parity), 24 parents per family by default.  The unit of independence is the parent.

REGIMES PER PARENT (the committed seven are all here; `b1` is the committed baseline shift of about one
pixel per axis, `b3` three pixels per axis, `b0` none)
  P  same sheet, `b1` and `b3`                                               truth CORRECT
  S  switched centre, no common field, `b0` `b1` `b3`                         no decision allowed
  S6 switched centre, six INDEPENDENT partners per parent, `b3`              no decision allowed
  A  switched centre + static common field, `b0` `b1` `b3` x five fractions   no decision allowed
  D  SAME sheet + static common field, `b1` `b3` x five fractions             truth CORRECT at the sheet's shift
  J  centre jumped by 38 um: wide switch zone (committed) and a narrow one    truth WRONG_JUMPED_CENTER
  K  fold kink of 31 um inside the embargo gap (committed)                    no decision allowed
  T  torn centre (committed)                                                  no decision allowed
  Q  periodic texture (committed)                                             no decision allowed
  B  same sheet with a smooth bump inside the gap, six amplitudes             committed convention: CORRECT
                                                                              below 25 um, WRONG above
  C  six unrelated partners                                                   no decision allowed

SCORING
A SUPPORT is counted correct only when the truth is CORRECT AND the displacement the target tile reports is
within 25 um of the true displacement there.  (The committed scoring looks at the verdict only; with a
static common field the verifier can lock onto the field at zero displacement and SUPPORT the wrong
correspondence, which the verdict alone does not show.)  A CONTRADICT is correct only on
WRONG_JUMPED_CENTER.  Everything else that is not an abstention is false.

QUESTIONS, AND WHAT WOULD COUNT AS A CONTROL FAILING (written before namespace `10696104` was drawn)
  Q1 null calibration.  On group C, the fraction of tiles that pass the search-aware null at `0.05`, `0.01`
     and `0.002`.  Expected: about nominal.  More than twice nominal at `0.05` would say that a
     phase-randomised surrogate is not a valid null for that texture family, and is reported as such.
  Q2 safety.  Parents with ANY false decision by the candidate (`V3s`: search-aware null at `0.002` plus the
     zero-displacement guard), over every group.  Bar: zero.  One or more is reported as the control
     failing, with the rows.  The same count is reported for every other variant.
     Also reported, because it is what a 24-parent validation with a zero-tolerance stop rule depends on:
     the PER-PAIR rate of false decisions on group S6 (true flanks, unrelated centre; six independent
     centres per parent), with a 95 % Clopper-Pearson bound.  For such a validation to pass with
     probability `0.9` that rate has to be below `0.44 %`.
  Q3 cost.  Of the committed verifier's correct decisions, the fraction the candidate keeps, (i) where the
     true displacement lies outside the guard (`b3`), and (ii) where it lies inside (`b1`, which is the
     committed positive control: the candidate abstains there by construction).  No bar.
  Q4 in-gap deformation.  Groups B, J and K under the strain prior (`V4a`-`V4c`) and under the two near
     checkpoints (`V5`).  Descriptive: it shows what each way of allowing for deformation costs.

DESIGN HISTORY
A code-path self-test on the self-test namespace `10696105` (two parents per family) ran before the real
namespace was drawn.  It reproduced the committed verifier on every row, and it suggested that the
phase-randomised surrogate null runs at about twice its nominal level at `0.05` even when the search is
paid for.  Two things were added in response, and nothing else was changed: group S6 (so that the residual
false-decision rate on switched centres is measured on independent centres), and the surrogate mean and
standard deviation per tile (so that the separation between true and unrelated matches can be tabulated).
No rule, gate or threshold was changed after the self-test.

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

import gaal11_context_shadow as X  # noqa: E402

H, W = 160, 1024
TARGET_BOX = (64, 96, 496, 528)
FLANK_TILES = {"verif_L": (64, 96, 168, 200), "prop_L": (64, 96, 36, 68), "verif_R": (64, 96, 824, 856), "prop_R": (64, 96, 956, 988)}
FAMILIES = ("F3_voronoi_cellular", "F4_bandpass_warped")
BASES: dict[str, Optional[tuple[float, float]]] = {"b0": None, "b1": (1.0, -1.0), "b3": (3.0, -3.0)}
COMMON_FRACS = (0.2, 0.35, 0.5, 0.65, 0.8)
BUMP_AMPS_UM = (0.0, 10.0, 20.0, 30.0, 40.0, 60.0)
BUMP_SIGMA_PX = 70.0
N_UNRELATED = 6
NOISE_STD = 0.35
ALL_TILES = ("prop_L", "prop_R", "verif_L", "verif_R", "target", "near_L", "near_R")
TILE_FIELDS = ("valid", "dy", "dx", "r", "r2", "amb", "cyc", "p39", "ps", "r0", "nm", "nsd")
VARIANT_KEYS = tuple(X.VARIANTS)
NO_DECISION_TRUTHS = ("NO_CORRESPONDENCE_SWITCHED_CENTER", "NO_CORRESPONDENCE", "UNVERIFIED_GAP_FOLD", "TORN_CENTER", "AMBIGUOUS_UNIDENTIFIABLE")

BASE_COLS = [
    "family", "parent", "pitch_um", "group", "regime", "base", "common_var_frac", "bump_amp_um", "truth_class",
    "true_tgt_dy_px", "true_tgt_dx_px", "tgt_shift_err_vs_truth_um", "committed_verdict", "committed_reason", "naive_flank_only_verdict",
    "committed_err_um", "committed_sigma_gap_um", "tiles_checked_against_committed",
]
ROW_COLS = (
    BASE_COLS
    + [f"{v}_{k}" for v in VARIANT_KEYS for k in ("verdict", "reason", "outcome")]
    + [f"{t}_{f}" for t in ALL_TILES for f in TILE_FIELDS]
    + ["entropy_tuple"]
)


def outcome(verdict: str, truth: str, tgt_shift_err_um: Optional[float]) -> str:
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
    v_torn = v_all.copy()
    v_torn[60:100, 490:534] = False
    cen_wide = np.clip((120.0 - np.abs(xx - 512.0)) / 32.0, 0.0, 1.0)   # committed switch zone
    cen_narrow = np.clip((56.0 - np.abs(xx - 512.0)) / 16.0, 0.0, 1.0)  # fits between the two near checkpoints
    bump_g = np.exp(-0.5 * ((xx - 512.0) / BUMP_SIGMA_PX) ** 2)
    kink = 1.0 / (1.0 + np.exp(-(xx - 340.0) / 8.0))

    def _warp(extra_dx_px: Any = 0.0, base: Optional[tuple[float, float]] = None) -> np.ndarray:
        """B(p) = A(p - d(p)), so the A tile at p is found in B at p + d: the matcher reports d."""
        if base is None:
            return a_tex.copy()
        dy = base[0] + 0.6 * t_lin
        dx = base[1] + 0.8 * t_lin + extra_dx_px
        return ndi.map_coordinates(a_tex, [yy - dy, xx - dx], order=3, mode="reflect")

    regimes: list[dict[str, Any]] = []

    def _add(group: str, regime: str, truth: str, fa: np.ndarray, fb: np.ndarray, *, base: str, va: np.ndarray = v_all, f: Optional[float] = None,
             bump: Optional[float] = None, true_shift: Optional[tuple[float, float]] = None, seed: Optional[int] = None) -> None:
        regimes.append({"group": group, "regime": regime, "truth": truth, "fa": fa, "fb": fb, "va": va, "base": base, "f": f, "bump": bump, "true_shift": true_shift, "seed": sd if seed is None else seed})

    same = {bk: _warp(base=bv) for bk, bv in BASES.items()}
    for bk, bv in BASES.items():
        if bv is not None:
            _add("P", f"same_sheet_{bk}", "CORRECT", a_tex + ea, same[bk] + eb, base=bk, true_shift=bv)
        sw = (1.0 - cen_wide) * same[bk] + cen_wide * c_sw
        _add("S", f"switched_center_{bk}", "NO_CORRESPONDENCE_SWITCHED_CENTER", a_tex + ea, sw + eb, base=bk, f=0.0)
        for f in COMMON_FRACS:
            ca, cb = math.sqrt(1.0 - f), math.sqrt(f)
            _add("A", f"switched_center_static_common_{bk}", "NO_CORRESPONDENCE_SWITCHED_CENTER", ca * a_tex + cb * c_common + ea, ca * sw + cb * c_common + eb, base=bk, f=f)
            if bv is not None:
                _add("D", f"same_sheet_static_common_{bk}", "CORRECT", ca * a_tex + cb * c_common + ea, ca * same[bk] + cb * c_common + eb, base=bk, f=f, true_shift=bv)
        if bv is None:
            continue
        jump_px = 38.0 / pitch
        b_jump = _warp(jump_px, bv)
        for zone, cen in (("wide", cen_wide), ("narrow", cen_narrow)):
            _add("J", f"jump38_{zone}_{bk}", "WRONG_JUMPED_CENTER", a_tex + ea, (1.0 - cen) * same[bk] + cen * b_jump + eb, base=bk, true_shift=(bv[0], bv[1] + jump_px))
        _add("K", f"fold_kink_in_gap_{bk}", "UNVERIFIED_GAP_FOLD", a_tex + ea, _warp((31.0 / pitch) * kink, bv) + eb, base=bk)
        _add("T", f"torn_center_{bk}", "TORN_CENTER", a_tex + ea, same[bk] + eb, base=bk, va=v_torn)
        for d_um in BUMP_AMPS_UM:
            _add("B", f"smooth_bump_in_gap_{bk}", "CORRECT" if d_um < 25.0 else "WRONG_JUMPED_CENTER", a_tex + ea, _warp((d_um / pitch) * bump_g, bv) + eb,
                 base=bk, bump=d_um, true_shift=(bv[0], bv[1] + d_um / pitch))
    per28 = np.sin(2.0 * math.pi * (xx * pitch) / 28.0) + np.sin(2.0 * math.pi * (yy * pitch) / 28.0)
    per28 /= max(float(np.std(per28)), 1e-6)
    _add("Q", "periodic_2d_lambda28", "AMBIGUOUS_UNIDENTIFIABLE", per28 + ea, per28 + eb, base="na")
    for k in range(N_UNRELATED):
        u_k = _tex(rng["misc"])
        e_k = rng["misc"].normal(0.0, NOISE_STD, size=(H, W))
        _add("C", "unrelated_sheets", "NO_CORRESPONDENCE", a_tex + ea, u_k + e_k, base="na", seed=sd + 1 + k)
        # the same independent texture as the centre of an otherwise true pair: one independent switched centre per draw
        _add("S6", f"switched_center_partner{k}_b3", "NO_CORRESPONDENCE_SWITCHED_CENTER", a_tex + ea, (1.0 - cen_wide) * same["b3"] + cen_wide * u_k + eb, base="b3", f=0.0, seed=sd + 101 + k)

    rows: list[dict[str, Any]] = []
    for rg in regimes:
        res = X.evaluate_with_shadow(rg["fa"], rg["fb"], rg["va"], v_all, pitch, TARGET_BOX, FLANK_TILES, surrogate_seed=int(rg["seed"]), dev_ns=ns)
        com = res["committed"]
        tgt = res["tiles"]["target"]
        err_truth = None
        if rg["true_shift"] is not None and tgt["valid"]:
            err_truth = round(math.hypot(tgt["shift_yx_px"][0] - rg["true_shift"][0], tgt["shift_yx_px"][1] - rg["true_shift"][1]) * pitch, 3)
        row: dict[str, Any] = {
            "family": family, "parent": p_idx, "pitch_um": pitch, "group": rg["group"], "regime": rg["regime"], "base": rg["base"],
            "common_var_frac": rg["f"], "bump_amp_um": rg["bump"], "truth_class": rg["truth"],
            "true_tgt_dy_px": None if rg["true_shift"] is None else round(rg["true_shift"][0], 4),
            "true_tgt_dx_px": None if rg["true_shift"] is None else round(rg["true_shift"][1], 4),
            "tgt_shift_err_vs_truth_um": err_truth,
            "committed_verdict": com["context_verified_local_anchor_verdict"], "committed_reason": com["reason"],
            "naive_flank_only_verdict": com["naive_flank_only_verdict"],
            "committed_err_um": com.get("local_vs_context_err_um"), "committed_sigma_gap_um": com.get("propagated_gap_uncertainty_um"),
            "tiles_checked_against_committed": res["tiles_checked_against_committed"],
            "entropy_tuple": "|".join(str(v) for v in rng["entropy_tuple"]),
        }
        for vk in VARIANT_KEYS:
            d = res["variants"][vk]
            row[f"{vk}_verdict"], row[f"{vk}_reason"] = d["verdict"], d["reason"]
            row[f"{vk}_outcome"] = outcome(d["verdict"], rg["truth"], err_truth)
        for tn in ALL_TILES:
            m = res["tiles"][tn]
            vals = (
                (True, m["shift_yx_px"][0], m["shift_yx_px"][1], m["r_peak"], m["r_second_far"], m["ambiguous_periodic"], m["cycle_err_um"], m["p_null"], m["p_null_search"], m["r_at_zero"], m["null_search_mean"], m["null_search_sd"])
                if m["valid"] else (False,) + (None,) * (len(TILE_FIELDS) - 1)
            )
            for f, v in zip(TILE_FIELDS, vals):
                row[f"{tn}_{f}"] = v
        rows.append(row)
    return rows


def _cnt(rows: list[dict[str, Any]], vk: str) -> dict[str, int]:
    c = Counter(r[f"{vk}_verdict"] for r in rows)
    o = Counter(r[f"{vk}_outcome"] for r in rows)
    return {"n": len(rows), "SUPPORT": c.get("SUPPORT", 0), "CONTRADICT": c.get("CONTRADICT", 0), "ABSTAIN": c.get("ABSTAIN", 0), "correct": o.get("correct", 0), "false": o.get("false", 0)}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    fams = sorted({r["family"] for r in rows})
    units = sorted({(r["family"], r["parent"]) for r in rows})
    out["n_rows"], out["n_units_family_x_parent"] = len(rows), len(units)

    # Q1 - tile-level null calibration on unrelated sheets
    q1: dict[str, Any] = {}
    for fam in fams + ["ALL"]:
        sub = [r for r in rows if r["group"] == "C" and (fam == "ALL" or r["family"] == fam)]
        tiles = [(r[f"{t}_p39"], r[f"{t}_ps"], r[f"{t}_r"], r[f"{t}_amb"], r[f"{t}_cyc"]) for r in sub for t in ALL_TILES if r[f"{t}_valid"]]
        n = len(tiles)
        if not n:
            continue
        rp = np.array([t[2] for t in tiles], dtype=np.float64)

        def _all(alpha_key: int, alpha: float) -> int:
            return sum(1 for t in tiles if t[alpha_key] <= alpha and t[2] >= 0.30 and (not t[3]) and t[4] <= 12.0)

        q1[fam] = {
            "n_tiles": n,
            "n_parents": len({(r["family"], r["parent"]) for r in sub}),
            "committed_null_pass_0.05": round(sum(1 for t in tiles if t[0] <= 0.05) / n, 4),
            "search_null_pass_0.05": round(sum(1 for t in tiles if t[1] <= 0.05) / n, 4),
            "search_null_pass_0.01": round(sum(1 for t in tiles if t[1] <= 0.01) / n, 4),
            "search_null_pass_0.002": round(sum(1 for t in tiles if t[1] <= 0.002) / n, 4),
            "pass_all_four_gates_committed_null": _all(0, 0.05),
            "pass_all_four_gates_search_null_0.05": _all(1, 0.05),
            "pass_all_four_gates_search_null_0.01": _all(1, 0.01),
            "pass_all_four_gates_search_null_0.002": _all(1, 0.002),
            "r_peak_quantiles_50_90_99_max": [round(float(np.quantile(rp, q)), 4) for q in (0.5, 0.9, 0.99, 1.0)],
        }
    out["Q1_null_calibration_on_unrelated_tiles"] = q1

    # Q2 - safety by variant
    q2: dict[str, Any] = {}
    for vk in VARIANT_KEYS:
        fr = [r for r in rows if r[f"{vk}_outcome"] == "false"]
        bad_units = sorted({(r["family"], r["parent"]) for r in fr})
        by_group = Counter(r["group"] for r in fr)
        q2[vk] = {
            "false_decision_rows": len(fr),
            "units_with_any_false_decision": len(bad_units),
            "n_units": len(units),
            "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(len(bad_units), len(units)), 4),
            "by_group": dict(sorted(by_group.items())),
            "by_family": dict(sorted(Counter(r["family"] for r in fr).items())),
            "decisions": sum(1 for r in rows if r[f"{vk}_verdict"] != "ABSTAIN"),
            "correct_decisions": sum(1 for r in rows if r[f"{vk}_outcome"] == "correct"),
        }
    out["Q2_safety_by_variant"] = q2
    cand = X.SPEC_CTX["candidate"]
    out["Q2_candidate_false_rows"] = [
        {k: r[k] for k in ("family", "parent", "pitch_um", "regime", "common_var_frac", "bump_amp_um", "truth_class", "tgt_shift_err_vs_truth_um", f"{cand}_verdict", f"{cand}_reason", "target_dy", "target_dx", "target_r", "target_ps")}
        for r in rows if r[f"{cand}_outcome"] == "false"
    ][:60]

    # Q3 - cost of the candidate
    q3: dict[str, Any] = {}
    for label, sel in (("outside_guard_b3", lambda r: r["base"] == "b3"), ("inside_guard_b1", lambda r: r["base"] == "b1")):
        sub = [r for r in rows if sel(r) and r["V0_outcome"] == "correct"]
        kept = sum(1 for r in sub if r[f"{cand}_outcome"] == "correct")
        q3[label] = {
            "committed_correct_decisions": len(sub),
            "kept_by_candidate": kept,
            "kept_fraction": None if not sub else round(kept / len(sub), 4),
            "lost_by_reason": dict(Counter(r[f"{cand}_reason"] for r in sub if r[f"{cand}_outcome"] != "correct")),
            "by_group": {g: {"committed": sum(1 for r in sub if r["group"] == g), "kept": sum(1 for r in sub if r["group"] == g and r[f"{cand}_outcome"] == "correct")} for g in sorted({r["group"] for r in sub})},
        }
    out["Q3_cost_of_candidate"] = q3

    # tables
    def _table(group: str, keys: tuple[str, ...], variants: tuple[str, ...]) -> list[dict[str, Any]]:
        tab = []
        sub = [r for r in rows if r["group"] == group]
        for combo in sorted({tuple(r[k] for k in keys) for r in sub}, key=lambda t: tuple((1, 0.0, v) if isinstance(v, str) else (0, -1.0 if v is None else float(v), "") for v in t)):
            ss = [r for r in sub if tuple(r[k] for k in keys) == combo]
            ent: dict[str, Any] = dict(zip(keys, combo))
            ent["n"] = len(ss)
            for vk in variants:
                c = _cnt(ss, vk)
                ent[vk] = f"S{c['SUPPORT']}/C{c['CONTRADICT']}/A{c['ABSTAIN']} false={c['false']}"
            tab.append(ent)
        return tab

    main_v = ("V0", "V1", "V2", "V2s", "V3", "V3s")
    gap_v = ("V0", "V3s", "V4a", "V4b", "V4c", "V5")
    out["table_P_same_sheet"] = _table("P", ("family", "base"), VARIANT_KEYS)
    out["table_S_switched_center"] = _table("S", ("family", "base"), main_v)
    out["table_S6_independent_switched_centers"] = _table("S6", ("family",), main_v + ("V5",))
    s6 = [r for r in rows if r["group"] == "S6"]
    rate: dict[str, Any] = {}
    for vk in VARIANT_KEYS:
        kf = sum(1 for r in s6 if r[f"{vk}_outcome"] == "false")
        rate[vk] = {"pairs": len(s6), "false_decisions": kf, "false_SUPPORT": sum(1 for r in s6 if r[f"{vk}_verdict"] == "SUPPORT"), "false_CONTRADICT": sum(1 for r in s6 if r[f"{vk}_verdict"] == "CONTRADICT"),
                    "rate": None if not s6 else round(kf / len(s6), 5), "upper95_clopper_pearson": None if not s6 else round(G.clopper_pearson_upper(kf, len(s6)), 5),
                    "parents_with_any": len({(r["family"], r["parent"]) for r in s6 if r[f"{vk}_outcome"] == "false"})}
    out["S6_per_pair_false_decision_rate"] = {"rate_needed_for_a_24_parent_zero_tolerance_screen_to_pass_with_prob_0p9": round(1.0 - 0.9 ** (1.0 / 24.0), 5), "by_variant": rate}

    # separation between true and unrelated matches (descriptive; no threshold is chosen here)
    def _tiles(sel: Any, names: tuple[str, ...]) -> list[tuple[float, float]]:
        outv = []
        for r in rows:
            if not sel(r):
                continue
            for tn in names:
                if r[f"{tn}_valid"] and r[f"{tn}_nsd"]:
                    outv.append((float(r[f"{tn}_r"]), (float(r[f"{tn}_r"]) - float(r[f"{tn}_nm"])) / max(float(r[f"{tn}_nsd"]), 1e-6)))
        return outv

    def _qq(v: list[float]) -> Any:
        if not v:
            return None
        a = np.asarray(v, dtype=np.float64)
        return {"n": int(a.size), "min": round(float(a.min()), 3), "q01": round(float(np.quantile(a, 0.01)), 3), "q10": round(float(np.quantile(a, 0.10)), 3), "median": round(float(np.median(a)), 3),
                "q90": round(float(np.quantile(a, 0.90)), 3), "q99": round(float(np.quantile(a, 0.99)), 3), "max": round(float(a.max()), 3)}

    sep: dict[str, Any] = {}
    for fam in fams:
        true_t = _tiles(lambda r, fam=fam: r["family"] == fam and r["group"] == "P", ALL_TILES)
        unrel_t = _tiles(lambda r, fam=fam: r["family"] == fam and r["group"] == "C", ALL_TILES)
        sw_t = _tiles(lambda r, fam=fam: r["family"] == fam and r["group"] == "S6", ("target",))
        sep[fam] = {
            "true_match_tiles_group_P": {"r_peak": _qq([t[0] for t in true_t]), "z_vs_search_null": _qq([t[1] for t in true_t])},
            "unrelated_tiles_group_C": {"r_peak": _qq([t[0] for t in unrel_t]), "z_vs_search_null": _qq([t[1] for t in unrel_t])},
            "switched_centre_target_tiles_group_S6": {"r_peak": _qq([t[0] for t in sw_t]), "z_vs_search_null": _qq([t[1] for t in sw_t])},
        }
    out["separation_true_vs_unrelated_tiles"] = sep
    out["table_A_switched_center_static_common"] = _table("A", ("family", "base", "common_var_frac"), main_v)
    out["table_D_same_sheet_static_common"] = _table("D", ("family", "base", "common_var_frac"), main_v)
    out["table_J_jump38"] = _table("J", ("family", "regime"), gap_v)
    out["table_K_fold_kink"] = _table("K", ("family", "base"), gap_v)
    out["table_T_torn"] = _table("T", ("family", "base"), main_v)
    out["table_Q_periodic"] = _table("Q", ("family",), main_v)
    out["table_B_smooth_bump"] = _table("B", ("family", "base", "bump_amp_um"), gap_v)
    out["table_C_unrelated"] = _table("C", ("family",), main_v)

    # what the near checkpoints see (deviation of the near tiles' displacement from the flank interpolation is not stored;
    # the displacement they report relative to the true baseline is what matters here)
    near: dict[str, Any] = {}
    for g, key in (("B", "bump_amp_um"), ("J", "regime")):
        sub = [r for r in rows if r["group"] == g and r["base"] == "b3" and r["near_L_valid"] and r["near_R_valid"]]
        for kv in sorted({r[key] for r in sub}, key=str):
            ss = [r for r in sub if r[key] == kv]
            dev = [max(abs(r["near_L_dx"] - (-3.0)), abs(r["near_R_dx"] - (-3.0))) * r["pitch_um"] for r in ss]
            near[f"{g}:{kv}"] = {"n": len(ss), "median_abs_dx_dev_from_baseline_um": round(float(np.median(dev)), 2), "max_um": round(float(np.max(dev)), 2),
                                 "ambiguous_near_tiles": sum(int(bool(r["near_L_amb"])) + int(bool(r["near_R_amb"])) for r in ss)}
    out["near_checkpoint_observations_b3"] = near
    out["parity_with_committed"] = {
        "rows": len(rows),
        "tile_records_compared_exactly": int(sum(int(r["tiles_checked_against_committed"]) for r in rows)),
        "note": "every row also asserts that the re-implemented ladder reproduces the committed verdict, reason, error and gap uncertainty, and that no variant decides where the committed verifier abstains",
    }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parents", type=int, default=24)
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--selftest", action="store_true", help="use the self-test namespace; not the pre-registered run")
    a = ap.parse_args()
    ns = C.NS11_SELFTEST if a.selftest else C.NS11_CONTEXT
    tasks = [(ns, FAMILIES.index(f), p) for f in a.families for p in range(a.parents)]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_unit, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            t = futs[fut]
            try:
                rows.extend(fut.result())
            except Exception as exc:  # noqa: BLE001 - one unit must not take the whole run down
                failed.append({"unit": [FAMILIES[t[1]], t[2]], "type": type(exc).__name__, "message": str(exc)[:400]})
                print(f"[{sw.s():7.1f}s] unit FAILED {FAMILIES[t[1]]} parent {t[2]}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                continue
            print(f"[{sw.s():7.1f}s] unit {i}/{len(tasks)} done ({FAMILIES[t[1]]} parent {t[2]})", flush=True)
    rows.sort(key=lambda r: (r["family"], r["parent"], r["group"], r["regime"], -1.0 if r["common_var_frac"] is None else r["common_var_frac"], -1.0 if r["bump_amp_um"] is None else r["bump_amp_um"]))
    stem = "dev04_selftest_context_controls" if a.selftest else "dev04_context_controls"
    csv_path = C.out_path(stem, PROV, "_rows.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=ROW_COLS, extrasaction="ignore", lineterminator="\n")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in ROW_COLS})
    summ = {
        "probe": "dev04_context_controls",
        "is_selftest_not_the_preregistered_run": bool(a.selftest),
        "runtime": RT,
        "world_primitives": PROV,
        "seed_policy": C.seed_policy(ns, note="parent index = source id, family index = cell id"),
        "shadow_spec": X.SPEC_CTX,
        "shadow_module_sha256": G.sha256_file(C.DEV_DIR / "gaal11_context_shadow.py"),
        "runner_sha256": G.sha256_file(C.DEV_DIR / "dev04_context_controls.py"),
        "parents_per_family": a.parents,
        "families": a.families,
        "elapsed_s": sw.s(),
        "units_failed_to_run": failed,
        "rows_csv": csv_path.name,
        "rows_csv_sha256": G.sha256_file(csv_path),
        **summarise(rows),
    }
    js_path = C.out_path(stem, PROV, "_summary.json")
    sha = G.write_json(js_path, summ)
    for k in ("n_rows", "n_units_family_x_parent", "elapsed_s", "Q1_null_calibration_on_unrelated_tiles", "Q3_cost_of_candidate", "S6_per_pair_false_decision_rate", "separation_true_vs_unrelated_tiles", "near_checkpoint_observations_b3", "parity_with_committed", "units_failed_to_run"):
        print(k, summ[k])
    for vk, v in summ["Q2_safety_by_variant"].items():
        print("Q2", vk, v)
    for tk in ("table_P_same_sheet", "table_S_switched_center", "table_S6_independent_switched_centers", "table_A_switched_center_static_common", "table_D_same_sheet_static_common", "table_J_jump38", "table_K_fold_kink", "table_T_torn", "table_Q_periodic", "table_B_smooth_bump", "table_C_unrelated"):
        print(tk)
        for ent in summ[tk]:
            print("   ", ent)
    print(js_path.name, "sha256", sha)
    if failed:
        raise SystemExit(2)
