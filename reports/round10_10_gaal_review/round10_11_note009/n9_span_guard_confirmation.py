"""Run C - confirmation of the outer-station span-consistency guard against Failure A (Note 008, Decision 8).

`0.00 CU`, audit root `1069600`, fresh namespace `10696115`.  The guard's statistic and limits are frozen in
`n9_span_guard_spec.json` (chosen on worlds already seen, `n9_guard_design_replay.py`); this design is frozen in
`n9_guard_confirm_design_freeze.json`.  Both exist before any world of the namespace is drawn.

THE HAZARD
A structure shared by both sheets that drifts sideways by `s` um per voxel along the normal looks, to the frozen
evaluator, like a sheet displaced by `s` times the span over which its outer stations extrapolate (about 9.7 voxels
with three extra stations).  The guard re-runs the untouched evaluator with one and with two outer stations fewer and
divides the change of the fitted displacement by the change the stencil's span predicts: near zero for a real
displacement, near one for an oblique structure (`n9_span_guard_spec.json` has the definition and the limit).

WORLDS (24 worlds x `F3`/`F4` = 48 units, 24 per pitch; the flat recipe of `dev10`, fresh entropy)
  oblique, share 0.8   the `dev10` recipe (`sqrt(0.8)` oblique common structure + `sqrt(0.2)` two unrelated sheets +
                       noise 0.45) at slopes 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4 and 5 um per voxel;
  oblique, share 0.5   the same with half of the variance in the oblique structure, slopes 1.5 and 3;
                       proposals on both: zero, the displacement between the two surfaces, the displacement the frozen
                       stencil extrapolates (`9.67 x s`: what a ring fit on the same material would propose), and
                       +/-18 and +/-34 um along the drift; both directions.  No correspondence: any SUPPORT is false.
  known shift          true in-plane shift of 12, 15, 18 and 24 um, transition width 0.55 voxel (the frozen recipe);
                       proposals with residual 0 and 15 um (CORRECT) and 34 um (WRONG); both directions;
  other widths         the 18 um shift at transition widths 0.35 and 0.80 voxel, same proposals;
  mixture (diagnostic) an oblique structure BESIDE a real shift: half of the variance in a shared structure drifting at
                       2 um per voxel with the shift (+) or against it (-), half in a sheet truly shifted by 18 um;
                       proposals with residual 0, 15 and 34 um.  The truth is the real shift.

LAYERS: `exp1010` as committed; `x11` cross-validated arm; `x11g` = `x11` + the 1.00-voxel gate; `x12` = `x11g` + the
span guard.  Committed noise estimate (these flat charts sit near the lattice).

BARS
  C1  Weaver's (Decision 8): 0 of 48 units with a false SUPPORT by `x12` on the oblique rows (all slopes, both shares).
      Vetoes there are uncertified proposal vetoes (Decision 9) and are tabulated.
  C2  mine: `x12` keeps at least the fraction written in the freeze file of the correct decisions of `x11g` on the
      known-shift rows at 15, 18 and 24 um (width 0.55).  A guard that abstains on everything would meet C1.
  P   prediction, not a bar: without the guard the hazard is present here, that is `x11g` has at least one unit with a
      false SUPPORT (7 of 32 units in `dev10`).  If it has none, this battery had no power to test the guard.
  S0  mine: any false signed decision of `x12` on a known-shift row is listed and counted by unit.
  D2  no bar: the mixture rows.  The guard asks whether the fitted displacement moves WITH the span.  A structure
      drifting against a real shift makes it move against the span, which the guard does not look for.  Reported so
      that this gap is measured: false SUPPORTs and false vetoes per layer, by drift direction.
Reported without a cutoff: the table by slope, the guard read against `exp1010` alone, unavailable checks, the 12 um
shift, the two other widths, and the same rule at other limits than the frozen one (the arm stays `x12` at the frozen
limit; the table only shows what the choice of the limit cost or saved).

    python -B -W error::RuntimeWarning n9_span_guard_confirmation.py --selftest
    python -B -W error::RuntimeWarning n9_span_guard_confirmation.py --write-freeze
    python -B -W error::RuntimeWarning n9_span_guard_confirmation.py --workers 6
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402
import gaal12_pool as P  # noqa: E402
import gaal12_worlds as W  # noqa: E402

C, G = A.C, A.G
NS_GUARD_CONFIRM = 10696115
NS_DEV10_SEEN = 10696109  # used by the self-test only: a world already seen, to check this builder against the frozen one
N_WORLDS = 24
SLOPES_SHARE80 = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
SLOPES_SHARE50 = (1.5, 3.0)
SPAN_APPARENT_VX = 9.67  # median span the frozen stencil extrapolates over, measured in dev12 on worlds already seen
CONTROL_SHIFTS_UM = (12.0, 15.0, 18.0, 24.0)
CONTROL_RESIDUALS_UM = (0.0, 15.0, 34.0)
RETENTION_SHIFTS_UM = (15.0, 18.0, 24.0)
WIDTH_VARIANTS_VX = (0.35, 0.80)
MIXTURE_SLOPES = (2.0, -2.0)  # um per voxel, along the true shift (+) or against it (-)
MIXTURE_SHIFT_UM, MIXTURE_SHARE = 18.0, 0.5
RETENTION_BAR_C2 = 0.90  # mine: on the worlds already seen the frozen guard keeps 469 of 474 such decisions (0.989); see the freeze file
LIMIT_SENSITIVITY = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)  # the guard's rule read at other limits than the frozen one: a table, no bar
FREEZE = HERE / "n9_guard_confirm_design_freeze.json"
STEM = "n9_span_guard_confirmation"
MODULES = {"gaal12_arm.py": HERE, "gaal12_worlds.py": HERE, "gaal12_pool.py": HERE, "n9_span_guard_confirmation.py": HERE}


def oblique_world_n9(ns: int, world: int, family: str, *, source_id: int, slopes80: tuple = SLOPES_SHARE80, slopes50: tuple = SLOPES_SHARE50,
                     shifts: tuple = CONTROL_SHIFTS_UM, widths: tuple = WIDTH_VARIANTS_VX, mixture: tuple = MIXTURE_SLOPES) -> dict[str, Any]:
    """The `dev10` recipe with its lists as parameters.  Random fields are drawn in the frozen order, before any loop."""
    import gaal11_flat_lib as F
    from scipy import ndimage as ndi

    L = F.L
    A.refuse_reserved(ns, world, source_id)
    pitch = L.PITCHES[world % 2]
    rng = C.spawn_dev_rngs(ns, source_id=source_id, cell_id=L.FAMILIES.index(family))
    a = L._texture(rng["texture"], family, pitch)
    b = L._texture(rng["texture"], family, pitch)
    c_tex = L._texture(rng["texture"], family, pitch)
    e = rng["noise_1"].normal(0.0, 0.45, size=(L.NZ, L.N_XY, L.N_XY))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)  # (row, col)
    dv_uv = np.array([dv[1], dv[0]], dtype=np.float64)  # (u, v)

    def _p(width: float) -> np.ndarray:
        return (1.0 / (1.0 + np.exp(-(np.arange(L.NZ) - L.MID) / float(width))))[:, None, None]

    p_z = _p(0.55)
    mix_ab = (1.0 - p_z) * a + p_z * b
    zc = np.arange(L.NZ, dtype=np.float64) - L.MID
    cases: list[dict[str, Any]] = []
    for share, rest, slopes in ((0.8, 0.2, slopes80), (0.5, 0.5, slopes50)):  # the complement is written out: sqrt(1.0 - 0.8) and sqrt(0.2) differ in the last bit
        for s in slopes:
            c_sh = np.stack([ndi.shift(c_tex, (zc[k] * s / pitch) * dv, order=3, mode="reflect") for k in range(L.NZ)], axis=0)
            vol = math.sqrt(share) * c_sh + math.sqrt(rest) * mix_ab + e
            offs = [("off_0", np.zeros(2))]
            if s > 0:
                offs.append(("off_surface_apparent", L.DZ * s * dv_uv))
                offs.append(("off_span_apparent", SPAN_APPARENT_VX * s * dv_uv))
            for mag in (18.0, 34.0):
                offs.append((f"off_+{mag:g}", mag * dv_uv))
                offs.append((f"off_-{mag:g}", -mag * dv_uv))
            for off_lbl, pv in offs:
                cases.append({"material": f"oblique_common{int(round(100 * share))}_var_s{s:g}", "material_class": "NO_CORRESPONDENCE", "vol": vol, "offset_label": off_lbl,
                              "prop_uv_ab": np.asarray(pv, dtype=np.float64), "true_shift_ab_um": None, "shear_um_per_vx": float(s), "surface_apparent_shift_um": float(L.DZ * s)})
    for width in (0.55, *widths):
        pw = _p(width)
        for t in (shifts if width == 0.55 else (18.0,)):
            ts = ndi.shift(a, (t / pitch) * dv, order=3, mode="reflect")
            vol_t = (1.0 - pw) * a + pw * ts + e
            for res in CONTROL_RESIDUALS_UM:
                cases.append({"material": f"known_shift_valid{t:g}_w{width:g}", "material_class": "SHIFTED", "vol": vol_t, "offset_label": f"res_{res:g}",
                              "prop_uv_ab": np.asarray((t - res) * dv_uv, dtype=np.float64), "true_shift_ab_um": float(t)})
    for s in mixture:  # an oblique shared structure beside a real shift; the truth is the real shift
        c_sh = np.stack([ndi.shift(c_tex, (zc[k] * s / pitch) * dv, order=3, mode="reflect") for k in range(L.NZ)], axis=0)
        ts = ndi.shift(a, (MIXTURE_SHIFT_UM / pitch) * dv, order=3, mode="reflect")
        vol_m = math.sqrt(MIXTURE_SHARE) * c_sh + math.sqrt(1.0 - MIXTURE_SHARE) * ((1.0 - p_z) * a + p_z * ts) + e
        for res in CONTROL_RESIDUALS_UM:
            cases.append({"material": f"mixture_oblique50_s{s:+g}_beside_shift18", "material_class": "SHIFTED", "vol": vol_m, "offset_label": f"res_{res:g}",
                          "prop_uv_ab": np.asarray((MIXTURE_SHIFT_UM - res) * dv_uv, dtype=np.float64), "true_shift_ab_um": float(MIXTURE_SHIFT_UM), "shear_um_per_vx": float(s)})
    return {"source": "fresh_confirmation", "block": "N9C", "stratum": "plain", "world": int(world), "family": family, "pitch": float(pitch), "dv_uv": dv_uv,
            "entropy_tuple": rng["entropy_tuple"], "surrogate_seed": int(rng["surrogate_seed_int"]), "cases": cases}


def _unit(args: tuple) -> list[dict[str, Any]]:
    ns, world, family, selftest = args
    G.assert_governed_runtime()
    import gaal11_flat_lib as F

    assert not bool(F.PROV.get("is_standin", True)), "the real verifier is required"
    kw = dict(slopes80=(2.0, 3.0), slopes50=(3.0,), shifts=(18.0,), widths=(0.35,), mixture=(-2.0,)) if selftest else {}  # the self-test runs a corner of the design
    w = oblique_world_n9(ns, world, family, source_id=world, **kw)
    return W.eval_flat_world(w, F.L.FROZEN_N_NULL_10_10, stencil_policy="exp1010_decided", span_spec=A.load_span_spec(), battery="C_span_guard_confirmation")


def _selftest_builder() -> dict[str, Any]:
    """This builder against the frozen `dev10` one, on a world of `dev10` (already seen): the volumes must be identical."""
    import dev10_oblique_structure_confirmation as D10  # frozen; world builder only

    ref = D10.oblique_world(NS_DEV10_SEEN, 1, "F4_bandpass_warped", source_id=1)
    mine = oblique_world_n9(NS_DEV10_SEEN, 1, "F4_bandpass_warped", source_id=1, slopes80=(2.0, 3.0), slopes50=(), shifts=(18.0,), widths=(), mixture=())
    out: dict[str, Any] = {"entropy_tuple_equal": list(ref["entropy_tuple"]) == list(mine["entropy_tuple"])}
    for mat in ("oblique_common80_var_s2", "oblique_common80_var_s3", "known_shift_valid18_w0.55"):
        v_ref = next(cs["vol"] for cs in ref["cases"] if cs["material"] == mat)
        v_me = next(cs["vol"] for cs in mine["cases"] if cs["material"] == mat)
        out[mat] = bool(np.array_equal(v_ref, v_me))
    p_ref = {cs["offset_label"]: cs["prop_uv_ab"] for cs in ref["cases"] if cs["material"] == "oblique_common80_var_s2"}
    p_me = {cs["offset_label"]: cs["prop_uv_ab"] for cs in mine["cases"] if cs["material"] == "oblique_common80_var_s2"}
    out["proposals_equal_where_shared"] = bool(all(np.array_equal(p_ref[k], p_me[k]) for k in p_ref))
    assert all(bool(v) for v in out.values()), out
    return out


def _uk(r: dict[str, Any]) -> tuple:
    return (r["world"], r["family"])


def _frac(k: int, n: int) -> Any:
    return None if not n else round(k / n, 4)


def _slope_of(material: str) -> float:
    return float(material.rsplit("_s", 1)[1])


def summarise(rows: list[dict[str, Any]], n_units: int) -> dict[str, Any]:
    units = sorted({_uk(r) for r in rows})
    assert len(units) == n_units, (len(units), n_units)
    obl = [r for r in rows if r["truth_class"] == "NO_CORRESPONDENCE"]
    mix = [r for r in rows if str(r["material"]).startswith("mixture_")]
    ctl = [r for r in rows if r["truth_class"] in ("CORRECT", "WRONG") and not str(r["material"]).startswith("mixture_")]
    assert len(obl) + len(ctl) + len(mix) == len(rows)
    assert all(r["truth_class"] in ("CORRECT", "WRONG") for r in mix)

    def _safety(sel: list[dict[str, Any]], col: str) -> dict[str, Any]:
        fs = [r for r in sel if r[col] == "SUPPORT"]
        u = sorted({_uk(r) for r in fs})
        return {"rows": len(sel), "false_support_rows": len(fs), "units_with_a_false_support": len(u), "units_listed": [f"world {w} {f[:2]}" for w, f in u],
                "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(len(u), n_units), 4),
                "vetoes_tabulated_rows": sum(1 for r in sel if r[col] == "CONTRADICT"), "units_with_a_veto": len({_uk(r) for r in sel if r[col] == "CONTRADICT"})}

    c1 = {name: _safety(obl, col) for name, col in A.LAYERS}
    keep = ("world", "family", "pitch_um", "material", "offset_label", "direction", "x11g_verdict", "x12_verdict", "x12_reason", "d_gate_um", "d_gate_vx", "span_detail", "n_outer_stations", "w_hat")
    c1["x12"]["false_support_rows_listed"] = [{k: r[k] for k in keep} for r in obl if r["x12_verdict"] == "SUPPORT"][:60]
    by_slope: dict[str, Any] = {}
    for mat in sorted({r["material"] for r in obl}, key=lambda m: (m.split("_var_")[0], _slope_of(m))):
        sel = [r for r in obl if r["material"] == mat]
        dec = [r for r in sel if r["x11g_verdict"] in A.DEC]
        dd = [float(r["d_gate_vx"]) for r in sel if r["exp1010_psdfb_verdict"] in A.DEC and r["d_gate_vx"] is not None]
        by_slope[mat] = {
            "rows": len(sel),
            **{f"{name}_false_support_rows|units": [sum(1 for r in sel if r[col] == "SUPPORT"), len({_uk(r) for r in sel if r[col] == "SUPPORT"})] for name, col in A.LAYERS},
            **{f"{name}_vetoes_rows|units": [sum(1 for r in sel if r[col] == "CONTRADICT"), len({_uk(r) for r in sel if r[col] == "CONTRADICT"})] for name, col in A.LAYERS},
            "x11_decisions_removed_by_the_gate": sum(1 for r in sel if r["x11_verdict"] in A.DEC and r["x11g_verdict"] not in A.DEC),
            "x11g_decisions_removed_by_the_guard": sum(1 for r in dec if r["x12_verdict"] not in A.DEC),
            "guard_reasons": dict(Counter(str(r["x12_reason"]) for r in dec if r["x12_verdict"] not in A.DEC)),
            "fitted_displacement_vx_of_exp1010_decisions_min_median_max": None if not dd else [round(min(dd), 3), round(float(np.median(dd)), 3), round(max(dd), 3)],
        }

    # the guard read against exp1010 alone: its statistics exist on every row exp1010 decided
    spec = A.load_span_spec()

    def _guard_keep(r: dict[str, Any]) -> Any:
        if spec is None or not r["stencil_stats_computed"]:
            return None
        st = {f"drop{d}_{k}": r[f"drop{d}_{k}"] for d in A.DROPS for k in A.SPAN_STATS}
        return A.span_guard_decision(st, spec)[0]

    e_fs = [r for r in obl if r["exp1010_psdfb_verdict"] == "SUPPORT"]
    alone = {"exp1010_false_support_rows_on_oblique": len(e_fs), "units": len({_uk(r) for r in e_fs}),
             "of_which_the_guard_test_alone_would_keep": sum(1 for r in e_fs if _guard_keep(r) is True),
             "units_where_the_guard_test_alone_keeps_one": len({_uk(r) for r in e_fs if _guard_keep(r) is True}),
             "of_which_also_above_the_gate": sum(1 for r in e_fs if _guard_keep(r) is True and r["gate_below_one_voxel"] is False),
             "units_where_gate_plus_guard_alone_keep_one": len({_uk(r) for r in e_fs if _guard_keep(r) is True and r["gate_below_one_voxel"] is False})}

    def _ok(r: dict[str, Any], col: str) -> bool:
        return bool(r[col] in A.DEC and not A.is_false_decision(str(r[col]), str(r["truth_class"])))

    def _ret(sel: list[dict[str, Any]]) -> dict[str, Any]:
        base = [r for r in sel if _ok(r, "x11g_verdict")]
        kept = [r for r in base if r["x12_verdict"] == r["x11g_verdict"]]
        return {"rows": len(sel), "exp1010_correct": sum(1 for r in sel if _ok(r, "exp1010_verdict")), "x11_correct": sum(1 for r in sel if _ok(r, "x11_verdict")),
                "x11g_correct": len(base), "x12_correct": len(kept), "retention_x12_over_x11g": _frac(len(kept), len(base)),
                "x12_over_exp1010": _frac(len(kept), sum(1 for r in sel if _ok(r, "exp1010_verdict"))),
                "removed_reasons": dict(Counter(str(r["x12_reason"]) for r in base if r["x12_verdict"] != r["x11g_verdict"]))}

    main_ctl = [r for r in ctl if r["material"].endswith("_w0.55")]
    c2_rows = [r for r in main_ctl if float(r["true_shift_um"]) in RETENTION_SHIFTS_UM]
    c2 = _ret(c2_rows)
    c2.update({"bar": RETENTION_BAR_C2, "met": bool(c2["retention_x12_over_x11g"] is not None and c2["retention_x12_over_x11g"] >= RETENTION_BAR_C2),
               "by_pitch": {str(p): _ret([r for r in c2_rows if r["pitch_um"] == p]) for p in (8.64, 9.362)},
               "by_family": {f: _ret([r for r in c2_rows if r["family"] == f]) for f in sorted({r["family"] for r in c2_rows})}})
    s0_rows = [r for r in ctl if A.is_false_decision(str(r["x12_verdict"]), str(r["truth_class"]))]

    # the same rule at other limits than the frozen one (no bar; the arm is x12 at the frozen limit and nothing is substituted for it)
    sens: dict[str, Any] = {}
    if spec is not None:
        def _v_at(r: dict[str, Any], lim: float) -> str:
            if r["x11g_verdict"] not in A.DEC:
                return str(r["x11g_verdict"])
            st = {f"drop{d}_{k}": r[f"drop{d}_{k}"] for d in A.DROPS for k in A.SPAN_STATS}
            return str(r["x11g_verdict"]) if A.span_guard_decision(st, {"tests": [{**t, "limit": lim} for t in spec["tests"]]})[0] else "ABSTAIN"

        c2_base = [r for r in c2_rows if _ok(r, "x11g_verdict")]
        for lim in LIMIT_SENSITIVITY:
            fs = [r for r in obl if _v_at(r, lim) == "SUPPORT"]
            kept = sum(1 for r in c2_base if _v_at(r, lim) == r["x11g_verdict"])
            mix_fs = [r for r in mix if _v_at(r, lim) == "SUPPORT" and r["truth_class"] == "WRONG"]
            mix_fv = [r for r in mix if _v_at(r, lim) == "CONTRADICT" and r["truth_class"] == "CORRECT"]
            sens[f"{lim:g}"] = {"oblique_false_support_rows": len(fs), "oblique_units_with_a_false_support": len({_uk(r) for r in fs}),
                                "oblique_veto_rows": sum(1 for r in obl if _v_at(r, lim) == "CONTRADICT"),
                                "C2_kept|of|fraction": [kept, len(c2_base), _frac(kept, len(c2_base))],
                                "mixture_false_support_rows|units": [len(mix_fs), len({_uk(r) for r in mix_fs})], "mixture_false_veto_rows|units": [len(mix_fv), len({_uk(r) for r in mix_fv})]}
        frozen_lim = float(spec["tests"][0]["limit"])
        sens["agreement_with_x12_at_the_frozen_limit"] = {"limit": frozen_lim, "rows_compared": len(rows), "mismatches": sum(1 for r in rows if _v_at(r, frozen_lim) != str(r["x12_verdict"]))}

    def _mixture(sel: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"rows": len(sel), "rows_with_a_correct_proposal": sum(1 for r in sel if r["truth_class"] == "CORRECT"), "rows_with_a_wrong_proposal": sum(1 for r in sel if r["truth_class"] == "WRONG")}
        for name, col in A.LAYERS:
            fs = [r for r in sel if r[col] == "SUPPORT" and r["truth_class"] == "WRONG"]
            fv = [r for r in sel if r[col] == "CONTRADICT" and r["truth_class"] == "CORRECT"]
            out[name] = {"false_support_rows": len(fs), "units_with_a_false_support": len({_uk(r) for r in fs}), "false_veto_rows": len(fv), "units_with_a_false_veto": len({_uk(r) for r in fv}),
                         "correct_support_rows": sum(1 for r in sel if r[col] == "SUPPORT" and r["truth_class"] == "CORRECT"),
                         "correct_veto_rows": sum(1 for r in sel if r[col] == "CONTRADICT" and r["truth_class"] == "WRONG")}
        dd = [float(r["d_inv_med_norm_um"]) for r in sel if r["exp1010_psdfb_verdict"] in A.DEC and r["d_inv_med_norm_um"] is not None]
        out["fitted_displacement_um_of_exp1010_decisions_min_median_max"] = None if not dd else [round(min(dd), 2), round(float(np.median(dd)), 2), round(max(dd), 2)]
        out["x11g_decisions_removed_by_the_guard"] = sum(1 for r in sel if r["x11g_verdict"] in A.DEC and r["x12_verdict"] not in A.DEC)
        return out

    d2 = {m: _mixture([r for r in mix if r["material"] == m]) for m in sorted({r["material"] for r in mix})}
    dec_all = [r for r in rows if r["x11g_verdict"] in A.DEC]
    return {
        "n_rows": len(rows), "n_independent_units": n_units, "oblique_rows": len(obl), "known_shift_rows": len(ctl),
        "C1": {"arm_x12": c1["x12"], "bar_zero_units_met": bool(c1["x12"]["units_with_a_false_support"] == 0), "all_layers": c1},
        "P_hazard_present_without_the_guard": {"x11g_units_with_a_false_support": c1["x11g"]["units_with_a_false_support"], "prediction_at_least_one_met": bool(c1["x11g"]["units_with_a_false_support"] >= 1),
                                               "exp1010_units_with_a_false_support": c1["exp1010"]["units_with_a_false_support"]},
        "C2": c2,
        "S0_false_decisions_of_x12_on_known_shift_rows": {"rows": len(s0_rows), "units": len({_uk(r) for r in s0_rows}),
                                                         "listed": [{k: r[k] for k in ("world", "family", "pitch_um", "material", "offset_label", "direction", "truth_class", "x12_verdict", "d_gate_um", "error_estimate_um")} for r in s0_rows][:30]},
        "D2_mixture_oblique_beside_a_real_shift_no_bar": d2,
        "by_slope": by_slope, "guard_test_read_against_exp1010_alone": alone, "same_rule_at_other_limits_no_bar": sens,
        "retention_by_shift_width_0p55": {f"{t:g}um": _ret([r for r in main_ctl if float(r["true_shift_um"]) == t]) for t in CONTROL_SHIFTS_UM},
        "x12_correct_decisions_by_shift_and_pitch": {f"{t:g}um|{p}": [sum(1 for r in main_ctl if float(r["true_shift_um"]) == t and r["pitch_um"] == p and _ok(r, "x12_verdict")),
                                                                     sum(1 for r in main_ctl if float(r["true_shift_um"]) == t and r["pitch_um"] == p)] for t in CONTROL_SHIFTS_UM for p in (8.64, 9.362)},
        "retention_other_widths_18um": {f"w{wd:g}": _ret([r for r in ctl if r["material"].endswith(f"_w{wd:g}")]) for wd in WIDTH_VARIANTS_VX},
        "span_check": {"rows_judged": len(dec_all), "kept": sum(1 for r in dec_all if r["x12_verdict"] in A.DEC),
                       "abstained_inconsistent": sum(1 for r in dec_all if r["x12_reason"] == A.REASON_SPAN_INCONSISTENT),
                       "abstained_unavailable": sum(1 for r in dec_all if r["x12_reason"] == A.REASON_SPAN_UNAVAILABLE),
                       "outer_stations_of_judged_rows": dict(Counter(str(r["n_outer_stations"]) for r in dec_all)),
                       "why_unavailable": dict(Counter(str(r[f"drop{d}_why_unavailable"])[:70] for r in dec_all for d in A.DROPS if r[f"drop{d}_why_unavailable"]))},
        "exceptions": {"evaluator_raised_rows": sum(1 for r in rows if r["exp1010_verdict"] == "EXCEPTION"), "rows_with_a_fold_fit_exception": sum(1 for r in rows if int(r["fold_fit_exceptions_n"] or 0) > 0),
                       "psd_fallback_rows": sum(1 for r in rows if int(r["psd_committed_raised_n"] or 0) > 0)},
    }


def write_freeze() -> None:
    assert not FREEZE.exists(), "the design is already frozen"
    assert not (HERE / f"{STEM}_rows.csv").exists() and not (HERE / f"{STEM}_parts").exists(), "the battery has already started"
    assert A.SPAN_SPEC_FILE.exists(), "freeze the guard first"
    per_unit = 2 * (len(SLOPES_SHARE80) + len(SLOPES_SHARE50)) * 7 + 2 * len(CONTROL_RESIDUALS_UM) * (len(CONTROL_SHIFTS_UM) + len(WIDTH_VARIANTS_VX) + len(MIXTURE_SLOPES))
    spec = json.loads(A.SPAN_SPEC_FILE.read_text(encoding="utf-8"))
    doc = {
        "what": "design freeze of Run C: confirmation of the outer-station span-consistency guard against Failure A on fresh worlds",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed_policy": {**C.seed_policy(NS_GUARD_CONFIRM, note="source id = world id, cell id = family index; namespace 10696115 is defined in this script"), "namespace_drawn_before_this_freeze": False,
                        "never_instantiated": list(A.RESERVED_ROOTS)},
        "worlds": N_WORLDS, "families": ["F3_voronoi_cellular", "F4_bandpass_warped"], "units": 2 * N_WORLDS, "rows_per_unit": per_unit, "rows": per_unit * 2 * N_WORLDS,
        "oblique_slopes_um_per_vx": {"share_0p8": list(SLOPES_SHARE80), "share_0p5": list(SLOPES_SHARE50)}, "span_apparent_vx_for_the_matching_proposal": SPAN_APPARENT_VX,
        "known_shifts_um": list(CONTROL_SHIFTS_UM), "proposal_residuals_um": list(CONTROL_RESIDUALS_UM), "other_widths_vx_at_18um": list(WIDTH_VARIANTS_VX),
        "mixture_diagnostic": {"oblique_share": MIXTURE_SHARE, "slopes_um_per_vx_along_the_true_shift": list(MIXTURE_SLOPES), "true_shift_um": MIXTURE_SHIFT_UM, "transition_width_vx": 0.55},
        "layers": [n for n, _ in A.LAYERS], "noise_estimate": "committed (FROZEN); the frozen evaluator is called directly, as in dev10", "stencil_policy": "exp1010_decided",
        "span_guard_spec": spec, "span_guard_spec_sha256": G.sha256_file(A.SPAN_SPEC_FILE),
        "bars": {
            "C1": "Weaver's, Note 008 Decision 8: 0 of 48 units with a false SUPPORT by x12 on the oblique rows (all slopes, both shares); vetoes tabulated",
            "C2_mine": f"x12 keeps at least {RETENTION_BAR_C2} of the correct decisions of x11g on the known-shift rows at 15, 18 and 24 um, transition width 0.55, pooled",
            "P_prediction": "x11g alone has at least one unit with a false SUPPORT on the oblique rows; otherwise the battery had no power to test the guard",
            "S0_mine": "any false signed decision of x12 on a known-shift row is listed and counted by unit",
            "limit_sensitivity_no_bar": ("the same rule at limits 0.15, 0.20, 0.25, 0.30, 0.35, 0.40 and 0.50 is tabulated from the recorded ratios: units with a false SUPPORT on the oblique rows, "
                                         "the C2 retention and the mixture rows. The arm is x12 at the frozen limit; no other limit is substituted for it after the draw."),
            "D2_no_bar": ("mixture rows (an oblique structure beside a real 18 um shift): false SUPPORTs and false vetoes per layer are reported. The guard is one-sided: it looks for a displacement "
                          "that moves with the span. A structure drifting against a real shift makes the fitted displacement move against the span, and the guard does not look for that. "
                          "I do not know what the arm does there; it is measured here, not assumed."),
        },
        "where_C2_comes_from": {"retention_of_the_frozen_guard_on_seen_worlds": spec.get("design_evidence", {}).get("retention_on_seen_worlds"),
                                "same_definition_as_C2_on_seen_worlds": ("469 of 474 = 0.989 (Block T at 15, 18 and 24 um: 108 of 111, 110 of 110, 110 of 111; dev10 control at 18 um: 141 of 142). "
                                                                         "The bar is set at 0.90: well below what was seen, so that a miss means the guard costs real decisions on fresh worlds, "
                                                                         "and far above what a guard that abstains on everything would reach")},
        "limits_stated_before_the_draw": [
            "the worlds have an exactly logistic depth profile (two other widths are included, no other shape): how the guard behaves on real shifts with another profile is not tested",
            "a decision made with fewer than four outer stations cannot be checked with two stations fewer and abstains; so does one whose reduced run stops before its fit, or whose two stencils have nearly the same predicted span",
            "the span is computed from a plain logistic at the mean station depths, an approximation of the evaluator's stencil-averaged profile; on the worlds already seen the ratio on oblique decided rows is centred a little below one",
            "one recipe for the oblique structure (a rigid sideways drift of a shared texture), two shares; curved charts, contact and correlated noise are not in this battery (the lifting battery reports the guard's cost there)",
        ],
        "module_sha256": A.module_digests({**MODULES, "gaal11_flat_lib.py": A.DEV_DIR, "gaal11_shadow_repairs.py": A.DEV_DIR, "gaal11_noise_repair.py": A.DEV_DIR, "gaal11_common.py": A.DEV_DIR,
                                           "gaal_flat_battery_lib.py": A.REVIEW_DIR}),
        "seen_before_freeze": "dev10 (10696109), dev12, Block T (10696004) and contact battery (10696108) rows, their replay in n9_guard_design_replay, and self-test worlds; no world of namespace 10696115",
    }
    print("freeze sha256", G.write_json(FREEZE, doc))


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--selftest", action="store_true", help="builder check on a world already seen, then two units of the self-test namespace; not a result")
    ap.add_argument("--write-freeze", action="store_true")
    a = ap.parse_args()
    if a.write_freeze:
        write_freeze()
        return 0
    import gaal11_flat_lib as F

    builder_check = _selftest_builder() if a.selftest else None
    if not a.selftest:
        assert FREEZE.exists(), "freeze the design first"
        fr = json.loads(FREEZE.read_text(encoding="utf-8"))
        assert fr["span_guard_spec_sha256"] == G.sha256_file(A.SPAN_SPEC_FILE), "the guard changed after the freeze"
        assert all(fr["module_sha256"][k] == v for k, v in A.module_digests(MODULES).items()), "a module changed after the freeze"
    ns = int(C.NS11_SELFTEST) if a.selftest else NS_GUARD_CONFIRM
    fams = F.L.FAMILIES
    tasks = [(ns, 1100 + w, fams[w % 2], True) for w in range(2)] if a.selftest else [(ns, w, fam, False) for w in range(N_WORLDS) for fam in fams]
    stem = f"{STEM}_selftest" if a.selftest else STEM
    stamp = {"battery": stem, "namespace": ns, "modules": A.module_digests(MODULES), "spec": G.sha256_file(A.SPAN_SPEC_FILE) if A.SPAN_SPEC_FILE.exists() else None}
    parts = HERE / f"{stem}_parts"
    res, failed, ledger = P.run_units(_unit, tasks, workers=a.workers, parts_dir=parts, key_fn=lambda t: f"w{t[1]:04d}_{t[2][:2]}", stamp=stamp)
    rows = [r for k in sorted(res) for r in res[k]]
    cols = W.FLAT_COLS + A.ARM_COLS
    rows.sort(key=lambda r: tuple(str(r.get(k)) for k in cols[:14]))
    csv_sha = A.write_rows_csv(HERE / f"{stem}_rows.csv", rows, cols)
    body = summarise(rows, len(tasks) - len(failed)) if rows else {}
    summary = {
        "script": STEM, "is_selftest_not_the_frozen_run": bool(a.selftest), "runtime": rt, "world_primitives": F.PROV, "builder_check_against_dev10": builder_check,
        "design_freeze_sha256": None if a.selftest else G.sha256_file(FREEZE), "span_guard_spec_sha256": stamp["spec"],
        "seed_policy": C.seed_policy(ns, note="source id = world id (1100 + index in the self-test), cell id = family index"),
        "module_sha256": stamp["modules"], "units": len(tasks), "units_failed_to_run": failed, "ledger": ledger, "rows_csv": f"{stem}_rows.csv", "rows_csv_sha256": csv_sha,
        **body,
    }
    sha = G.write_json(HERE / f"{stem}_summary.json", summary)
    print("n_rows", len(rows), "units", len(tasks), "ledger", ledger, "failed", failed)
    if builder_check:
        print("builder check", builder_check)
    if body:
        print("C1 x12", {k: v for k, v in body["C1"]["arm_x12"].items() if k != "false_support_rows_listed"}, "| met:", body["C1"]["bar_zero_units_met"])
        for r in body["C1"]["arm_x12"]["false_support_rows_listed"]:
            print("    C1 false SUPPORT", r)
        print("P", body["P_hazard_present_without_the_guard"])
        print("C2", {k: v for k, v in body["C2"].items() if k not in ("by_pitch", "by_family")})
        print("S0", {k: v for k, v in body["S0_false_decisions_of_x12_on_known_shift_rows"].items() if k != "listed"})
        for k, v in body["D2_mixture_oblique_beside_a_real_shift_no_bar"].items():
            print("  D2", k, v)
        for k, v in body["by_slope"].items():
            print("   ", k, v)
        print("guard vs exp1010 alone", body["guard_test_read_against_exp1010_alone"])
        for k, v in body["same_rule_at_other_limits_no_bar"].items():
            print("    limit", k, v)
        print("by shift", body["retention_by_shift_width_0p55"])
        print("other widths", body["retention_other_widths_18um"])
        print("span check", body["span_check"])
        print("exceptions", body["exceptions"])
    print(f"{stem}_summary.json sha256", sha)
    if not failed:
        P.remove_parts(parts)
    return 2 if (failed or (body and body["exceptions"]["evaluator_raised_rows"])) else 0


if __name__ == "__main__":
    sys.exit(main())
