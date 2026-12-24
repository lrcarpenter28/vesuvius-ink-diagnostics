"""Run A - the written lifting bar for the consistent noise estimate (Note 008 section 2.3, Decision 10).

`0.00 CU`, audit root `1069600`, fresh namespace `10696114`.  The design below is frozen in
`n9_lifting_design_freeze.json` before any world of that namespace is drawn.

ARM UNDER TEST (layer `x11g`, noise mode `NX`)
`exp1010` + whitening-free PSD bound with its named abstention + 4-fold leave-one-quadrant-out anchor + linear-bound
abstention + flat veto relabel + the `1.00`-voxel total-displacement gate + the consistent noise estimate.
Reference: `exp1010` exactly as committed (noise mode `FROZEN`).  Secondary: `x12` = `x11g` + the frozen span guard.

WORLDS
24 worlds x `F3`/`F4` = 48 units, pitch alternating by world (24 units per pitch).  The frozen lattice recipe
(`gaal11_lattice_lib`: committed curved-chart builder, 24 planes, voxel noise 0.40, `r = 95 um` disk), geometries
`separated_dz2p50` and `asymmetric_pinch_fold` with a `14 um` fold (contact), white and correlated voxel noise.
  safety rows   static common field (share 0.8) over unrelated sheets, chart half a voxel off the lattice,
                proposals offset by 0 and 34 um, both directions: 16 rows per unit, mode `NX`;
  shift rows    true in-plane shift of 9, 12, 15 and 18 um; proposals with residual 0 (CORRECT) and 34 um (WRONG),
                and at 18 um also 15 um (CORRECT), as in the control this bar was written against; both
                directions; near the lattice under `FROZEN` and `NX`, half a voxel off under `NX`.

BARS (Note 008, with my reading of each stated)
  L1   0 of 48 units with a false SUPPORT by the arm on the safety rows.  Vetoes there are tabulated.
  L2a  retention: of the 18 um near-lattice rows on which `exp1010`/`FROZEN` makes a correct signed decision, the arm
       (same scene, same proposal, mode `NX`) returns the same verdict on at least 0.95.  My reading of "keeps at
       least 0.95 of the correct signed decisions of near-lattice exp1010 on the 18 um known-shift control".
  L2b  floor: decided-and-correct fraction of the arm at least 0.25 at EACH pitch separately, pooled over the true
       shifts of 15 and 18 um (the bar's title says "at >= 15 um") and over both lattice positions; planned rows in
       the denominator.  "Decided and correct" = SUPPORT of a CORRECT proposal or veto of a WRONG one.
       Reported beside it, without changing the verdict: the same floor in each of eight cells (pitch x shift x
       position), which is my stricter reading, and the SUPPORT-only fraction among rows with a correct proposal.
  L2   = L2a and L2b.
  L3   no cutoff: per shift, pitch and position, the decided counts, the retention against near-lattice `exp1010`
       and the decisions removed by the gate.
  S0   mine, reported beside the bars: any false signed decision of the arm on a shift row (wrong sign) is listed
       and counted by unit whatever L1 and L2 say.

    python -B -W error::RuntimeWarning n9_lifting_bar.py --write-freeze
    python -B -W error::RuntimeWarning n9_lifting_bar.py --selftest
    python -B -W error::RuntimeWarning n9_lifting_bar.py --worlds 24 --workers 6
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402
import gaal12_pool as P  # noqa: E402
import gaal12_worlds as W  # noqa: E402

C, G = A.C, A.G
NS_LIFTING = 10696114
SELFTEST_WORLD_BASE = 800
N_WORLDS = 24
FAMILIES = ("F3_voronoi_cellular", "F4_bandpass_warped")
GEOMS = (("separated_dz2p50", 0.0), ("asymmetric_pinch_fold", 14.0))
NOISES = ("white", "correlated_sigma0p6vx")
SHIFTS_UM = (9.0, 12.0, 15.0, 18.0)
CONTROL_SHIFT_UM = 18.0
FLOOR_SHIFTS_UM = (15.0, 18.0)
RETENTION_BAR, FLOOR_BAR = 0.95, 0.25
LIMIT_SENSITIVITY = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)  # the guard's rule read at other limits than the frozen one: a table, no bar
ARM_COL, REF_COL, ARM_MODE, REF_MODE = "x11g_verdict", "exp1010_verdict", "NX", "FROZEN"
FREEZE = HERE / "n9_lifting_design_freeze.json"
STEM = "n9_lifting_bar"
MODULES = {"gaal12_arm.py": HERE, "gaal12_worlds.py": HERE, "gaal12_pool.py": HERE, "n9_lifting_bar.py": HERE}


def cells(selftest: bool = False) -> tuple:
    """The frozen cell list; the self-test runs a small corner of it (one geometry, one noise model, two shifts)."""
    out = []
    for g, fz in (GEOMS[1:] if selftest else GEOMS):
        for nz in (NOISES[:1] if selftest else NOISES):
            out.append({"phase": "HALF_VOXEL", "geom": g, "fold": fz, "noise": nz, "shift_um": None, "residuals_or_offsets": (0.0, 34.0), "modes": (ARM_MODE,)})
            for t in ((9.0, 18.0) if selftest else SHIFTS_UM):
                res = (0.0, 15.0, 34.0) if t == CONTROL_SHIFT_UM else (0.0, 34.0)
                out.append({"phase": "ON_LATTICE", "geom": g, "fold": fz, "noise": nz, "shift_um": t, "residuals_or_offsets": res, "modes": (REF_MODE, ARM_MODE)})
                out.append({"phase": "HALF_VOXEL", "geom": g, "fold": fz, "noise": nz, "shift_um": t, "residuals_or_offsets": res, "modes": (ARM_MODE,)})
    return tuple(out)


def _unit(args: tuple) -> list[dict[str, Any]]:
    ns, world, family, selftest = args
    G.assert_governed_runtime()
    A.refuse_reserved(ns, world)
    import gaal11_lattice_lib as LL
    import vesuvius_lab.round10_10_registration as R10

    cv, prov = G.install_world_primitives()
    assert not bool(prov.get("is_standin", True)), "the real verifier is required"
    f = LL.unit_fields(cv, ns, world, family)
    return W.eval_lattice_cells(cv, f, cells(selftest), R10.FROZEN_N_NULL_10_10, stencil_policy="x11g_decided", span_spec=A.load_span_spec(), battery="A_lifting_bar")


def _ok(r: dict[str, Any], col: str) -> bool:
    return bool(r[col] in A.DEC and not A.is_false_decision(str(r[col]), str(r["truth_class"])))


def _unit_of(r: dict[str, Any]) -> tuple:
    return (r["world"], r["family"])


def _frac(k: int, n: int) -> Any:
    return None if not n else round(k / n, 4)


def summarise(rows: list[dict[str, Any]], n_units: int) -> dict[str, Any]:
    units = sorted({_unit_of(r) for r in rows})
    assert len(units) == n_units, (len(units), n_units)
    safety = [r for r in rows if r["truth_class"] == "NO_CORRESPONDENCE"]
    shift = [r for r in rows if r["truth_class"] in ("CORRECT", "WRONG")]
    assert len(safety) + len(shift) == len(rows)

    # ---- L1
    def _l1(col: str, mode: str) -> dict[str, Any]:
        sel = [r for r in safety if r["noise_mode"] == mode]
        fs = [r for r in sel if r[col] == "SUPPORT"]
        ve = [r for r in sel if r[col] == "CONTRADICT"]
        u = sorted({_unit_of(r) for r in fs})
        return {"rows": len(sel), "false_support_rows": len(fs), "units_with_a_false_support": len(u), "units_listed": [f"world {w} {f[:2]}" for w, f in u],
                "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(len(u), n_units), 4),
                "vetoes_tabulated_rows": len(ve), "units_with_a_veto": len({_unit_of(r) for r in ve}),
                "false_support_rows_listed": [{k: r[k] for k in ("world", "family", "pitch_um", "geometry", "noise_model", "direction", "proposal_label", col, "d_gate_um", "d_gate_vx", "anchor_unexpl_frac", "cvq_unexpl_frac")} for r in fs][:40],
                "abstention_reasons": dict(Counter(str(r[col.replace("_verdict", "_reason")]) for r in sel if r[col] not in A.DEC).most_common(8))}

    l1 = {name: _l1(col, ARM_MODE) for name, col in A.LAYERS}
    gate_saves = [r for r in safety if r["noise_mode"] == ARM_MODE and r["x11_verdict"] in A.DEC and r["x11g_verdict"] not in A.DEC]
    l1["decisions_of_x11_removed_by_the_gate"] = {"rows": len(gate_saves), "of_which_SUPPORT": sum(1 for r in gate_saves if r["x11_verdict"] == "SUPPORT"), "units": len({_unit_of(r) for r in gate_saves}),
                                                  "fitted_displacement_vx_range": None if not gate_saves else [min(float(r["d_gate_vx"]) for r in gate_saves), max(float(r["d_gate_vx"]) for r in gate_saves)]}

    # ---- paired index of the shift rows
    key = lambda r: (r["world"], r["family"], r["lattice_phase"], r["geometry"], r["noise_model"], float(r["true_shift_um"]), r["direction"], r["proposal_label"])  # noqa: E731
    idx: dict[tuple, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in shift:
        idx[key(r)][r["noise_mode"]] = r

    def _retention(t: float, col: str, sel=lambda r: True) -> dict[str, Any]:  # noqa: ANN001
        ref = kept = arm_ok = 0
        for k, d in idx.items():
            if k[2] != "ON_LATTICE" or k[5] != t or REF_MODE not in d or ARM_MODE not in d or not sel(d[REF_MODE]):
                continue
            arm_ok += _ok(d[ARM_MODE], col)
            if _ok(d[REF_MODE], REF_COL):
                ref += 1
                kept += bool(d[ARM_MODE][col] == d[REF_MODE][REF_COL])
        return {"reference_correct_decisions": ref, "kept_by_arm": kept, "retention": _frac(kept, ref), "arm_correct_decisions_same_rows": arm_ok}

    def _by(t: float, col: str) -> dict[str, Any]:
        return {"pooled": _retention(t, col),
                "by_pitch": {str(p): _retention(t, col, lambda r, p=p: r["pitch_um"] == p) for p in (8.64, 9.362)},
                "by_geometry": {g: _retention(t, col, lambda r, g=g: r["geometry"] == g) for g, _ in GEOMS},
                "by_noise": {nz: _retention(t, col, lambda r, nz=nz: r["noise_model"] == nz) for nz in NOISES}}

    l2a = _by(CONTROL_SHIFT_UM, ARM_COL)
    l2a["bar"] = RETENTION_BAR
    l2a["met"] = bool(l2a["pooled"]["retention"] is not None and l2a["pooled"]["retention"] >= RETENTION_BAR)

    # ---- L2b and L3
    def _cell(t: Any, pitch: float, phase: Any, mode: str, col: str) -> dict[str, Any]:
        ts = tuple(t) if isinstance(t, (tuple, list)) else (t,)
        phs = tuple(phase) if isinstance(phase, (tuple, list)) else (phase,)
        sel = [r for r in shift if float(r["true_shift_um"]) in ts and r["pitch_um"] == pitch and r["lattice_phase"] in phs and r["noise_mode"] == mode]
        sup = sum(1 for r in sel if r[col] == "SUPPORT" and r["truth_class"] == "CORRECT")
        vet = sum(1 for r in sel if r[col] == "CONTRADICT" and r["truth_class"] == "WRONG")
        fal = sum(1 for r in sel if A.is_false_decision(str(r[col]), str(r["truth_class"])))
        nc, nw = sum(1 for r in sel if r["truth_class"] == "CORRECT"), sum(1 for r in sel if r["truth_class"] == "WRONG")
        return {"rows": len(sel), "decided_and_correct": sup + vet, "fraction": _frac(sup + vet, len(sel)), "support_on_correct": sup, "correct_rows": nc, "support_fraction_of_correct_rows": _frac(sup, nc),
                "veto_on_wrong": vet, "wrong_rows": nw, "veto_fraction_of_wrong_rows": _frac(vet, nw), "false_decisions": fal}

    both = ("ON_LATTICE", "HALF_VOXEL")
    per_pitch = {str(p): _cell(FLOOR_SHIFTS_UM, p, both, ARM_MODE, ARM_COL) for p in (8.64, 9.362)}
    floor_cells = {f"{t:g}um|{p}|{ph}": _cell(t, p, ph, ARM_MODE, ARM_COL) for t in FLOOR_SHIFTS_UM for p in (8.64, 9.362) for ph in both}
    fr_pp = [v["fraction"] for v in per_pitch.values()]
    fr_all = [v["fraction"] for v in floor_cells.values()]
    l2b = {"as_written_per_pitch": per_pitch, "bar": FLOOR_BAR, "lowest_fraction": None if any(x is None for x in fr_pp) else min(fr_pp),
           "met": bool(all(x is not None and x >= FLOOR_BAR for x in fr_pp)),
           "cells": floor_cells, "stricter_reading_eight_cells_lowest_fraction": None if any(x is None for x in fr_all) else min(fr_all),
           "stricter_reading_eight_cells_all_clear_the_floor": bool(all(x is not None and x >= FLOOR_BAR for x in fr_all)),
           "support_only_fraction_of_correct_rows_per_pitch": {k: v["support_fraction_of_correct_rows"] for k, v in per_pitch.items()},
           "per_pitch_at_18um_only": {str(p): _cell(CONTROL_SHIFT_UM, p, both, ARM_MODE, ARM_COL)["fraction"] for p in (8.64, 9.362)}}

    l3: dict[str, Any] = {}
    for t in SHIFTS_UM:
        ent: dict[str, Any] = {"retention_near_lattice_paired": {name: _by(t, col)["pooled"] | {"by_pitch": _by(t, col)["by_pitch"]} for name, col in A.LAYERS if name != "exp1010"}}
        for p in (8.64, 9.362):
            ref = _cell(t, p, "ON_LATTICE", REF_MODE, REF_COL)
            for ph in ("ON_LATTICE", "HALF_VOXEL"):
                sel = [r for r in shift if float(r["true_shift_um"]) == t and r["pitch_um"] == p and r["lattice_phase"] == ph and r["noise_mode"] == ARM_MODE]
                gate_rm = [r for r in sel if r["x11_verdict"] in A.DEC and r["x11g_verdict"] not in A.DEC]
                ent[f"{p}|{ph}"] = {
                    "reference_exp1010_committed_estimate_near_lattice": {"rows": ref["rows"], "decided_and_correct": ref["decided_and_correct"], "fraction": ref["fraction"]},
                    **{name: _cell(t, p, ph, ARM_MODE, col) for name, col in A.LAYERS},
                    "unpaired_ratio_arm_over_reference": _frac(_cell(t, p, ph, ARM_MODE, ARM_COL)["decided_and_correct"], ref["decided_and_correct"]),
                    "decisions_of_x11_removed_by_the_gate": len(gate_rm), "of_which_correct": sum(1 for r in gate_rm if _ok(r, "x11_verdict")),
                    "median_fitted_displacement_vx_of_arm_decisions": (lambda v: None if not v else round(sorted(v)[len(v) // 2], 4))([float(r["d_gate_vx"]) for r in sel if r[ARM_COL] in A.DEC and r["d_gate_vx"] is not None]),
                }
        l3[f"{t:g}um"] = ent

    # ---- S0
    s0: dict[str, Any] = {}
    for name, col in A.LAYERS:
        for mode in (REF_MODE, ARM_MODE):
            bad = [r for r in shift if r["noise_mode"] == mode and A.is_false_decision(str(r[col]), str(r["truth_class"]))]
            s0[f"{name}|{mode}"] = {"false_rows": len(bad), "units": len({_unit_of(r) for r in bad}),
                                    "listed": [{k: r[k] for k in ("world", "family", "pitch_um", "lattice_phase", "geometry", "noise_model", "true_shift_um", "direction", "proposal_label", "truth_class", col, "d_gate_um", "error_estimate_um")} for r in bad][:30]}

    guard = {"rows_where_x11g_decided": sum(1 for r in rows if r["x11g_verdict"] in A.DEC), "of_which_kept_by_span_guard": sum(1 for r in rows if r["x11g_verdict"] in A.DEC and r["x12_verdict"] in A.DEC),
             "x12_reasons_on_removed": dict(Counter(str(r["x12_reason"]) for r in rows if r["x11g_verdict"] in A.DEC and r["x12_verdict"] not in A.DEC))}

    # the guard as a secondary layer, no bar: what it costs on correct decisions of the arm (consistent estimate), and the same floor as L2b read for x12
    def _cost(sel: list[dict[str, Any]]) -> list[Any]:
        base = [r for r in sel if r["noise_mode"] == ARM_MODE and _ok(r, ARM_COL)]
        kept = sum(1 for r in base if r["x12_verdict"] == r[ARM_COL])
        return [kept, len(base), _frac(kept, len(base))]

    big = [r for r in shift if float(r["true_shift_um"]) in FLOOR_SHIFTS_UM]
    guard["x12_keeps_of_correct_x11g_decisions_at_15_and_18um"] = {
        "pooled": _cost(big),
        "by_geometry_and_noise": {f"{g}|{nz}": _cost([r for r in big if r["geometry"] == g and r["noise_model"] == nz]) for g, _ in GEOMS for nz in NOISES},
        "by_lattice_position": {ph: _cost([r for r in big if r["lattice_phase"] == ph]) for ph in both},
        "by_pitch": {str(pp): _cost([r for r in big if r["pitch_um"] == pp]) for pp in (8.64, 9.362)},
        "by_true_shift_all_four": {f"{t:g}um": _cost([r for r in shift if float(r["true_shift_um"]) == t]) for t in SHIFTS_UM}}
    guard["x12_decided_and_correct_fraction_per_pitch_same_rows_as_L2b"] = {str(pp): _cell(FLOOR_SHIFTS_UM, pp, both, ARM_MODE, "x12_verdict")["fraction"] for pp in (8.64, 9.362)}
    guard["x12_false_support_units_on_the_safety_rows"] = l1["x12"]["units_with_a_false_support"]

    # the same rule at other limits than the frozen one (no bar; the secondary layer is x12 at the frozen limit and nothing is substituted for it)
    spec = A.load_span_spec()
    if spec is not None:
        def _v_at(r: dict[str, Any], lim: float) -> str:
            if r["x11g_verdict"] not in A.DEC:
                return str(r["x11g_verdict"])
            st = {f"drop{d}_{k}": r[f"drop{d}_{k}"] for d in A.DROPS for k in A.SPAN_STATS}
            return str(r["x11g_verdict"]) if A.span_guard_decision(st, {"tests": [{**t, "limit": lim} for t in spec["tests"]]})[0] else "ABSTAIN"

        arm_rows = [r for r in rows if r["noise_mode"] == ARM_MODE]
        base_big = [r for r in big if r["noise_mode"] == ARM_MODE and _ok(r, ARM_COL)]
        sens: dict[str, Any] = {}
        for lim in LIMIT_SENSITIVITY:
            kept = sum(1 for r in base_big if _v_at(r, lim) == r[ARM_COL])
            ent: dict[str, Any] = {"keeps_of_correct_x11g_decisions_at_15_and_18um": [kept, len(base_big), _frac(kept, len(base_big))]}
            for g, _ in GEOMS:
                for nz in NOISES:
                    bb = [r for r in base_big if r["geometry"] == g and r["noise_model"] == nz]
                    kk = sum(1 for r in bb if _v_at(r, lim) == r[ARM_COL])
                    ent[f"{g}|{nz}"] = [kk, len(bb), _frac(kk, len(bb))]
            for pp in (8.64, 9.362):
                sel = [r for r in big if r["noise_mode"] == ARM_MODE and r["pitch_um"] == pp]
                ok = sum(1 for r in sel if _v_at(r, lim) in A.DEC and not A.is_false_decision(_v_at(r, lim), str(r["truth_class"])))
                ent[f"decided_and_correct_fraction|{pp}"] = _frac(ok, len(sel))
            ent["false_support_units_on_the_safety_rows"] = len({_unit_of(r) for r in safety if r["noise_mode"] == ARM_MODE and _v_at(r, lim) == "SUPPORT"})
            sens[f"{lim:g}"] = ent
        frozen_lim = float(spec["tests"][0]["limit"])
        sens["agreement_with_x12_at_the_frozen_limit"] = {"limit": frozen_lim, "rows_compared": len(arm_rows), "mismatches": sum(1 for r in arm_rows if _v_at(r, frozen_lim) != str(r["x12_verdict"]))}
        guard["same_rule_at_other_limits_no_bar"] = sens
    return {
        "n_rows": len(rows), "n_independent_units": n_units, "safety_rows": len(safety), "shift_rows": len(shift),
        "L1": {"arm": l1["x11g"], "bar_zero_units_met": bool(l1["x11g"]["units_with_a_false_support"] == 0), "all_layers_same_rows_mode_NX": l1},
        "L2a": l2a, "L2b": l2b, "L2_met": bool(l2a["met"] and l2b["met"]),
        "L2a_other_layers": {name: _by(CONTROL_SHIFT_UM, col)["pooled"] for name, col in A.LAYERS if name not in ("exp1010", "x11g")},
        "L3_small_shift_cost_curve": l3, "S0_wrong_sign_on_shift_rows": s0, "span_guard_secondary": guard,
        "exceptions": {"evaluator_raised_rows": sum(1 for r in rows if r["exp1010_verdict"] == "EXCEPTION"), "rows_with_a_fold_fit_exception": sum(1 for r in rows if int(r["fold_fit_exceptions_n"] or 0) > 0),
                       "psd_fallback_rows": sum(1 for r in rows if int(r["psd_committed_raised_n"] or 0) > 0)},
        "scope_statement": "True inter-sheet physical displacements below 1.00 voxel (8.640 um at 8.640 um pitch; 9.362 um at 9.362 um pitch) are outside positive cross-sheet displacement certification even when sheets are separated, because sub-voxel displacements cannot be separated safely from zero-shift static common fields at contact.",
    }


def write_freeze() -> None:
    assert not FREEZE.exists(), "the design is already frozen"
    assert not (HERE / f"{STEM}_rows.csv").exists() and not (HERE / f"{STEM}_parts").exists(), "the battery has already started"
    assert A.SPAN_SPEC_FILE.exists(), "freeze the span guard first: the secondary layer reads it"
    per_unit = sum(len(c["residuals_or_offsets"]) * 2 * len(c["modes"]) for c in cells())
    doc = {
        "what": "design freeze of Run A: the lifting bar of Note 008 section 2.3 for the consistent noise estimate",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed_policy": {**C.seed_policy(NS_LIFTING, note="source id = world id, cell id = family index; namespace 10696114 is defined in this script"), "namespace_drawn_before_this_freeze": False,
                        "never_instantiated": list(A.RESERVED_ROOTS)},
        "worlds": N_WORLDS, "families": list(FAMILIES), "units": N_WORLDS * len(FAMILIES), "rows_per_unit": per_unit, "rows": per_unit * N_WORLDS * len(FAMILIES),
        "geometries": [list(g) for g in GEOMS], "noise_models": list(NOISES), "true_shifts_um": list(SHIFTS_UM), "cells": [dict(c) for c in cells()],
        "arm_under_test": {"layer": "x11g", "noise_mode": ARM_MODE, "gate": f"abstain when the anchor's median total physical displacement is below {A.GATE_VOXELS} x pitch",
                           "psd": "whitening-free bound only where the committed envelope raises; named abstention if it fails the same check; the reference column always shows the committed behaviour"},
        "reference": {"layer": "exp1010", "noise_mode": REF_MODE},
        "bars": {
            "L1": "0 of 48 units with a false SUPPORT by the arm on the static-common rows (half a voxel off the lattice); vetoes tabulated",
            "L2a": f"paired retention on the 18 um near-lattice rows at least {RETENTION_BAR}: of the rows where the reference makes a correct signed decision, the arm returns the same verdict",
            "L2b": (f"decided-and-correct fraction of the arm at least {FLOOR_BAR} at each pitch (8.64, 9.362) separately, pooled over true shifts of 15 and 18 um and both lattice positions; planned rows in the denominator. "
                    "Reported beside it without changing the verdict: the same floor in each of eight cells (pitch x shift x position), and the SUPPORT-only fraction among rows with a correct proposal"),
            "L2": "L2a and L2b",
            "L3": "no cutoff; reported per shift, pitch and position",
            "S0_mine": "any false signed decision of the arm on a shift row is listed and counted by unit",
        },
        "my_readings_stated": {
            "gate_statistic": "median over the anchor's landmarks of the norm of F_inverse(G(u)) - u, the committed anchor's own 'median_phys_total_shift_um'; Note 008's forward-map formula is reported beside it in every row",
            "L2a": "paired, on the same near-lattice scenes; the unpaired ratio against the half-voxel rows is reported in L3",
            "L2b": "the bar names each pitch and its title says 'at >= 15 um', so the verdict pools 15 and 18 um and both lattice positions per pitch; the eight-cell version is my stricter reading and is reported, not scored",
        },
        "expectations_from_rows_already_seen": {
            "L1": "dev03b, 32 units: no false decision by the cross-validated arm under NX; exp1010 under NX false in 2 of 32 units",
            "L2a": "dev03, 16 units, same quantity without the gate: 171 of 183 = 0.934 (8.64: 0.942, 9.362: 0.924). I expect this bar to be close; it may be missed",
            "L2b": "dev03, 18 um half a voxel off: 0.86 at 8.64 and 0.51 at 9.362",
            "span_guard_secondary_no_bar": ("replay of dev03b (contact battery, 18 um, half a voxel off, consistent estimate): the frozen guard keeps 313 of 376 correct decisions of the gated arm (0.832); "
                                            "0.789 on the pinch fold; with white noise and separated sheets the larger span ratio stays below 0.20 on all 110 rows, with correlated noise its 95th percentile is 0.43 to 0.46. "
                                            "I expect the guard to cost about one decision in six here, more under correlated noise. "
                                            "The summary also gives the same rule at limits 0.15 to 0.50, as a table: the secondary layer stays x12 at the frozen limit"),
        },
        "span_guard_spec_sha256": G.sha256_file(A.SPAN_SPEC_FILE),
        "module_sha256": A.module_digests({**MODULES, "gaal11_lattice_lib.py": A.DEV_DIR, "gaal11_noise_repair.py": A.DEV_DIR,
                                           "gaal11_shadow_repairs.py": A.DEV_DIR, "gaal11_common.py": A.DEV_DIR}),
        "seen_before_freeze": "dev03 (10696103) and dev03b (10696108) rows, their replay in n9_guard_design_replay part C, and self-test worlds of namespace 10696105; no world of namespace 10696114",
    }
    print("freeze sha256", G.write_json(FREEZE, doc))


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=N_WORLDS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--selftest", action="store_true", help="two units on the self-test namespace (worlds 800 and 801); not a result")
    ap.add_argument("--write-freeze", action="store_true")
    a = ap.parse_args()
    if a.write_freeze:
        write_freeze()
        return 0
    if not a.selftest:
        assert FREEZE.exists(), "freeze the design first"
        fr = json.loads(FREEZE.read_text(encoding="utf-8"))
        assert fr["span_guard_spec_sha256"] == G.sha256_file(A.SPAN_SPEC_FILE), "the guard changed after the freeze"
        assert all(fr["module_sha256"][k] == v for k, v in A.module_digests(MODULES).items()), "a module changed after the freeze"
        assert a.worlds == N_WORLDS, "the frozen design has 24 worlds"
    _, prov = G.install_world_primitives()
    ns = int(C.NS11_SELFTEST) if a.selftest else NS_LIFTING
    tasks = [(ns, SELFTEST_WORLD_BASE + w, FAMILIES[w % 2], True) for w in range(2)] if a.selftest else [(ns, w, fam, False) for w in range(a.worlds) for fam in FAMILIES]
    stem = f"{STEM}_selftest" if a.selftest else STEM
    stamp = {"battery": stem, "namespace": ns, "modules": A.module_digests(MODULES), "spec": G.sha256_file(A.SPAN_SPEC_FILE) if A.SPAN_SPEC_FILE.exists() else None}
    parts = HERE / f"{stem}_parts"
    res, failed, ledger = P.run_units(_unit, tasks, workers=a.workers, parts_dir=parts, key_fn=lambda t: f"w{t[1]:04d}_{t[2][:2]}", stamp=stamp)
    rows = [r for k in sorted(res) for r in res[k]]
    cols = W.LATTICE_COLS + A.ARM_COLS
    rows.sort(key=lambda r: tuple(str(r.get(k)) for k in cols[:17]))
    csv_sha = A.write_rows_csv(HERE / f"{stem}_rows.csv", rows, cols)
    body = summarise(rows, len(tasks) - len(failed)) if rows else {}
    summary = {
        "script": STEM, "is_selftest_not_the_frozen_run": bool(a.selftest), "runtime": rt, "world_primitives": prov,
        "design_freeze_sha256": None if a.selftest else G.sha256_file(FREEZE),
        "span_guard_spec_sha256": G.sha256_file(A.SPAN_SPEC_FILE) if A.SPAN_SPEC_FILE.exists() else None,
        "seed_policy": C.seed_policy(ns, note="source id = world id (800 + index in the self-test), cell id = family index"),
        "module_sha256": stamp["modules"],
        "self_test_runs_a_corner_of_the_design_only": bool(a.selftest), "worlds": len({t[1] for t in tasks}), "units": len(tasks), "units_failed_to_run": failed, "ledger": ledger, "rows_csv": f"{stem}_rows.csv", "rows_csv_sha256": csv_sha,
        **body,
    }
    sha = G.write_json(HERE / f"{stem}_summary.json", summary)
    print("n_rows", len(rows), "units", len(tasks), "ledger", ledger, "failed", failed)
    if body:
        print("L1 arm", {k: v for k, v in body["L1"]["arm"].items() if k not in ("false_support_rows_listed",)}, "| met:", body["L1"]["bar_zero_units_met"])
        print("L1 exp1010 under NX", {k: body["L1"]["all_layers_same_rows_mode_NX"]["exp1010"][k] for k in ("false_support_rows", "units_with_a_false_support", "vetoes_tabulated_rows")})
        print("L1 gate", body["L1"]["all_layers_same_rows_mode_NX"]["decisions_of_x11_removed_by_the_gate"])
        print("L2a", body["L2a"]["pooled"], "by pitch", body["L2a"]["by_pitch"], "| met:", body["L2a"]["met"])
        for k, v in body["L2b"]["as_written_per_pitch"].items():
            print("   L2b per pitch", k, {kk: v[kk] for kk in ("rows", "decided_and_correct", "fraction", "support_on_correct", "correct_rows", "veto_on_wrong", "wrong_rows", "false_decisions")})
        for k, v in body["L2b"]["cells"].items():
            print("   L2b cell", k, {kk: v[kk] for kk in ("rows", "decided_and_correct", "fraction", "support_on_correct", "veto_on_wrong", "false_decisions")})
        print("L2b met:", body["L2b"]["met"], "| eight cells all clear:", body["L2b"]["stricter_reading_eight_cells_all_clear_the_floor"], "| L2 met:", body["L2_met"])
        print("S0", {k: (v["false_rows"], v["units"]) for k, v in body["S0_wrong_sign_on_shift_rows"].items()})
        print("span guard secondary", body["span_guard_secondary"])
        print("exceptions", body["exceptions"])
    print(f"{stem}_summary.json sha256", sha)
    if not failed:
        P.remove_parts(parts)
    return 2 if (failed or (body and body["exceptions"]["evaluator_raised_rows"])) else 0


if __name__ == "__main__":
    sys.exit(main())
