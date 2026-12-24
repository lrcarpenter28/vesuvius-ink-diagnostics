"""World runners for the Note 009 batteries: the FROZEN world recipes, evaluated through `gaal12_arm.run_arm`.

Two recipes, both unchanged from the batteries of Notes 006 and 007:

  flat worlds      `gaal_flat_battery_lib` geometry (12 planes, `136 x 136`, surfaces `0.85` voxel apart), as in
                   `gaal11_flat_lib.evaluate_world`; the committed noise estimate only (these charts sit near the lattice);
  lattice worlds   `gaal11_lattice_lib` (24 planes, committed curved-chart builder, chart placed near the voxel lattice
                   or half a voxel off it, separated or pinch-fold geometry, white or correlated voxel noise).

The only addition to the lattice recipe is the true shift: `gaal11_lattice_lib` knows one shifted copy of the texture
(18 um).  Other shifts are the SAME deterministic transform of the same texture with another magnitude; nothing more
is drawn, and at 18 um the copy is asserted identical to the library's.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy import ndimage as ndi

import gaal12_arm as A

C, G = A.C, A.G
TOL_UM = 25.0

FLAT_COLS = (
    "battery", "world", "family", "material", "truth_class", "offset_label", "direction", "shear_um_per_vx", "surface_apparent_shift_um",
    "true_shift_um", "true_error_um", "entropy_tuple", "surrogate_seed", "volume_sha256_16",
)
LATTICE_COLS = (
    "battery", "world", "family", "lattice_phase", "chart_lattice_distance_vx", "geometry", "fold_z_amp_um", "noise_model", "material", "true_shift_um",
    "direction", "proposal_label", "designed_residual_um", "truth_class", "target_px_with_separation_below_1vx_frac", "entropy_tuple", "surrogate_seed",
)


def eval_flat_world(w: Mapping[str, Any], n_null: int, *, stencil_policy: str, span_spec: Optional[Mapping[str, Any]] = None,
                    materials: Optional[Sequence[str]] = None, battery: str = "") -> list[dict[str, Any]]:
    """Every case of one flat world, both directions, through all arm layers (scene code as in `gaal11_flat_lib`)."""
    import gaal11_flat_lib as F

    L, CV = F.L, F.CV
    pitch, dv_uv, sd = w["pitch"], w["dv_uv"], w["surrogate_seed"]
    c_off = L.grid_centre_offset_um(pitch)
    rows: list[dict[str, Any]] = []
    vol_sha: dict[int, str] = {}
    for cs in w["cases"]:
        if materials is not None and cs["material"] not in materials:
            continue
        vol = cs["vol"]
        if id(vol) not in vol_sha:
            vol_sha[id(vol)] = hashlib.sha256(np.ascontiguousarray(vol).tobytes()).hexdigest()
        for d_lbl in ("A_to_B", "B_to_A"):
            rev = d_lbl == "B_to_A"
            vy_d = vol[::-1].copy() if rev else vol
            p_uv = (-cs["prop_uv_ab"]) if rev else cs["prop_uv_ab"]
            tt, err_u, _ = F._truth(cs, rev, p_uv, dv_uv, c_off)
            prop_d = CV.ProposalFit(d_lbl, np.eye(2), p_uv.astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
            sa = CV._build_surface_grid("A", vy_d, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID - 0.5 * L.DZ))
            sb = CV._build_surface_grid("B", vy_d, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID + 0.5 * L.DZ))
            tgt = CV._make_target_mask(sa.uv_coords_um, "disk", 95.0)
            _, ma, mb = L.trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop_d)
            vs = L.make_unified_dense_ray_sampler(vy_d, vy_d, pitch_um=pitch)
            sa0, sb0, _ = L.reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
            arm = A.run_arm(vs, sa0, sb0, tgt, prop_d, mode="FROZEN", noise_diag=False, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb,
                            n_null=n_null, stencil_policy=stencil_policy, span_spec=span_spec)
            rows.append({
                "battery": battery, "world": w["world"], "family": w["family"], "material": cs["material"], "truth_class": tt, "offset_label": cs["offset_label"],
                "direction": d_lbl, "shear_um_per_vx": cs.get("shear_um_per_vx"), "surface_apparent_shift_um": cs.get("surface_apparent_shift_um"),
                "true_shift_um": cs.get("true_shift_ab_um"), "true_error_um": err_u, "entropy_tuple": "-".join(str(x) for x in w["entropy_tuple"]),
                "surrogate_seed": sd, "volume_sha256_16": vol_sha[id(vol)][:16], **arm,
            })
    return rows


def lattice_fields_with_shift(f: Mapping[str, Any], shift_um: float) -> dict[str, Any]:
    """The unit's fields with the shifted copy of the texture replaced by one at another magnitude (no draw)."""
    import gaal11_lattice_lib as LL

    dv = np.array([f["dv_uv"][1], f["dv_uv"][0]])  # (row, col), as in `unit_fields`
    b = ndi.shift(f["a"], (float(shift_um) / f["pitch"]) * dv, order=3, mode="reflect")
    if abs(float(shift_um) - LL.TRUE_SHIFT_UM) < 1e-12:
        assert np.array_equal(b, f["b_shift"]), "the 18 um copy must be the library's own"
    return {**f, "b_shift": b}


def eval_lattice_cells(cv: Any, f: Mapping[str, Any], cells: Sequence[Mapping[str, Any]], n_null: int, *, stencil_policy: str,
                       span_spec: Optional[Mapping[str, Any]] = None, battery: str = "") -> list[dict[str, Any]]:
    """Rows of one (world, family) for a list of cells.

    A cell is `{phase, geom, fold, noise, shift_um (None = static common field over unrelated sheets), residuals_or_offsets,
    modes}`; both directions are run.  On a known shift a proposal is the true shift minus the residual along the shift
    direction (CORRECT below 25 um, WRONG above); on the common-field material it is an offset (any decision is false).
    """
    import gaal11_lattice_lib as LL
    from vesuvius_lab.round10_5_registration import trace_buffered_target_evaluation_voxels

    pitch, sd, dv_uv = f["pitch"], f["surrogate_seed"], f["dv_uv"]
    rows: list[dict[str, Any]] = []
    shifted: dict[float, dict[str, Any]] = {}
    for cell in cells:
        t = cell["shift_um"]
        if t is None:
            ff, material = f, "common80_amp_unrelated"
        else:
            if float(t) not in shifted:
                shifted[float(t)] = lattice_fields_with_shift(f, float(t))
            ff, material = shifted[float(t)], "known_shift18"  # the library's label for "lower sheet = texture, upper sheet = its shifted copy"
        for d_lbl in ("A_to_B", "B_to_A"):
            sc = LL.build_scene(cv, ff, cell["phase"], cell["geom"], cell["fold"], cell["noise"], material, d_lbl)
            sign = -1.0 if sc["rev"] else 1.0
            for val in cell["residuals_or_offsets"]:
                if t is None:
                    p_lbl, p_uv, res, tt = f"offset_{int(val)}um", sign * float(val) * dv_uv, None, "NO_CORRESPONDENCE"
                else:
                    p_lbl, p_uv, res, tt = f"residual_{int(val)}um", sign * (float(t) - float(val)) * dv_uv, float(val), ("CORRECT" if float(val) < TOL_UM else "WRONG")
                prop = cv.ProposalFit(d_lbl, np.eye(2), np.asarray(p_uv, dtype=np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
                _, ma, mb = trace_buffered_target_evaluation_voxels(sc["sa"], sc["sb"], sc["tgt"], prop)
                for mode in cell["modes"]:
                    arm = A.run_arm(sc["vs"], sc["sa0"], sc["sb0"], sc["tgt"], prop, mode=mode, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb,
                                    n_null=n_null, stencil_policy=stencil_policy, span_spec=span_spec)
                    rows.append({
                        "battery": battery, "world": f["world"], "family": f["family"], "lattice_phase": cell["phase"], "chart_lattice_distance_vx": sc["chart_lattice_distance_vx"],
                        "geometry": cell["geom"], "fold_z_amp_um": cell["fold"], "noise_model": cell["noise"],
                        "material": "static_common80_unrelated" if t is None else f"known_shift_{float(t):g}um", "true_shift_um": t,
                        "direction": d_lbl, "proposal_label": p_lbl, "designed_residual_um": res, "truth_class": tt,
                        "target_px_with_separation_below_1vx_frac": sc["target_px_with_separation_below_1vx_frac"],
                        "entropy_tuple": "-".join(str(x) for x in f["entropy_tuple"]), "surrogate_seed": sd, **arm,
                    })
    return rows


def layer_counts(rows: Sequence[Mapping[str, Any]], unit_key: Any) -> dict[str, Any]:
    """Per layer: decisions, false decisions and false SUPPORTs as rows and as units, and correct decisions on known shifts."""
    out: dict[str, Any] = {}
    for name, col in A.LAYERS:
        dec = [r for r in rows if r[col] in A.DEC]
        fal = [r for r in rows if A.is_false_decision(str(r[col]), str(r["truth_class"]))]
        fsu = [r for r in rows if A.is_false_support(str(r[col]), str(r["truth_class"]))]
        tr = [r for r in rows if r["truth_class"] in ("CORRECT", "WRONG")]
        out[name] = {
            "decisions": len(dec), "false_decision_rows": len(fal), "units_with_any_false_decision": len({unit_key(r) for r in fal}),
            "false_support_rows": len(fsu), "units_with_a_false_support": len({unit_key(r) for r in fsu}),
            "vetoes_without_correspondence_rows": sum(1 for r in rows if r["truth_class"] not in ("CORRECT", "WRONG") and r[col] == "CONTRADICT"),
            "correct_decisions_on_known_shift": sum(1 for r in tr if r[col] in A.DEC and not A.is_false_decision(str(r[col]), str(r["truth_class"]))),
            "wrong_sign_on_known_shift": sum(1 for r in tr if A.is_false_decision(str(r[col]), str(r["truth_class"]))),
            "exception_rows": sum(1 for r in rows if r[col] == "EXCEPTION"),
        }
    return out
