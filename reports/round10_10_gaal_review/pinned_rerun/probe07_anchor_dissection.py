"""Probe 07 - dissection of the Block R false SUPPORTs (`0.00 CU`, CPU only, single process).

Block R world 4 / `F3_voronoi_cellular` / `common80_amp_unrel_w0.55` / `A_to_B` produced two false SUPPORTs
from `exp1010_m3_physical_anchor_shadow` (proposals `off_0` and `off_-1pitch_x`): the sheets are unrelated,
the only shared structure is a STATIC common field, yet the physical anchor reported
`CONSISTENT_PHYSICAL_ANCHOR` for all 15 proposals in that direction.

QUESTION: what makes `unexpl_frac` drop to ~0.35 on a static field?  The anchor scores the SAME fitted total
map `F` on the SAME pixels the fit was optimised on, and `F` has six free parameters.  This probe rebuilds
the identical volume (same audit entropy as Block R), captures the anchor's inputs through an in-process
wrapper (repository code is not modified) and re-evaluates the committed anchor function with:

  FITTED            the total map exactly as the evaluator passed it (reproduces the committed outcome);
  TRANSLATION_ONLY  the same fit with its linear part `M_d` set to zero (keeps the fitted shift at the
                    landmark centroid);
  STATIC_REFERENCE  `F = P` (no residual at all).

The same three are reported for the genuine known-shift material of the same world as a positive control,
and for the reverse direction, where the committed anchor correctly said STATIC_COMMON.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import gaal_probe_common as G

RT = G.assert_governed_runtime()

import gaal_flat_battery_lib as L  # noqa: E402
import vesuvius_lab.round10_10_registration as R10  # noqa: E402

CV = L.CV
WORLD, FAMILY = 4, "F3_voronoi_cellular"
CASES = (
    ("common80_amp_unrel_w0.55", "off_0"),
    ("common80_amp_unrel_w0.55", "off_-1pitch_x"),
    ("common80_amp_unrel_w0.55", "off_+34"),
    ("known_shift_valid18_w0.55", "off_+18"),
)
_FROZEN_ANCHOR = R10.check_physical_anchor_total_map_consistency
_CAPTURE: dict[str, Any] = {}


def _capturing_anchor(*args: Any, **kwargs: Any) -> dict[str, Any]:
    _CAPTURE["args"], _CAPTURE["kwargs"] = args, kwargs
    return _FROZEN_ANCHOR(*args, **kwargs)


def _anchor_with_theta(theta: np.ndarray) -> dict[str, Any]:
    a = list(_CAPTURE["args"])
    a[10] = np.asarray(theta, dtype=np.float64)  # positional index of `theta_phys`
    return _FROZEN_ANCHOR(*a, **_CAPTURE["kwargs"])


def _pick(d: dict[str, Any]) -> dict[str, Any]:
    return {k: d.get(k) for k in ("outcome", "consistent", "z_obs_odd", "odd_corr", "unexpl_frac", "direct_bg_afinv_corr", "median_phys_total_shift_um", "det_F", "cond_F", "n_anchor_orig")}


def main() -> None:
    w = L.build_world("R", WORLD, FAMILY)
    pitch, sd = w["pitch"], w["surrogate_seed"]
    by_key = {(c["material"], c["offset_label"]): c for c in w["cases"]}
    R10.check_physical_anchor_total_map_consistency = _capturing_anchor
    rows: list[dict[str, Any]] = []
    try:
        for mat, off in CASES:
            cs = by_key[(mat, off)]
            for d_lbl in ("A_to_B", "B_to_A"):
                rev = d_lbl == "B_to_A"
                vy = cs["vol"][::-1].copy() if rev else cs["vol"]
                p_uv = (-cs["prop_uv_ab"]) if rev else cs["prop_uv_ab"]
                prop = CV.ProposalFit(d_lbl, np.eye(2), p_uv.astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
                sa = CV._build_surface_grid("A", vy, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID - 0.5 * L.DZ))
                sb = CV._build_surface_grid("B", vy, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID + 0.5 * L.DZ))
                tgt = CV._make_target_mask(sa.uv_coords_um, "disk", 95.0)
                _, ma, mb = L.trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop)
                vs = L.make_unified_dense_ray_sampler(vy, vy, pitch_um=pitch)
                sa0, sb0, _ = L.reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
                _CAPTURE.clear()
                rec = L.evaluate_exp1010_physical_anchor_shadow(vs, sa0, sb0, tgt, prop, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=L.FROZEN_N_NULL_10_10)
                row: dict[str, Any] = {
                    "material": mat, "offset_label": off, "direction": d_lbl,
                    "verdict": rec["verdict"], "reason": rec["reason"],
                    "error_estimate_um": rec.get("error_estimate_um"), "nonrigid_orig_ci_high_um": rec.get("nonrigid_orig_ci_high_um"),
                    "n_eff": rec.get("n_eff"), "n_final_fitted": rec.get("n_final_fitted"), "n_original_eligible": rec.get("n_original_eligible"),
                    "corr_at_proposal": rec.get("corr_at_proposal"), "corr_peak": rec.get("corr_peak"),
                    "winning_model": rec.get("winning_model"), "winning_channel": rec.get("winning_channel"),
                    "p_out_op_null": rec.get("p_out_op_null"), "failure_flags": rec.get("failure_flags"),
                    "admissible_width_set": rec.get("admissible_width_set"), "width_envelope_table": rec.get("width_envelope_table"),
                    "proposal_anchored_10_9_audit_kept_as_telemetry": {k: (rec.get("static_common_audit") or {}).get(k) for k in ("checked", "consistent", "outcome", "odd_corr", "unexpl_frac", "z_obs_odd")},
                }
                if _CAPTURE:
                    a = _CAPTURE["args"]
                    th = np.asarray(a[10], dtype=np.float64).ravel()
                    s_uv = max(float(a[12]), 1e-6)
                    m_d = np.array([[th[2], th[3]], [th[4], th[5]]]) / s_uv
                    th_trans = th.copy()
                    th_trans[2:] = 0.0
                    row.update({
                        "fitted_theta_translation_um_at_landmark_centroid": [round(float(th[0]), 4), round(float(th[1]), 4)],
                        "fitted_linear_part_M_d": np.round(m_d, 5).tolist(),
                        "fitted_linear_part_frobenius": round(float(np.linalg.norm(m_d)), 5),
                        "linear_part_bound_in_fit": 0.28,
                        "free_parameters_in_fit": 6,
                        "anchor_FITTED": _pick(_anchor_with_theta(th)),
                        "anchor_TRANSLATION_ONLY": _pick(_anchor_with_theta(th_trans)),
                        "anchor_STATIC_REFERENCE": _pick(_anchor_with_theta(np.zeros(6))),
                    })
                rows.append(row)
                print({k: row.get(k) for k in ("material", "offset_label", "direction", "verdict", "reason", "error_estimate_um", "n_eff", "fitted_linear_part_frobenius", "fitted_theta_translation_um_at_landmark_centroid")})
                for k in ("anchor_FITTED", "anchor_TRANSLATION_ONLY", "anchor_STATIC_REFERENCE"):
                    if k in row:
                        print("     ", k, row[k])
    finally:
        R10.check_physical_anchor_total_map_consistency = _FROZEN_ANCHOR
    out = {
        "probe": "probe07_anchor_dissection",
        "runtime": RT,
        "world_primitives": L.PROV,
        "seed_policy": {"root": G.GAAL_AUDIT_ROOT, "namespace": G.NS_OOS_REPLICATION, "source_id": WORLD, "note": "same entropy as Block R world 4, so the volume is the one that produced the false SUPPORTs", "reserved_root_1070000_spent": False},
        "world": WORLD, "family": FAMILY, "pitch_um": pitch,
        "method_note": "the anchor function is the committed one; only its `theta_phys` argument is replaced for the two counterfactual rows; nothing is tuned",
        "rows": rows,
    }
    sha = G.write_json(G.HERE / "probe07_anchor_dissection.json", out)
    print("sha256", sha)


if __name__ == "__main__":
    main()
