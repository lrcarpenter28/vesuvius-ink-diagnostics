"""Dev 00 - the three first-round false SUPPORTs, replayed with the `exp1011_shadow` arm (`0.00 CU`).

Same entropy as the first round (audit root `1069600`, namespace `10696001`, worlds 4 and 20, family
`F3_voronoi_cellular`), so the volumes are the ones that produced the false SUPPORTs.  For each world the
script evaluates the rows that failed plus sibling rows of the SAME world: the other no-correspondence
offsets and the known-shift material (where a decision is correct), so that the first look at the repair
shows both what it removes and what it costs.

This is a replay of worlds the repair was designed after seeing, so it demonstrates the mechanism; it is
not the confirmation.  The confirmation runs on fresh entropy (`dev02_anchor_confirmation.py`).
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np

import gaal11_common as C

G = C.G
RT = G.assert_governed_runtime()

import gaal_flat_battery_lib as L  # noqa: E402
import gaal11_shadow_repairs as X  # noqa: E402

CV = L.CV
SELECT = {
    4: (("common80_amp_unrel_w0.55", ("off_0", "off_-1pitch_x", "off_+1pitch_x", "off_+12.5", "off_+34", "off_-34")),
        ("common80_var_unrel_w0.55", ("off_0", "off_-1pitch_x")),
        ("known_shift_valid18_w0.55", ("off_+18", "off_+12.5", "off_+25", "off_-16", "off_0", "off_-9_res27"))),
    20: (("common80_var_unrel_w0.55", ("off_0", "off_-1pitch_x", "off_+1pitch_x", "off_+12.5", "off_+34", "off_-34")),
         ("common80_amp_unrel_w0.55", ("off_0", "off_-1pitch_x")),
         ("known_shift_valid18_w0.55", ("off_+18", "off_+12.5", "off_+25", "off_-16", "off_0", "off_-9_res27"))),
}
FAMILY = "F3_voronoi_cellular"


def evaluate_case(w: dict[str, Any], cs: dict[str, Any], d_lbl: str) -> dict[str, Any]:
    pitch, sd = w["pitch"], w["surrogate_seed"]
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
    rec, sh = X.evaluate_exp1010_with_shadow(vs, sa0, sb0, tgt, prop, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=L.FROZEN_N_NULL_10_10)
    tt = cs["material_class"]
    err_u = None
    if cs["true_shift_ab_um"] is not None:
        ts = (-cs["true_shift_ab_um"] if rev else cs["true_shift_ab_um"]) * w["dv_uv"]
        err_u = round(float(np.linalg.norm(ts - p_uv)), 6)
        tt = "CORRECT" if err_u < L.SYNTH_TRUTH_TOL_UM else "WRONG"

    def _false(v: str) -> bool:
        if tt == "CORRECT":
            return v == "CONTRADICT"
        if tt == "WRONG":
            return v == "SUPPORT"
        return v in ("SUPPORT", "CONTRADICT")

    return {
        "world": w["world"], "family": w["family"], "pitch_um": pitch, "material": cs["material"], "truth_class": tt,
        "offset_label": cs["offset_label"], "direction": d_lbl, "true_error_um": err_u,
        "exp1010_verdict": rec["verdict"], "exp1010_reason": rec["reason"], "exp1010_false_decision": _false(rec["verdict"]),
        "exp1011_shadow_verdict": sh["verdict"], "exp1011_shadow_reason": sh["reason"], "exp1011_shadow_false_decision": _false(sh["verdict"]),
        "error_estimate_um": rec.get("error_estimate_um"), "n_eff": rec.get("n_eff"),
        "n_original_eligible": rec.get("n_original_eligible"), "n_final_fitted": rec.get("n_final_fitted"),
        "shadow": sh,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", nargs="*", type=int, default=[4, 20])
    a = ap.parse_args()
    X.install_tap()
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    try:
        for world in a.worlds:
            w = L.build_world("R", world, FAMILY)
            by_key = {(c["material"], c["offset_label"]): c for c in w["cases"]}
            for mat, offs in SELECT[world]:
                for off in offs:
                    for d_lbl in ("A_to_B", "B_to_A"):
                        r = evaluate_case(w, by_key[(mat, off)], d_lbl)
                        rows.append(r)
                        sh = r["shadow"]
                        ins = sh.get("insample_anchor") or {}
                        pu = (sh.get("loqo") or {}).get("pooled_heldout_anchor") or {}
                        pv = (sh.get("split_v") or {}).get("pooled_heldout_anchor") or {}
                        print(f"[{sw.s():7.1f}s] w{world} {mat[:14]:14s} {off:14s} {d_lbl} | 1010 {r['exp1010_verdict']:10s} -> 1011 {r['exp1011_shadow_verdict']:10s}"
                              f" | in-sample unexpl {ins.get('unexpl_frac')} odd {ins.get('odd_corr')} | held-out LOQO: {pu.get('unexpl_frac')}/{pu.get('odd_corr')} halves-v: {pv.get('unexpl_frac')}/{pv.get('odd_corr')}"
                              f" | lin {sh.get('lin_frob')} CVQ {sh.get('rule_CVQ_pass')} CVA2 {sh.get('rule_CVA2_pass')}", flush=True)
    finally:
        X.remove_tap()
    out = {
        "script": "dev00_known_false_supports",
        "runtime": RT,
        "world_primitives": L.PROV,
        "spec": X.SPEC,
        "seed_policy": {"root": G.GAAL_AUDIT_ROOT, "namespace": G.NS_OOS_REPLICATION, "source_ids": list(a.worlds), "note": "first-round entropy reused on purpose (replay, not confirmation)", "reserved_root_1070000_spent": False},
        "elapsed_s": sw.s(),
        "n_rows": len(rows),
        "exp1010_false_decisions": sum(int(r["exp1010_false_decision"]) for r in rows),
        "exp1011_shadow_false_decisions": sum(int(r["exp1011_shadow_false_decision"]) for r in rows),
        "exp1010_correct_decisions": sum(int(r["exp1010_verdict"] != "ABSTAIN" and not r["exp1010_false_decision"]) for r in rows),
        "exp1011_shadow_correct_decisions": sum(int(r["exp1011_shadow_verdict"] != "ABSTAIN" and not r["exp1011_shadow_false_decision"]) for r in rows),
        "rows": rows,
    }
    p = C.out_path("dev00_known_false_supports", L.PROV, ".json")
    sha = G.write_json(p, out)
    print({k: out[k] for k in ("n_rows", "exp1010_false_decisions", "exp1011_shadow_false_decisions", "exp1010_correct_decisions", "exp1011_shadow_correct_decisions", "elapsed_s")})
    print(p.name, "sha256", sha)


if __name__ == "__main__":
    main()
