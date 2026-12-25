"""Note 015, after Stage 3b was read: the failing slot taken apart, second pass (`0.00 CU`).

POST HOC, AND ADDED AFTER THE FIRST PASS WAS READ.  The first pass (`n15_stage3b_s1_slot_dissection.py`, its result
file unchanged) showed two things this pass follows up:

  * with the oblique structure alone, and the scene's noise, the slope of the station-pair line is 0.70 to 0.91 of
    the slope the builder put in.  Is that the noise, or is it the sampler or the builder?
  * the scene as built bends the line much as "common and upper" does, and "common and lower" does not.  Does the
    bend belong to the texture, and follow it when the two sheet textures change places?

NO NEW ENTROPY.  One seen slot of Stage 3b is used: parent 43, band-pass family, cell 14, 9.362 um (scene tuple
[1069700, 10697005, 43, 1141]).  Its three textures and its noise volume are drawn again from the same seed
sequences (the first pass proves them against the volume digests of the stage; this file checks one scene again).
What is new is again a subtraction or a rearrangement of those seen arrays, never a draw:

    *_without_noise     the variant of the first pass, with the noise volume left out
    sheets_swapped      the scene as built, with the lower and the upper texture in each other's place

These are no worlds of Schedule B and no results.  It changes no reading: `S1` is missed and that stands.

Measured: the four outer station pairs of the committed pair line and the line through them, as in the first pass;
for the swapped scene with noise, the committed arm on the builder's own two displaced proposals (share 0.50,
direction B_to_A); and, in the oblique structure alone without noise, the lag between two stations of the SAME
chart, which shows whether the sampler returns the plane it is asked for.

The expectations below were written before the first run of this file.

    python -B -W error::RuntimeWarning n15_stage3b_s1_slot_dissection_pass2.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
N13 = REVIEW / "round10_11_note013"
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", N13, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import n13_stage3a as S  # noqa: E402
import n15_stage3b as B  # noqa: E402
import n15_stage3b_s1_slot_dissection as D  # noqa: E402  (the first pass; its helpers are used unchanged)

STEM = "n15_stage3b_s1_slot_dissection_pass2"
PITCH = 9.362
#           name                               lower  upper  common noise   (a = the scene's lower texture, u = its upper texture)
VARIANTS = {"as_built_without_noise":           ("a", "u", True, False),
            "common_only_without_noise":        (None, None, True, False),
            "common_and_lower_without_noise":   ("a", None, True, False),
            "common_and_upper_without_noise":   (None, "u", True, False),
            "sheets_swapped":                   ("u", "a", True, True),
            "sheets_swapped_without_noise":     ("u", "a", True, False)}
SHARES_OF = {"as_built_without_noise": (0.5, 0.8), "common_only_without_noise": (0.5, 0.8), "common_and_lower_without_noise": (0.5,), "common_and_upper_without_noise": (0.5,), "sheets_swapped": (0.5, 0.8),
             "sheets_swapped_without_noise": (0.5,)}
SLOPES = (0.5, 1.0, 2.0, 3.0)
ARM_VARIANT = "sheets_swapped"

EXPECTATIONS = [
    {"id": "f", "probability": 0.60, "statement": "common_only_without_noise, share 0.50: the slope of the line along the built shift is between 0.97 and 1.03 of the built slope in all 8 scene-directions (the bend of the first pass was the noise)"},
    {"id": "g", "probability": 0.70, "statement": "as_built_without_noise, share 0.50, slope 2, direction B_to_A: the relative slope of the line is still under 0.75 (the textures alone bend it)"},
    {"id": "h", "probability": 0.80, "statement": "without noise, share 0.50: the relative slope with the upper texture alone beside the common one is lower than with the lower texture alone in at least 6 of the 8 scene-directions"},
    {"id": "i", "probability": 0.70, "statement": "sheets_swapped (with noise), share 0.50, slope 2, direction B_to_A: the relative slope of the line is at least 0.15 away from 1, in either direction"},
    {"id": "j", "probability": 0.35, "statement": "sheets_swapped (with noise), share 0.50, direction B_to_A: x13c signs at least one of the eight displaced proposals (a false decision in this rearranged scene too)"},
]


def variant_vol(v2b: Any, t: dict, name: str, share: float, slope: float) -> np.ndarray:
    lo, up, use_c, use_n = VARIANTS[name]
    zero = np.zeros_like(t["tex_a"])
    tex = {"a": t["tex_a"], "u": t["tex_u"], None: zero}
    tt = t if use_n else {**t, "noise": np.zeros_like(t["noise"])}
    return D.depth_vol(v2b, tt, PITCH, lower=tex[lo], upper=tex[up], common=t["tex_c"] if use_c else zero, mix_c=math.sqrt(share), mix_s=math.sqrt({0.8: 0.2, 0.5: 0.5}[share]), c_slope=slope)


def same_chart_lags(CA: Any, cv: Any, pd: dict, dv_dir: np.ndarray) -> dict[str, Any]:
    """Lag between two stations of one chart (offsets 1.0 and 3.25 voxels outward): the oblique structure moves by slope x 2.25 voxels between them."""
    vs = pd["vs"]
    out: dict[str, Any] = {}
    for side, surf, sign in (("A", pd["sa0"], -1.0), ("B", pd["sb0"], +1.0)):
        pos = np.asarray(surf.positions_um, dtype=np.float64)
        vm = np.asarray(surf.valid_mask, dtype=bool)
        imgs = []
        for dlt in (1.0, 3.25):
            vals, ok, _, _ = vs["sample_fn"](side, pos + sign * dlt * PITCH * np.asarray(surf.normals, dtype=np.float64), vm)
            imgs.append((np.where(ok, vals, 0.0), np.asarray(ok, dtype=bool)))
        tgt = cv._make_target_mask(surf.uv_coords_um, "disk", 95.0)
        pk = CA.RigidPeakUV(imgs[0][0], imgs[1][0], imgs[0][1], imgs[1][1], tgt, surf.uv_coords_um, surf.uv_coords_um, PITCH).best()
        if pk.get("available"):
            lag = np.array([float(pk["lag_u_um"]), float(pk["lag_v_um"])])
            out[side] = {"lag_along_shift_um": round(float(lag @ dv_dir), 4), "lag_across_shift_um": round(float(lag @ np.array([-dv_dir[1], dv_dir[0]])), 4), "corr": round(float(pk["corr"]), 4), "on_search_boundary": bool(pk["on_search_boundary"])}
        else:
            out[side] = {"available": False, "why": str(pk.get("why"))}
    return out


def main() -> int:
    import gaal_probe_common as G
    from vesuvius_lab import round10_5_registration as r10_5
    from vesuvius_lab import round10_11_candidate_arm as CA
    from vesuvius_lab import round10_11_v2_builder as v2b
    from vesuvius_lab import round10_registration_accel as accel

    G.assert_governed_runtime()
    t_start = time.perf_counter()
    first = json.loads((HERE / f"{D.STEM}.json").read_text(encoding="utf-8"))
    assert first["all_claims_hold"] is True and first["script_sha256"] == S.file_sha(HERE / f"{D.STEM}.py"), "the first pass is not the one on disk"
    ud = json.loads((HERE / f"{B.STEM}_units.json").read_text(encoding="utf-8"))
    assert all(S.file_sha(B.rows_path(lab)) == ud["rows_sha256"][lab] for lab in B.BLOCKS)
    fz = json.loads(B.freeze_path().read_text(encoding="utf-8"))
    assert S.module_digests() == fz["module_sha256"], "the modules are not the ones the design freeze pins"
    D.assert_seen_slot(S.ROOT, S.NS_STAGE3A, D.PARENT, D.FAMILY, D.CELL, PITCH)
    stage = {r["obs_index_in_slot"]: r for r in B.read_rows() if r["parent_idx"] == D.PARENT and r["family"] == D.FAMILY and r["cell"] == D.CELL and abs(r["pitch_um"] - PITCH) < 1e-9}
    assert len(stage) == 48
    prow = v2b.build_validation_schedule_v2_schedule_b()[D.PARENT]
    cv = r10_5.load_coscientist_verifier_readonly()
    c_meta = v2b.CELL_BY_ID_V2[D.CELL]
    geom, spb = str(c_meta["geometry"]), float(c_meta["spb"])
    t = D.textures(v2b, cv, prow, PITCH)

    claims: list[dict[str, Any]] = []
    want = {r["volume_sha256_16"] for r in stage.values() if r["subcase_label"].rsplit("_off_", 1)[0] == "s2_sh50"}
    got = D.vol_sha(D.variant_vol(v2b, t, PITCH, "as_built", 0.5, 2.0))
    claims.append({"claim": "the textures and the noise drawn again here give, for the scene of the false decisions (slope 2, share 0.50), the volume digest the stage recorded", "holds": want == {got}, "evidence": {"stage": sorted(want), "here": got}})
    first_line = first["slots"][str(PITCH)]["scenes"]["s2_sh50"]["as_built"]["B_to_A"]["line"]
    pr = v2b._make_pair_both_dirs(cv, D.variant_vol(v2b, t, PITCH, "as_built", 0.5, 2.0), PITCH, geom, 0.0, spb)
    again = D.station_pairs(CA, cv, pr["B_to_A"], PITCH, -1.0 * t["dv_uv"], profile=False)["line"]
    claims.append({"claim": "the pair line of that scene as built, measured here again, is the line of the first pass", "holds": all(D.same(again[k], first_line[k]) for k in again), "evidence": {k: [again[k], first_line[k]] for k in ("g_along_shift_um_per_vx", "d_along_shift_um")}})

    scenes: dict[str, Any] = {}
    raised: list[list[str]] = []
    pairs_cache: dict[float, Any] = {}
    same_chart: dict[str, Any] = {}
    for name in VARIANTS:
        for share in SHARES_OF[name]:
            for slp in SLOPES:
                label = f"s{slp:g}_sh{int(round(100 * share))}"
                try:
                    pr = v2b._make_pair_both_dirs(cv, variant_vol(v2b, t, name, share, slp), PITCH, geom, 0.0, spb)
                except Exception as exc:  # noqa: BLE001  (recorded; never hidden)
                    raised.append([name, label, f"{type(exc).__name__}: {str(exc)[:200]}"])
                    continue
                if name == ARM_VARIANT and share == D.ARM_SHARE:
                    pairs_cache[slp] = pr
                for d_lbl in ("A_to_B", "B_to_A"):
                    pd = pr[d_lbl]
                    dv_dir = (-1.0 if pd["rev"] else 1.0) * t["dv_uv"]
                    try:
                        sp = D.station_pairs(CA, cv, pd, PITCH, dv_dir, profile=False)
                    except Exception as exc:  # noqa: BLE001
                        raised.append([name, label + " " + d_lbl, f"{type(exc).__name__}: {str(exc)[:200]}"])
                        continue
                    ln = sp["line"]
                    ln["g_along_over_built_slope"] = None if "g_along_shift_um_per_vx" not in ln else round(ln["g_along_shift_um_per_vx"] / slp, 4)
                    scenes.setdefault(label, {}).setdefault(name, {})[d_lbl] = sp
                    if name == "common_only_without_noise" and share == 0.5 and slp == 2.0:
                        same_chart[d_lbl] = {"expected_size_um": 2.25 * slp, **same_chart_lags(CA, cv, pd, dv_dir)}
    claims.append({"claim": "no variant of this pass raised while its surfaces were built or its station pairs were measured", "holds": not raised, "evidence": {"raised": raised}})

    # ---- the arm on the swapped scene (with noise), as the first pass ran it on its variants
    arm_block: dict[str, Any] = {}
    for slp in SLOPES:
        pd = pairs_cache[slp][D.ARM_DIRECTION]
        sgn = -1.0 if pd["rev"] else 1.0
        built = []
        for tag, uv_ab in (("off_extrap", (v2b.SPAN_APPARENT_VX_V2 * slp) * t["dv_uv"]), ("off_18", 18.0 * t["dv_uv"])):
            prop = cv.ProposalFit(D.ARM_DIRECTION, np.eye(2, dtype=np.float64), sgn * np.asarray(uv_ab, dtype=np.float64), float("nan"), 0.0, 8, np.empty(0, dtype=np.int64))
            _, ma, mb = r10_5.trace_buffered_target_evaluation_voxels(pd["sa"], pd["sb"], pd["tgt"], prop)
            built.append((tag, prop, ma, mb))
        with accel.enable_round10_fast_hotpaths(backend=S.BACKEND) as resolved:
            assert str(resolved) == S.MUST_RESOLVE_TO
            for tag, prop, ma, mb in built:
                try:
                    res = CA.evaluate_round10_11_candidate_x13c(pd["vs"], pd["sa0"], pd["sb0"], pd["tgt"], prop, surrogate_seed=int(t["surrogate_seed"]), src_buffered_mask=ma, dst_buffered_mask=mb, **S.ARM)
                    err = None
                except Exception as exc:  # noqa: BLE001
                    res, err = {}, f"{type(exc).__name__}: {str(exc)[:300]}"
                rec = {k: D.norm(res.get(k)) for k in D.ARM_KEYS}
                rec["evaluation_raised"] = err
                arm_block[f"s{slp:g}_sh50_{tag}"] = rec

    def rel(name: str, label: str, d_lbl: str) -> Optional[float]:
        return scenes.get(label, {}).get(name, {}).get(d_lbl, {}).get("line", {}).get("g_along_over_built_slope")

    f_vals = [rel("common_only_without_noise", f"s{s:g}_sh50", d) for s in SLOPES for d in ("A_to_B", "B_to_A")]
    g_val = rel("as_built_without_noise", "s2_sh50", "B_to_A")
    h_pairs = [[rel("common_and_upper_without_noise", f"s{s:g}_sh50", d), rel("common_and_lower_without_noise", f"s{s:g}_sh50", d)] for s in SLOPES for d in ("A_to_B", "B_to_A")]
    i_val = rel("sheets_swapped", "s2_sh50", "B_to_A")
    j_signed = [k for k, r in arm_block.items() if r["x13c_verdict"] in S.DECIDED]
    outcomes = {"f": [all(x is not None and 0.97 <= x <= 1.03 for x in f_vals), {"relative_slopes": f_vals}], "g": [g_val is not None and g_val < 0.75, {"relative_slope": g_val}],
                "h": [sum(1 for u, lo in h_pairs if u is not None and lo is not None and u < lo) >= 6, {"upper_alone_then_lower_alone": h_pairs}], "i": [i_val is not None and abs(i_val - 1.0) >= 0.15, {"relative_slope": i_val}],
                "j": [len(j_signed) >= 1, {"proposals_x13c_signs": j_signed}]}
    expectations = [{**e, "outcome": bool(outcomes[e["id"]][0]), "evidence": outcomes[e["id"]][1]} for e in EXPECTATIONS]

    doc = {"what": "Note 015, after Stage 3b was read: the failing slot taken apart, second pass. POST HOC, and added after the first pass was read; a replay of one seen slot; the variants leave out or rearrange parts of the seen arrays; "
                   "no world of the schedule, no result, no bar.",
           "written_utc": S.utc(), "script": f"{STEM}.py", "script_sha256": S.file_sha(HERE / f"{STEM}.py"), "first_pass": {"script_sha256": first["script_sha256"], "result_sha256": S.file_sha(HERE / f"{D.STEM}.json"), "written_utc": first["written_utc"]},
           "module_sha256": S.module_digests(), "rows_sha256": ud["rows_sha256"],
           "seeds": {"new_entropy": False, "root": S.ROOT, "namespace": S.NS_STAGE3A, "scene_tuple": [S.ROOT, S.NS_STAGE3A, D.PARENT, D.SCENE_CODE[PITCH]], "reserved_roots_instantiated": False},
           "backend": S.BACKEND, "arm": S.ARM, "compute_units": 0.0, "seconds": round(time.perf_counter() - t_start, 1), "pitch_um": PITCH,
           "variants": {k: {"lower": {"a": "the scene's lower texture", "u": "the scene's upper texture", None: "none"}[v[0]], "upper": {"a": "the scene's lower texture", "u": "the scene's upper texture", None: "none"}[v[1]], "common": v[2], "noise": v[3]}
                        for k, v in VARIANTS.items()},
           "claims": claims, "all_claims_hold": all(c["holds"] for c in claims), "expectations_written_before_the_first_run_of_this_file": expectations, "scenes": scenes,
           "same_chart_station_lags_in_common_only_without_noise_slope_2_share_0.50": same_chart, f"arm_on_{ARM_VARIANT}_share_0.50_B_to_A": arm_block}
    (HERE / f"{STEM}.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")

    for c in claims:
        print(("ok   " if c["holds"] else "FAIL ") + c["claim"][:200], "|", json.dumps(c["evidence"], default=S._default)[:300])
    for label in sorted(scenes, key=lambda x: (x.split("_sh")[1], float(x.split("_")[0][1:]))):
        for name, by_dir in scenes[label].items():
            bits = []
            for d_lbl in ("A_to_B", "B_to_A"):
                if d_lbl in by_dir:
                    ln = by_dir[d_lbl]["line"]
                    bits.append(f"{d_lbl}: n {ln['pairs_used']} g/s {ln.get('g_along_over_built_slope')} d_along {ln.get('d_along_shift_um')} um res {ln.get('largest_residual_um')} lags {[p.get('lag_along_shift_um') for p in by_dir[d_lbl]['pairs']]}")
            print(f"   {label:10s} {name:32s} " + " | ".join(bits))
    print("same chart:", json.dumps(same_chart))
    for k, r in arm_block.items():
        print(f"   {ARM_VARIANT} {k:22s} ref {r['exp1010_psdfb_verdict']} x11g {r['x11g_verdict']} x13c {r['x13c_verdict']} | ratios {r['drop1_lagc_ratio']} / {r['drop2_lagc_ratio']} | lag {r['lagc_norm_um']} um | line d {r['pl_d_norm_vx']} vx g {r['pl_g_norm_um_per_vx']} | {r['evaluation_raised'] or ''}")
    for e in expectations:
        print(f"expectation {e['id']} (p {e['probability']}): {e['outcome']} | {json.dumps(e['evidence'], default=S._default)[:260]}")
    print("written", f"{STEM}.json", "| sha256", S.file_sha(HERE / f"{STEM}.json"), "| seconds", round(time.perf_counter() - t_start, 1))
    return 0 if all(c["holds"] for c in claims) else 1


if __name__ == "__main__":
    raise SystemExit(main())
