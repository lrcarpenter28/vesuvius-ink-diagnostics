"""Note 015, after Stage 3b was read: the failing slot taken apart, third pass (`0.00 CU`).

POST HOC, AND ADDED AFTER THE SECOND PASS WAS READ.  The second pass showed that the builder and the sampler move
the oblique structure at the built rate when the noise is left out, and that the line through the station pairs
bends only when the scene's noise is in.  One noise volume serves all eight scenes of a slot.  So the question this
pass asks is narrow:

    does the bend belong to THIS ARRANGEMENT of the noise (a chance alignment, one draw), or to noise as such?

NO NEW ENTROPY.  One seen slot of Stage 3b is used: parent 43, band-pass family, cell 14, 9.362 um (scene tuple
[1069700, 10697005, 43, 1141]).  Its textures and its noise volume are drawn again from the same seed sequences.
The noise volume is then REARRANGED, never drawn again:

    as_drawn                      the scene's noise (must give the first pass's lines again)
    rotated_half_turn_in_plane    noise[:, ::-1, ::-1]   (the target disk maps onto itself)
    transposed_in_plane           noise with its two in-plane axes exchanged
    reversed_in_depth             noise[::-1]            (the stations of the two charts exchange their noise)
    sign_changed                  minus the noise

Each rearranged volume has the same values and the same statistics as the scene's noise.  These are no worlds of
Schedule B and no results.  It changes no reading: `S1` is missed and that stands.

Measured: the four outer station pairs and the line through them, for the oblique structure alone and for the scene
as built, share 0.50, four slopes, both directions; and the committed arm on the builder's own two displaced
proposals of the scene as built under each of the four rearrangements (share 0.50, direction B_to_A, the slot's own
surrogate seed, as in the first two passes).

The expectations below were written before the first run of this file.

    python -B -W error::RuntimeWarning n15_stage3b_s1_slot_dissection_pass3.py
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

STEM = "n15_stage3b_s1_slot_dissection_pass3"
PITCH = 9.362
SHARE = 0.5
SLOPES = (0.5, 1.0, 2.0, 3.0)
REARRANGED = {
    "as_drawn": lambda n: n,
    "rotated_half_turn_in_plane": lambda n: np.ascontiguousarray(n[:, ::-1, ::-1]),
    "transposed_in_plane": lambda n: np.ascontiguousarray(np.transpose(n, (0, 2, 1))),
    "reversed_in_depth": lambda n: np.ascontiguousarray(n[::-1]),
    "sign_changed": lambda n: -n,
}
NEW = [k for k in REARRANGED if k != "as_drawn"]
SCENE_PARTS = {"common_only": (False, False), "as_built": (True, True)}

EXPECTATIONS = [
    {"id": "k", "probability": 0.65, "statement": "common only, share 0.50: under at least one of the four rearrangements of the noise the median over the 8 scene-directions of the relative slope is 0.97 or more "
                                                  "(the bend of the first pass belongs to this arrangement of the noise, not to noise as such)"},
    {"id": "l", "probability": 0.55, "statement": "as built, share 0.50, slope 2, direction B_to_A: under at least two of the four rearrangements the relative slope is 0.75 or more (0.451 as drawn, 0.9175 without noise)"},
    {"id": "m", "probability": 0.50, "statement": "common only, share 0.50, noise with its sign changed: the median over the 8 scene-directions of the relative slope is above 1 (the pull reverses with the sign of the noise)"},
    {"id": "n", "probability": 0.60, "statement": "as built, share 0.50, direction B_to_A: x13c signs none of the 32 displaced proposals over the four rearrangements (the false decisions need this arrangement of the noise)"},
]


def scene_vol(v2b: Any, t: dict, noise: np.ndarray, parts: str, slope: float) -> np.ndarray:
    with_lower, with_upper = SCENE_PARTS[parts]
    zero = np.zeros_like(t["tex_a"])
    return D.depth_vol(v2b, {**t, "noise": noise}, PITCH, lower=t["tex_a"] if with_lower else zero, upper=t["tex_u"] if with_upper else zero, common=t["tex_c"], mix_c=math.sqrt(SHARE), mix_s=math.sqrt(1.0 - SHARE), c_slope=slope)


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
    prow = v2b.build_validation_schedule_v2_schedule_b()[D.PARENT]
    cv = r10_5.load_coscientist_verifier_readonly()
    c_meta = v2b.CELL_BY_ID_V2[D.CELL]
    geom, spb = str(c_meta["geometry"]), float(c_meta["spb"])
    t = D.textures(v2b, cv, prow, PITCH)
    noise = {k: f(t["noise"]) for k, f in REARRANGED.items()}

    claims: list[dict[str, Any]] = []
    same_values = {k: bool(np.array_equal(np.sort(np.abs(noise[k]).ravel()), np.sort(np.abs(t["noise"]).ravel()))) for k in NEW}
    claims.append({"claim": "each rearranged noise volume holds the scene's noise values (up to sign for the sign change), in another arrangement; no value was drawn", "holds": all(same_values.values()) and all(noise[k].shape == t["noise"].shape for k in NEW),
                   "evidence": {"same_absolute_values": same_values, "standard_deviation": {k: round(float(noise[k].std()), 6) for k in REARRANGED}}})

    scenes: dict[str, Any] = {}
    raised: list[list[str]] = []
    pairs_cache: dict[tuple[str, float], Any] = {}
    for arr in REARRANGED:
        for parts in SCENE_PARTS:
            for slp in SLOPES:
                label = f"s{slp:g}_sh50"
                try:
                    pr = v2b._make_pair_both_dirs(cv, scene_vol(v2b, t, noise[arr], parts, slp), PITCH, geom, 0.0, spb)
                except Exception as exc:  # noqa: BLE001  (recorded; never hidden)
                    raised.append([arr, parts, label, f"{type(exc).__name__}: {str(exc)[:200]}"])
                    continue
                if parts == "as_built" and arr in NEW:
                    pairs_cache[(arr, slp)] = pr
                for d_lbl in ("A_to_B", "B_to_A"):
                    pd = pr[d_lbl]
                    dv_dir = (-1.0 if pd["rev"] else 1.0) * t["dv_uv"]
                    try:
                        sp = D.station_pairs(CA, cv, pd, PITCH, dv_dir, profile=False)
                    except Exception as exc:  # noqa: BLE001
                        raised.append([arr, parts, label + " " + d_lbl, f"{type(exc).__name__}: {str(exc)[:200]}"])
                        continue
                    ln = sp["line"]
                    ln["g_along_over_built_slope"] = None if ln.get("g_along_shift_um_per_vx") is None else round(ln["g_along_shift_um_per_vx"] / slp, 4)
                    scenes.setdefault(arr, {}).setdefault(parts, {}).setdefault(label, {})[d_lbl] = sp
    claims.append({"claim": "no scene of this pass raised while its surfaces were built or its station pairs were measured", "holds": not raised, "evidence": {"raised": raised}})

    differ = []
    for parts in SCENE_PARTS:
        for slp in SLOPES:
            label = f"s{slp:g}_sh50"
            for d_lbl in ("A_to_B", "B_to_A"):
                here = scenes.get("as_drawn", {}).get(parts, {}).get(label, {}).get(d_lbl, {}).get("line", {})
                there = first["slots"][str(PITCH)]["scenes"][label][parts][d_lbl]["line"]
                for k in ("pairs_used", "g_along_shift_um_per_vx", "d_along_shift_um", "largest_residual_um"):
                    if not D.same(here.get(k), there.get(k)):
                        differ.append([parts, label, d_lbl, k, here.get(k), there.get(k)])
    claims.append({"claim": "with the noise as drawn, the 16 lines measured here (oblique structure alone and scene as built, share 0.50) are the lines of the first pass", "holds": not differ, "evidence": {"lines_compared": 16, "values_that_differ": differ[:6]}})

    # ---- the arm on the scene as built, under each rearrangement of the noise
    arm_block: dict[str, Any] = {}
    for arr in NEW:
        for slp in SLOPES:
            pd = pairs_cache[(arr, slp)][D.ARM_DIRECTION]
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
                    arm_block.setdefault(arr, {})[f"s{slp:g}_sh50_{tag}"] = rec
    claims.append({"claim": "no evaluation of the arm raised in this pass", "holds": all(r["evaluation_raised"] is None for by in arm_block.values() for r in by.values()), "evidence": {"evaluations": sum(len(by) for by in arm_block.values())}})

    def rels(arr: str, parts: str) -> list[Optional[float]]:
        return [scenes.get(arr, {}).get(parts, {}).get(f"s{s:g}_sh50", {}).get(d, {}).get("line", {}).get("g_along_over_built_slope") for s in SLOPES for d in ("A_to_B", "B_to_A")]

    def med(vals: list[Optional[float]]) -> Optional[float]:
        v = [x for x in vals if x is not None]
        return None if not v else round(float(np.median(v)), 4)

    summary = {arr: {parts: {"relative_slopes": rels(arr, parts), "median_relative_slope": med(rels(arr, parts)),
                             "intercepts_along_shift_um": [scenes.get(arr, {}).get(parts, {}).get(f"s{s:g}_sh50", {}).get(d, {}).get("line", {}).get("d_along_shift_um") for s in SLOPES for d in ("A_to_B", "B_to_A")]}
                     for parts in SCENE_PARTS} for arr in REARRANGED}
    k_meds = {arr: summary[arr]["common_only"]["median_relative_slope"] for arr in NEW}
    l_vals = {arr: scenes.get(arr, {}).get("as_built", {}).get("s2_sh50", {}).get("B_to_A", {}).get("line", {}).get("g_along_over_built_slope") for arr in NEW}
    signed = {arr: [k for k, r in arm_block.get(arr, {}).items() if r["x13c_verdict"] in S.DECIDED] for arr in NEW}
    outcomes = {"k": [any(v is not None and v >= 0.97 for v in k_meds.values()), {"median_relative_slope_by_rearrangement": k_meds, "as_drawn": summary["as_drawn"]["common_only"]["median_relative_slope"]}],
                "l": [sum(1 for v in l_vals.values() if v is not None and v >= 0.75) >= 2, {"relative_slope_by_rearrangement": l_vals}],
                "m": [k_meds["sign_changed"] is not None and k_meds["sign_changed"] > 1.0, {"median_relative_slope": k_meds["sign_changed"]}],
                "n": [all(len(v) == 0 for v in signed.values()), {"proposals_x13c_signs_by_rearrangement": signed}]}
    expectations = [{**e, "outcome": bool(outcomes[e["id"]][0]), "evidence": outcomes[e["id"]][1]} for e in EXPECTATIONS]
    arm_counts = {arr: {"reference_signs": sum(1 for r in by.values() if r["exp1010_psdfb_verdict"] in S.DECIDED), "x11g_signs": sum(1 for r in by.values() if r["x11g_verdict"] in S.DECIDED),
                        "x13c_signs": sum(1 for r in by.values() if r["x13c_verdict"] in S.DECIDED), "of": len(by)} for arr, by in arm_block.items()}

    doc = {"what": "Note 015, after Stage 3b was read: the failing slot taken apart, third pass. POST HOC, and added after the second pass was read; a replay of one seen slot; the noise volume is rearranged, never drawn again; "
                   "no world of the schedule, no result, no bar.",
           "written_utc": S.utc(), "script": f"{STEM}.py", "script_sha256": S.file_sha(HERE / f"{STEM}.py"), "first_pass": {"script_sha256": first["script_sha256"], "result_sha256": S.file_sha(HERE / f"{D.STEM}.json"), "written_utc": first["written_utc"]},
           "module_sha256": S.module_digests(), "rows_sha256": ud["rows_sha256"],
           "seeds": {"new_entropy": False, "root": S.ROOT, "namespace": S.NS_STAGE3A, "scene_tuple": [S.ROOT, S.NS_STAGE3A, D.PARENT, D.SCENE_CODE[PITCH]], "reserved_roots_instantiated": False},
           "backend": S.BACKEND, "arm": S.ARM, "compute_units": 0.0, "seconds": round(time.perf_counter() - t_start, 1), "pitch_um": PITCH, "share": SHARE,
           "rearrangements": {"as_drawn": "the scene's noise", "rotated_half_turn_in_plane": "noise[:, ::-1, ::-1]", "transposed_in_plane": "the two in-plane axes exchanged", "reversed_in_depth": "noise[::-1]", "sign_changed": "minus the noise"},
           "claims": claims, "all_claims_hold": all(c["holds"] for c in claims), "expectations_written_before_the_first_run_of_this_file": expectations, "summary": summary,
           "arm_on_the_scene_as_built_share_0.50_B_to_A": {"signed_of_8_by_rearrangement": arm_counts, "rows": arm_block}, "scenes": scenes}
    (HERE / f"{STEM}.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")

    for c in claims:
        print(("ok   " if c["holds"] else "FAIL ") + c["claim"][:200], "|", json.dumps(c["evidence"], default=S._default)[:300])
    for arr in REARRANGED:
        for parts in SCENE_PARTS:
            s = summary[arr][parts]
            print(f"   {arr:28s} {parts:12s} median g/s {s['median_relative_slope']} | g/s {s['relative_slopes']} | d_along {s['intercepts_along_shift_um']}")
    for arr, by in arm_block.items():
        print(f"   arm {arr:28s} {arm_counts[arr]}")
        for k, r in by.items():
            print(f"      {k:22s} ref {r['exp1010_psdfb_verdict']} x11g {r['x11g_verdict']} x13c {r['x13c_verdict']} | ratios {r['drop1_lagc_ratio']} / {r['drop2_lagc_ratio']} | lag {r['lagc_norm_um']} um | line d {r['pl_d_norm_vx']} vx g {r['pl_g_norm_um_per_vx']} | {r['evaluation_raised'] or ''}")
    for e in expectations:
        print(f"expectation {e['id']} (p {e['probability']}): {e['outcome']} | {json.dumps(e['evidence'], default=S._default)[:300]}")
    print("written", f"{STEM}.json", "| sha256", S.file_sha(HERE / f"{STEM}.json"), "| seconds", round(time.perf_counter() - t_start, 1))
    return 0 if all(c["holds"] for c in claims) else 1


if __name__ == "__main__":
    raise SystemExit(main())
