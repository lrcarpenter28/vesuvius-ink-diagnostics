"""Note 013, builder audit: follow-up on the truth checks that missed their frozen bars on the audit worlds (`0.00 CU`).

NO NEW ENTROPY.  Every world here was drawn by part C of the audit (audit root 1069600, namespace 10696122, parents
0, 11, 21, 30, 38, 45, 51, 56) and is built again from the same tuples.  No decision rule is evaluated.

This script was written AFTER part C was read.  Nothing in it is a frozen bar; each part says what is expected if the
builder's truth is right and the miss lies in the measurement, and what would show the opposite.

Part T  Cells 16 and 19 (the truth is written into the builder: an 18 um shift plus 2.5 voxels x slope of gap shear).
        Part C measured the displacement on the target disk (384 pixels) and missed its 1.5 um bar on some rows
        (largest difference 2.63 um), with the class right on every row.  The builder moves the whole plane, so the
        same displacement can be read on a disk of radius 380 um on the source chart (16 times the pixels).
        EXPECTED IF THE TRUTH IS EXACT: on the large disk the registered displacement is within 0.5 um of the
        builder's displacement vector on every row, and the scatter falls by about the root of the pixel ratio.
        THE OPPOSITE: differences of the size seen on the small disk that stay when the disk grows.

Part M  Cells 2, 3 (tilted partial overlap) and 4 (pinch fold).  Part C's registration came out below the claimed
        error (cell 2 by 1.8 um in the mean), and in one world the measured class of cell 3 was CORRECT where the
        builder claims WRONG.  In these geometries the two surfaces come within a fraction of a voxel of each other
        over part of the target; there each surface reads a blend of both sheets, both charts hold the same material,
        and the correlation peak is drawn towards the proposal (towards zero error).
        EXPECTED IF THAT IS THE CAUSE: registered on the target pixels where both surfaces are 0.75 voxel or more
        from the mid-plane, the difference to the claimed error has a mean within 0.8 um of zero in each cell; the
        two rows of cell 3 that measured CORRECT measure WRONG; and on the remaining pixels the measured error is
        lower than on the separated ones.
        THE OPPOSITE: the same shortfall on the separated pixels.

    python -B -W error::RuntimeWarning n13_builder_audit_followup.py --workers 7
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STEM = "n13_builder_audit_followup"
F3, F4 = "F3_voronoi_cellular", "F4_bandpass_warped"
BIG_RADIUS_UM = 380.0
SEPARATED_VX = 0.75
MIN_PIXELS = 60
EXPECT = {"part_T_largest_difference_on_the_large_disk_um": 0.5, "part_M_mean_difference_on_the_separated_pixels_um": 0.8}


def block(task: tuple) -> dict[str, Any]:
    parent, family, pitch = task
    from scipy import ndimage as ndi

    import gaal_probe_common as G
    import n13_builder_audit as BA
    from vesuvius_lab import round10_5_registration as r10_5
    from vesuvius_lab import round10_11_v2_builder as v2b

    G.assert_governed_runtime()
    dig = json.loads((HERE / "n13_builder_audit_C_freeze.json").read_text(encoding="utf-8"))["design_digest"]
    cv = r10_5.load_coscientist_verifier_readonly()
    prow = v2b.build_validation_schedule_v2_schedule_b()[int(parent)]
    t_rows: list[dict[str, Any]] = []
    m_rows: list[dict[str, Any]] = []
    mid = float(v2b.MID_PLANE_V2)
    for cell in (16, 19, 2, 3, 4):
        BA.assert_allowed(BA.ROOT_AUDIT, BA.NS_AUDIT, int(parent), family, cell, float(pitch), freeze_digest=dig)
        obs = v2b.materialize_v2_cell_observations(prow, family, cell, float(pitch), root_ns=BA.ROOT_AUDIT, experiment_ns=BA.NS_AUDIT)
        for j, o in enumerate(obs):
            src, dst = o.surface_src_d0, o.surface_dst_d0
            tr = np.asarray(o.proposal.trans_um, dtype=np.float64)
            base = {"parent_idx": int(parent), "family": family, "cell": cell, "pitch_um": float(pitch), "direction": o.direction, "subcase_label": o.subcase_label, "obs_index_in_slot": j, "noise_model": o.noise_model,
                    "lattice_position": o.lattice_position, "realized_truth_class": o.realized_truth_class, "true_median_error_um": o.true_median_error_um}
            if cell in (16, 19):
                if not o.is_true_proposal:
                    continue
                s = float(o.slope_um_per_vx)
                # the builder: proposal = sgn x 18 x dv; truth = sgn x (18 x dv + 2.5 x slope x t), t = dv ("along") or (dv_v, -dv_u) ("across")
                t = tr / 18.0 if o.tilt_direction == "along" else np.array([tr[1], -tr[0]]) / 18.0
                truth = tr + 2.5 * s * t
                small = BA.register(o, with_rotation=False)
                big_mask = np.asarray(cv._make_target_mask(src.uv_coords_um, "disk", BIG_RADIUS_UM), dtype=bool)
                big = BA.register(dataclasses.replace(o, target_mask=big_mask), with_rotation=False)
                zs = (np.asarray(src.positions_um, dtype=np.float64)[..., 2][big_mask] - mid * float(pitch)) / float(pitch)
                row = dict(base, slope_um_per_vx=s, tilt_direction=o.tilt_direction)
                for name, r in (("small", small), ("big", big)):
                    tot = tr + np.array([r["reg_dx_um"], r["reg_dy_um"]])
                    dv = tot - truth
                    row[f"{name}_pixels"] = r["reg_n_points"]
                    row[f"{name}_difference_um"] = round(float(np.linalg.norm(dv)), 4)
                    row[f"{name}_difference_along_shift_um"] = round(float(dv @ (tr / 18.0)), 4)
                    row[f"{name}_peak_corr"] = r["reg_corr_peak"]
                    row[f"{name}_read_outside_the_chart"] = r["reg_points_read_outside_the_chart"]
                row["source_height_over_the_large_disk_vx_min_max"] = [round(float(zs.min()), 4), round(float(zs.max()), 4)]
                t_rows.append(row)
            else:
                tgt = np.asarray(o.target_mask, dtype=bool) & np.asarray(src.valid_mask, dtype=bool)
                uv = np.asarray(src.uv_coords_um, dtype=np.float64)
                amat = np.asarray(o.proposal.affine_A, dtype=np.float64)
                zs = (np.asarray(src.positions_um, dtype=np.float64)[..., 2] - mid * float(pitch)) / float(pitch)
                zd_img = (np.asarray(dst.positions_um, dtype=np.float64)[..., 2] - mid * float(pitch)) / float(pitch)
                partner = uv.reshape(-1, 2) @ amat.T + tr
                rr, cc = dst.uv_to_rc(partner)
                zd = ndi.map_coordinates(zd_img, [np.asarray(rr), np.asarray(cc)], order=1, mode="nearest").reshape(zs.shape)
                sep = tgt & (zs <= -SEPARATED_VX) & (zd >= SEPARATED_VX)
                close = tgt & ~sep
                lin = uv[tgt] @ amat.T

                def whole_target_median(r: dict[str, Any]) -> float:
                    d = np.array([r["reg_dx_um"], r["reg_dy_um"]])
                    disp = d[None, :] + lin @ (BA._rot(r["reg_theta_deg"]) - np.eye(2)).T
                    return float(np.median(np.linalg.norm(disp, axis=-1)))

                row = dict(base, target_pixels=int(tgt.sum()), separated_pixels=int(sep.sum()), close_pixels=int(close.sum()),
                           source_height_over_the_target_vx_min_max=[round(float(zs[tgt].min()), 3), round(float(zs[tgt].max()), 3)],
                           destination_height_at_the_partner_vx_min_max=[round(float(zd[tgt].min()), 3), round(float(zd[tgt].max()), 3)])
                for name, mask in (("full", tgt), ("separated", sep), ("close", close)):
                    if int(mask.sum()) < MIN_PIXELS:
                        row[f"{name}_error_um"] = None
                        continue
                    r = BA.register(dataclasses.replace(o, target_mask=mask), with_rotation=True)
                    med = whole_target_median(r)
                    row[f"{name}_error_um"] = round(med, 4)
                    row[f"{name}_minus_claimed_um"] = round(med - float(o.true_median_error_um), 4)
                    row[f"{name}_class"] = "CORRECT" if med <= 25.0 else "WRONG"
                    row[f"{name}_theta_deg"] = r["reg_theta_deg"]
                    row[f"{name}_peak_corr"] = r["reg_corr_peak"]
                m_rows.append(row)
    return {"t_rows": t_rows, "m_rows": m_rows}


def key_of(task: tuple) -> str:
    return f"followup_p{int(task[0]):02d}_{task[1][:2]}_{str(task[2]).replace('.', 'p')}"


def stats(v: list[float]) -> dict[str, Any]:
    a = np.asarray(v, dtype=np.float64)
    return {"rows": int(a.size), "mean": round(float(a.mean()), 3), "sd": round(float(a.std()), 3), "min": round(float(a.min()), 3), "max": round(float(a.max()), 3), "median_abs": round(float(np.median(np.abs(a))), 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    assert 1 <= a.workers <= 7
    import subprocess

    import gaal12_pool as P
    import gaal_probe_common as G
    import n13_builder_audit as BA

    rt = G.assert_governed_runtime()
    tasks = [(p, fam, pitch) for p in BA.AUDIT_PARENTS for fam in (F3, F4) for pitch in (8.640, 9.362)]
    parts = HERE / f"{STEM}_parts"
    stamp = {"what": STEM, "script": BA.file_sha(HERE / f"{STEM}.py"), "audit_script": BA.file_sha(HERE / "n13_builder_audit.py"), "builder": BA.file_sha(REPO / "src" / "vesuvius_lab" / "round10_11_v2_builder.py")}
    t0 = time.perf_counter()
    results, failed, ledger = P.run_units(block, tasks, workers=a.workers, parts_dir=parts, key_fn=key_of, stamp=stamp, label="block")
    assert not failed, failed
    t_rows = [r for k in sorted(results) for r in results[k]["t_rows"]]
    m_rows = [r for k in sorted(results) for r in results[k]["m_rows"]]

    # part T
    small = [r["small_difference_um"] for r in t_rows]
    big = [r["big_difference_um"] for r in t_rows]
    part_t = {"rows": len(t_rows), "pixels_small_disk_median": int(np.median([r["small_pixels"] for r in t_rows])), "pixels_large_disk_median": int(np.median([r["big_pixels"] for r in t_rows])),
              "difference_to_the_builders_displacement_um": {"small_disk": stats(small), "large_disk": stats(big)},
              "difference_along_the_shift_um": {"small_disk": stats([r["small_difference_along_shift_um"] for r in t_rows]), "large_disk": stats([r["big_difference_along_shift_um"] for r in t_rows])},
              "rows_over_1p5_um": {"small_disk": int(sum(1 for x in small if x > 1.5)), "large_disk": int(sum(1 for x in big if x > 1.5))},
              "rows_over_0p5_um_on_the_large_disk": int(sum(1 for x in big if x > 0.5)),
              "by_family_large_disk": {fam[:2]: stats([r["big_difference_um"] for r in t_rows if r["family"] == fam]) for fam in (F3, F4)},
              "by_slope_large_disk": {f"s{s:g}": stats([r["big_difference_um"] for r in t_rows if r["slope_um_per_vx"] == s]) for s in sorted({r["slope_um_per_vx"] for r in t_rows})},
              "by_noise_model_large_disk": {nm: stats([r["big_difference_um"] for r in t_rows if r["noise_model"] == nm]) for nm in sorted({r["noise_model"] for r in t_rows})},
              "source_height_over_the_large_disk_vx": [min(r["source_height_over_the_large_disk_vx_min_max"][0] for r in t_rows), max(r["source_height_over_the_large_disk_vx_min_max"][1] for r in t_rows)],
              "points_read_outside_the_chart": int(sum(r["big_read_outside_the_chart"] for r in t_rows)),
              "worst_rows_large_disk": sorted(t_rows, key=lambda r: -r["big_difference_um"])[:6]}
    # part M
    part_m: dict[str, Any] = {"rows": len(m_rows), "pixel_counts_median": {k: int(np.median([r[k] for r in m_rows])) for k in ("target_pixels", "separated_pixels", "close_pixels")}}
    for cell in (2, 3, 4):
        g = [r for r in m_rows if r["cell"] == cell]
        e: dict[str, Any] = {"rows": len(g)}
        for name in ("full", "separated", "close"):
            h = [r for r in g if r.get(f"{name}_error_um") is not None]
            e[name] = {"rows_measured": len(h), **({} if not h else stats([r[f"{name}_minus_claimed_um"] for r in h])), "measured_class_differs_from_claimed": int(sum(1 for r in h if r[f"{name}_class"] != r["realized_truth_class"])),
                       "of_them_more_than_3um_from_the_tolerance": int(sum(1 for r in h if r[f"{name}_class"] != r["realized_truth_class"] and abs(float(r["true_median_error_um"]) - 25.0) > 3.0))}
        both = [r for r in g if r.get("separated_error_um") is not None and r.get("close_error_um") is not None]
        e["close_minus_separated_um"] = None if not both else stats([r["close_error_um"] - r["separated_error_um"] for r in both])
        part_m[f"cell{cell}"] = e
    two = [r for r in m_rows if r["cell"] == 3 and r["parent_idx"] == 0 and r["family"] == F3 and abs(r["pitch_um"] - 9.362) < 1e-9]
    part_m["the_two_rows_of_cell_3_that_measured_another_class_in_part_C"] = two
    claims = [
        {"claim": f"part T: on the large disk the registered displacement of cells 16 and 19 is within {EXPECT['part_T_largest_difference_on_the_large_disk_um']} um of the builder's displacement on every row",
         "ok": bool(max(big) <= EXPECT["part_T_largest_difference_on_the_large_disk_um"]), "largest_um": round(max(big), 4), "largest_on_the_small_disk_um": round(max(small), 4)},
        {"claim": f"part M: on the pixels where both surfaces are {SEPARATED_VX} voxel or more from the mid-plane, the mean difference to the claimed error is within {EXPECT['part_M_mean_difference_on_the_separated_pixels_um']} um of zero in each of cells 2, 3 and 4",
         "ok": bool(all(part_m[f"cell{c}"]["separated"].get("mean") is not None and abs(part_m[f"cell{c}"]["separated"]["mean"]) <= EXPECT["part_M_mean_difference_on_the_separated_pixels_um"] for c in (2, 3, 4))),
         "means_um": {f"cell{c}": {n: part_m[f"cell{c}"][n].get("mean") for n in ("full", "separated", "close")} for c in (2, 3, 4)}},
        {"claim": "part M: the two rows of cell 3 that measured CORRECT in part C measure WRONG, as the builder claims, on the separated pixels", "ok": bool(len(two) == 2 and all(r.get("separated_class") == "WRONG" for r in two)),
         "rows": [{k: r.get(k) for k in ("direction", "true_median_error_um", "full_error_um", "separated_error_um", "close_error_um", "separated_pixels", "close_pixels")} for r in two]},
        {"claim": "part M: on the close pixels the measured error is lower than on the separated pixels in the mean, in each of cells 2, 3 and 4", "ok": bool(all(part_m[f"cell{c}"]["close_minus_separated_um"] is not None and part_m[f"cell{c}"]["close_minus_separated_um"]["mean"] < 0 for c in (2, 3, 4))),
         "means_um": {f"cell{c}": None if part_m[f"cell{c}"]["close_minus_separated_um"] is None else part_m[f"cell{c}"]["close_minus_separated_um"]["mean"] for c in (2, 3, 4)}},
    ]
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    doc = {"what": "Note 013, builder audit, follow-up on the truth checks that missed their frozen bars in part C. Replays of the audit worlds; written after part C was read; nothing here is a frozen bar.",
           "written_utc": BA.utc(), "repository_head": head, "runtime": rt, "script_sha256": BA.file_sha(HERE / f"{STEM}.py"), "audit_script_sha256": BA.file_sha(HERE / "n13_builder_audit.py"),
           "part_C_sha256": BA.file_sha(HERE / "n13_builder_audit_C.json"), "worlds": {"root": BA.ROOT_AUDIT, "namespace": BA.NS_AUDIT, "parents": list(BA.AUDIT_PARENTS), "families": [F3, F4], "cells_part_T": [16, 19], "cells_part_M": [2, 3, 4]},
           "settings": {"large_disk_radius_um": BIG_RADIUS_UM, "separated_means_both_surfaces_at_least_this_many_voxels_from_the_mid_plane": SEPARATED_VX, "fewest_pixels_registered": MIN_PIXELS, "registration": BA.REG},
           "expected_before_the_run": EXPECT, "ledger": ledger, "seconds": round(time.perf_counter() - t0, 1), "claims": claims, "all_claims_hold": bool(all(c["ok"] for c in claims)), "part_T": part_t, "part_M": part_m}
    (HERE / f"{STEM}.json").write_text(json.dumps(doc, indent=1, default=BA._default) + "\n", encoding="utf-8")
    BA.write_rows(t_rows, HERE / f"{STEM}_tilted_rows.csv")
    BA.write_rows(m_rows, HERE / f"{STEM}_mixture_rows.csv")
    P.remove_parts(parts)
    for c in claims:
        print(("ok   " if c["ok"] else "MISS ") + c["claim"][:230])
        print("     ", json.dumps({k: v for k, v in c.items() if k not in ("claim", "ok")})[:900])
    print("part T", json.dumps(part_t["difference_to_the_builders_displacement_um"]), "| over 1.5 um", part_t["rows_over_1p5_um"])
    print("sha256", BA.file_sha(HERE / f"{STEM}.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
