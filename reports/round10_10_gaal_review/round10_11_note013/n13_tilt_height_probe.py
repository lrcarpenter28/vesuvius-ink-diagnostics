"""Note 013, builder audit: where the 0.36 um offset of the tilted cells comes from (`0.00 CU`).

NO NEW ENTROPY.  Replays of the audit worlds drawn by part C (audit root 1069600, namespace 10696122).  No decision
rule is evaluated.  Written after the follow-up (`n13_builder_audit_followup.json`) was read.

The follow-up found that on a disk of 16 times the pixels the registered displacement of cells 16 and 19 still reads
0.36 um less along the shift than the builder's truth (18 um plus 2.5 voxels x slope), in 93 per cent of the rows.

THE EXPLANATION TESTED HERE.  The builder blends the two sheets across the mid-plane with a logistic of width a
quarter voxel, and the charts lie 1.25 voxels from it.  A chart read by interpolation between the two voxel planes
that enclose it then holds about 3 per cent of the other sheet, the cross-correlation of the two charts gains a term
at zero displacement of about 6 per cent of the main one, and the peak is drawn towards zero by a fraction of a um.

THE TEST.  Read both charts one voxel farther from the mid-plane, through the same volume and on the same lattice
(2.25 voxels: the share of the other sheet falls below one part in a thousand), and register on the same large disk
against the builder's rule for that height (18 um plus 4.5 voxels x slope).

EXPECTED IF THE EXPLANATION IS RIGHT, written before the run: at 2.25 voxels the mean difference along the shift is
within 0.10 um of zero (against -0.36 um at 1.25 voxels, which this script measures again), and the charts this
script reads at 1.25 voxels equal the builder's own to 1e-9 (so that the reading at 2.25 voxels is the same reading).
THE OPPOSITE: the offset stays, in which case the shift written into the volume is not the one the builder labels.

    python -B -W error::RuntimeWarning n13_tilt_height_probe.py --workers 7
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STEM = "n13_tilt_height_probe"
F3, F4 = "F3_voronoi_cellular", "F4_bandpass_warped"
BIG_RADIUS_UM = 380.0
EXTRA_VX = 1.0
EXPECT = {"mean_difference_along_the_shift_at_2p25_voxels_within_um": 0.10, "charts_read_here_equal_the_builders_within": 1e-9}


def _with(obj: Any, **kw: Any) -> Any:
    try:
        return dataclasses.replace(obj, **kw)
    except (TypeError, ValueError):
        c = copy.copy(obj)
        for k, v in kw.items():
            object.__setattr__(c, k, v)
        return c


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
    mid = float(v2b.MID_PLANE_V2)
    p = float(pitch)
    rows: list[dict[str, Any]] = []

    def read(vol: np.ndarray, pos: np.ndarray, dz_vx: float) -> np.ndarray:
        return ndi.map_coordinates(vol, [pos[..., 2] / p + dz_vx, pos[..., 1] / p, pos[..., 0] / p], order=1, mode="nearest")

    for cell in (16, 19):
        BA.assert_allowed(BA.ROOT_AUDIT, BA.NS_AUDIT, int(parent), family, cell, p, freeze_digest=dig)
        obs = v2b.materialize_v2_cell_observations(prow, family, cell, p, root_ns=BA.ROOT_AUDIT, experiment_ns=BA.NS_AUDIT)
        for j, o in enumerate(obs):
            if not o.is_true_proposal:
                continue
            src, dst = o.surface_src_d0, o.surface_dst_d0
            vol = np.asarray(o.vol_sampler["vol_a"], dtype=np.float64)
            ps, pd = np.asarray(src.positions_um, dtype=np.float64), np.asarray(dst.positions_um, dtype=np.float64)
            vs, vd = np.asarray(src.valid_mask, dtype=bool), np.asarray(dst.valid_mask, dtype=bool)
            own_s, own_d = read(vol, ps, 0.0), read(vol, pd, 0.0)
            same = max(float(np.max(np.abs(own_s[vs] - np.asarray(src.intensities, dtype=np.float64)[vs]))), float(np.max(np.abs(own_d[vd] - np.asarray(dst.intensities, dtype=np.float64)[vd]))))
            hs = float(np.median((ps[..., 2][vs] - mid * p) / p))
            hd = float(np.median((pd[..., 2][vd] - mid * p) / p))
            sgn_s, sgn_d = (-1.0 if hs < 0 else 1.0), (-1.0 if hd < 0 else 1.0)
            tr = np.asarray(o.proposal.trans_um, dtype=np.float64)
            s = float(o.slope_um_per_vx)
            t = tr / 18.0 if o.tilt_direction == "along" else np.array([tr[1], -tr[0]]) / 18.0
            big_mask = np.asarray(cv._make_target_mask(src.uv_coords_um, "disk", BIG_RADIUS_UM), dtype=bool)
            row = {"parent_idx": int(parent), "family": family, "cell": cell, "pitch_um": p, "direction": o.direction, "subcase_label": o.subcase_label, "obs_index_in_slot": j, "noise_model": o.noise_model,
                   "slope_um_per_vx": s, "tilt_direction": o.tilt_direction, "source_height_vx": round(hs, 4), "destination_height_vx": round(hd, 4), "largest_difference_of_the_charts_read_here_to_the_builders": same}
            for name, extra in (("at_1p25", 0.0), ("at_2p25", EXTRA_VX)):
                gap = abs(hd - hs) + 2.0 * extra
                truth = tr + gap * s * t
                if extra == 0.0:
                    o2 = dataclasses.replace(o, target_mask=big_mask)
                else:
                    far_s, far_d = read(vol, ps, sgn_s * extra), read(vol, pd, sgn_d * extra)
                    o2 = dataclasses.replace(o, target_mask=big_mask, surface_src_d0=_with(src, intensities=far_s), surface_dst_d0=_with(dst, intensities=far_d))
                r = BA.register(o2, with_rotation=False)
                dv = tr + np.array([r["reg_dx_um"], r["reg_dy_um"]]) - truth
                row[f"{name}_gap_vx"] = round(gap, 4)
                row[f"{name}_difference_um"] = round(float(np.linalg.norm(dv)), 4)
                row[f"{name}_difference_along_shift_um"] = round(float(dv @ (tr / 18.0)), 4)
                row[f"{name}_difference_along_tilt_um"] = round(float(dv @ t), 4)
                row[f"{name}_peak_corr"] = r["reg_corr_peak"]
                row[f"{name}_pixels"] = r["reg_n_points"]
            rows.append(row)
    return {"rows": rows}


def key_of(task: tuple) -> str:
    return f"tilt_p{int(task[0]):02d}_{task[1][:2]}_{str(task[2]).replace('.', 'p')}"


def stats(v: list[float]) -> dict[str, Any]:
    a = np.asarray(v, dtype=np.float64)
    return {"rows": int(a.size), "mean": round(float(a.mean()), 3), "sd": round(float(a.std()), 3), "min": round(float(a.min()), 3), "max": round(float(a.max()), 3), "share_negative": round(float((a < 0).mean()), 3)}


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
    rows = [r for k in sorted(results) for r in results[k]["rows"]]
    same = max(r["largest_difference_of_the_charts_read_here_to_the_builders"] for r in rows)
    tab: dict[str, Any] = {"rows": len(rows), "heights_vx": {"source": sorted({r["source_height_vx"] for r in rows}), "destination": sorted({r["destination_height_vx"] for r in rows})},
                           "largest_difference_of_the_charts_read_here_to_the_builders": same}
    for name in ("at_1p25", "at_2p25"):
        tab[name] = {"gap_vx": sorted({r[f"{name}_gap_vx"] for r in rows}), "difference_um": stats([r[f"{name}_difference_um"] for r in rows]), "along_the_shift_um": stats([r[f"{name}_difference_along_shift_um"] for r in rows]),
                     "along_the_shift_by_family_um": {fam[:2]: stats([r[f"{name}_difference_along_shift_um"] for r in rows if r["family"] == fam]) for fam in (F3, F4)},
                     "along_the_shift_by_pitch_um": {str(p): stats([r[f"{name}_difference_along_shift_um"] for r in rows if abs(r["pitch_um"] - p) < 1e-9]) for p in (8.640, 9.362)},
                     "along_the_tilt_by_slope_um": {f"s{s:g}": stats([r[f"{name}_difference_along_tilt_um"] for r in rows if r["slope_um_per_vx"] == s]) for s in sorted({r["slope_um_per_vx"] for r in rows})},
                     "peak_corr_median": round(float(np.median([r[f"{name}_peak_corr"] for r in rows])), 4), "rows_over_0p5_um": int(sum(1 for r in rows if r[f"{name}_difference_um"] > 0.5)),
                     "rows_over_1p5_um": int(sum(1 for r in rows if r[f"{name}_difference_um"] > 1.5))}
    far = tab["at_2p25"]["along_the_shift_um"]["mean"]
    near = tab["at_1p25"]["along_the_shift_um"]["mean"]
    claims = [
        {"claim": f"the charts this script reads through the volume at the builder's heights equal the builder's own within {EXPECT['charts_read_here_equal_the_builders_within']}", "ok": bool(same <= EXPECT["charts_read_here_equal_the_builders_within"]), "largest_difference": same},
        {"claim": f"read 2.25 voxels from the mid-plane, the mean difference along the shift between the registered displacement and the builder's rule is within {EXPECT['mean_difference_along_the_shift_at_2p25_voxels_within_um']} um of zero",
         "ok": bool(abs(far) <= EXPECT["mean_difference_along_the_shift_at_2p25_voxels_within_um"]), "mean_at_2p25_voxels_um": far, "mean_at_1p25_voxels_um": near},
    ]
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    doc = {"what": "Note 013, builder audit: the tilted cells read one voxel farther from the mid-plane. Replays of the audit worlds; written after the follow-up was read; the expectation was written into the script before it ran.",
           "written_utc": BA.utc(), "repository_head": head, "runtime": rt, "script_sha256": BA.file_sha(HERE / f"{STEM}.py"), "audit_script_sha256": BA.file_sha(HERE / "n13_builder_audit.py"),
           "followup_sha256": BA.file_sha(HERE / "n13_builder_audit_followup.json"), "worlds": {"root": BA.ROOT_AUDIT, "namespace": BA.NS_AUDIT, "parents": list(BA.AUDIT_PARENTS), "families": [F3, F4], "cells": [16, 19], "rows": "true proposals"},
           "settings": {"large_disk_radius_um": BIG_RADIUS_UM, "extra_distance_from_the_mid_plane_vx": EXTRA_VX, "reading": "linear interpolation through the sampler's volume at the surfaces' own positions", "registration": BA.REG},
           "expected_before_the_run": EXPECT, "ledger": ledger, "seconds": round(time.perf_counter() - t0, 1), "claims": claims, "all_claims_hold": bool(all(c["ok"] for c in claims)), "tabulations": tab}
    (HERE / f"{STEM}.json").write_text(json.dumps(doc, indent=1, default=BA._default) + "\n", encoding="utf-8")
    BA.write_rows(rows, HERE / f"{STEM}_rows.csv")
    P.remove_parts(parts)
    for c in claims:
        print(("ok   " if c["ok"] else "MISS ") + c["claim"][:230])
        print("     ", json.dumps({k: v for k, v in c.items() if k not in ("claim", "ok")})[:600])
    for name in ("at_1p25", "at_2p25"):
        print(name, json.dumps({k: tab[name][k] for k in ("gap_vx", "difference_um", "along_the_shift_um", "along_the_tilt_by_slope_um", "rows_over_0p5_um", "rows_over_1p5_um", "peak_corr_median")}))
    print("sha256", BA.file_sha(HERE / f"{STEM}.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
