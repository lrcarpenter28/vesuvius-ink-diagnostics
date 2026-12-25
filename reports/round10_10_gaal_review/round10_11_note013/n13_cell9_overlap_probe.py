"""Note 013, builder audit: what the fit/target overlap of cell 9 is, and whether it moves a verdict (`0.00 CU`).

NO NEW ENTROPY.  The world is the one Weaver's tests replay on every run (rehearsal root 1069700, namespace 10697099,
parent 0, pitch 8.640, band-pass family).  Only cells 8 and 9 of it are built here.

Cell 9 takes the ring-fitted proposal of a static-common scene and displaces it by 12.5, 18 and 34 um.  The builder
asserts that the voxels a proposal was fitted on are disjoint from the buffered target masks for the ring fit itself;
for the displaced proposals it traces new masks and asserts nothing.  The builder audit found the two sets overlapping
on every displaced proposal of the seen world.  This script

  1. says where the overlap lies (how many pixels of each buffered mask, how far from the target);
  2. evaluates the committed candidate arm on the six observations of cell 9 twice: with the masks as the builder
     hands them over, and with the pixels whose footprint touches a fit voxel taken out of both masks (the builder's
     own last-resort repair in `_fit_ring_proposal_exact_pitch`), and compares every cell of the two rows;
  3. does the same on cell 8 (the undisplaced ring fit, where the overlap is zero) as a control: there the two mask
     sets are the same and the two rows must be identical.

    python -B -W error::RuntimeWarning n13_cell9_overlap_probe.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
for _p in (REPO / "src", REVIEW):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ROOT, NS, PARENT, PITCH, FAMILY = 1069700, 10697099, 0, 8.640, "F4_bandpass_warped"
STEM = "n13_cell9_overlap_probe"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def touched(surface: Any, fit: np.ndarray) -> np.ndarray:
    """Pixels of a chart whose trilinear footprint holds a fit voxel with positive weight (the builder's own test)."""
    fp = surface.footprint
    return np.any(np.isin(fp.voxel_ids, fit) & (fp.voxel_ids >= 0) & (fp.weights > 0), axis=-1)


def main() -> int:
    import gaal_probe_common as G
    from vesuvius_lab import round10_10_registration as r10_10
    from vesuvius_lab import round10_11_candidate_arm as CA
    from vesuvius_lab import round10_11_v2_builder as v2b
    from vesuvius_lab import round10_registration_accel as accel

    rt = G.assert_governed_runtime()
    prow = v2b.build_validation_schedule_v2_schedule_b()[PARENT]
    out_rows = []
    t0 = time.perf_counter()
    for cell in (8, 9):
        obs = v2b.materialize_v2_cell_observations(prow, FAMILY, cell, PITCH, root_ns=ROOT, experiment_ns=NS)  # built outside the accelerator block
        for o in obs:
            src, dst = o.surface_src_d0, o.surface_dst_d0
            fit = np.asarray(o.proposal.v_fit_ids, dtype=np.int64)
            ma, mb = np.asarray(o.buffered_src_mask, dtype=bool), np.asarray(o.buffered_dst_mask, dtype=bool)
            ts, td = touched(src, fit), touched(dst, fit)
            ma2, mb2 = ma & ~ts, mb & ~td
            v1 = np.union1d(src.footprint.voxels_for_mask(ma), dst.footprint.voxels_for_mask(mb))
            v2 = np.union1d(src.footprint.voxels_for_mask(ma2), dst.footprint.voxels_for_mask(mb2))
            uvs, uvd = np.asarray(src.uv_coords_um, dtype=np.float64), np.asarray(dst.uv_coords_um, dtype=np.float64)
            centre_d = np.asarray(o.proposal.predict_partner_uv(np.zeros((1, 2))), dtype=np.float64)[0]
            rs = np.hypot(uvs[..., 0], uvs[..., 1])
            rd = np.hypot(uvd[..., 0] - centre_d[0], uvd[..., 1] - centre_d[1])
            geo = {
                "fit_voxels": int(fit.size), "voxels_under_the_masks": int(v1.size), "voxels_in_both": int(np.intersect1d(fit, v1).size), "voxels_in_both_after_trimming": int(np.intersect1d(fit, v2).size),
                "src_mask_px": int(ma.sum()), "src_px_touching_a_fit_voxel": int((ma & ts).sum()), "dst_mask_px": int(mb.sum()), "dst_px_touching_a_fit_voxel": int((mb & td).sum()),
                "src_mask_radius_um_max": round(float(rs[ma].max()), 2), "dst_mask_radius_um_max_from_the_proposed_centre": round(float(rd[mb].max()), 2),
                "nearest_touching_px_to_the_target_centre_um_src": None if not (ma & ts).any() else round(float(rs[ma & ts].min()), 2),
                "nearest_touching_px_to_the_proposed_centre_um_dst": None if not (mb & td).any() else round(float(rd[mb & td].min()), 2),
                "nearest_fit_px_to_the_chart_centre_um_src": None if not ts.any() else round(float(rs[ts].min()), 2), "nearest_fit_px_to_the_chart_centre_um_dst": None if not td.any() else round(float(np.hypot(uvd[..., 0], uvd[..., 1])[td].min()), 2),
                "proposal_translation_norm_um": round(float(np.linalg.norm(np.asarray(o.proposal.trans_um, dtype=np.float64))), 4),
            }
            res = {}
            with accel.enable_round10_fast_hotpaths(backend="auto") as resolved:
                for name, (xa, xb) in (("masks_as_built", (ma, mb)), ("masks_trimmed", (ma2, mb2))):
                    t1 = time.perf_counter()
                    r = CA.evaluate_round10_11_candidate_x13c(o.vol_sampler, src, dst, o.target_mask, o.proposal, surrogate_seed=o.surrogate_seed, src_buffered_mask=xa, dst_buffered_mask=xb,
                                                              n_null=int(r10_10.FROZEN_N_NULL_10_10), noise_mode="NX", stencil_policy="x11g_decided")
                    r["_seconds"] = round(time.perf_counter() - t1, 3)
                    res[name] = r
            a, b = res["masks_as_built"], res["masks_trimmed"]
            keys = sorted(k for k in a if not k.startswith("_"))
            diff = {k: [a[k], b[k]] for k in keys if not (a[k] == b[k] or (a[k] != a[k] and b[k] != b[k]))}
            verdict_cols = [k for k in keys if k.endswith("_verdict") or k.endswith("_reason")]
            out_rows.append({"cell": cell, "direction": o.direction, "subcase_label": o.subcase_label, "truth_class": o.realized_truth_class, "resolved_backend": str(resolved), **geo,
                             "verdicts_as_built": {k: a[k] for k in verdict_cols}, "verdict_or_reason_cells_that_differ": [k for k in diff if k in verdict_cols], "cells_compared": len(keys), "cells_that_differ": len(diff),
                             "cells_that_differ_what": {k: v for k, v in list(diff.items())[:40]}, "seconds": [a["_seconds"], b["_seconds"]]})
            print(cell, o.direction, o.subcase_label, "overlap", geo["voxels_in_both"], "->", geo["voxels_in_both_after_trimming"], "| px src/dst", geo["src_px_touching_a_fit_voxel"], geo["dst_px_touching_a_fit_voxel"],
                  "| x13c", a["x13c_verdict"], a["x13c_reason"][:44], "| cells differing", len(diff), "of", len(keys), flush=True)
    c9 = [r for r in out_rows if r["cell"] == 9]
    c8 = [r for r in out_rows if r["cell"] == 8]
    claims = [
        {"claim": "control, cell 8 (the ring fit itself): no fit voxel lies under the masks, trimming removes nothing, and the two evaluations are identical in every cell", "ok": bool(all(r["voxels_in_both"] == 0 and r["cells_that_differ"] == 0 for r in c8)), "rows": len(c8)},
        {"claim": "cell 9: fit voxels lie under the masks of every displaced proposal (the builder finding), and trimming the touching pixels removes all of them", "ok": bool(all(r["voxels_in_both"] > 0 and r["voxels_in_both_after_trimming"] == 0 for r in c9)), "rows": len(c9),
         "voxels_in_both": [r["voxels_in_both"] for r in c9]},
        {"claim": "cell 9: no verdict and no reason of any layer (exp1010 under NX, x11, x11g, x13c, the one-ratio shadow) differs between the masks as built and the trimmed masks", "ok": bool(all(len(r["verdict_or_reason_cells_that_differ"]) == 0 for r in c9)),
         "rows_with_any_differing_cell": sum(1 for r in c9 if r["cells_that_differ"] > 0)},
    ]
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    doc = {"what": "Note 013: the fit/target overlap of cell 9 on the seen smoke world, and its effect on the committed candidate arm. Replays only.", "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "repository_head": head, "runtime": rt, "world": {"root": ROOT, "namespace": NS, "parent": PARENT, "pitch_um": PITCH, "family": FAMILY, "cells": [8, 9]},
           "builder_sha256": sha((REPO / "src" / "vesuvius_lab" / "round10_11_v2_builder.py").read_bytes()), "script_sha256": sha((HERE / f"{STEM}.py").read_bytes()),
           "seconds_total": round(time.perf_counter() - t0, 1), "claims": claims, "all_claims_hold": bool(all(c["ok"] for c in claims)), "rows": out_rows}
    (HERE / f"{STEM}.json").write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else o.tolist()) + "\n", encoding="utf-8")
    for c in claims:
        print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:200])
    print("sha256", sha((HERE / f"{STEM}.json").read_bytes()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
