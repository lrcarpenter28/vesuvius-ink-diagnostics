"""Round 10.1 Track 2 — Companion Hygiene Operators (Strictly Separated from Track 1 `B2`).

Provides:
  1. Indexed-subset sparse volume stitching preserving original shard indices `v_{orig_idx:03d}_*`.
  2. Modulo-stride XY phase partitioning for `A4` pure shifted-only vs same-phase gap-fill null strata.
  3. Unoptimized reference `joint_exclusivity` loop solely for bit-identical parity/speedup verification.
  4. Same-weight union-footprint (`halo=0` and `halo=35 um`) neighbor-exclusivity sensitivity check.
  5. Fixed score-independent `D` grouping audit helper comparing `frozen_p95` vs `two_sided_joint_exclusive_p95`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from vesuvius_lab import phase3_3d_scout as p3
from vesuvius_lab import turn10a_operators as op10a


def build_phase_partition_origins(
    exact_origins: Sequence[tuple[int, int, int]],
    shift_origins: Sequence[tuple[int, int, int]],
    *,
    stride: int = 192,
) -> dict[str, Any]:
    """Separate shifted origins into genuinely phase-shifted vs same-XY-phase-mod-stride gap-fill."""
    s = int(stride)
    exact_xy_res = {(int(o[1]) % s, int(o[2]) % s) for o in exact_origins}
    exact_tuples = {tuple(int(v) for v in o) for o in exact_origins}
    shifted_idx: list[tuple[int, tuple[int, int, int]]] = []
    gapfill_idx: list[tuple[int, tuple[int, int, int]]] = []
    exact_tuple_matches = 0
    for idx, org in enumerate(shift_origins):
        o = (int(org[0]), int(org[1]), int(org[2]))
        if o in exact_tuples:
            exact_tuple_matches += 1
        if (o[1] % s, o[2] % s) in exact_xy_res:
            gapfill_idx.append((idx, o))
        else:
            shifted_idx.append((idx, o))
    return {
        "stride": s,
        "exact_xy_residues": sorted(exact_xy_res),
        "exact_tuple_matches": exact_tuple_matches,
        "phase_shifted_indexed": shifted_idx,
        "same_phase_gapfill_indexed": gapfill_idx,
    }


def stitch_indexed_subset_sparse_volume(
    indexed_origins: Sequence[tuple[int, tuple[int, int, int]]],
    shard_dir: Path,
    suffix: str,
    *,
    brick_size: int = 128,
    side: int = 256,
    edge_floor: float = 0.05,
    store_dtype: Any = np.float16,
) -> p3.SparseRibbonVolume:
    """Stitch an indexed subset of shard cubes preserving exact `v_{orig_idx:03d}_{suffix}` filenames."""
    vol = p3.SparseRibbonVolume(brick_size=brick_size, edge_floor=edge_floor, store_dtype=store_dtype)
    bs = int(brick_size)
    last_touch: dict[tuple[int, int, int], int] = {}
    for pos_i, (_, (cz, cy, cx)) in enumerate(indexed_origins):
        for bz in range(cz // bs, (cz + side - 1) // bs + 1):
            for by in range(cy // bs, (cy + side - 1) // bs + 1):
                for bx in range(cx // bs, (cx + side - 1) // bs + 1):
                    last_touch[(bz, by, bx)] = pos_i

    for pos_i, (orig_idx, org) in enumerate(indexed_origins):
        p_file = shard_dir / f"v_{int(orig_idx):03d}_{suffix}"
        if not p_file.is_file():
            raise FileNotFoundError(f"Missing shard file for orig_idx={orig_idx}: {p_file}")
        crop = np.load(p_file).astype(np.float32)
        vol.add_crop(org, crop)
        del crop
        cz, cy, cx = org
        for bz in range(cz // bs, (cz + side - 1) // bs + 1):
            for by in range(cy // bs, (cy + side - 1) // bs + 1):
                for bx in range(cx // bs, (cx + side - 1) // bs + 1):
                    bkey = (bz, by, bx)
                    if last_touch.get(bkey) == pos_i and bkey in vol._acc_bricks:
                        acc = vol._acc_bricks.pop(bkey)
                        wt = vol._wt_bricks.pop(bkey)
                        out = np.zeros(acc.shape, dtype=np.float32)
                        covered = wt > 1e-12
                        out[covered] = np.clip(acc[covered] / wt[covered], 0.0, 1.0).astype(np.float32)
                        vol._final_bricks[bkey] = out.astype(vol.store_dtype, copy=False)
                        del acc, wt, covered, out

    for bkey in list(vol._acc_bricks.keys()):
        acc = vol._acc_bricks.pop(bkey)
        wt = vol._wt_bricks.pop(bkey)
        out = np.zeros(acc.shape, dtype=np.float32)
        covered = wt > 1e-12
        out[covered] = np.clip(acc[covered] / wt[covered], 0.0, 1.0).astype(np.float32)
        vol._final_bricks[bkey] = out.astype(vol.store_dtype, copy=False)
    vol._finalized = True
    vol.freeze()
    return vol


def reference_unoptimized_joint_exclusivity(
    surf_self: op10a.TrackSurface,
    comp_mask: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    verified_aligned_neighbors: Mapping[str, op10a.TrackSurface],
    *,
    window_half_vx: float = 2.0,
    required_stack_half_vx: int = op10a.DEFAULT_STACK_HALF_DEPTH_VX,
    min_exclusive_support_frac: float = 0.20,
) -> dict[str, Any]:
    """Pre-optimization nested-loop reference for two-sided verified parity verification."""
    ga = op10a.compute_two_tangent_geometry(surf_self)
    sup_self = surf_self.full_stack_support_2d(required_stack_half_vx) & (~ga["degenerate_normal_mask"])
    eligible = np.asarray(comp_mask, dtype=bool) & sup_self
    n_elig = int(np.sum(eligible))
    if n_elig == 0:
        return {"n_eligible_pixels": 0, "joint_exclusive_pixel_count": 0, "joint_exclusive_p95": None, "joint_exclusive_mean": None, "ownership_eligible": False, "joint_two_side_exclusive_mask": np.zeros_like(eligible, dtype=bool)}

    da_idx = op10a._select_depth_indices(surf_self.depth_offsets_vx, window_half_vx, None, surf_self.pitch_um)
    us, vs = np.where(eligible)
    all_max = np.full(n_elig, np.nan, dtype=np.float64)
    for i, (u, v) in enumerate(zip(us.tolist(), vs.tolist())):
        vals = [
            float(surf_self.pred_stack[u, v, k])
            for k in da_idx
            if surf_self.valid_support_3d[u, v, k] and np.isfinite(float(surf_self.pred_stack[u, v, k]))
        ]
        if vals:
            all_max[i] = max(vals)

    nb_packs = []
    for s_nb in verified_aligned_neighbors.values():
        gnb = op10a.compute_two_tangent_geometry(s_nb)
        sup_nb = s_nb.full_stack_support_2d(required_stack_half_vx) & (~gnb["degenerate_normal_mask"])
        d_nb = op10a._select_depth_indices(s_nb.depth_offsets_vx, window_half_vx, None, s_nb.pitch_um)
        nb_packs.append((s_nb, gnb, sup_nb, d_nb))

    excl_mask = np.zeros_like(eligible, dtype=bool)
    excl_max = np.full(n_elig, np.nan, dtype=np.float64)
    for i, (u, v) in enumerate(zip(us.tolist(), vs.tolist())):
        if not np.isfinite(all_max[i]):
            continue
        if any(not sup_nb[u, v] for _, _, sup_nb, _ in nb_packs):
            continue
        nbr_voxels: set[int] = set()
        for s_nb, gnb, _, d_nb in nb_packs:
            for k in d_nb:
                if s_nb.valid_support_3d[u, v, k] and np.isfinite(float(s_nb.pred_stack[u, v, k])):
                    pt_nb = gnb["mid_pos_zyx"][u, v] + s_nb.depth_offsets_vx[k] * gnb["unit_normal_zyx"][u, v]
                    nbr_voxels.update(op10a._trilinear_source_contributors(pt_nb, vol_shape_zyx).keys())
        ex_vals = []
        for k in da_idx:
            val = float(surf_self.pred_stack[u, v, k])
            if surf_self.valid_support_3d[u, v, k] and np.isfinite(val):
                pt_a = ga["mid_pos_zyx"][u, v] + surf_self.depth_offsets_vx[k] * ga["unit_normal_zyx"][u, v]
                c_a = op10a._trilinear_source_contributors(pt_a, vol_shape_zyx)
                if c_a and set(c_a.keys()).isdisjoint(nbr_voxels):
                    ex_vals.append(val)
        if ex_vals:
            excl_max[i] = max(ex_vals)
            excl_mask[u, v] = True

    fin_ex = np.isfinite(excl_max)
    n_ex = int(np.sum(fin_ex))
    ex_px_frac = float(n_ex / n_elig)
    if ex_px_frac >= min_exclusive_support_frac and n_ex > 0:
        ex_p95: Optional[float] = round(float(np.percentile(excl_max[fin_ex], 95.0)), 6)
        ex_mean: Optional[float] = round(float(np.mean(excl_max[fin_ex])), 6)
        own_ok = True
    else:
        ex_p95 = None
        ex_mean = round(float(np.mean(excl_max[fin_ex])), 6) if n_ex > 0 else None
        own_ok = False
    return {
        "n_eligible_pixels": n_elig,
        "joint_exclusive_pixel_count": n_ex,
        "retained_exclusive_pixel_frac": round(ex_px_frac, 6),
        "joint_exclusive_p95": ex_p95,
        "joint_exclusive_mean": ex_mean,
        "ownership_eligible": own_ok,
        "joint_two_side_exclusive_mask": excl_mask,
    }


def compute_union_footprint_exclusivity_sensitivity(
    surf_self: op10a.TrackSurface,
    s_nb_aligned: op10a.TrackSurface,
    comp_mask: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    *,
    window_half_vx: float = 2.0,
    halo_um: float = 0.0,
    required_stack_half_vx: int = op10a.DEFAULT_STACK_HALF_DEPTH_VX,
) -> dict[str, Any]:
    """Same-weight sensitivity excluding the UNION of neighbor footprints across `comp_mask` (+ optional halo)."""
    ga = op10a.compute_two_tangent_geometry(surf_self)
    gb = op10a.compute_two_tangent_geometry(s_nb_aligned)
    sup_a_3d = surf_self.valid_support_3d
    sup_b_3d = s_nb_aligned.valid_support_3d
    req_a = np.abs(surf_self.depth_offsets_vx) <= required_stack_half_vx + 1e-6
    req_b = np.abs(s_nb_aligned.depth_offsets_vx) <= required_stack_half_vx + 1e-6
    sup_a = np.all(sup_a_3d[:, :, req_a], axis=-1) & (~ga["degenerate_normal_mask"])
    sup_b = np.all(sup_b_3d[:, :, req_b], axis=-1) & (~gb["degenerate_normal_mask"])
    joint = np.asarray(comp_mask, dtype=bool) & sup_a & sup_b
    n_elig = int(np.sum(joint))
    if n_elig == 0:
        return {"halo_um": halo_um, "n_eligible_px": 0, "n_exclusive_px": 0, "retained_frac": 0.0, "support_loss_frac": 1.0, "p95_all": None, "p95_excl": None, "mean_excl": None}

    halo_px = max(0, int(round(float(halo_um) / float(surf_self.pitch_um))))
    nb_region = np.asarray(comp_mask, dtype=bool)
    if halo_px > 0:
        nb_region = ndi.binary_dilation(nb_region, iterations=halo_px)
    nb_region = nb_region & sup_b

    da_idx = op10a._select_depth_indices(surf_self.depth_offsets_vx, window_half_vx, None, surf_self.pitch_um)
    db_idx = op10a._select_depth_indices(s_nb_aligned.depth_offsets_vx, window_half_vx, None, s_nb_aligned.pitch_um)

    # Collect union of neighbor contributor voxel IDs across nb_region
    nb_union: set[int] = set()
    bu, bv = np.where(nb_region)
    for u, v in zip(bu.tolist(), bv.tolist()):
        mid_b = gb["mid_pos_zyx"][u, v]
        nrm_b = gb["unit_normal_zyx"][u, v]
        for k in db_idx:
            if sup_b_3d[u, v, k] and np.isfinite(float(s_nb_aligned.pred_stack[u, v, k])):
                nb_union.update(op10a._trilinear_source_contributors(mid_b + float(s_nb_aligned.depth_offsets_vx[k]) * nrm_b, vol_shape_zyx).keys())

    all_max: list[float] = []
    excl_max: list[float] = []
    au, av = np.where(joint)
    for u, v in zip(au.tolist(), av.tolist()):
        mid_a = ga["mid_pos_zyx"][u, v]
        nrm_a = ga["unit_normal_zyx"][u, v]
        vs_all = []
        vs_ex = []
        for k in da_idx:
            val = float(surf_self.pred_stack[u, v, k])
            if sup_a_3d[u, v, k] and np.isfinite(val):
                vs_all.append(val)
                c_a = op10a._trilinear_source_contributors(mid_a + float(surf_self.depth_offsets_vx[k]) * nrm_a, vol_shape_zyx)
                if c_a and set(c_a.keys()).isdisjoint(nb_union):
                    vs_ex.append(val)
        if vs_all:
            all_max.append(max(vs_all))
        if vs_ex:
            excl_max.append(max(vs_ex))

    n_ex = len(excl_max)
    ret = float(n_ex / n_elig)
    return {
        "halo_um": float(halo_um),
        "halo_px": halo_px,
        "n_eligible_px": n_elig,
        "n_exclusive_px": n_ex,
        "retained_frac": round(ret, 4),
        "support_loss_frac": round(1.0 - ret, 4),
        "p95_all": round(float(np.percentile(all_max, 95.0)), 6) if all_max else None,
        "p95_excl": round(float(np.percentile(excl_max, 95.0)), 6) if excl_max else None,
        "mean_excl": round(float(np.mean(excl_max)), 6) if excl_max else None,
    }


def _nominate_on_fixed_events(
    events: Sequence[Mapping[str, Any]],
    by_id: Mapping[str, op10a.CandidateComponent],
    budget_sec: float,
    *,
    use_exclusive_score: bool,
    max_per_band: int = 3,
    min_review_score: float = 0.16,
) -> dict[str, Any]:
    sched = op10a.ReviewCostSchedule()
    disp_weight = {
        "supported_localization": 1.00,
        "ambiguous_contact": 1.00,
        "unresolved_outer_interface": 1.00,
        "rim_adjacent_review": 0.45,
        "insufficient_support": 0.30,
    }
    scored = []
    for ev in events:
        vis = [by_id[cid] for cid in ev["visible_face_ids"]]
        scores = []
        sources = []
        for c in vis:
            if use_exclusive_score and c.exclusive_score is not None and math.isfinite(c.exclusive_score):
                scores.append(float(c.exclusive_score))
                sources.append("two_sided_joint_exclusive_p95")
            else:
                scores.append(float(c.frozen_score))
                sources.append("frozen_p95_same_op")
        best_i = int(np.argmax(scores))
        ev_score = scores[best_i]
        ev_src = sources[best_i]
        costs = op10a.compute_event_review_cost(ev, sched)
        w = disp_weight.get(ev["review_disposition"], 0.5)
        dual_bonus = 1.08 if ev["dual_face_bundle"] and ev_score >= min_review_score else 1.0
        cost_factor = max(costs["total_review_sec"] / 60.0, 0.5) ** 0.15
        utility = (ev_score * w * dual_bonus) / cost_factor
        scored.append((utility, ev_score, ev_src, ev, costs))

    scored.sort(key=lambda it: (-it[0], -it[1], it[3]["event_id"]))
    used = 0.0
    band_counts: dict[str, int] = {}
    nom = []
    for utility, ev_score, ev_src, ev, costs in scored:
        if ev_score < min_review_score:
            continue
        bid = ev["band_id"]
        if band_counts.get(bid, 0) >= max_per_band:
            continue
        c_sec = float(costs["total_review_sec"])
        if used + c_sec <= budget_sec + 1e-9:
            used += c_sec
            band_counts[bid] = band_counts.get(bid, 0) + 1
            nom.append({
                "event_id": ev["event_id"],
                "member_ids": list(ev["member_ids"]),
                "visible_face_ids": list(ev["visible_face_ids"]),
                "score": round(ev_score, 6),
                "score_source": ev_src,
                "review_cost_sec": round(c_sec, 2),
                "dual_face_bundle": bool(ev["dual_face_bundle"]),
            })
    return {
        "n_events": len(events),
        "n_nominated": len(nom),
        "budget_used_sec": round(used, 2),
        "nominated": nom,
        "selected_face_ids": sorted({cid for x in nom for cid in x["visible_face_ids"]}),
    }


def audit_d_grouping_and_fixed_order_scoring(
    cands_before_flag_fix: Sequence[op10a.CandidateComponent],
    cands_after_flag_fix: Sequence[op10a.CandidateComponent],
    budgets: Sequence[float] = (240.0, 360.0, 480.0),
) -> dict[str, Any]:
    """Compare D1/D2 before vs after ownership flag repair and under fixed score-independent grouping."""
    d1_before = op10a.d1_anti_transitive_dual_face(cands_before_flag_fix, seed_order_mode="score_descending")
    d1_after = op10a.d1_anti_transitive_dual_face(cands_after_flag_fix, seed_order_mode="score_descending")
    d1_fixed = op10a.d1_anti_transitive_dual_face(cands_after_flag_fix, seed_order_mode="score_independent_id")

    by_before = {c.component_id: c for c in cands_before_flag_fix}
    by_after = {c.component_id: c for c in cands_after_flag_fix}

    flag_fix_cmp: dict[str, Any] = {}
    score_only_cmp: dict[str, Any] = {}
    for b_sec in budgets:
        key = f"{int(b_sec)}s"
        nb = _nominate_on_fixed_events(d1_before["events"], by_before, b_sec, use_exclusive_score=True)
        na = _nominate_on_fixed_events(d1_after["events"], by_after, b_sec, use_exclusive_score=True)
        sb = set(nb["selected_face_ids"])
        sa = set(na["selected_face_ids"])
        flag_fix_cmp[key] = {
            "before": nb,
            "after": na,
            "added_face_ids": sorted(sa - sb),
            "removed_face_ids": sorted(sb - sa),
            "identical_selected_faces": sb == sa,
        }

        nf = _nominate_on_fixed_events(d1_fixed["events"], by_after, b_sec, use_exclusive_score=False)
        ne = _nominate_on_fixed_events(d1_fixed["events"], by_after, b_sec, use_exclusive_score=True)
        sf = set(nf["selected_face_ids"])
        se = set(ne["selected_face_ids"])
        score_only_cmp[key] = {
            "frozen_p95": nf,
            "two_sided_exclusive_p95": ne,
            "added_face_ids": sorted(se - sf),
            "removed_face_ids": sorted(sf - se),
            "identical_selected_faces": sf == se,
        }

    return {
        "n_events_before_flag_fix": d1_before["n_events"],
        "n_events_after_flag_fix": d1_after["n_events"],
        "n_events_fixed_id_order": d1_fixed["n_events"],
        "flag_fix_membership_identical": (
            [sorted(e["member_ids"]) for e in d1_before["events"]] == [sorted(e["member_ids"]) for e in d1_after["events"]]
        ),
        "before_vs_after_flag_fix": flag_fix_cmp,
        "fixed_grouping_score_only_comparison": score_only_cmp,
    }
