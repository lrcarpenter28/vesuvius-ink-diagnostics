"""Round 10.2 Track 2 — Companion Support, Explicit Halo, Symmetric `D` Per-Band Budgets,
`A3` Valid-Geometry Runs, `W22` Comparable-Block Contrast, and Matched-Workload Timing.

Strictly preserves every historical file and manifest SHA-256 lock.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from vesuvius_lab import turn10a_operators as op10a
from vesuvius_lab.round10_1_companion_hygiene import _nominate_on_fixed_events


# =============================================================================
# 1. EXPLICIT HALO REGION BUILDER & UNION-FOOTPRINT SENSITIVITY
# =============================================================================


def build_physical_3d_sheet_halo(
    surf_self: op10a.TrackSurface,
    comp_mask: np.ndarray,
    radius_um: float = 35.0,
) -> np.ndarray:
    """Return 2D bool mask of valid target pixels within `<= radius_um` 3D Euclidean distance of `comp_mask`."""
    ga = op10a.compute_two_tangent_geometry(surf_self)
    va = surf_self.valid_surface_2d & (~ga["degenerate_normal_mask"])
    cm = np.asarray(comp_mask, dtype=bool) & va
    out = np.zeros_like(cm, dtype=bool)
    if not np.any(cm) or not np.any(va):
        return out
    r_vx = float(radius_um) / float(surf_self.pitch_um)
    mid = ga["mid_pos_zyx"]
    tree = cKDTree(mid[cm])
    vu, vv = np.where(va)
    ds, _ = tree.query(mid[vu, vv], k=1, distance_upper_bound=r_vx)
    hit = np.isfinite(ds) & (ds <= r_vx + 1e-9)
    out[vu[hit], vv[hit]] = True
    return out | cm


def compute_union_footprint_explicit_region(
    surf_self: op10a.TrackSurface,
    s_nb_aligned: op10a.TrackSurface,
    comp_mask: np.ndarray,
    nb_region_mask: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    *,
    window_half_vx: float = 2.0,
    required_stack_half_vx: int = op10a.DEFAULT_STACK_HALF_DEPTH_VX,
    label: str = "explicit_region",
) -> dict[str, Any]:
    """Union-footprint exclusivity check reporting requested vs supported exterior counts and areas."""
    ga = op10a.compute_two_tangent_geometry(surf_self)
    gb = op10a.compute_two_tangent_geometry(s_nb_aligned)
    sup_a_3d = surf_self.valid_support_3d
    sup_b_3d = s_nb_aligned.valid_support_3d
    req_a = np.abs(surf_self.depth_offsets_vx) <= required_stack_half_vx + 1e-6
    req_b = np.abs(s_nb_aligned.depth_offsets_vx) <= required_stack_half_vx + 1e-6
    sup_a = np.all(sup_a_3d[:, :, req_a], axis=-1) & (~ga["degenerate_normal_mask"])
    sup_b = np.all(sup_b_3d[:, :, req_b], axis=-1) & (~gb["degenerate_normal_mask"])
    cm = np.asarray(comp_mask, dtype=bool)
    ext_req = np.asarray(nb_region_mask, dtype=bool) & (~cm)
    ext_sup = ext_req & sup_b
    px_area_mm2 = (float(surf_self.pitch_um) / 1000.0) ** 2

    joint = cm & sup_a & sup_b
    n_elig = int(np.sum(joint))
    if n_elig == 0:
        return {
            "label": label,
            "requested_exterior_px": int(np.sum(ext_req)),
            "requested_exterior_area_mm2": round(float(np.sum(ext_req)) * px_area_mm2, 6),
            "supported_exterior_px": int(np.sum(ext_sup)),
            "supported_exterior_area_mm2": round(float(np.sum(ext_sup)) * px_area_mm2, 6),
            "n_eligible_px": 0,
            "n_exclusive_px": 0,
            "retained_frac": 0.0,
            "p95_all": None,
            "p95_excl": None,
            "mean_excl": None,
        }

    da_idx = op10a._select_depth_indices(surf_self.depth_offsets_vx, window_half_vx, None, surf_self.pitch_um)
    db_idx = op10a._select_depth_indices(s_nb_aligned.depth_offsets_vx, window_half_vx, None, s_nb_aligned.pitch_um)

    nb_active = np.asarray(nb_region_mask, dtype=bool) & sup_b
    nb_union: set[int] = set()
    bu, bv = np.where(nb_active)
    for u, v in zip(bu.tolist(), bv.tolist()):
        mb = gb["mid_pos_zyx"][u, v]
        nbv = gb["unit_normal_zyx"][u, v]
        for k in db_idx:
            if sup_b_3d[u, v, k] and np.isfinite(float(s_nb_aligned.pred_stack[u, v, k])):
                nb_union.update(op10a._trilinear_source_contributors(mb + float(s_nb_aligned.depth_offsets_vx[k]) * nbv, vol_shape_zyx).keys())

    all_max: list[float] = []
    excl_max: list[float] = []
    au, av = np.where(joint)
    for u, v in zip(au.tolist(), av.tolist()):
        ma = ga["mid_pos_zyx"][u, v]
        nav = ga["unit_normal_zyx"][u, v]
        va_l = []
        ve_l = []
        for k in da_idx:
            val = float(surf_self.pred_stack[u, v, k])
            if sup_a_3d[u, v, k] and np.isfinite(val):
                va_l.append(val)
                ca = op10a._trilinear_source_contributors(ma + float(surf_self.depth_offsets_vx[k]) * nav, vol_shape_zyx)
                if ca and set(ca.keys()).isdisjoint(nb_union):
                    ve_l.append(val)
        if va_l:
            all_max.append(max(va_l))
        if ve_l:
            excl_max.append(max(ve_l))

    return {
        "label": label,
        "requested_exterior_px": int(np.sum(ext_req)),
        "requested_exterior_area_mm2": round(float(np.sum(ext_req)) * px_area_mm2, 6),
        "supported_exterior_px": int(np.sum(ext_sup)),
        "supported_exterior_area_mm2": round(float(np.sum(ext_sup)) * px_area_mm2, 6),
        "n_eligible_px": n_elig,
        "n_exclusive_px": len(excl_max),
        "retained_frac": round(len(excl_max) / n_elig, 4),
        "p95_all": round(float(np.percentile(all_max, 95.0)), 6) if all_max else None,
        "p95_excl": round(float(np.percentile(excl_max, 95.0)), 6) if excl_max else None,
        "mean_excl": round(float(np.mean(excl_max)), 6) if excl_max else None,
    }


# =============================================================================
# 2. BIDIRECTIONAL SYMMETRIC `D` LINKS, SHUFFLE INVARIANCE & PER-BAND BUDGETS
# =============================================================================


def wire_bidirectional_symmetric_links(
    candidates: Sequence[op10a.CandidateComponent],
    comp_geom_lookup: Mapping[str, Mapping[str, Any]],
    *,
    max_sep_um: float = 180.0,
) -> None:
    """Wire symmetric pairwise links inspecting BOTH `i -> j` and `j -> i` directions."""
    for c in candidates:
        c.pairwise_links.clear()
    n = len(candidates)
    for i in range(n):
        ci = candidates[i]
        gi = comp_geom_lookup[ci.component_id]
        for j in range(i + 1, n):
            cj = candidates[j]
            if ci.band_id != cj.band_id or ci.track_id == cj.track_id:
                continue
            gj = comp_geom_lookup[cj.component_id]
            sep_um = float(np.linalg.norm(np.asarray(ci.center_zyx_vx) - np.asarray(cj.center_zyx_vx)) * gi["voxel_um"])
            if sep_um > max_sep_um:
                continue
            mc_ov = 0.0
            abstain_pair = False
            unreg_pair = False
            # Inspect BOTH directions symmetrically!
            for g_src, trk_dst in ((gi, cj.track_id), (gj, ci.track_id)):
                for side in ("plus_side", "minus_side"):
                    if g_src["n_ids"].get(side) == trk_dst:
                        b3s = g_src["b3_by_side"].get(side)
                        if b3s is None:
                            unreg_pair = True
                        else:
                            sym = b3s.get("max_contributor_overlap", {}).get("symmetric")
                            if sym is not None:
                                mc_ov = max(mc_ov, float(sym))
                            if b3s.get("abstain_no_exclusive_evidence"):
                                abstain_pair = True
            both_excl = (ci.exclusive_score is not None and ci.exclusive_score >= 0.16) and (cj.exclusive_score is not None and cj.exclusive_score >= 0.16)
            ambig = bool(
                unreg_pair
                or abstain_pair
                or mc_ov >= 0.25
                or (ci.review_disposition == "ambiguous_contact" and cj.review_disposition == "ambiguous_contact")
            )
            link = {
                "mc_overlap_sym": round(mc_ov, 4),
                "sep_um": round(sep_um, 2),
                "both_have_exclusive_evidence": both_excl,
                "ambiguous_contact_pair": ambig,
            }
            ci.pairwise_links[cj.component_id] = link
            cj.pairwise_links[ci.component_id] = link


def canonical_event_membership(events: Sequence[Mapping[str, Any]]) -> list[list[str]]:
    """Order-invariant sorted set of sorted cluster member IDs."""
    return sorted(sorted(str(m) for m in e["member_ids"]) for e in events)


def verify_d_shuffle_invariance(
    candidates: Sequence[op10a.CandidateComponent],
    *,
    n_perms: int = 10,
    base_seed: int = 42,
) -> dict[str, Any]:
    """Verify `score_independent_id` grouping yields identical set-of-sets across random shuffles."""
    base_ev = op10a.d1_anti_transitive_dual_face(candidates, seed_order_mode="score_independent_id")["events"]
    base_mem = canonical_event_membership(base_ev)
    mismatches = 0
    for p in range(n_perms):
        rng = np.random.default_rng(base_seed + p)
        perm_idx = rng.permutation(len(candidates))
        perm_cands = [candidates[int(k)] for k in perm_idx]
        ev = op10a.d1_anti_transitive_dual_face(perm_cands, seed_order_mode="score_independent_id")["events"]
        if canonical_event_membership(ev) != base_mem:
            mismatches += 1
    return {"n_permutations": n_perms, "base_seed": base_seed, "mismatches": mismatches, "invariant": mismatches == 0}


def audit_d_per_band_and_pooled(
    cands_before: Sequence[op10a.CandidateComponent],
    cands_after: Sequence[op10a.CandidateComponent],
    budgets: Sequence[float] = (240.0, 360.0, 480.0),
) -> dict[str, Any]:
    """Primary per-band budgets (matching original v2!) plus separate pooled 2-band comparison."""
    d1_b = op10a.d1_anti_transitive_dual_face(cands_before, seed_order_mode="score_descending")["events"]
    d1_a = op10a.d1_anti_transitive_dual_face(cands_after, seed_order_mode="score_descending")["events"]
    d1_fix = op10a.d1_anti_transitive_dual_face(cands_after, seed_order_mode="score_independent_id")["events"]
    by_b = {c.component_id: c for c in cands_before}
    by_a = {c.component_id: c for c in cands_after}
    bands = sorted({c.band_id for c in cands_after})

    per_band: dict[str, Any] = {}
    for bid in bands:
        ev_b = [e for e in d1_b if e["band_id"] == bid]
        ev_a = [e for e in d1_a if e["band_id"] == bid]
        ev_f = [e for e in d1_fix if e["band_id"] == bid]
        b_out: dict[str, Any] = {}
        for b_sec in budgets:
            key = f"{int(b_sec)}s"
            nb = _nominate_on_fixed_events(ev_b, by_b, b_sec, use_exclusive_score=True)
            na = _nominate_on_fixed_events(ev_a, by_a, b_sec, use_exclusive_score=True)
            nf = _nominate_on_fixed_events(ev_f, by_a, b_sec, use_exclusive_score=False)
            ne = _nominate_on_fixed_events(ev_f, by_a, b_sec, use_exclusive_score=True)
            b_out[key] = {
                "flag_fix_before": nb,
                "flag_fix_after": na,
                "flag_fix_identical_faces": set(nb["selected_face_ids"]) == set(na["selected_face_ids"]),
                "fixed_group_frozen_p95": nf,
                "fixed_group_exclusive_p95": ne,
                "fixed_group_identical_faces": set(nf["selected_face_ids"]) == set(ne["selected_face_ids"]),
                "n_exclusive_winning_scores_used": sum(1 for x in ne["nominated"] if x["score_source"] == "two_sided_joint_exclusive_p95"),
            }
        per_band[bid] = b_out

    pooled: dict[str, Any] = {}
    for b_sec in budgets:
        key = f"{int(b_sec)}s"
        nf = _nominate_on_fixed_events(d1_fix, by_a, b_sec, use_exclusive_score=False)
        ne = _nominate_on_fixed_events(d1_fix, by_a, b_sec, use_exclusive_score=True)
        pooled[key] = {
            "fixed_group_frozen_p95": nf,
            "fixed_group_exclusive_p95": ne,
            "fixed_group_identical_faces": set(nf["selected_face_ids"]) == set(ne["selected_face_ids"]),
        }

    return {
        "n_events_before": len(d1_b),
        "n_events_after": len(d1_a),
        "n_events_fixed_id_order": len(d1_fix),
        "canonical_membership_identical_before_vs_after": canonical_event_membership(d1_b) == canonical_event_membership(d1_a),
        "shuffle_invariance_10perms": verify_d_shuffle_invariance(cands_after, n_perms=10, base_seed=42),
        "per_band_primary": per_band,
        "pooled_secondary": pooled,
    }


# =============================================================================
# 3. A4 DIRECT COMPARABLE SPATIAL-BLOCK CONTRAST (`W22`, `W25`, `W26`)
# =============================================================================


def compute_comparable_block_seam_contrast(
    edge_sh: np.ndarray,
    int_sh: np.ndarray,
    diff_sh: np.ndarray,
    flip_sh: np.ndarray,
    edge_gf: np.ndarray,
    int_gf: np.ndarray,
    diff_gf: np.ndarray,
    flip_gf: np.ndarray,
    *,
    block_size: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired macro-block contrast `(edge-interior)_shifted - (edge-interior)_gapfill` on shared blocks."""
    h, w = edge_sh.shape
    paired_diff: list[float] = []
    paired_flip: list[float] = []
    for y0 in range(0, h, block_size):
        for x0 in range(0, w, block_size):
            sl = (slice(y0, y0 + block_size), slice(x0, x0 + block_size))
            es, is_ = edge_sh[sl], int_sh[sl]
            eg, ig = edge_gf[sl], int_gf[sl]
            if min(int(np.sum(es)), int(np.sum(is_)), int(np.sum(eg)), int(np.sum(ig))) >= 16:
                d_s = float(np.mean(diff_sh[sl][es]) - np.mean(diff_sh[sl][is_]))
                d_g = float(np.mean(diff_gf[sl][eg]) - np.mean(diff_gf[sl][ig]))
                f_s = float(np.mean(flip_sh[sl][es]) - np.mean(flip_sh[sl][is_]))
                f_g = float(np.mean(flip_gf[sl][eg]) - np.mean(flip_gf[sl][ig]))
                paired_diff.append(d_s - d_g)
                paired_flip.append(f_s - f_g)
    if len(paired_diff) < 2:
        return {"block_size": block_size, "n_comparable_blocks": len(paired_diff), "status": "INSUFFICIENT_BLOCKS"}
    rng = np.random.default_rng(seed)
    ad = np.asarray(paired_diff, dtype=np.float64)
    af = np.asarray(paired_flip, dtype=np.float64)
    bd = rng.choice(ad, size=(500, ad.size), replace=True).mean(axis=1)
    bf = rng.choice(af, size=(500, af.size), replace=True).mean(axis=1)
    return {
        "block_size": block_size,
        "n_comparable_blocks": int(ad.size),
        "status": "OK",
        "diff_excess_shifted_minus_gapfill": round(float(np.mean(ad)), 5),
        "diff_contrast_ci95": [round(float(np.percentile(bd, 2.5)), 5), round(float(np.percentile(bd, 97.5)), 5)],
        "flip_excess_shifted_minus_gapfill": round(float(np.mean(af)), 5),
        "flip_contrast_ci95": [round(float(np.percentile(bf, 2.5)), 5), round(float(np.percentile(bf, 97.5)), 5)],
    }
