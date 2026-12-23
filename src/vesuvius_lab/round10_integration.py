"""Round-10 Cross-Commission (`10A <-> 10B`) Integration Bridge, Audit Guards & Dual-Backend `B3-2`.

Preserves canonical vendored Co-Scientist reference implementations (`turn10a_operators.py` and
`turn10b_operators.py`) unmodified in scientific semantics while adding:
  1. Dual-backend `b3_max_contributor_attribution_dual(..., backend='python'|'rust'|'auto')`
     accelerating `B3-2` via `vesuvius_fast.b3_max_contributor_attribution_f64` with Python default.
  2. `b1_physical_bidirectional_3d_culled(...)`: exact 3D bounding-box pre-culling with 2-px
     gradient halo avoiding full-wrap multi-million-point KD-tree rebuilds on 38 mm bands.
  3. `plan_corridor_a2_m2_causal(...)`: causal real-CT wrapper for `A2-M2` preventing the
     synthetic fixture oracle shortcut (`guide.true_sheet_xy_vox`) and clamping track-switch jumps.
  4. `classify_substrate_c1_physical_tile(...)`: physical `pixel_step_mm` generalization fixing
     `step_mm = 3.0 / H` for native-pitch and arbitrary-size real-CT tiles.
  5. `bridge_10b_to_10a_component_handoff(...)`: schema bridge translating 10B `C1`/`C2` outputs
     into 10A `B4-2` optional morphology arguments while keeping `C1` (CT-only) and `C2`
     (prediction-dependent, optional `None`) strictly separated.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from vesuvius_lab import turn10a_operators as op10a
from vesuvius_lab import turn10b_operators as op10b
from vesuvius_lab.rust_accel import get_vesuvius_fast_module

BackendChoice = Literal["python", "rust", "auto"]


def _resolve_backend(backend: BackendChoice) -> Literal["python", "rust"]:
    if backend == "python":
        return "python"
    if backend == "rust":
        get_vesuvius_fast_module(required=True)
        return "rust"
    if backend == "auto":
        return "rust" if get_vesuvius_fast_module(required=False) is not None else "python"
    raise ValueError(f"Unsupported backend={backend!r}; expected 'python', 'rust', or 'auto'")


# =============================================================================
# 1. DUAL-BACKEND `B3-2` MAX-CONTRIBUTOR ATTRIBUTION (`Ada Priority #1`)
# =============================================================================


def b3_max_contributor_attribution_dual(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    common_mask_a: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    shift_uv_px: Tuple[float, float] = (0.0, 0.0),
    window_half_vx: Optional[float] = 2.0,
    window_half_um: Optional[float] = None,
    required_stack_half_vx: int = op10a.DEFAULT_STACK_HALF_DEPTH_VX,
    tie_atol: float = 1e-7,
    crop_blend_weights_a: Optional[np.ndarray] = None,
    crop_blend_weights_b: Optional[np.ndarray] = None,
    min_exclusive_support_frac: float = 0.20,
    *,
    backend: BackendChoice = "python",
    verify_immutability_sha256: bool = True,
) -> dict[str, Any]:
    """Run exact `B3-2` per-pixel max-contributor attribution on canonical Python or Rust `vesuvius_fast`."""
    if shift_uv_px is None:
        raise ValueError(
            "shift_uv_px cannot be None; unidentifiable registrations must not be routed as zero shift"
        )
    resolved = _resolve_backend(backend)
    if resolved == "python":
        return op10a.b3_max_contributor_attribution(
            surf_a=surf_a,
            surf_b=surf_b,
            common_mask_a=common_mask_a,
            vol_shape_zyx=vol_shape_zyx,
            shift_uv_px=shift_uv_px,
            window_half_vx=window_half_vx,
            window_half_um=window_half_um,
            required_stack_half_vx=required_stack_half_vx,
            tie_atol=tie_atol,
            crop_blend_weights_a=crop_blend_weights_a,
            crop_blend_weights_b=crop_blend_weights_b,
            min_exclusive_support_frac=min_exclusive_support_frac,
        )

    mod = get_vesuvius_fast_module(required=True)
    assert mod is not None

    pred_a_hash_before = op10a.array_sha256(surf_a.pred_stack) if verify_immutability_sha256 else None
    pred_b_hash_before = op10a.array_sha256(surf_b.pred_stack) if verify_immutability_sha256 else None

    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)
    sup_a = surf_a.full_stack_support_2d(required_stack_half_vx)
    sup_b = surf_b.full_stack_support_2d(required_stack_half_vx)
    da_idx = op10a._select_depth_indices(surf_a.depth_offsets_vx, window_half_vx, window_half_um, surf_a.pitch_um)
    db_idx = op10a._select_depth_indices(surf_b.depth_offsets_vx, window_half_vx, window_half_um, surf_b.pitch_um)
    req_idx_a = op10a._select_depth_indices(surf_a.depth_offsets_vx, float(required_stack_half_vx), None, surf_a.pitch_um)
    req_idx_b = op10a._select_depth_indices(surf_b.depth_offsets_vx, float(required_stack_half_vx), None, surf_b.pitch_um)
    du, dv = int(round(shift_uv_px[0])), int(round(shift_uv_px[1]))
    window_spec = (
        f"±{window_half_um:.1f}_um" if window_half_um is not None else f"±{(window_half_vx if window_half_vx is not None else 2.0):.1f}_vx"
    )

    cb_a_in = None if crop_blend_weights_a is None else np.ascontiguousarray(crop_blend_weights_a, dtype=np.float64)
    cb_b_in = None if crop_blend_weights_b is None else np.ascontiguousarray(crop_blend_weights_b, dtype=np.float64)

    out = dict(
        mod.b3_max_contributor_attribution_f64(
            np.ascontiguousarray(ga["mid_pos_zyx"], dtype=np.float64),
            np.ascontiguousarray(ga["unit_normal_zyx"], dtype=np.float64),
            np.ascontiguousarray(surf_a.pred_stack, dtype=np.float64),
            np.ascontiguousarray(surf_a.valid_support_3d, dtype=bool),
            np.ascontiguousarray(sup_a, dtype=bool),
            np.ascontiguousarray(surf_a.depth_offsets_vx, dtype=np.float64),
            np.ascontiguousarray(da_idx, dtype=np.int64),
            np.ascontiguousarray(req_idx_a, dtype=np.int64),
            np.ascontiguousarray(gb["mid_pos_zyx"], dtype=np.float64),
            np.ascontiguousarray(gb["unit_normal_zyx"], dtype=np.float64),
            np.ascontiguousarray(surf_b.pred_stack, dtype=np.float64),
            np.ascontiguousarray(surf_b.valid_support_3d, dtype=bool),
            np.ascontiguousarray(sup_b, dtype=bool),
            np.ascontiguousarray(surf_b.depth_offsets_vx, dtype=np.float64),
            np.ascontiguousarray(db_idx, dtype=np.int64),
            np.ascontiguousarray(req_idx_b, dtype=np.int64),
            np.ascontiguousarray(common_mask_a, dtype=bool),
            int(vol_shape_zyx[0]),
            int(vol_shape_zyx[1]),
            int(vol_shape_zyx[2]),
            int(du),
            int(dv),
            float(surf_a.pitch_um),
            int(required_stack_half_vx),
            float(tie_atol),
            float(min_exclusive_support_frac),
            str(window_spec),
            cb_a_in,
            cb_b_in,
        )
    )

    if verify_immutability_sha256:
        assert op10a.array_sha256(surf_a.pred_stack) == pred_a_hash_before, "Frozen pred_stack A mutated!"
        assert op10a.array_sha256(surf_b.pred_stack) == pred_b_hash_before, "Frozen pred_stack B mutated!"
    return out


# =============================================================================
# 2. `B1-2` 3D BOUNDING-BOX PRE-CULLED NEIGHBOR DISCOVERY (EXACT PARITY)
# =============================================================================


def b1_physical_bidirectional_3d_culled(
    target_surface: op10a.TrackSurface,
    all_surfaces: Sequence[op10a.TrackSurface],
    component_mask: np.ndarray,
    ct_volume_zyx: Optional[np.ndarray] = None,
    max_search_um: float = 350.0,
    max_tangential_um: float = 120.0,
    min_tissue_support_frac: float = 0.25,
    cand_artificial_border_masks: Optional[Mapping[str, np.ndarray]] = None,
) -> dict[str, Any]:
    """Run `B1-2` after culling candidate surfaces to the component's padded 3D bounding box.

    Avoids rebuilding multi-million-point KD-trees across full 38 mm wraps while preserving explicit
    oriented normals/tangents/validity masks and a 2-px 2D gradient halo so two-tangent surface
    normals remain bit-identical to unculled `B1-2`.
    """
    t_geom = op10a.compute_two_tangent_geometry(target_surface)
    valid_comp = component_mask & target_surface.valid_surface_2d & (~t_geom["degenerate_normal_mask"])
    if not np.any(valid_comp):
        return op10a.b1_physical_bidirectional_3d(
            target_surface,
            all_surfaces,
            component_mask,
            ct_volume_zyx,
            max_search_um,
            max_tangential_um,
            min_tissue_support_frac,
            cand_artificial_border_masks=cand_artificial_border_masks,
        )

    t_mid = t_geom["mid_pos_zyx"][valid_comp]
    pad_vx = (float(max_search_um) / float(target_surface.pitch_um)) + 4.0
    lo_zyx = np.min(t_mid, axis=0) - pad_vx
    hi_zyx = np.max(t_mid, axis=0) + pad_vx

    culled: list[op10a.TrackSurface] = [target_surface]
    culled_border_masks: dict[str, np.ndarray] = {}
    for cand in all_surfaces:
        if cand.track_id == target_surface.track_id:
            continue
        # Coarse check using raw positions + max |mid_correction_vx| margin (ignoring NaNs)
        fin_corr = np.isfinite(cand.mid_correction_vx)
        max_corr = float(np.max(np.abs(cand.mid_correction_vx[fin_corr]))) if np.any(fin_corr) else 0.0
        p = cand.pos_zyx
        p_fin = np.all(np.isfinite(p), axis=-1)
        in_box = (
            cand.valid_surface_2d
            & p_fin
            & (p[..., 0] >= lo_zyx[0] - max_corr)
            & (p[..., 0] <= hi_zyx[0] + max_corr)
            & (p[..., 1] >= lo_zyx[1] - max_corr)
            & (p[..., 1] <= hi_zyx[1] + max_corr)
            & (p[..., 2] >= lo_zyx[2] - max_corr)
            & (p[..., 2] <= hi_zyx[2] + max_corr)
        )
        if not np.any(in_box):
            continue
        us, vs = np.where(in_box)
        h_c, w_c = cand.shape_uv
        # Pad 2D slice by 2 px so masked finite differences at every in-box vertex match unculled
        u0, u1 = max(0, int(us.min()) - 2), min(h_c, int(us.max()) + 3)
        v0, v1 = max(0, int(vs.min()) - 2), min(w_c, int(vs.max()) + 3)
        if cand_artificial_border_masks is not None and cand.track_id in cand_artificial_border_masks:
            bm_src = np.asarray(cand_artificial_border_masks[cand.track_id], dtype=bool)
            if bm_src.shape == cand.shape_uv:
                culled_border_masks[cand.track_id] = bm_src[u0:u1, v0:v1]

        if (u1 - u0) < 3 or (v1 - v0) < 3:
            if cand_artificial_border_masks is not None and cand.track_id in cand_artificial_border_masks:
                culled_border_masks[cand.track_id] = np.asarray(cand_artificial_border_masks[cand.track_id], dtype=bool)
            culled.append(cand)
            continue

        # Slice optional explicit normals/tangents/masks; if unit_normal_zyx is None, compute halo
        # normals BEFORE masking `sub_in_box` so boundary vertices match unculled `B1-2` exactly.
        sub_unmasked = op10a.TrackSurface(
            track_id=cand.track_id,
            track_order_index=cand.track_order_index,
            pitch_um=cand.pitch_um,
            pos_zyx=cand.pos_zyx[u0:u1, v0:v1, :],
            mid_correction_vx=cand.mid_correction_vx[u0:u1, v0:v1],
            ct_stack=cand.ct_stack[u0:u1, v0:v1, :],
            pred_stack=cand.pred_stack[u0:u1, v0:v1, :],
            depth_offsets_vx=cand.depth_offsets_vx,
            mask_acquired=cand.mask_acquired[u0:u1, v0:v1, :],
            mask_valid_sheet=cand.mask_valid_sheet[u0:u1, v0:v1, :],
            mask_valid_interp=cand.mask_valid_interp[u0:u1, v0:v1, :],
            mask_tissue=cand.mask_tissue[u0:u1, v0:v1, :],
            sign_convention=cand.sign_convention,
            transform_version=cand.transform_version,
            lower_two_thirds_eligible=cand.lower_two_thirds_eligible,
            unit_normal_zyx=None if cand.unit_normal_zyx is None else cand.unit_normal_zyx[u0:u1, v0:v1, :],
            tangent_u_zyx=None if cand.tangent_u_zyx is None else cand.tangent_u_zyx[u0:u1, v0:v1, :],
            tangent_v_zyx=None if cand.tangent_v_zyx is None else cand.tangent_v_zyx[u0:u1, v0:v1, :],
            normal_valid_mask=None if cand.normal_valid_mask is None else cand.normal_valid_mask[u0:u1, v0:v1],
        )
        if cand.unit_normal_zyx is None:
            g_halo = op10a.compute_two_tangent_geometry(sub_unmasked)
            sub_unit_nrm = g_halo["unit_normal_zyx"]
            sub_tu = g_halo["tangent_u_zyx"]
            sub_tv = g_halo["tangent_v_zyx"]
            sub_nrm_valid = ~g_halo["degenerate_normal_mask"]
        else:
            sub_unit_nrm = sub_unmasked.unit_normal_zyx
            sub_tu = sub_unmasked.tangent_u_zyx
            sub_tv = sub_unmasked.tangent_v_zyx
            sub_nrm_valid = sub_unmasked.normal_valid_mask

        sub_in_box = in_box[u0:u1, v0:v1]
        sub_valid_sheet = sub_unmasked.mask_valid_sheet & sub_in_box[:, :, None]
        culled.append(
            op10a.TrackSurface(
                track_id=sub_unmasked.track_id,
                track_order_index=sub_unmasked.track_order_index,
                pitch_um=sub_unmasked.pitch_um,
                pos_zyx=sub_unmasked.pos_zyx,
                mid_correction_vx=sub_unmasked.mid_correction_vx,
                ct_stack=sub_unmasked.ct_stack,
                pred_stack=sub_unmasked.pred_stack,
                depth_offsets_vx=sub_unmasked.depth_offsets_vx,
                mask_acquired=sub_unmasked.mask_acquired,
                mask_valid_sheet=sub_valid_sheet,
                mask_valid_interp=sub_unmasked.mask_valid_interp,
                mask_tissue=sub_unmasked.mask_tissue,
                sign_convention=sub_unmasked.sign_convention,
                transform_version=sub_unmasked.transform_version,
                lower_two_thirds_eligible=sub_unmasked.lower_two_thirds_eligible,
                unit_normal_zyx=sub_unit_nrm,
                tangent_u_zyx=sub_tu,
                tangent_v_zyx=sub_tv,
                normal_valid_mask=sub_nrm_valid,
            )
        )

    return op10a.b1_physical_bidirectional_3d(
        target_surface=target_surface,
        all_surfaces=culled,
        component_mask=component_mask,
        ct_volume_zyx=ct_volume_zyx,
        max_search_um=max_search_um,
        max_tangential_um=max_tangential_um,
        min_tissue_support_frac=min_tissue_support_frac,
        cand_artificial_border_masks=culled_border_masks if cand_artificial_border_masks is not None else None,
    )


# =============================================================================
# 3. `A2-M2` CAUSAL REAL-CT CORRIDOR GUARD (BLOCKS SYNTHETIC ORACLE SHORTCUT)
# =============================================================================


def _select_minimax_cells_for_curve(
    guide: op10b.CorridorSurfaceGuide,
    target_curve: np.ndarray,
    *,
    budget_xy: int,
    expand_pool_to_curve: bool,
) -> list[tuple[int, int]]:
    ay, ax = guide.lattice_anchor_yx
    pool_set: set[tuple[int, int]] = set(op10b._uncapped_corridor_cells(guide))
    if expand_pool_to_curve:
        for k in range(0, len(target_curve), 2):
            py, px = target_curve[k]
            i0 = int(np.floor((py - ay - op10b.CUBE_SIZE_VOX + 1) / op10b.XY_STRIDE_VOX))
            i1 = int(np.floor((py - ay) / op10b.XY_STRIDE_VOX))
            j0 = int(np.floor((px - ax - op10b.CUBE_SIZE_VOX + 1) / op10b.XY_STRIDE_VOX))
            j1 = int(np.floor((px - ax) / op10b.XY_STRIDE_VOX))
            for ii in range(i0, i1 + 1):
                for jj in range(j0, j1 + 1):
                    pool_set.add((ii, jj))
    pool = sorted(pool_set)
    arr = np.asarray(pool, dtype=np.float64)
    y0 = ay + arr[:, 0] * op10b.XY_STRIDE_VOX
    x0 = ax + arr[:, 1] * op10b.XY_STRIDE_VOX
    my = np.minimum(target_curve[:, 0:1] - y0[None, :], (y0 + op10b.CUBE_SIZE_VOX)[None, :] - target_curve[:, 0:1])
    mx = np.minimum(target_curve[:, 1:2] - x0[None, :], (x0 + op10b.CUBE_SIZE_VOX)[None, :] - target_curve[:, 1:2])
    m_mat = np.minimum(my, mx)

    start_best = int(np.argmax(m_mat[0]))
    chosen_idx: list[int] = [start_best]
    used = {start_best}
    cur_margin = m_mat[:, start_best].copy()
    while len(chosen_idx) < min(int(budget_xy), len(pool)):
        worst_pt = int(np.argmin(cur_margin))
        new_margins = np.maximum(cur_margin[:, None], m_mat)
        uncov_before = cur_margin < 8.0
        if np.any(uncov_before):
            newly_cov = np.sum((new_margins >= 8.0) & uncov_before[:, None], axis=0)
            worst_gain = new_margins[worst_pt] - cur_margin[worst_pt]
            low_q_gain = np.mean(np.minimum(new_margins, 24.0), axis=0) - np.mean(np.minimum(cur_margin, 24.0))
            score = newly_cov * 10.0 + np.maximum(worst_gain, 0.0) * 0.25 + low_q_gain
        else:
            min_after = np.min(new_margins, axis=0)
            p05_after = np.percentile(new_margins, 5.0, axis=0)
            score = min_after * 100.0 + p05_after
        for u in used:
            score[u] = -1e12
        best_c = int(np.argmax(score))
        chosen_idx.append(best_c)
        used.add(best_c)
        cur_margin = np.maximum(cur_margin, m_mat[:, best_c])
    return [pool[i] for i in chosen_idx]


def plan_corridor_a2_m2_causal(
    guide: op10b.CorridorSurfaceGuide,
    *,
    budget_xy: int = 36,
    observed_sheet_xy_vox: Optional[np.ndarray] = None,
    max_step_jump_vox: float = 12.0,
) -> dict[str, Any]:
    """Strictly causal real-CT wrapper for `A2-M2` (`turn10b_operators.a2_m2_minimax_gap_adaptive`).

    Fixes the synthetic oracle shortcut (`turn10b_operators.py:1437`) where `moving_aperture=True`
    reads `guide.true_sheet_xy_vox` up front before cubes are acquired:
      - When `observed_sheet_xy_vox is None`, plans strictly from `guide.guide_xy_vox` only
        (`moving_aperture=False`), guaranteeing zero oracle leakage from `guide.true_sheet_xy_vox`.
      - When `observed_sheet_xy_vox` is supplied from causally acquired local CT probes/cubes,
        clamps step-to-step normal jumps to `max_step_jump_vox` (anti-track-switch safeguard)
        before planning, and evaluates realized yield honestly against `guide`.
    """
    n_pts = int(guide.guide_xy_vox.shape[0])
    if observed_sheet_xy_vox is None:
        selected_cells = _select_minimax_cells_for_curve(
            guide, guide.guide_xy_vox, budget_xy=budget_xy, expand_pool_to_curve=False
        )
        res = op10b._evaluate_corridor_plan(
            "A2_M2_CausalGuideOnly",
            guide,
            selected_cells,
            budget_xy_cells=budget_xy,
            moving_aperture=False,
        )
        res["causal_mode"] = "GUIDE_ONLY_PRE_ACQUISITION"
        res["jump_clamped_steps"] = 0
        res["oracle_true_sheet_used"] = False
        return res

    obs = np.asarray(observed_sheet_xy_vox, dtype=np.float64)
    if obs.shape != (n_pts, 2):
        raise ValueError(f"observed_sheet_xy_vox must have shape {(n_pts, 2)}, got {obs.shape}")

    # Anti-track-switch causal jump clamp relative to previous step's displacement from guide
    clamped = obs.copy()
    disp = obs - guide.guide_xy_vox
    n_clamped = 0
    prev_disp = disp[0].copy()
    for k in range(1, n_pts):
        step_delta = disp[k] - prev_disp
        step_norm = float(np.linalg.norm(step_delta))
        if step_norm > float(max_step_jump_vox):
            scale = float(max_step_jump_vox) / step_norm
            prev_disp = prev_disp + step_delta * scale
            clamped[k] = guide.guide_xy_vox[k] + prev_disp
            n_clamped += 1
        else:
            prev_disp = disp[k]

    selected_cells = _select_minimax_cells_for_curve(
        guide, clamped, budget_xy=budget_xy, expand_pool_to_curve=True
    )
    res = op10b._evaluate_corridor_plan(
        "A2_M2_CausalMovingAperture",
        guide,
        selected_cells,
        budget_xy_cells=budget_xy,
        moving_aperture=True,
    )
    res["causal_mode"] = "CAUSAL_OBSERVED_WITH_JUMP_CLAMP"
    res["jump_clamped_steps"] = int(n_clamped)
    res["max_step_jump_vox"] = float(max_step_jump_vox)
    res["oracle_true_sheet_used"] = False
    return res


# =============================================================================
# 4. `C1` PHYSICAL PIXEL-STEP WRAPPER (FIXES `step_mm = 3.0 / H` ASSUMPTION)
# =============================================================================


def classify_substrate_c1_physical_tile(
    tile: op10b.SubstrateTileFixture,
    *,
    pixel_step_mm: Optional[float] = None,
    method: Literal["M1", "M2"] = "M2",
) -> dict[str, Any]:
    """Run strictly CT-only `C1-M1`/`C1-M2` using true physical `pixel_step_mm` instead of hardcoded `3.0 / H`."""
    h, _w = tile.mask_acquired.shape
    step_mm = float(pixel_step_mm) if pixel_step_mm is not None else float(tile.voxel_pitch_um) * 1e-3
    if step_mm <= 0.0:
        raise ValueError(f"pixel_step_mm must be > 0, got {step_mm}")

    mid = tile.ct_stack.shape[0] // 2
    ct_mid = tile.ct_stack[mid].astype(np.float64)
    acq_frac = float(np.mean(tile.mask_acquired))
    stencil_valid = ndimage.binary_erosion(tile.mask_valid_interp & tile.mask_acquired, structure=np.ones((3, 3)))
    stencil_tissue = ndimage.binary_erosion(tile.mask_valid_interp & tile.mask_tissue, structure=np.ones((3, 3)))
    stencil_valid_frac = float(np.mean(stencil_valid))
    censoring_frac = float(np.mean(tile.mask_acquired & (~stencil_valid))) / max(acq_frac, 1e-9) if acq_frac > 0 else 1.0

    # Masked physical Weingarten curvature in true mm^-1 using actual `step_mm`
    n = tile.normal_zyx.astype(np.float64)
    dn_dy = np.zeros_like(n)
    dn_dx = np.zeros_like(n)
    dn_dy[:, 1:-1, :] = (n[:, 2:, :] - n[:, :-2, :]) / (2.0 * step_mm)
    dn_dx[:, :, 1:-1] = (n[:, :, 2:] - n[:, :, :-2]) / (2.0 * step_mm)
    curv_mag = np.sqrt(np.sum(dn_dy**2 + dn_dx**2, axis=0))

    if int(np.sum(stencil_tissue)) >= 16:
        curv_p95 = float(np.percentile(curv_mag[stencil_tissue], 95.0))
        n_valid = n[:, stencil_tissue]
        n_mean = np.mean(n_valid, axis=1, keepdims=True)
        n_mean /= max(float(np.linalg.norm(n_mean)), 1e-12)
        min_cos_to_mean = float(np.min(np.sum(n_valid * n_mean, axis=0)))
        n_dots_min = float(2.0 * (min_cos_to_mean**2) - 1.0)
    else:
        curv_p95 = 0.0
        n_dots_min = 1.0

    valid_sp = tile.inter_sheet_spacing_um[tile.mask_acquired & tile.mask_tissue & np.isfinite(tile.inter_sheet_spacing_um)]
    if valid_sp.size >= 16:
        compression_ratio: Optional[float] = float(np.percentile(valid_sp, 10.0)) / max(float(np.median(valid_sp)), 1e-6)
        compression_unknown = False
    else:
        compression_ratio = None
        compression_unknown = True

    # Acquired-only air topology scaled by actual `step_mm ** 2`
    air_in_acq = tile.mask_acquired & (ct_mid < 220.0) & (~tile.mask_tissue)
    obs_cavity = False
    tear_evidence = False
    min_cc_px = max(4, int(round(0.03 / (step_mm * step_mm))))
    if int(np.sum(air_in_acq)) >= min_cc_px:
        labeled, n_cc = ndimage.label(air_in_acq)
        for cid in range(1, n_cc + 1):
            cc = labeled == cid
            area_px = int(np.sum(cc))
            if area_px < min_cc_px:
                continue
            area_mm2 = float(area_px) * (step_mm * step_mm)
            ys, xs = np.where(cc)
            pts = np.stack([ys.astype(np.float64), xs.astype(np.float64)], axis=1)
            cov = np.cov(pts.T) if pts.shape[0] > 2 else np.eye(2)
            evals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-6))
            elong = float(np.sqrt(evals[-1] / evals[0]))
            if area_mm2 >= 0.35 and elong < 3.2:
                obs_cavity = True
            elif area_mm2 >= 0.06 and elong >= 3.2:
                tear_evidence = True

    if method == "M1":
        comp_fold_hit = (compression_ratio is not None) and (curv_p95 >= 1.15 and compression_ratio <= 0.78)
        has_fold = bool((curv_p95 >= 1.55) or (n_dots_min <= 0.05) or comp_fold_hit)
        if acq_frac < 0.35 or stencil_valid_frac < 0.25:
            pred = "unknown"
        elif (has_fold and obs_cavity) or (has_fold and tear_evidence) or (obs_cavity and tear_evidence):
            pred = "mixed"
        elif has_fold:
            pred = "fold"
        elif tear_evidence:
            pred = "tear"
        elif obs_cavity:
            pred = "cavity"
        else:
            pred = "intact"
        return {
            "tile_id": tile.tile_id,
            "method": "C1_M1_physical_step",
            "pixel_step_mm": round(step_mm, 6),
            "tile_physical_span_mm": round(h * step_mm, 4),
            "predicted_class": pred,
            "observable_cavity": obs_cavity,
            "stencil_valid_frac_pre": round(stencil_valid_frac, 4),
            "stencil_valid_frac_post": round(0.0 if pred == "unknown" else stencil_valid_frac, 4),
            "censoring_frac": round(censoring_frac, 4),
            "weingarten_curv_p95_mm_inv": round(curv_p95, 4),
            "compression_ratio": None if compression_ratio is None else round(compression_ratio, 4),
            "compression_unknown": bool(compression_unknown),
            "ct_only_verified": True,
        }

    # M2: Multi-scale physical normalized convolution (sigma = 0.08 mm scaled by actual `step_mm`)
    sigma_px = 0.08 / step_mm
    m_f = (tile.mask_valid_interp & tile.mask_tissue).astype(np.float64)
    w = ndimage.gaussian_filter(m_f, sigma=sigma_px)
    n_sm = np.zeros_like(n, dtype=np.float64)
    for c in range(3):
        n_sm[c] = ndimage.gaussian_filter(n[c] * m_f, sigma=sigma_px) / np.maximum(w, 1e-6)
    n_sm /= np.maximum(np.linalg.norm(n_sm, axis=0, keepdims=True), 1e-12)

    valid_core = w > 0.75
    dn_dy_s = np.zeros_like(n_sm)
    dn_dx_s = np.zeros_like(n_sm)
    dn_dy_s[:, 1:-1, :] = (n_sm[:, 2:, :] - n_sm[:, :-2, :]) / (2.0 * step_mm)
    dn_dx_s[:, :, 1:-1] = (n_sm[:, :, 2:] - n_sm[:, :, :-2]) / (2.0 * step_mm)
    curv_sm = np.sqrt(np.sum(dn_dy_s**2 + dn_dx_s**2, axis=0))
    curv_ms_p95 = float(np.percentile(curv_sm[valid_core], 95.0)) if int(np.sum(valid_core)) >= 16 else 0.0

    comp_term = 0.0 if compression_ratio is None else 0.2 * max(0.0, (0.90 - compression_ratio) / 0.35)
    b_fold = float(
        np.clip(
            0.5 * (curv_ms_p95 / 2.2)
            + 0.3 * max(0.0, (0.4 - n_dots_min) / 1.2)
            + comp_term,
            0.0,
            1.0,
        )
    )
    b_cav = 1.0 if obs_cavity else 0.0
    b_tear = 1.0 if tear_evidence else 0.0

    if acq_frac < 0.35 or stencil_valid_frac < 0.25:
        pred = "unknown"
    elif (b_fold >= 0.55 and b_cav > 0.5) or (b_fold >= 0.55 and b_tear > 0.5) or (b_cav > 0.5 and b_tear > 0.5):
        pred = "mixed"
    elif b_fold >= 0.55:
        pred = "fold"
    elif b_tear > 0.5:
        pred = "tear"
    elif b_cav > 0.5:
        pred = "cavity"
    elif 0.38 <= b_fold < 0.55 and censoring_frac > 0.35:
        pred = "unknown"
    else:
        pred = "intact"

    return {
        "tile_id": tile.tile_id,
        "method": "C1_M2_physical_step",
        "pixel_step_mm": round(step_mm, 6),
        "tile_physical_span_mm": round(h * step_mm, 4),
        "predicted_class": pred,
        "observable_cavity": obs_cavity,
        "stencil_valid_frac_pre": round(stencil_valid_frac, 4),
        "stencil_valid_frac_post": round(0.0 if pred == "unknown" else stencil_valid_frac, 4),
        "censoring_frac": round(censoring_frac, 4),
        "fold_belief": round(b_fold, 3),
        "compression_ratio": None if compression_ratio is None else round(compression_ratio, 4),
        "compression_unknown": bool(compression_unknown),
        "ct_only_verified": True,
    }


# =============================================================================
# 5. `10B -> 10A` SCHEMA HANDOFF BRIDGE (`round10.v1`)
# =============================================================================


def bridge_10b_to_10a_component_handoff(
    c1_result: Optional[Mapping[str, Any]] = None,
    c2_result: Optional[Mapping[str, Any]] = None,
) -> dict[str, Optional[dict[str, Any]]]:
    """Translate 10B `C1` (CT-only) and optional `C2` (pred-dependent) outputs into 10A `B4-2` kwargs.

    Maintains the strict `round10.v1` firewall:
      - `optional_c_ct_substrate` carries ONLY CT-derived substrate flags from `C1`.
      - `optional_c_pred_shape` carries ONLY optional prediction-dependent stroke descriptors from `C2`
        (may be `None`; `B4-2` and `D` MUST run cleanly when either or both are `None`).
    """
    opt_c1: Optional[dict[str, Any]] = None
    if c1_result is not None:
        pred_cls = str(c1_result.get("predicted_class", "unknown"))
        obs_cav = bool(c1_result.get("observable_cavity", False))
        opt_c1 = {
            "substrate_class": pred_cls,
            "observable_cavity": obs_cav,
            "fold_crest": pred_cls in ("fold", "mixed"),
            "tear": pred_cls in ("tear", "mixed"),
            "delamination_flag": bool(obs_cav or pred_cls in ("tear", "cavity", "mixed")),
            "compression_unknown": bool(c1_result.get("compression_unknown", True)),
            "stencil_censoring_frac": float(c1_result.get("censoring_frac", 0.0)),
            "fold_belief": c1_result.get("fold_belief"),
            "ct_only_verified": True,
        }

    opt_c2: Optional[dict[str, Any]] = None
    if c2_result is not None:
        desc = c2_result.get("descriptors", c2_result)
        opt_c2 = {
            "score": c2_result.get("score"),
            "abstain": bool(c2_result.get("abstain", False)),
            "connected_length_mm": desc.get("connected_length_mm"),
            "skeleton_width_median_mm": desc.get("skeleton_width_median_mm"),
            "in_exploratory_015_045mm_width_band": desc.get("in_exploratory_015_045mm_width_band"),
            "persistence_score": desc.get("persistence_score"),
            "truncated_at_boundary": desc.get("truncated_at_boundary"),
            "prediction_dependent": True,
        }

    return {
        "optional_c_ct_substrate": opt_c1,
        "optional_c_pred_shape": opt_c2,
    }


# =============================================================================
# 6. GATE 1 & GATE 2: ORIENTATION REVERSAL, PROVENANCE, 3D->2D PROJECTION &
#    JOINT FULL-COMPONENT EXCLUSIVITY HELPERS
# =============================================================================


def reverse_track_surface_orientation(
    surface: op10a.TrackSurface,
    *,
    swap_uv_axes: bool = False,
) -> op10a.TrackSurface:
    """Consistently reverse normal orientation (and optionally swap U/V axes) on a `TrackSurface`.

    Preserves exact physical 3D sample locations `p + (d_mid + k) * n`:
      - Negates `unit_normal_zyx` and `mid_correction_vx`
      - Reverses `depth_offsets_vx` with negation (`-d[::-1]`) and reverses all depth stacks `[..., ::-1]`
      - Optionally transposes spatial axes `(0, 1)` and swaps `tangent_u_zyx <-> tangent_v_zyx`.
    """
    g = op10a.compute_two_tangent_geometry(surface)
    nrm_rev = -g["unit_normal_zyx"].astype(np.float64, copy=True)
    nrm_valid = ~g["degenerate_normal_mask"]
    nrm_rev = np.where(nrm_valid[..., None], nrm_rev, np.nan)
    tu_rev = g["tangent_u_zyx"].astype(np.float64, copy=True)
    tv_rev = g["tangent_v_zyx"].astype(np.float64, copy=True)

    pos = surface.pos_zyx.astype(np.float64, copy=True)
    dmid = -surface.mid_correction_vx.astype(np.float64, copy=True)
    depths = -surface.depth_offsets_vx[::-1].astype(np.float64, copy=True)
    ct = surface.ct_stack[:, :, ::-1].copy()
    pr = surface.pred_stack[:, :, ::-1].copy()
    m_acq = surface.mask_acquired[:, :, ::-1].copy()
    m_sh = surface.mask_valid_sheet[:, :, ::-1].copy()
    m_in = surface.mask_valid_interp[:, :, ::-1].copy()
    m_ti = surface.mask_tissue[:, :, ::-1].copy()
    nv = nrm_valid.copy()

    if swap_uv_axes:
        pos = np.transpose(pos, (1, 0, 2)).copy()
        dmid = np.transpose(dmid, (1, 0)).copy()
        nrm_rev = np.transpose(nrm_rev, (1, 0, 2)).copy()
        tu_new = np.transpose(tv_rev, (1, 0, 2)).copy()
        tv_new = np.transpose(tu_rev, (1, 0, 2)).copy()
        tu_rev, tv_rev = tu_new, tv_new
        nv = np.transpose(nv, (1, 0)).copy()
        ct = np.transpose(ct, (1, 0, 2)).copy()
        pr = np.transpose(pr, (1, 0, 2)).copy()
        m_acq = np.transpose(m_acq, (1, 0, 2)).copy()
        m_sh = np.transpose(m_sh, (1, 0, 2)).copy()
        m_in = np.transpose(m_in, (1, 0, 2)).copy()
        m_ti = np.transpose(m_ti, (1, 0, 2)).copy()

    return op10a.TrackSurface(
        track_id=surface.track_id,
        track_order_index=surface.track_order_index,
        pitch_um=surface.pitch_um,
        pos_zyx=pos,
        mid_correction_vx=dmid,
        ct_stack=ct,
        pred_stack=pr,
        depth_offsets_vx=depths,
        mask_acquired=m_acq,
        mask_valid_sheet=m_sh,
        mask_valid_interp=m_in,
        mask_tissue=m_ti,
        sign_convention=f"{surface.sign_convention}_reversed" + ("_uv_swapped" if swap_uv_axes else ""),
        transform_version=surface.transform_version,
        lower_two_thirds_eligible=surface.lower_two_thirds_eligible,
        unit_normal_zyx=nrm_rev,
        tangent_u_zyx=tu_rev,
        tangent_v_zyx=tv_rev,
        normal_valid_mask=nv,
    )


def verify_surface_sampling_vs_tracing_provenance(
    surface: op10a.TrackSurface,
    sampling_coords_local_zyx: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    *,
    local_dense_pred_vol: Optional[np.ndarray] = None,
    weight_atol: float = 1e-9,
    coord_atol: float = 1e-9,
) -> dict[str, Any]:
    """Compare exact coordinates and positive-weight trilinear corners used for sampling vs B3 tracing."""
    g = op10a.compute_two_tangent_geometry(surface)
    traced = (
        g["mid_pos_zyx"][:, :, None, :]
        + surface.depth_offsets_vx[None, None, :, None] * g["unit_normal_zyx"][:, :, None, :]
    )
    sampled = np.asarray(sampling_coords_local_zyx, dtype=np.float64)
    if sampled.shape != traced.shape:
        raise ValueError(f"sampling_coords_local_zyx shape {sampled.shape} != expected {traced.shape}")

    valid_3d = surface.valid_support_3d & (~g["degenerate_normal_mask"][:, :, None])
    us, vs, ks = np.where(valid_3d)
    if us.size == 0:
        return {
            "n_valid_entries": 0,
            "max_coord_abs_diff_vx": 0.0,
            "corner_mismatch_count": 0,
            "max_weight_abs_diff": 0.0,
            "max_sample_recon_abs_diff": None,
            "passed": True,
        }

    diffs = np.abs(sampled[us, vs, ks, :] - traced[us, vs, ks, :])
    max_coord_diff = float(np.max(diffs)) if np.all(np.isfinite(diffs)) else float("inf")
    corner_mismatches = 0
    max_w_diff = 0.0
    max_recon_diff: Optional[float] = 0.0 if local_dense_pred_vol is not None else None
    nz, ny, nx = (int(vol_shape_zyx[0]), int(vol_shape_zyx[1]), int(vol_shape_zyx[2]))
    flat_pred = None if local_dense_pred_vol is None else np.asarray(local_dense_pred_vol, dtype=np.float64).reshape(-1)

    for u, v, k in zip(us.tolist(), vs.tolist(), ks.tolist()):
        cs = op10a._trilinear_source_contributors(sampled[u, v, k], (nz, ny, nx))
        ct = op10a._trilinear_source_contributors(traced[u, v, k], (nz, ny, nx))
        if cs.keys() != ct.keys():
            corner_mismatches += 1
        else:
            for vid, wv in cs.items():
                dw = abs(wv - ct[vid])
                if dw > max_w_diff:
                    max_w_diff = dw
        if flat_pred is not None and ct:
            recon = sum(wv * float(flat_pred[vid]) for vid, wv in ct.items())
            pv = float(surface.pred_stack[u, v, k])
            if np.isfinite(pv):
                dr = abs(recon - pv)
                assert max_recon_diff is not None
                if dr > max_recon_diff:
                    max_recon_diff = dr

    passed = bool(
        max_coord_diff <= coord_atol
        and corner_mismatches == 0
        and max_w_diff <= weight_atol
        and (max_recon_diff is None or max_recon_diff <= 1e-5)
    )
    return {
        "n_valid_entries": int(us.size),
        "max_coord_abs_diff_vx": max_coord_diff,
        "corner_mismatch_count": int(corner_mismatches),
        "max_weight_abs_diff": max_w_diff,
        "max_sample_recon_abs_diff": max_recon_diff,
        "passed": passed,
    }


def _bilinear_interp_strict_2d(
    arr: np.ndarray,
    valid_mask: np.ndarray,
    u_coords: np.ndarray,
    v_coords: np.ndarray,
    *,
    forbidden_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strict valid-only bilinear interpolation rejecting any positive-weight invalid/forbidden corner."""
    h, w = valid_mask.shape
    u_f = np.asarray(u_coords, dtype=np.float64)
    v_f = np.asarray(v_coords, dtype=np.float64)
    out_shape = u_f.shape
    is_vec = arr.ndim == 3
    out = np.full(out_shape + ((arr.shape[2],) if is_vec else ()), np.nan, dtype=np.float64)
    ok = np.zeros(out_shape, dtype=bool)

    in_b = np.isfinite(u_f) & np.isfinite(v_f) & (u_f >= 0.0) & (u_f <= h - 1.0) & (v_f >= 0.0) & (v_f <= w - 1.0)
    if not np.any(in_b):
        return out, ok

    uu = u_f[in_b]
    vv = v_f[in_b]
    u0 = np.floor(uu).astype(np.int64)
    v0 = np.floor(vv).astype(np.int64)
    u1 = np.minimum(u0 + 1, h - 1)
    v1 = np.minimum(v0 + 1, w - 1)
    fu = uu - u0
    fv = vv - v0
    weights = (
        (1.0 - fu) * (1.0 - fv),
        (1.0 - fu) * fv,
        fu * (1.0 - fv),
        fu * fv,
    )
    coords = ((u0, v0), (u0, v1), (u1, v0), (u1, v1))

    all_ok = np.ones(uu.shape[0], dtype=bool)
    acc = np.zeros((uu.shape[0], arr.shape[2]) if is_vec else uu.shape[0], dtype=np.float64)
    base_valid = valid_mask if forbidden_mask is None else (valid_mask & (~forbidden_mask))
    for w_k, (cu, cv) in zip(weights, coords):
        pos_w = w_k > 1e-12
        c_vals = arr[cu, cv]
        c_fin = np.all(np.isfinite(c_vals), axis=-1) if is_vec else np.isfinite(c_vals)
        all_ok &= (~pos_w) | (base_valid[cu, cv] & c_fin)
        safe_vals = np.where(c_fin[..., None] if is_vec else c_fin, c_vals, 0.0).astype(np.float64)
        acc += (w_k[:, None] if is_vec else w_k) * safe_vals

    out_flat = out[in_b]
    out_flat[all_ok] = acc[all_ok]
    out[in_b] = out_flat
    ok_flat = ok[in_b]
    ok_flat[all_ok] = True
    ok[in_b] = ok_flat
    return out, ok


def project_neighbor_to_target_physical_grid(
    surf_a: op10a.TrackSurface,
    surf_b_wide: op10a.TrackSurface,
    *,
    max_search_um: float = 350.0,
    max_tangential_um: float = 120.0,
    b_artificial_border_mask: Optional[np.ndarray] = None,
    allow_nearest_fallback_in_fit: bool = False,
    max_metric_cond: float = 1e4,
) -> dict[str, Any]:
    """Project `surf_b_wide` onto `surf_a`'s `(H_A, W_A)` physical grid via 3D nearest + 2x2 metric projection.

    Handles arbitrary unequal `(H_A, W_A) != (H_B, W_B)` crop sizes without dropping pairs.
    By default (`allow_nearest_fallback_in_fit=False`), points lacking a valid invertible
    2x2 local tangent metric are excluded from the fit grid and recorded strictly inside
    `nearest_only_diag_mask` + `diagnostics`.
    """
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b_wide)
    ha, wa = surf_a.shape_uv
    pitch = float(surf_a.pitch_um)
    max_search_vx = float(max_search_um) / pitch
    max_tang_vx = float(max_tangential_um) / pitch

    ub0 = np.full((ha, wa), np.nan, dtype=np.float64)
    vb0 = np.full((ha, wa), np.nan, dtype=np.float64)
    proj_valid = np.zeros((ha, wa), dtype=bool)
    nearest_only_diag = np.zeros((ha, wa), dtype=bool)
    ct_b_on_a = np.full((ha, wa), np.nan, dtype=np.float64)

    a_valid = surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"])
    b_valid = surf_b_wide.valid_surface_2d & (~gb["degenerate_normal_mask"])
    diag: dict[str, Any] = {
        "n_target_valid": int(np.sum(a_valid)),
        "n_neighbor_valid": int(np.sum(b_valid)),
        "n_kdtree_hits": 0,
        "n_metric_inv_ok": 0,
        "n_missing_deriv_stencil": 0,
        "n_small_metric_det": 0,
        "n_high_metric_cond": 0,
        "n_clip_1p5_hits": 0,
        "n_large_tang_residual_rejected": 0,
        "n_interp_mask_loss_rejected": 0,
        "n_metric_kept": 0,
        "n_nearest_only_diagnostic": 0,
        "allow_nearest_fallback_in_fit": bool(allow_nearest_fallback_in_fit),
        "max_metric_cond": float(max_metric_cond),
    }
    if not np.any(a_valid) or not np.any(b_valid):
        return {
            "ub0_map": ub0,
            "vb0_map": vb0,
            "proj_valid_mask": proj_valid,
            "ct_b_on_a": ct_b_on_a,
            "nearest_only_diag_mask": nearest_only_diag,
            "diagnostics": diag,
        }

    b_us, b_vs = np.where(b_valid)
    b_pts_mid = gb["mid_pos_zyx"]
    gu_b, gu_ok = op10a._masked_axis_diff(b_pts_mid, b_valid, axis=0)
    gv_b, gv_ok = op10a._masked_axis_diff(b_pts_mid, b_valid, axis=1)
    tree = cKDTree(b_pts_mid[b_us, b_vs])

    a_us, a_vs = np.where(a_valid)
    t_mid = ga["mid_pos_zyx"][a_us, a_vs]
    t_nrm = ga["unit_normal_zyx"][a_us, a_vs]
    dists, nn_idx = tree.query(t_mid, k=1, distance_upper_bound=max_search_vx)
    hit = np.isfinite(dists) & (nn_idx < b_us.size)
    diag["n_kdtree_hits"] = int(np.sum(hit))
    if np.any(hit):
        hi_a_u = a_us[hit]
        hi_a_v = a_vs[hit]
        ni = nn_idx[hit]
        bu_nn = b_us[ni]
        bv_nn = b_vs[ni]
        dp = t_mid[hit] - b_pts_mid[bu_nn, bv_nn]
        gu = gu_b[bu_nn, bv_nn]
        gv = gv_b[bu_nn, bv_nn]
        g_ok = gu_ok[bu_nn, bv_nn] & gv_ok[bu_nn, bv_nn]

        gu_s = np.where(g_ok[:, None], gu, 0.0)
        gv_s = np.where(g_ok[:, None], gv, 0.0)
        g00 = np.einsum("ij,ij->i", gu_s, gu_s)
        g01 = np.einsum("ij,ij->i", gu_s, gv_s)
        g11 = np.einsum("ij,ij->i", gv_s, gv_s)
        det = g00 * g11 - g01 * g01
        trace = g00 + g11
        disc = np.sqrt(np.maximum(0.0, (g00 - g11) ** 2 + 4.0 * g01 * g01))
        lam_max = 0.5 * (trace + disc)
        lam_min = np.maximum(0.5 * (trace - disc), 1e-18)
        cond_2x2 = lam_max / lam_min
        r0 = np.einsum("ij,ij->i", dp, gu_s)
        r1 = np.einsum("ij,ij->i", dp, gv_s)

        det_ok = g_ok & (det > 1e-8)
        cond_ok = cond_2x2 <= float(max_metric_cond)
        inv_ok = det_ok & cond_ok

        dub = np.zeros(bu_nn.shape[0], dtype=np.float64)
        dvb = np.zeros(bv_nn.shape[0], dtype=np.float64)
        raw_dub = np.zeros(bu_nn.shape[0], dtype=np.float64)
        raw_dvb = np.zeros(bv_nn.shape[0], dtype=np.float64)
        raw_dub[inv_ok] = (g11[inv_ok] * r0[inv_ok] - g01[inv_ok] * r1[inv_ok]) / det[inv_ok]
        raw_dvb[inv_ok] = (-g01[inv_ok] * r0[inv_ok] + g00[inv_ok] * r1[inv_ok]) / det[inv_ok]
        clip_hit = inv_ok & ((np.abs(raw_dub) >= 1.5) | (np.abs(raw_dvb) >= 1.5))
        dub[inv_ok] = np.clip(raw_dub[inv_ok], -1.5, 1.5)
        dvb[inv_ok] = np.clip(raw_dvb[inv_ok], -1.5, 1.5)

        ub_cand = bu_nn.astype(np.float64) + dub
        vb_cand = bv_nn.astype(np.float64) + dvb
        p_proj = b_pts_mid[bu_nn, bv_nn] + dub[:, None] * gu_s + dvb[:, None] * gv_s
        delta_res = p_proj - t_mid[hit]
        dn_res = np.einsum("ij,ij->i", delta_res, t_nrm[hit])
        tang_res = np.sqrt(np.maximum(0.0, np.sum(delta_res * delta_res, axis=-1) - dn_res * dn_res))
        tang_ok = tang_res <= max_tang_vx

        mid_d_b = int(np.argmin(np.abs(surf_b_wide.depth_offsets_vx)))
        ct_b = surf_b_wide.ct_stack[:, :, mid_d_b].astype(np.float64, copy=False)
        forb = None if b_artificial_border_mask is None else np.asarray(b_artificial_border_mask, dtype=bool)
        ct_interp, interp_ok = _bilinear_interp_strict_2d(ct_b, b_valid, ub_cand, vb_cand, forbidden_mask=forb)

        metric_keep = inv_ok & tang_ok & interp_ok
        nn_diag_hits = (~inv_ok) & tang_ok & interp_ok
        keep = (tang_ok & interp_ok) if allow_nearest_fallback_in_fit else metric_keep

        ku = hi_a_u[keep]
        kv = hi_a_v[keep]
        ub0[ku, kv] = ub_cand[keep]
        vb0[ku, kv] = vb_cand[keep]
        ct_b_on_a[ku, kv] = ct_interp[keep]
        proj_valid[ku, kv] = True

        nu_d = hi_a_u[nn_diag_hits]
        nv_d = hi_a_v[nn_diag_hits]
        nearest_only_diag[nu_d, nv_d] = True

        diag["n_metric_inv_ok"] = int(np.sum(inv_ok))
        diag["n_missing_deriv_stencil"] = int(np.sum(~g_ok))
        diag["n_small_metric_det"] = int(np.sum(g_ok & (det <= 1e-8)))
        diag["n_high_metric_cond"] = int(np.sum(det_ok & (~cond_ok)))
        diag["n_clip_1p5_hits"] = int(np.sum(clip_hit))
        diag["n_large_tang_residual_rejected"] = int(np.sum(inv_ok & (~tang_ok)))
        diag["n_interp_mask_loss_rejected"] = int(np.sum(inv_ok & tang_ok & (~interp_ok)))
        diag["n_metric_kept"] = int(np.sum(metric_keep))
        diag["n_nearest_only_diagnostic"] = int(np.sum(nn_diag_hits))

    return {
        "ub0_map": ub0,
        "vb0_map": vb0,
        "proj_valid_mask": proj_valid,
        "ct_b_on_a": ct_b_on_a,
        "nearest_only_diag_mask": nearest_only_diag,
        "diagnostics": diag,
    }


def compose_registered_neighbor_coords_uv(
    ub0_map: np.ndarray,
    vb0_map: np.ndarray,
    proj_valid_mask: np.ndarray,
    applied_shift_uv_px: Tuple[float, float],
    surf_b_shape_uv: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compose `Phi_3D(u + du, v + dv)` using strict valid-only bilinear interpolation (zero rounding)."""
    ha, wa = proj_valid_mask.shape
    hb, wb = int(surf_b_shape_uv[0]), int(surf_b_shape_uv[1])
    du, dv = float(applied_shift_uv_px[0]), float(applied_shift_uv_px[1])
    uu, vv = np.meshgrid(np.arange(ha, dtype=np.float64), np.arange(wa, dtype=np.float64), indexing="ij")
    ub_reg, ok_u = _bilinear_interp_strict_2d(ub0_map, proj_valid_mask, uu + du, vv + dv)
    vb_reg, ok_v = _bilinear_interp_strict_2d(vb0_map, proj_valid_mask, uu + du, vv + dv)
    valid = ok_u & ok_v & np.isfinite(ub_reg) & np.isfinite(vb_reg) & (ub_reg >= 0.0) & (ub_reg <= hb - 1.0) & (vb_reg >= 0.0) & (vb_reg <= wb - 1.0)
    ub_reg = np.where(valid, ub_reg, np.nan)
    vb_reg = np.where(valid, vb_reg, np.nan)
    return ub_reg, vb_reg, valid


VALID_SIDE_OUTCOMES: Tuple[str, ...] = (
    "verified_registered",
    "failed_registration",
    "insufficient_support",
    "unresolved_or_unindexed",
    "demonstrated_free_boundary",
)


def _batch_trilinear_corner_ids(
    pts_zyx: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
) -> np.ndarray:
    """Vectorized exact match to `op10a._trilinear_source_contributors` returning `(..., 8)` int64 voxel IDs (`-1` = inactive)."""
    nz, ny, nx = (int(vol_shape_zyx[0]), int(vol_shape_zyx[1]), int(vol_shape_zyx[2]))
    z = pts_zyx[..., 0]
    y = pts_zyx[..., 1]
    x = pts_zyx[..., 2]
    in_b = (
        np.isfinite(z)
        & np.isfinite(y)
        & np.isfinite(x)
        & (z >= 0.0)
        & (y >= 0.0)
        & (x >= 0.0)
        & (z <= nz - 1.0)
        & (y <= ny - 1.0)
        & (x <= nx - 1.0)
    )
    zs = np.where(in_b, z, 0.0)
    ys = np.where(in_b, y, 0.0)
    xs = np.where(in_b, x, 0.0)

    z0 = np.floor(zs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    dz = zs - z0
    dy = ys - y0
    dx = xs - x0
    z1 = np.minimum(z0 + 1, nz - 1)
    y1 = np.minimum(y0 + 1, ny - 1)
    x1 = np.minimum(x0 + 1, nx - 1)

    out = np.full(pts_zyx.shape[:-1] + (8,), -1, dtype=np.int64)
    c_i = 0
    for iz, wz in ((z0, 1.0 - dz), (z1, dz)):
        mz = in_b & (wz > 1e-12)
        for iy, wy in ((y0, 1.0 - dy), (y1, dy)):
            mzy = mz & (wy > 1e-12)
            wzy = wz * wy
            for ix, wx in ((x0, 1.0 - dx), (x1, dx)):
                act = mzy & ((wzy * wx) > 1e-12)
                if np.any(act):
                    vid = (iz * ny + iy) * nx + ix
                    out[..., c_i] = np.where(act, vid, -1)
                c_i += 1
    return out


def _compute_exclusive_stats_vectorized(
    surf_self: op10a.TrackSurface,
    sup_self_3d: np.ndarray,
    ga: Mapping[str, np.ndarray],
    us: np.ndarray,
    vs: np.ndarray,
    all_max: np.ndarray,
    da_idx: Sequence[int],
    nb_packs: Sequence[Tuple[op10a.TrackSurface, np.ndarray, Mapping[str, np.ndarray], np.ndarray, Sequence[int]]],
    vol_shape_zyx: Tuple[int, int, int],
    *,
    chunk_px: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute `(excl_max, excl_mask_flat)` bit-identically to the nested contributor loop."""
    n_elig = int(us.size)
    excl_max = np.full(n_elig, np.nan, dtype=np.float64)
    excl_flag = np.zeros(n_elig, dtype=bool)
    da_arr = np.asarray(da_idx, dtype=np.int64)
    if n_elig == 0 or da_arr.size == 0:
        return excl_max, excl_flag

    depths_self = np.asarray(surf_self.depth_offsets_vx, dtype=np.float64)[da_arr]
    mid_self_all = ga["mid_pos_zyx"][us, vs]
    nrm_self_all = ga["unit_normal_zyx"][us, vs]
    pred_self_all = np.asarray(surf_self.pred_stack, dtype=np.float64)[us, vs][:, da_arr]
    val_self_all = sup_self_3d[us, vs][:, da_arr] & np.isfinite(pred_self_all)
    fin_all = np.isfinite(all_max)

    # Precompute neighbor support eligibility at each (u, v)
    nb_ok_all = np.ones(n_elig, dtype=bool)
    for _, _, _, sup_nb, _ in nb_packs:
        nb_ok_all &= sup_nb[us, vs]

    for p0 in range(0, n_elig, chunk_px):
        p1 = min(n_elig, p0 + chunk_px)
        sub_ok = fin_all[p0:p1] & nb_ok_all[p0:p1]
        if not np.any(sub_ok):
            continue
        loc_idx = np.where(sub_ok)[0]
        g_idx = loc_idx + p0
        uc = us[g_idx]
        vc = vs[g_idx]
        m_c = int(g_idx.size)

        pts_a = mid_self_all[g_idx, None, :] + depths_self[None, :, None] * nrm_self_all[g_idx, None, :]
        a_ids = _batch_trilinear_corner_ids(pts_a, vol_shape_zyx)  # (m_c, Da, 8)
        va = val_self_all[g_idx]  # (m_c, Da)
        a_ids = np.where(va[:, :, None], a_ids, -1)

        if nb_packs:
            nb_id_parts = []
            for s_nb, sup_nb_3d, gnb, _, d_nb in nb_packs:
                d_nb_arr = np.asarray(d_nb, dtype=np.int64)
                if d_nb_arr.size == 0:
                    continue
                d_nb_off = np.asarray(s_nb.depth_offsets_vx, dtype=np.float64)[d_nb_arr]
                pred_nb = np.asarray(s_nb.pred_stack, dtype=np.float64)[uc, vc][:, d_nb_arr]
                v_nb = sup_nb_3d[uc, vc][:, d_nb_arr] & np.isfinite(pred_nb)
                pts_nb = gnb["mid_pos_zyx"][uc, vc][:, None, :] + d_nb_off[None, :, None] * gnb["unit_normal_zyx"][uc, vc][:, None, :]
                ids_nb = _batch_trilinear_corner_ids(pts_nb, vol_shape_zyx)  # (m_c, Dn, 8)
                ids_nb = np.where(v_nb[:, :, None], ids_nb, -1)
                nb_id_parts.append(ids_nb.reshape(m_c, -1))
            if nb_id_parts:
                nb_ids = np.concatenate(nb_id_parts, axis=1)  # (m_c, N_tot)
                # Fast matching: compare active a_ids against nb_ids per pixel
                any_hit = np.any(
                    (a_ids[:, :, :, None] >= 0) & (a_ids[:, :, :, None] == nb_ids[:, None, None, :]),
                    axis=-1,
                )
                disjoint = va & np.any(a_ids >= 0, axis=-1) & (~np.any(any_hit, axis=-1))
            else:
                disjoint = va & np.any(a_ids >= 0, axis=-1)
        else:
            disjoint = va & np.any(a_ids >= 0, axis=-1)

        has_ex = np.any(disjoint, axis=1)
        if np.any(has_ex):
            pc = pred_self_all[g_idx]
            masked_ex = np.where(disjoint, pc, -np.inf)
            max_ex = np.max(masked_ex, axis=1)
            gi_ok = g_idx[has_ex]
            excl_max[gi_ok] = max_ex[has_ex]
            excl_flag[gi_ok] = True

    return excl_max, excl_flag


def compute_component_joint_exclusivity(
    surf_self: op10a.TrackSurface,
    comp_mask: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    verified_aligned_neighbors: Mapping[str, op10a.TrackSurface],
    *,
    has_unregistered_contact_side: bool = False,
    side_outcomes: Optional[Mapping[str, str]] = None,
    allow_free_boundary_ownership: bool = False,
    window_half_vx: float = 2.0,
    required_stack_half_vx: int = op10a.DEFAULT_STACK_HALF_DEPTH_VX,
    min_exclusive_support_frac: float = 0.20,
) -> dict[str, Any]:
    """Compute matched-operator full-component frozen p95/mean and joint two-side exclusive p95/mean.

    Requires two explicit side outcomes (`plus_side`, `minus_side`). Never treats missing,
    unindexed, insufficient-support, or failed sides as exclusive evidence.
    """
    # Resolve both explicit side outcomes first
    resolved: dict[str, str] = {}
    if side_outcomes is not None:
        if set(side_outcomes.keys()) != {"plus_side", "minus_side"}:
            raise ValueError(f"side_outcomes must have exact keys ('plus_side', 'minus_side'), got {sorted(side_outcomes.keys())}")
        for side in ("plus_side", "minus_side"):
            st = str(side_outcomes[side])
            if st not in VALID_SIDE_OUTCOMES:
                raise ValueError(f"Invalid side outcome {st!r} for {side}; expected one of {VALID_SIDE_OUTCOMES}")
            if st == "verified_registered" and side not in verified_aligned_neighbors:
                st = "unresolved_or_unindexed"
            resolved[side] = st
    else:
        for side in ("plus_side", "minus_side"):
            if side in verified_aligned_neighbors:
                resolved[side] = "verified_registered"
            elif has_unregistered_contact_side:
                resolved[side] = "failed_registration"
            else:
                resolved[side] = "unresolved_or_unindexed"

    # Hoist 3D support once per surface (zero repeated full-mask allocations!)
    ga = op10a.compute_two_tangent_geometry(surf_self)
    sup_self_3d = surf_self.valid_support_3d
    req = np.abs(surf_self.depth_offsets_vx) <= required_stack_half_vx + 1e-6
    if np.any(req) and np.max(np.abs(surf_self.depth_offsets_vx[req])) >= required_stack_half_vx - 1e-6:
        sup_self_2d = np.all(sup_self_3d[:, :, req], axis=-1)
    else:
        sup_self_2d = np.zeros(surf_self.shape_uv, dtype=bool)
    sup_self = sup_self_2d & (~ga["degenerate_normal_mask"])
    eligible = np.asarray(comp_mask, dtype=bool) & sup_self
    n_elig = int(np.sum(eligible))
    empty_mask = np.zeros_like(eligible, dtype=bool)

    if n_elig == 0:
        return {
            "n_eligible_pixels": 0,
            "frozen_p95_same_op": None,
            "frozen_mean_same_op": None,
            "ownership_eligible": False,
            "ownership_category": "insufficient_self_support",
            "two_sided_contact_verified": False,
            "resolved_side_outcomes": resolved,
            "exclusivity_missing_reason": "no_eligible_full_stack_component_pixels",
            "joint_exclusive_pixel_count": 0,
            "retained_exclusive_pixel_frac": 0.0,
            "retained_exclusive_mass_frac": None,
            "joint_exclusive_p95": None,
            "joint_exclusive_mean": None,
            "free_boundary_exclusive_p95": None,
            "one_sided_diagnostic_side": None,
            "one_sided_diagnostic_exclusive_p95": None,
            "one_sided_diagnostic_exclusive_mean": None,
            "one_sided_diagnostic_retained_frac": None,
            "joint_two_side_exclusive_mask": empty_mask,
        }

    da_idx = op10a._select_depth_indices(surf_self.depth_offsets_vx, window_half_vx, None, surf_self.pitch_um)
    da_arr = np.asarray(da_idx, dtype=np.int64)
    us, vs = np.where(eligible)
    if da_arr.size > 0:
        pred_sel = np.asarray(surf_self.pred_stack, dtype=np.float64)[us, vs][:, da_arr]
        val_sel = sup_self_3d[us, vs][:, da_arr] & np.isfinite(pred_sel)
        any_v = np.any(val_sel, axis=1)
        all_max = np.full(n_elig, np.nan, dtype=np.float64)
        if np.any(any_v):
            all_max[any_v] = np.max(np.where(val_sel[any_v], pred_sel[any_v], -np.inf), axis=1)
    else:
        all_max = np.full(n_elig, np.nan, dtype=np.float64)

    fin_all = np.isfinite(all_max)
    frozen_p95 = float(np.percentile(all_max[fin_all], 95.0)) if np.any(fin_all) else None
    frozen_mean = float(np.mean(all_max[fin_all])) if np.any(fin_all) else None
    tot_mass = float(np.sum(all_max[fin_all])) if np.any(fin_all) else 0.0

    def _build_nb_pack(side_key: str) -> Tuple[op10a.TrackSurface, np.ndarray, Mapping[str, np.ndarray], np.ndarray, Sequence[int]]:
        s_nb = verified_aligned_neighbors[side_key]
        sup_nb_3d = s_nb.valid_support_3d
        gnb = op10a.compute_two_tangent_geometry(s_nb)
        req_nb = np.abs(s_nb.depth_offsets_vx) <= required_stack_half_vx + 1e-6
        if np.any(req_nb) and np.max(np.abs(s_nb.depth_offsets_vx[req_nb])) >= required_stack_half_vx - 1e-6:
            sup_nb_2d = np.all(sup_nb_3d[:, :, req_nb], axis=-1)
        else:
            sup_nb_2d = np.zeros(s_nb.shape_uv, dtype=bool)
        sup_nb = sup_nb_2d & (~gnb["degenerate_normal_mask"])
        d_nb = op10a._select_depth_indices(s_nb.depth_offsets_vx, window_half_vx, None, s_nb.pitch_um)
        return (s_nb, sup_nb_3d, gnb, sup_nb, d_nb)

    outcomes_vals = set(resolved.values())
    incomplete_states = {"failed_registration", "insufficient_support", "unresolved_or_unindexed"}
    if outcomes_vals & incomplete_states:
        if "failed_registration" in outcomes_vals:
            miss_reason = "unidentifiable_neighbor_ct_registration"
        elif "insufficient_support" in outcomes_vals:
            miss_reason = "insufficient_neighbor_side_support"
        else:
            miss_reason = "unresolved_or_unindexed_side"

        one_side: Optional[str] = None
        one_p95: Optional[float] = None
        one_mean: Optional[float] = None
        one_frac: Optional[float] = None
        verified_sides = [s for s in ("plus_side", "minus_side") if resolved[s] == "verified_registered"]
        if len(verified_sides) == 1:
            one_side = verified_sides[0]
            nb_one = [_build_nb_pack(one_side)]
            ex_m1, _ = _compute_exclusive_stats_vectorized(
                surf_self, sup_self_3d, ga, us, vs, all_max, da_idx, nb_one, vol_shape_zyx
            )
            fin1 = np.isfinite(ex_m1)
            n1 = int(np.sum(fin1))
            one_frac = round(float(n1 / n_elig), 6)
            if n1 > 0:
                one_mean = round(float(np.mean(ex_m1[fin1])), 6)
                if (n1 / n_elig) >= min_exclusive_support_frac:
                    one_p95 = round(float(np.percentile(ex_m1[fin1], 95.0)), 6)

        return {
            "n_eligible_pixels": n_elig,
            "frozen_p95_same_op": None if frozen_p95 is None else round(frozen_p95, 6),
            "frozen_mean_same_op": None if frozen_mean is None else round(frozen_mean, 6),
            "ownership_eligible": False,
            "ownership_category": "incomplete_side_evidence",
            "two_sided_contact_verified": False,
            "resolved_side_outcomes": resolved,
            "exclusivity_missing_reason": miss_reason,
            "joint_exclusive_pixel_count": 0,
            "retained_exclusive_pixel_frac": 0.0,
            "retained_exclusive_mass_frac": None,
            "joint_exclusive_p95": None,
            "joint_exclusive_mean": None,
            "free_boundary_exclusive_p95": None,
            "one_sided_diagnostic_side": one_side,
            "one_sided_diagnostic_exclusive_p95": one_p95,
            "one_sided_diagnostic_exclusive_mean": one_mean,
            "one_sided_diagnostic_retained_frac": one_frac,
            "joint_two_side_exclusive_mask": empty_mask,
        }

    verified_sides = [s for s in ("plus_side", "minus_side") if resolved[s] == "verified_registered"]
    nb_packs = [_build_nb_pack(s) for s in verified_sides]
    excl_max, excl_flag = _compute_exclusive_stats_vectorized(
        surf_self, sup_self_3d, ga, us, vs, all_max, da_idx, nb_packs, vol_shape_zyx
    )
    excl_mask = np.zeros_like(eligible, dtype=bool)
    excl_mask[us[excl_flag], vs[excl_flag]] = True

    fin_ex = np.isfinite(excl_max)
    n_ex = int(np.sum(fin_ex))
    ex_px_frac = float(n_ex / n_elig)
    ex_mass = float(np.sum(excl_max[fin_ex])) if n_ex > 0 else 0.0
    ex_mass_frac = None if tot_mass <= 1e-12 else float(ex_mass / tot_mass)

    has_free_boundary = "demonstrated_free_boundary" in outcomes_vals
    if has_free_boundary:
        fb_p95 = float(np.percentile(excl_max[fin_ex], 95.0)) if (ex_px_frac >= min_exclusive_support_frac and n_ex > 0) else None
        fb_mean = float(np.mean(excl_max[fin_ex])) if n_ex > 0 else None
        return {
            "n_eligible_pixels": n_elig,
            "frozen_p95_same_op": None if frozen_p95 is None else round(frozen_p95, 6),
            "frozen_mean_same_op": None if frozen_mean is None else round(frozen_mean, 6),
            "ownership_eligible": bool(allow_free_boundary_ownership and fb_p95 is not None),
            "ownership_category": "demonstrated_free_boundary_separate",
            "two_sided_contact_verified": False,
            "resolved_side_outcomes": resolved,
            "exclusivity_missing_reason": "demonstrated_free_boundary_separate_category" if not allow_free_boundary_ownership else (None if fb_p95 is not None else "depleted_free_boundary_exclusive_support"),
            "joint_exclusive_pixel_count": n_ex,
            "retained_exclusive_pixel_frac": round(ex_px_frac, 6),
            "retained_exclusive_mass_frac": None if ex_mass_frac is None else round(ex_mass_frac, 6),
            "joint_exclusive_p95": round(fb_p95, 6) if (allow_free_boundary_ownership and fb_p95 is not None) else None,
            "joint_exclusive_mean": round(fb_mean, 6) if (allow_free_boundary_ownership and fb_mean is not None) else None,
            "free_boundary_exclusive_p95": None if fb_p95 is None else round(fb_p95, 6),
            "one_sided_diagnostic_side": None,
            "one_sided_diagnostic_exclusive_p95": None,
            "one_sided_diagnostic_exclusive_mean": None,
            "one_sided_diagnostic_retained_frac": None,
            "joint_two_side_exclusive_mask": excl_mask,
        }

    if ex_px_frac >= min_exclusive_support_frac and n_ex > 0:
        ex_p95: Optional[float] = float(np.percentile(excl_max[fin_ex], 95.0))
        ex_mean: Optional[float] = float(np.mean(excl_max[fin_ex]))
        miss_reason = None
        own_ok = True
    else:
        ex_p95 = None
        ex_mean = float(np.mean(excl_max[fin_ex])) if n_ex > 0 else None
        miss_reason = "depleted_joint_exclusive_support"
        own_ok = False

    return {
        "n_eligible_pixels": n_elig,
        "frozen_p95_same_op": None if frozen_p95 is None else round(frozen_p95, 6),
        "frozen_mean_same_op": None if frozen_mean is None else round(frozen_mean, 6),
        "ownership_eligible": own_ok,
        "ownership_category": "two_sided_verified_contact",
        "two_sided_contact_verified": True,
        "resolved_side_outcomes": resolved,
        "exclusivity_missing_reason": miss_reason,
        "joint_exclusive_pixel_count": n_ex,
        "retained_exclusive_pixel_frac": round(ex_px_frac, 6),
        "retained_exclusive_mass_frac": None if ex_mass_frac is None else round(ex_mass_frac, 6),
        "joint_exclusive_p95": None if ex_p95 is None else round(ex_p95, 6),
        "joint_exclusive_mean": None if ex_mean is None else round(ex_mean, 6),
        "free_boundary_exclusive_p95": None,
        "one_sided_diagnostic_side": None,
        "one_sided_diagnostic_exclusive_p95": None,
        "one_sided_diagnostic_exclusive_mean": None,
        "one_sided_diagnostic_retained_frac": None,
        "joint_two_side_exclusive_mask": excl_mask,
    }
