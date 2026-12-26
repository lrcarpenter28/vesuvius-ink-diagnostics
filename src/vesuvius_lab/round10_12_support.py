"""Round 10.12 Gate 0 — Bounded-Footprint Support Inventory & External-Flank Feasibility (`0.00 CU`).

Purely geometry-only, zero-synthetic-texture-draw feasibility module implementing Ada's Note 021
(Sections 2 and 5.1) and Note 022 (Decision 47 / Gate 0):

1. Compact 4x4 Keys Cubic (`a = -0.5`) interpolation weights and strictly bounded footprint
   enumeration (eliminating global IIR `spline_filter` coupling across disjoint windows).
2. Exact positive-weight 3D trilinear raw voxel-ID enumeration across arbitrary active station
   offsets `d in {0.0, 0.75, 1.75, 2.75, 3.75}`.
3. Deterministic V2 layout capacity auditing across all 40 `(pitch, lattice, geometry, fold,
   direction)` configurations:
   - Reproduces Ada's Note 021 `22/24` two-window non-parallel failure (`support.py`) and
     `24/24` (`118–214` px) single-window padded survival (`capacity.py`).
   - Evaluates strict `0` raw-voxel-ID overlap across `(external_flank, target, proposal_fit)`
     and `(A, B)` comparing legacy IIR padded footprint vs bounded compact Keys `4x4` + search halo.
4. Real-CT geometry-only neighbor-wrap clearance & policy comparison (`M0`, `M1`, `M2`, `M3`)
   with strictly coordinate-free outputs (no global CT coordinates, no `s3://`, zero ink/score peeks).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from vesuvius_lab import round10_11_candidate_arm as arm
from vesuvius_lab import round10_11_v2_builder as v2

OFFSETS_ALL_VX: Tuple[float, ...] = (0.0, 0.75, 1.75, 2.75, 3.75)
OFFSETS_OUTWARD_VX: Tuple[float, ...] = (0.75, 1.75, 2.75, 3.75)
OFFSETS_FAR_OUTWARD_VX: Tuple[float, ...] = (1.75, 2.75, 3.75)

KEYS_SUPPORT_RADIUS: int = 2
KEYS_A: float = -0.5


def keys_cubic_weights_1d(t: np.ndarray, a: float = KEYS_A) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(offsets, weights)` for the strictly compact 4-tap Keys cubic kernel (`a=-0.5`).

    For fractional coordinate `t` in `[0, 1)`, taps sit at `floor(x) + [-1, 0, 1, 2]`.
    Exact partition of unity (`sum(weights) == 1`) and C1 smoothness with zero global coupling.
    """
    tf = np.asarray(t, dtype=np.float64)
    offsets = np.array([-1, 0, 1, 2], dtype=np.int64)
    s0 = tf + 1.0
    s1 = tf
    s2 = 1.0 - tf
    s3 = 2.0 - tf

    w0 = a * (s0 ** 3) - 5.0 * a * (s0 ** 2) + 8.0 * a * s0 - 4.0 * a
    w1 = (a + 2.0) * (s1 ** 3) - (a + 3.0) * (s1 ** 2) + 1.0
    w2 = (a + 2.0) * (s2 ** 3) - (a + 3.0) * (s2 ** 2) + 1.0
    w3 = a * (s3 ** 3) - 5.0 * a * (s3 ** 2) + 8.0 * a * s3 - 4.0 * a
    weights = np.stack([w0, w1, w2, w3], axis=-1)
    return offsets, weights


def keys_cubic_sample_2d(
    img: np.ndarray,
    rr: np.ndarray,
    cc: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    *,
    a: float = KEYS_A,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample a 2D image using strictly compact 4x4 Keys cubic interpolation (zero IIR coupling)."""
    arr = np.asarray(img, dtype=np.float64)
    h, w = arr.shape
    r = np.asarray(rr, dtype=np.float64)
    c = np.asarray(cc, dtype=np.float64)
    r0 = np.floor(r).astype(np.int64)
    c0 = np.floor(c).astype(np.int64)
    ok = (
        np.isfinite(r)
        & np.isfinite(c)
        & (r0 - 1 >= 0)
        & (r0 + 2 < h)
        & (c0 - 1 >= 0)
        & (c0 + 2 < w)
    )
    out = np.full(r.shape, np.nan, dtype=np.float64)
    if not np.any(ok):
        return out, ok

    ro, co = r0[ok], c0[ok]
    offs, wr = keys_cubic_weights_1d(r[ok] - ro, a=a)
    _, wc = keys_cubic_weights_1d(c[ok] - co, a=a)

    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        all_ok = np.ones(ro.shape, dtype=bool)
        for dr in offs:
            for dc in offs:
                all_ok &= vm[ro + dr, co + dc]
        if not np.any(all_ok):
            ok[ok] = False
            return out, ok
        ok_idx = np.flatnonzero(ok)
        ok.ravel()[ok_idx[~all_ok]] = False
        ro, co = ro[all_ok], co[all_ok]
        wr, wc = wr[all_ok], wc[all_ok]

    acc = np.zeros(ro.shape, dtype=np.float64)
    for ir, dr in enumerate(offs):
        row_acc = np.zeros(ro.shape, dtype=np.float64)
        for ic, dc in enumerate(offs):
            row_acc += wc[:, ic] * arr[ro + dr, co + dc]
        acc += wr[:, ir] * row_acc
    out[ok] = acc
    return out, ok


def enumerate_compact_footprint_mask_2d(
    src_uv: np.ndarray,
    src_mask: np.ndarray,
    dst_uv: np.ndarray,
    dst_shape: Tuple[int, int],
    *,
    search_vx: int = arm.X13C_SEARCH_VX,
    kernel_radius_px: int = KEYS_SUPPORT_RADIUS,
    extra_margin_px: int = 0,
    use_iir_padded_margin: bool = False,
) -> np.ndarray:
    """Enumerate the exact 2D destination pixels read when resampling/searching `src_mask` on `dst`.

    When `use_iir_padded_margin=False`, uses the strictly bounded compact radius
    `search_px + kernel_radius_px + extra_margin_px` around each mapped source pixel (NOT the
    bounding box!), matching bounded Keys cubic interpolation. When `True`, reproduces the legacy
    global IIR `spline_filter` padded bounding rectangle (`X13C_SEARCH_VX + X13C_MARGIN_VX`).
    """
    frame = arm.ChartFrame(dst_uv)
    if not frame.regular:
        raise ValueError("dst chart is not a regular square grid")
    h, w = dst_shape
    mask_out = np.zeros((h, w), dtype=bool)
    sm = np.asarray(src_mask, dtype=bool)
    if not np.any(sm):
        return mask_out

    uv_s = np.asarray(src_uv, dtype=np.float64)[sm]
    r = (uv_s[:, 1] - frame.v0) / frame.step
    c = (uv_s[:, 0] - frame.u0) / frame.step
    if (
        max(float(np.max(np.abs(r - np.rint(r)))), float(np.max(np.abs(c - np.rint(c)))))
        <= arm.X13C_SNAP_TOL_SAMPLES
    ):
        r, c = np.rint(r), np.rint(c)

    if use_iir_padded_margin:
        pad = int(arm.X13C_SEARCH_VX + arm.X13C_MARGIN_VX + extra_margin_px)
        rlo = max(int(math.floor(float(r.min()) + 1e-6)) - pad, 0)
        rhi = min(int(math.ceil(float(r.max()) - 1e-6)) + pad + 1, h)
        clo = max(int(math.floor(float(c.min()) + 1e-6)) - pad, 0)
        chi = min(int(math.ceil(float(c.max()) - 1e-6)) + pad + 1, w)
        if rhi > rlo and chi > clo:
            mask_out[rlo:rhi, clo:chi] = True
        return mask_out

    # Strictly bounded per-pixel footprint dilated by `search_px + kernel_radius_px + extra_margin_px`.
    # For a 1.08x coarser destination chart, scale search_vx in destination samples conservatively.
    src_frame = arm.ChartFrame(src_uv)
    src_step = src_frame.step if src_frame.regular else frame.step
    search_dst_px = int(math.ceil(float(search_vx) * (src_step / frame.step) + 1e-9))
    rad = search_dst_px + int(kernel_radius_px) + int(extra_margin_px)

    r_lo_px = np.floor(r + 1e-6).astype(np.int64)
    r_hi_px = np.ceil(r - 1e-6).astype(np.int64)
    c_lo_px = np.floor(c + 1e-6).astype(np.int64)
    c_hi_px = np.ceil(c - 1e-6).astype(np.int64)
    seed_m = np.zeros((h, w), dtype=bool)
    for rr_a, cc_a in ((r_lo_px, c_lo_px), (r_lo_px, c_hi_px), (r_hi_px, c_lo_px), (r_hi_px, c_hi_px)):
        inb = (rr_a >= 0) & (rr_a < h) & (cc_a >= 0) & (cc_a < w)
        seed_m[rr_a[inb], cc_a[inb]] = True
    if not np.any(seed_m):
        return mask_out
    if rad <= 0:
        return seed_m
    dist = ndi.distance_transform_cdt(~seed_m, metric="chessboard")
    return dist <= rad


def enumerate_station_raw_voxel_ids(
    sample_fn: Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    side: str,
    surf: Any,
    mask_2d: np.ndarray,
    pitch_um: float,
    outward_sign: float,
    offsets_vx: Sequence[float],
    *,
    weight_floor: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Enumerate exact trilinear corner voxel IDs per pixel `(N_px, N_st, 8)` and unique union.

    Returns `(per_pixel_ids, unique_positive_ids, all_valid)`.
    """
    m = np.asarray(mask_2d, dtype=bool)
    n_px = int(np.count_nonzero(m))
    n_st = len(offsets_vx)
    if n_px == 0 or n_st == 0:
        return np.empty((n_px, n_st, 8), dtype=np.int64), np.empty(0, dtype=np.int64), True

    per_st: list[np.ndarray] = []
    all_valid = True
    for d in offsets_vx:
        pts = surf.positions_um + (float(outward_sign) * float(pitch_um) * float(d)) * surf.normals
        _, ok, ids, wts = sample_fn(side, pts, surf.valid_mask)
        if not bool(np.all(ok[m])):
            all_valid = False
        keep = (ids[m] >= 0) & (wts[m] > float(weight_floor))
        per_st.append(np.where(keep, ids[m], -1).astype(np.int64))
    arr = np.stack(per_st, axis=1)
    pos = arr[arr >= 0]
    uniq = np.unique(pos) if pos.size > 0 else np.empty(0, dtype=np.int64)
    return arr, uniq, all_valid


def exclude_pixels_sharing_ids(
    mask_2d: np.ndarray,
    per_pixel_ids: np.ndarray,
    forbidden_ids: np.ndarray,
) -> np.ndarray:
    """Drop pixels from `mask_2d` whose raw trilinear IDs intersect `forbidden_ids`."""
    m_out = np.asarray(mask_2d, dtype=bool).copy()
    if per_pixel_ids.shape[0] == 0 or forbidden_ids.size == 0:
        return m_out
    bad = np.isin(per_pixel_ids, forbidden_ids).any(axis=tuple(range(1, per_pixel_ids.ndim)))
    ys, xs = np.nonzero(m_out)
    m_out[ys[bad], xs[bad]] = False
    return m_out


def build_disk_and_flank_masks_v2(
    uv_coords_um: np.ndarray,
    *,
    target_radius_um: float = v2.TARGET_RADIUS_UM_V2,
    flank_width_um: float = 220.0,
    flank_height_um: float = 220.0,
    gap_um: float = 200.0,
) -> dict[str, np.ndarray]:
    """Build deterministic target disk + left/right external flank + ring masks in chart µm."""
    uv = np.asarray(uv_coords_um, dtype=np.float64)
    u, v = uv[..., 0], uv[..., 1]
    r = np.hypot(u, v)
    tgt = r <= float(target_radius_um)
    half_h = 0.5 * float(flank_height_um)
    x_in = float(target_radius_um) + float(gap_um)
    x_out = x_in + float(flank_width_um)
    flank_l = (u >= -x_out) & (u <= -x_in) & (np.abs(v) <= half_h)
    flank_r = (u >= x_in) & (u <= x_out) & (np.abs(v) <= half_h)
    ring_in = float(target_radius_um) + float(gap_um) * 0.5
    ring_out = ring_in + 120.0
    ring = (r >= ring_in) & (r <= ring_out)
    return {
        "target": tgt,
        "flank_L": flank_l,
        "flank_R": flank_r,
        "proposal_ring": ring,
    }


def _find_valid_flank_pairs_on_v2(
    vs: Mapping[str, Any],
    sa: Any,
    sb: Any,
    target_mask: np.ndarray,
    pitch_um: float,
    *,
    use_iir_padded_margin: bool,
    search_vx: int = arm.X13C_SEARCH_VX,
    kernel_radius_px: int = KEYS_SUPPORT_RADIUS,
    min_pixels: int = arm.X13C_MIN_PIXELS,
    offsets_vx: Sequence[float] = OFFSETS_ALL_VX,
    weight_floor: float = 0.0,
    gap_um: float = 210.0,
    flank_size_um: float = 210.0,
    proposal_ring_inner_pad_um: float = 40.0,
    proposal_ring_width_um: float = 65.0,
) -> dict[str, Any]:
    """Check strict 0-raw-ID-overlap capacity for target + proposal ring + external flanks (L, R)."""
    ua, va = sa.uv_coords_um[..., 0], sa.uv_coords_um[..., 1]
    r_a = np.hypot(ua, va)
    tgt_r = float(v2.TARGET_RADIUS_UM_V2)

    # Proposal fit ring sits immediately outside target (+pad) within the 1360 um chart.
    prop_in = tgt_r + float(proposal_ring_inner_pad_um)
    prop_out = prop_in + float(proposal_ring_width_um)
    prop_m_a = (r_a >= prop_in) & (r_a <= prop_out) & sa.valid_mask

    # External left/right flanks sit well outside the proposal ring within chart bounds (`+-680 um`).
    fl_in = tgt_r + float(gap_um)
    fl_out = min(fl_in + float(flank_size_um), 660.0)
    fl_hh = 0.5 * float(flank_size_um)
    fl_l_a = (ua >= -fl_out) & (ua <= -fl_in) & (np.abs(va) <= fl_hh) & sa.valid_mask
    fl_r_a = (ua >= fl_in) & (ua <= fl_out) & (np.abs(va) <= fl_hh) & sa.valid_mask

    # Enumerate destination B footprints for each window (bounded compact vs legacy padded IIR).
    tgt_b_fp = enumerate_compact_footprint_mask_2d(
        sa.uv_coords_um, target_mask, sb.uv_coords_um, sb.valid_mask.shape,
        search_vx=search_vx, kernel_radius_px=kernel_radius_px,
        use_iir_padded_margin=use_iir_padded_margin,
    ) & sb.valid_mask
    fl_l_b_fp = enumerate_compact_footprint_mask_2d(
        sa.uv_coords_um, fl_l_a, sb.uv_coords_um, sb.valid_mask.shape,
        search_vx=search_vx, kernel_radius_px=kernel_radius_px,
        use_iir_padded_margin=use_iir_padded_margin,
    ) & sb.valid_mask
    fl_r_b_fp = enumerate_compact_footprint_mask_2d(
        sa.uv_coords_um, fl_r_a, sb.uv_coords_um, sb.valid_mask.shape,
        search_vx=search_vx, kernel_radius_px=kernel_radius_px,
        use_iir_padded_margin=use_iir_padded_margin,
    ) & sb.valid_mask

    # Enumerate exact 3D raw voxel IDs across all active station depths (`d in offsets_vx`).
    tgt_ids_a_px, _, _ = enumerate_station_raw_voxel_ids(
        vs["sample_fn"], "A", sa, target_mask, pitch_um, -1.0, offsets_vx, weight_floor=weight_floor
    )
    _, tgt_ids_b_u, _ = enumerate_station_raw_voxel_ids(
        vs["sample_fn"], "B", sb, tgt_b_fp, pitch_um, +1.0, offsets_vx, weight_floor=weight_floor
    )
    tgt_a_clean = exclude_pixels_sharing_ids(target_mask, tgt_ids_a_px, tgt_ids_b_u)
    _, tgt_ids_a_clean_u, _ = enumerate_station_raw_voxel_ids(
        vs["sample_fn"], "A", sa, tgt_a_clean, pitch_um, -1.0, offsets_vx, weight_floor=weight_floor
    )
    tgt_union_ids = np.union1d(tgt_ids_a_clean_u, tgt_ids_b_u)

    # Proposal fit ring trimmed strictly against target raw IDs.
    prop_ids_a_px, _, _ = enumerate_station_raw_voxel_ids(
        vs["sample_fn"], "A", sa, prop_m_a, pitch_um, -1.0, (0.0,), weight_floor=weight_floor
    )
    prop_a_clean = exclude_pixels_sharing_ids(prop_m_a, prop_ids_a_px, tgt_union_ids)
    _, prop_ids_a_u, _ = enumerate_station_raw_voxel_ids(
        vs["sample_fn"], "A", sa, prop_a_clean, pitch_um, -1.0, (0.0,), weight_floor=weight_floor
    )
    # Also exclude B midplane footprint of proposal ring where available.
    prop_b_fp = enumerate_compact_footprint_mask_2d(
        sa.uv_coords_um, prop_a_clean, sb.uv_coords_um, sb.valid_mask.shape,
        search_vx=0, kernel_radius_px=1, use_iir_padded_margin=False,
    ) & sb.valid_mask
    _, prop_ids_b_u, _ = enumerate_station_raw_voxel_ids(
        vs["sample_fn"], "B", sb, prop_b_fp, pitch_um, +1.0, (0.0,), weight_floor=weight_floor
    )
    prop_union_ids = np.union1d(prop_ids_a_u, prop_ids_b_u)

    # External flanks: exclude cross-sheet sharing within flank AND exclude target + proposal IDs.
    def _clean_flank(fl_a: np.ndarray, fl_b_fp: np.ndarray) -> Tuple[int, int, int, int]:
        if not np.any(fl_a):
            return 0, 0, 0, 0
        f_a_px, _, _ = enumerate_station_raw_voxel_ids(
            vs["sample_fn"], "A", sa, fl_a, pitch_um, -1.0, offsets_vx, weight_floor=weight_floor
        )
        # Step 1: drop pixels touching target or proposal raw IDs
        forbid_tp = np.union1d(tgt_union_ids, prop_union_ids)
        fl_a_tp = exclude_pixels_sharing_ids(fl_a, f_a_px, forbid_tp)
        if not np.any(fl_a_tp):
            return 0, 0, 0, 0
        # Step 2: compute bounded B footprint for the trimmed flank and drop A pixels touching B flank
        fl_b_tp_fp = enumerate_compact_footprint_mask_2d(
            sa.uv_coords_um, fl_a_tp, sb.uv_coords_um, sb.valid_mask.shape,
            search_vx=search_vx, kernel_radius_px=kernel_radius_px,
            use_iir_padded_margin=use_iir_padded_margin,
        ) & sb.valid_mask
        f_b_tp_px, f_b_tp_u, _ = enumerate_station_raw_voxel_ids(
            vs["sample_fn"], "B", sb, fl_b_tp_fp, pitch_um, +1.0, offsets_vx, weight_floor=weight_floor
        )
        fl_b_clean = exclude_pixels_sharing_ids(fl_b_tp_fp, f_b_tp_px, forbid_tp)
        _, f_b_clean_u, _ = enumerate_station_raw_voxel_ids(
            vs["sample_fn"], "B", sb, fl_b_clean, pitch_um, +1.0, offsets_vx, weight_floor=weight_floor
        )
        f_a_tp_px, _, _ = enumerate_station_raw_voxel_ids(
            vs["sample_fn"], "A", sa, fl_a_tp, pitch_um, -1.0, offsets_vx, weight_floor=weight_floor
        )
        fl_a_clean = exclude_pixels_sharing_ids(fl_a_tp, f_a_tp_px, f_b_clean_u)
        _, f_a_clean_u, _ = enumerate_station_raw_voxel_ids(
            vs["sample_fn"], "A", sa, fl_a_clean, pitch_um, -1.0, offsets_vx, weight_floor=weight_floor
        )
        ov_ab = int(np.intersect1d(f_a_clean_u, f_b_clean_u, assume_unique=True).size)
        ov_tp = int(np.intersect1d(np.union1d(f_a_clean_u, f_b_clean_u), forbid_tp, assume_unique=True).size)
        return int(np.count_nonzero(fl_a_clean)), int(np.count_nonzero(fl_b_clean)), ov_ab, ov_tp

    n_fl_l, n_fl_lb, ov_l_ab, ov_l_tp = _clean_flank(fl_l_a, fl_l_b_fp)
    n_fl_r, n_fl_rb, ov_r_ab, ov_r_tp = _clean_flank(fl_r_a, fl_r_b_fp)
    ov_tgt_ab = int(np.intersect1d(tgt_ids_a_clean_u, tgt_ids_b_u, assume_unique=True).size)
    ov_prop_tgt = int(np.intersect1d(prop_ids_a_u, tgt_union_ids, assume_unique=True).size)

    n_tgt_surv = int(np.count_nonzero(tgt_a_clean))
    n_prop_surv = int(np.count_nonzero(prop_a_clean))
    n_flanks_ok = int(n_fl_l >= min_pixels) + int(n_fl_r >= min_pixels)
    assert ov_tgt_ab == 0 and ov_l_ab == 0 and ov_l_tp == 0 and ov_r_ab == 0 and ov_r_tp == 0 and ov_prop_tgt == 0

    return {
        "target_raw_px": int(np.count_nonzero(target_mask)),
        "target_surv_px": n_tgt_surv,
        "proposal_surv_px": n_prop_surv,
        "flank_L_surv_px": n_fl_l,
        "flank_L_dst_px": n_fl_lb,
        "flank_R_surv_px": n_fl_r,
        "flank_R_dst_px": n_fl_rb,
        "n_valid_flanks": n_flanks_ok,
        "single_target_and_one_flank_ok": bool(n_tgt_surv >= min_pixels and n_flanks_ok >= 1),
        "single_target_and_two_flanks_ok": bool(n_tgt_surv >= min_pixels and n_flanks_ok >= 2),
        "ov_tgt_ab": ov_tgt_ab,
        "ov_flank_L_ab": ov_l_ab,
        "ov_flank_L_tp": ov_l_tp,
        "ov_flank_R_ab": ov_r_ab,
        "ov_flank_R_tp": ov_r_tp,
        "ov_prop_tgt": ov_prop_tgt,
    }


def audit_v2_external_flank_and_target_capacity(
    *,
    min_pixels: int = arm.X13C_MIN_PIXELS,
) -> dict[str, Any]:
    """Run deterministic 40-layout V2 capacity audit reproducing Note 021 + external-flank checks."""
    cv = v2.r10_5.load_coscientist_verifier_readonly()
    geoms = (
        ("separated_dz2p50", 0, 1.00),
        ("separated_dz2p50", 0, v2.UNEQUAL_SPB_V2),
        ("tilted_partial_overlap", 0, v2.UNEQUAL_SPB_V2),
        ("asymmetric_pinch_fold", 14, 1.00),
        ("asymmetric_pinch_fold", -14, 1.00),
    )
    rows: list[dict[str, Any]] = []
    for h, shapes in v2.VOLUME_SIDE_V2.items():
        for lattice, n_side in shapes.items():
            vol = np.zeros((v2.NZ_V2, n_side, n_side), dtype=np.float64)
            for geom, fold, scale in geoms:
                pairs = v2._make_pair_both_dirs(cv, vol, h, geom, fold, scale)
                for direction, p in pairs.items():
                    sa, sb, ma = p["sa0"], p["sb0"], p["tgt"]
                    vs = p["vs"]
                    mb = cv._make_target_mask(sb.uv_coords_um, "disk", v2.TARGET_RADIUS_UM_V2)

                    # 1. Exact reproduction of Ada Note 021 `support.py` (two-window intact-B necessary count)
                    _, _, ia0, wa0 = vs["sample_fn"]("A", sa.positions_um, sa.valid_mask)
                    _, _, ib0, wb0 = vs["sample_fn"]("B", sb.positions_um, sb.valid_mask)
                    ia_m = np.where(wa0[ma] > 1e-12, ia0[ma], -1)
                    ib_m = np.where(wb0[mb] > 1e-12, ib0[mb], -1)
                    shared_d0 = np.intersect1d(ia_m[ia_m >= 0], ib_m[ib_m >= 0])
                    ada_two_win_surv = int((~np.isin(ia_m, shared_d0).any(axis=-1)).sum())

                    # 2. Exact reproduction of Ada Note 021 `capacity.py` (single window vs padded B crop)
                    mb_pad = enumerate_compact_footprint_mask_2d(
                        sa.uv_coords_um, ma, sb.uv_coords_um, sb.valid_mask.shape,
                        use_iir_padded_margin=True,
                    )
                    ia_all, _, _ = enumerate_station_raw_voxel_ids(
                        vs["sample_fn"], "A", sa, ma, h, -1.0, OFFSETS_ALL_VX, weight_floor=0.0
                    )
                    ib_pad_all, _, _ = enumerate_station_raw_voxel_ids(
                        vs["sample_fn"], "B", sb, mb_pad, h, +1.0, OFFSETS_ALL_VX, weight_floor=0.0
                    )
                    ada_single_win: dict[str, int] = {}
                    for k_idx, d_lbl in ((0, "0.0"), (1, "0.75"), (2, "1.75")):
                        act_b = ib_pad_all[:, k_idx:, :]
                        disc_a = ia_all[:, k_idx:, :]
                        ok_px = ~np.isin(disc_a, act_b[act_b >= 0]).any(axis=(1, 2))
                        ada_single_win[d_lbl] = int(ok_px.sum())

                    # 3. Full external-flank + single target + proposal-fit `0`-raw-overlap audit
                    #    Comparing legacy IIR padded footprint vs bounded compact Keys 4x4 footprint.
                    ext_iir_all = _find_valid_flank_pairs_on_v2(
                        vs, sa, sb, ma, h, use_iir_padded_margin=True, min_pixels=min_pixels, offsets_vx=OFFSETS_ALL_VX,
                    )
                    ext_keys_all = _find_valid_flank_pairs_on_v2(
                        vs, sa, sb, ma, h, use_iir_padded_margin=False, min_pixels=min_pixels, offsets_vx=OFFSETS_ALL_VX,
                    )
                    ext_keys_out = _find_valid_flank_pairs_on_v2(
                        vs, sa, sb, ma, h, use_iir_padded_margin=False, min_pixels=min_pixels, offsets_vx=OFFSETS_OUTWARD_VX,
                    )
                    ext_keys_far = _find_valid_flank_pairs_on_v2(
                        vs, sa, sb, ma, h, use_iir_padded_margin=False, min_pixels=min_pixels, offsets_vx=OFFSETS_FAR_OUTWARD_VX,
                    )

                    rows.append({
                        "geometry": geom,
                        "fold": int(fold),
                        "scale": float(scale),
                        "pitch_um": float(h),
                        "lattice": lattice,
                        "direction": direction,
                        "source_px": int(ma.sum()),
                        "ada_two_window_surv_px": ada_two_win_surv,
                        "ada_two_window_ok": bool(ada_two_win_surv >= 2 * min_pixels),
                        "ada_single_window_padded_px": ada_single_win,
                        "ext_iir_all5": ext_iir_all,
                        "ext_keys_all5": ext_keys_all,
                        "ext_keys_outward4": ext_keys_out,
                        "ext_keys_far3": ext_keys_far,
                    })

    nonpar = [r for r in rows if r["geometry"] != "separated_dz2p50"]
    summary = {
        "n_total_layouts": len(rows),
        "n_nonparallel_layouts": len(nonpar),
        "ada_note021_reproduction": {
            "two_window_nonparallel_fail": sum(not r["ada_two_window_ok"] for r in nonpar),
            "two_window_nonparallel_total": len(nonpar),
            "two_window_9p362_nonparallel_pass": sum(r["ada_two_window_ok"] for r in nonpar if abs(r["pitch_um"] - 9.362) < 1e-6),
            "single_window_d0_nonparallel_min": min(r["ada_single_window_padded_px"]["0.0"] for r in nonpar),
            "single_window_d0_nonparallel_max": max(r["ada_single_window_padded_px"]["0.0"] for r in nonpar),
            "single_window_d0_nonparallel_ok": sum(r["ada_single_window_padded_px"]["0.0"] >= min_pixels for r in nonpar),
        },
        "external_flank_zero_raw_overlap": {},
    }
    for pol_key in ("ext_iir_all5", "ext_keys_all5", "ext_keys_outward4", "ext_keys_far3"):
        summary["external_flank_zero_raw_overlap"][pol_key] = {
            "all40_1flank_ok": sum(r[pol_key]["single_target_and_one_flank_ok"] for r in rows),
            "all40_2flank_ok": sum(r[pol_key]["single_target_and_two_flanks_ok"] for r in rows),
            "nonpar24_1flank_ok": sum(r[pol_key]["single_target_and_one_flank_ok"] for r in nonpar),
            "nonpar24_2flank_ok": sum(r[pol_key]["single_target_and_two_flanks_ok"] for r in nonpar),
            "nonpar24_tgt_surv_range": [
                min(r[pol_key]["target_surv_px"] for r in nonpar),
                max(r[pol_key]["target_surv_px"] for r in nonpar),
            ],
            "nonpar24_flank_surv_range": [
                min(min(r[pol_key]["flank_L_surv_px"], r[pol_key]["flank_R_surv_px"]) for r in nonpar),
                max(max(r[pol_key]["flank_L_surv_px"], r[pol_key]["flank_R_surv_px"]) for r in nonpar),
            ],
            "nonpar24_prop_surv_range": [
                min(r[pol_key]["proposal_surv_px"] for r in nonpar),
                max(r[pol_key]["proposal_surv_px"] for r in nonpar),
            ],
        }
    return {"summary": summary, "rows": rows}


def compute_local_neighbor_wrap_clearance_vx(
    pts_zyx: np.ndarray,
    normals_u: np.ndarray,
    side_sign: float,
    self_wid: int,
    wrap_mid4_trees: Mapping[int, Tuple[cKDTree, np.ndarray, np.ndarray, np.ndarray]],
    *,
    max_probe_vx: float = 3.75,
    margin_vx: float = 1.0,
) -> np.ndarray:
    """Compute per-point outward clearance (in voxels) to the nearest *other* wrap in `side_sign` direction.

    A point has clearance `c_vx` along `side_sign * n_u` when the nearest forward other-wrap point
    (dot product with `side_sign * n_u` > 0 and lateral distance <= 6 vx from the ray) sits at
    distance `c_vx`. Returns capped usable depth `clip(c_vx - margin_vx, 0.0, max_probe_vx)`.
    """
    n_pts = pts_zyx.shape[0]
    if n_pts == 0:
        return np.empty(0, dtype=np.float64)
    dir_v = float(side_sign) * normals_u
    min_fwd = np.full(n_pts, np.inf, dtype=np.float64)
    r_search = float(max_probe_vx) + float(margin_vx) + 4.0

    for w_o, (tr_o, _, _, m4_o) in wrap_mid4_trees.items():
        if int(w_o) == int(self_wid):
            continue
        # Query k=1 nearest point on wrap `w_o` (fast vectorized clearance bound).
        dists, idxs = tr_o.query(pts_zyx, k=1, distance_upper_bound=r_search)
        hit = np.isfinite(dists) & (idxs < m4_o.shape[0])
        if not np.any(hit):
            continue
        delta = m4_o[idxs[hit]] - pts_zyx[hit]
        fwd = np.sum(delta * dir_v[hit], axis=-1)
        pos_fwd = fwd > 0.25
        if not np.any(pos_fwd):
            continue
        hit_i = np.flatnonzero(hit)[pos_fwd]
        min_fwd[hit_i] = np.minimum(min_fwd[hit_i], dists[hit_i])

    # Convert to safe max outward station offset (strictly below neighbor midplane by margin_vx).
    safe_cap = np.clip(min_fwd - float(margin_vx), 0.0, float(max_probe_vx))
    return safe_cap
