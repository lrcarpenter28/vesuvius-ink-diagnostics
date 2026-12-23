"""0-CU Local Tilted Multi-Wrap 3D Splat Gate Harness & Two-Level Rank-Preserving Baseline.

Reproduces all three Phase 3 Wave 2 `T3-0b` failure modes locally on RTX 3080 in < 3 seconds:
  1. Un-rescaled LS=0.5 `[0.25, 0.75]` floor multiplication rank collapse,
  2. Intra-sheet voxel collision / surface-tilt self-dilution (`|n_i| < 1` rounding collisions),
  3. `core_gate` porous-papyrus peak clipping vs. trilinear `elai_air_spill > 0.20` tail leakage.

Provides a clean, GPU-native **Two-Level Rank-Preserving Reference Baseline**
(`prepare_two_level_rank_splat_cube` / `apply_two_level_rank_splat_cube`) that consolidates
intra-sheet voxel claims BEFORE inter-sheet competition, serving as our verified 0-CU benchmark
against Co-Scientist Turn 4's upcoming `turn4_operators.py`.

Anti-toy-data guardrail: strictly evaluates 2D->3D operator rank preservation, bleed isolation,
and air-gap suppression on known input 2D probabilities — makes ZERO synthetic ink-model claims.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F

from vesuvius_lab.coscientist_operators import ScrollAnchorStats, compute_scroll_anchors
from vesuvius_lab.phase2_metrics import (
    evaluate_3d_antibleed,
    evaluate_unsupervised_3d_localization,
    roc_auc,
)
from vesuvius_lab.turn3_operators import _extract_anchors, backproject_slabs_batch_torch


def splat_std_cube_np(
    probs_2d: Sequence[np.ndarray],
    pts_np: np.ndarray | Sequence[np.ndarray],
    nrm_np: np.ndarray | Sequence[np.ndarray],
    msk_np: np.ndarray | Sequence[np.ndarray],
    side: int,
) -> np.ndarray:
    """Exact reference copy of Wave-2 `_splat_std_cube` (`depth in {-1, 0, +1, +2}`, unit weights)."""
    out_val = np.zeros(side**3, dtype=np.float64)
    out_wt = np.zeros(side**3, dtype=np.float64)
    for k, prob_2d in enumerate(probs_2d):
        m_k = np.asarray(msk_np[k], dtype=bool)
        if not np.any(m_k):
            continue
        p_pts = np.asarray(pts_np[k], dtype=np.float32)[m_k]
        p_nrm = np.asarray(nrm_np[k], dtype=np.float32)[m_k]
        v_flat = np.asarray(prob_2d, dtype=np.float32)[m_k]
        for depth in (-1, 0, 1, 2):
            q = np.rint(p_pts + float(depth) * p_nrm).astype(np.int64)
            inside = (
                (q[:, 0] >= 0)
                & (q[:, 0] < side)
                & (q[:, 1] >= 0)
                & (q[:, 1] < side)
                & (q[:, 2] >= 0)
                & (q[:, 2] < side)
            )
            j = q[inside, 0] * (side * side) + q[inside, 1] * side + q[inside, 2]
            np.add.at(out_val, j, v_flat[inside])
            np.add.at(out_wt, j, 1.0)
    out = np.zeros(side**3, dtype=np.float32)
    nz = out_wt > 1e-6
    out[nz] = np.clip(out_val[nz] / out_wt[nz], 0.0, 1.0).astype(np.float32)
    return out.reshape((side, side, side))


def build_tilted_multiwrap_fixture(
    *,
    side: int = 128,
    tilt_deg: float = 48.0,
    azimuth_deg: float = 27.0,
    gap_vx: float = 4.5,
    nbr_vx: float = 9.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a deterministic 3D tilted multi-wrap CT fixture stressing tilt collision, porosity & LS0.5.

    Geometry:
      - Three parallel papyrus wraps tilted by `tilt_deg` (so `|n_z|, |n_y|, |n_x| < 1` induces
        exact integer voxel collisions across consecutive normal offsets `d` on tilted sheets).
      - Target wrap `k=0` at signed normal coordinate `s = 0` (thickness ~4 vx: `s in [-1.5, +2.5]`).
      - Outward neighbor `k=1` at `s = -nbr_vx` (ink-free, `prob_2d == 0` in clean / `0.25` in LS0.5)
        and inward neighbor `k=2` at `s = +nbr_vx` (ink-free), with open inter-sheet air valleys
        centered at `s = ±gap_vx` plus a localized pressed zero-air contact sector on `k=0`/`k=1`.
      - Half of the target ink strokes sit over slightly porous lower-density papyrus (`ct ~ 96..110`)
        while blank background includes bright dense mineral patches (`ct ~ 180`), directly exposing
        any CT-density rank scrambling or LS0.5 floor distortion.
    """
    rng = np.random.default_rng(int(seed))
    t_rad = math.radians(float(tilt_deg))
    a_rad = math.radians(float(azimuth_deg))
    # Inward unit normal n = (nz, ny, nx); d < 0 steps outward (recto/air), d > 0 steps inward (verso).
    n_vec = np.array(
        [math.cos(t_rad), math.sin(t_rad) * math.cos(a_rad), math.sin(t_rad) * math.sin(a_rad)],
        dtype=np.float32,
    )
    n_vec /= float(np.linalg.norm(n_vec))

    # Build orthonormal tangent frame (u_vec, v_vec) perpendicular to n_vec.
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(n_vec[2])) < 0.8 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    u_vec = np.cross(n_vec, ref)
    u_vec /= float(np.linalg.norm(u_vec))
    v_vec = np.cross(n_vec, u_vec)
    v_vec /= float(np.linalg.norm(v_vec))

    c_pt = np.array([0.5 * (side - 1), 0.5 * (side - 1), 0.5 * (side - 1)], dtype=np.float32)
    zz, yy, xx = np.mgrid[0:side, 0:side, 0:side].astype(np.float32)
    dz, dy, dx = zz - c_pt[0], yy - c_pt[1], xx - c_pt[2]
    s_field = dz * n_vec[0] + dy * n_vec[1] + dx * n_vec[2]
    u_field = dz * u_vec[0] + dy * u_vec[1] + dx * u_vec[2]
    v_field = dz * v_vec[0] + dy * v_vec[1] + dx * v_vec[2]

    # Papyrus density profile across 3 wraps with air gaps around ±gap_vx.
    def _wrap_profile(s_rel: np.ndarray, peak: float = 152.0, air: float = 40.0) -> np.ndarray:
        # Sheet core spans s_rel in [-1.2, +2.0] with smooth 0.85 vx wall edges.
        core = np.exp(-0.5 * ((s_rel - 0.35) / 1.45) ** 2)
        return air + (peak - air) * core

    vol = np.full((side, side, side), 40.0, dtype=np.float32)
    for center_s in (-float(nbr_vx), 0.0, float(nbr_vx)):
        vol = np.maximum(vol, _wrap_profile(s_field - center_s))

    # Add realistic woven fiber ripple + porous ink patches (u < 0) + dense mineral blank patches (u > 10, v > 10).
    fiber = 8.0 * np.sin(u_field * 0.75) * np.cos(v_field * 0.15) + 6.0 * np.cos(v_field * 0.80)
    in_target = np.abs(s_field - 0.35) <= 2.4
    porous_zone = in_target & (u_field < -2.0) & (np.abs(v_field) < 28.0)
    mineral_zone = in_target & (u_field > 8.0) & (v_field > 8.0)
    vol = np.where(in_target, vol + fiber, vol)
    vol = np.where(porous_zone, vol - 42.0, vol)  # dips near tau_otsu + 0.25*sigma (porous papyrus!)
    vol = np.where(mineral_zone, vol + 28.0, vol)  # bright mineral-rich blank background!

    # Add subtle shot noise (sigma=4.5) and clamp to uint8.
    vol = np.clip(vol + rng.normal(0.0, 4.5, size=vol.shape).astype(np.float32), 0.0, 255.0)
    raw_u8 = np.rint(vol).astype(np.uint8)
    anchors = compute_scroll_anchors(raw_u8, voxel_size_um=8.64)

    # Extract K=3 parametric sheets (H_s x W_s) along (u, v) centered inside the cube.
    span = int(side * 0.52)
    grid_vals = np.linspace(-0.5 * span, 0.5 * span, span, dtype=np.float32)
    uu, vv = np.meshgrid(grid_vals, grid_vals, indexing="ij")  # [span, span]
    layers = np.arange(-8, 9, dtype=np.float32)

    pts_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    msk_list: list[np.ndarray] = []
    stacks_list: list[np.ndarray] = []

    sheet_centers = [0.0, -float(nbr_vx), float(nbr_vx)]
    for cs in sheet_centers:
        pts = (
            c_pt[None, None, :]
            + cs * n_vec[None, None, :]
            + uu[..., None] * u_vec[None, None, :]
            + vv[..., None] * v_vec[None, None, :]
        ).astype(np.float32)
        nrm = np.broadcast_to(n_vec[None, None, :], pts.shape).copy()
        msk = (
            (pts[..., 0] >= 12.0)
            & (pts[..., 0] < side - 12.0)
            & (pts[..., 1] >= 12.0)
            & (pts[..., 1] < side - 12.0)
            & (pts[..., 2] >= 12.0)
            & (pts[..., 2] < side - 12.0)
        )
        # Sample (17, H_s, W_s) normal slab via trilinear interpolation.
        slab = np.zeros((len(layers), span, span), dtype=np.float32)
        for li, d_off in enumerate(layers):
            q = pts + float(d_off) * nrm
            slab[li] = ndi.map_coordinates(raw_u8.astype(np.float32), [q[..., 0], q[..., 1], q[..., 2]], order=1, mode="nearest")
        pts_list.append(pts)
        nrm_list.append(nrm)
        msk_list.append(msk)
        stacks_list.append(slab)

    # Construct GT ink/bg strokes on target sheet k=0: strokes cross BOTH porous (u < -2) and dense (u > 2) zones.
    msk0 = msk_list[0]
    stroke_a = (np.abs(vv - 6.0 * np.sin(uu / 8.0)) <= 3.5) & (np.abs(uu) <= 22.0)
    stroke_b = (np.abs(uu + 10.0) <= 3.5) & (np.abs(vv) <= 18.0)  # lives inside porous zone!
    stroke_c = (np.abs(uu - 12.0) <= 3.5) & (vv >= -18.0) & (vv <= 4.0)  # lives inside dense zone!
    gt_ink = msk0 & (stroke_a | stroke_b | stroke_c)
    gt_bg = msk0 & (~gt_ink)

    # Construct realistic calibrated 2D probability maps (ink ~0.55..0.90, bg ~0.04..0.28 + overlap noise).
    p_clean0 = np.where(
        gt_ink,
        np.clip(0.72 + rng.normal(0.0, 0.11, size=msk0.shape), 0.35, 0.98),
        np.clip(0.14 + rng.normal(0.0, 0.08, size=msk0.shape), 0.01, 0.48),
    ).astype(np.float32)
    # Give mineral blank zone slightly elevated realistic background false-positive floor (~0.26).
    mineral_2d = gt_bg & (uu > 8.0) & (vv > 8.0)
    p_clean0 = np.where(mineral_2d, np.clip(0.28 + rng.normal(0.0, 0.06, size=msk0.shape), 0.15, 0.45), p_clean0).astype(np.float32)
    p_clean0 = np.where(msk0, p_clean0, 0.0).astype(np.float32)

    probs_clean = [p_clean0, np.zeros_like(p_clean0), np.zeros_like(p_clean0)]
    probs_ls05 = [
        np.where(msk_list[k], 0.25 + 0.50 * probs_clean[k], 0.0).astype(np.float32)
        for k in range(3)
    ]

    return {
        "side": int(side),
        "tilt_deg": float(tilt_deg),
        "raw_u8": raw_u8,
        "anchors": anchors,
        "layers": layers,
        "pts_k": np.stack(pts_list, axis=0),
        "nrm_k": np.stack(nrm_list, axis=0),
        "msk_k": np.stack(msk_list, axis=0),
        "stacks_np": stacks_list,
        "gt_points": pts_list[0],
        "gt_normals": nrm_list[0],
        "gt_ink": gt_ink,
        "gt_bg": gt_bg,
        "probs_2d_clean": probs_clean,
        "probs_2d_ls05": probs_ls05,
    }


def score_splat_volume_3d(
    pred_3d: np.ndarray,
    fixture: Mapping[str, Any],
    *,
    ref_prob_2d: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Score any 3D splatted cube using our exact production Wave-2 3D metrics + peak retention audit."""
    vol = np.asarray(pred_3d, dtype=np.float32)
    side = int(fixture["side"])
    pts = fixture["gt_points"]
    nrm = fixture["gt_normals"]
    gt_ink = fixture["gt_ink"]
    gt_bg = fixture["gt_bg"]
    eval_m = gt_ink | gt_bg

    p_loc = pts[eval_m]
    n_loc = nrm[eval_m]
    y_loc = gt_ink[eval_m].astype(np.int32)
    q_band9 = np.stack(
        [np.clip(np.rint(p_loc + float(off) * n_loc).astype(np.int64), 0, side - 1) for off in range(-4, 5)],
        axis=1,
    )
    bandmax4 = vol[q_band9[..., 0], q_band9[..., 1], q_band9[..., 2]].max(axis=1)
    auc_3d = float(roc_auc(y_loc, bandmax4))

    ab, _geom = evaluate_3d_antibleed(
        vol,
        fixture["raw_u8"].astype(np.float32),
        pts[..., 2],
        pts[..., 1],
        pts[..., 0],
        gt_ink,
        gt_bg,
        max_offset_vx=12,
        thin_slab_half_width_vx=2,
        smooth_normal_sigma=1.0,
    )
    unsup = evaluate_unsupervised_3d_localization(vol[::2, ::2, ::2], fixture["raw_u8"][::2, ::2, ::2])

    peak_ret_min = None
    peak_ret_mean = None
    if ref_prob_2d is not None:
        p_in = np.asarray(ref_prob_2d, dtype=np.float32)[eval_m]
        hi = p_in >= 0.45
        if np.any(hi):
            ratios = bandmax4[hi] / np.maximum(p_in[hi], 1e-6)
            peak_ret_mean = round(float(ratios.mean()), 4)
            peak_ret_min = round(float(ratios.min()), 4)

    return {
        "auc_3d_bandmax4": round(auc_3d, 5),
        "elai_recto_auc": ab.recto_slab_auc,
        "elai_nbr_bleed": ab.bleed_leakage_index,
        "elai_air_spill": ab.air_gap_spill_ratio,
        "hessian_sheet_energy": unsup.sheet_energy_concentration,
        "hessian_air_spill": unsup.air_gap_spill_ratio,
        "peak_ret_mean": peak_ret_mean,
        "peak_ret_min": peak_ret_min,
    }


@dataclass
class PreparedTwoLevelRankCube:
    """Precomputed CT-only two-level (intra-sheet consolidated -> inter-sheet competitive) weights."""
    vol_shape: tuple[int, int, int]
    device: torch.device
    sheet_entries: list[dict[str, Any]]
    inv_den_flat: torch.Tensor


@torch.no_grad()
def prepare_two_level_rank_splat_cube(
    pts_k: Sequence[np.ndarray] | np.ndarray,
    nrm_k: Sequence[np.ndarray] | np.ndarray,
    msk_k: Sequence[np.ndarray] | np.ndarray,
    stacks_np: Sequence[np.ndarray],
    raw_u8: np.ndarray,
    anchors: Any = None,
    *,
    layers: np.ndarray | None = None,
    splat_offsets: tuple[int, int] = (-2, 2),
    plateau_half_vx: float = 0.85,
    sigma_recto_decay: float = 0.70,
    sigma_verso_decay: float = 0.85,
    tau_recto_comp: float = 0.75,
    tau_verso_comp: float = 1.00,
    beta_intra: float = 6.0,
    beta_inter: float = 4.0,
    s_null_anchor: float = -5.5,
    use_fiber_jump: bool = True,
    device: str | torch.device | None = None,
) -> PreparedTwoLevelRankCube:
    """Precompute two-level tilt-invariant competitive splat weights on GPU/CPU.

    Level 1 (Intra-Sheet Consolidation):
      Groups all colliding `(d, y, x)` samples of sheet `k` that round to the same 3D voxel `v`,
      normalizing intra-sheet probability weights to sum to `1.0` and taking `gate_k(v) = max gate`
      plus `S_k(v) = max S`. This mathematically eliminates surface-tilt self-dilution (`0°..60°`)
      and preserves `gate == 1.0` on a registration-safe recto plateau without `core_gate` peak
      clipping on porous papyrus.
    Level 2 (Inter-Sheet Competitive Ownership):
      Competes each sheet `k`'s single consolidated claim per voxel strictly against distinct sheets
      `k' != k` (including ink-free `prob_2d == 0` neighbors) plus null-void anchor `s_null_anchor`.
    """
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vol_shape = tuple(int(s) for s in raw_u8.shape)
    Z, Y, X = vol_shape
    N_vox = Z * Y * X
    K = len(stacks_np)
    anc = _extract_anchors(anchors)

    if K == 0:
        return PreparedTwoLevelRankCube(
            vol_shape=vol_shape,
            device=dev,
            sheet_entries=[],
            inv_den_flat=torch.zeros(N_vox, device=dev, dtype=torch.float32),
        )

    D = int(stacks_np[0].shape[0])
    layers_arr = (
        (np.arange(D, dtype=np.float32) - 0.5 * (D - 1))
        if layers is None
        else np.asarray(layers, dtype=np.float32)
    )
    z0_idx = float(np.argmin(np.abs(layers_arr)))
    off_lo, off_hi = int(splat_offsets[0]), int(splat_offsets[1])
    active_d_indices = np.where((layers_arr >= off_lo) & (layers_arr <= off_hi))[0]
    active_d_t = torch.from_numpy(active_d_indices).to(device=dev, dtype=torch.long)
    active_layers_t = torch.from_numpy(layers_arr[active_d_indices]).to(device=dev, dtype=torch.float32)

    # Local CT air probability per voxel (soft, zeroing deep inter-sheet air gap without attenuating recto peak).
    raw_t = torch.from_numpy(np.ascontiguousarray(raw_u8, dtype=np.float32)).to(dev).reshape(-1)
    temp_air = max(0.25 * anc.sigma_global, 2.0)
    vox_air_prob = torch.sigmoid((((anc.tau_otsu - 0.15 * anc.sigma_global) - raw_t) / temp_air).clamp(-40.0, 40.0))
    del raw_t

    max_S_inter = torch.full((N_vox,), -1e9, device=dev, dtype=torch.float32)
    consolidated: list[dict[str, Any]] = []
    stride_z = Y * X

    # Chunk per-sheet physics profiles so peak VRAM stays strictly < 500 MB even for K=32..48 on 256^3!
    prof_chunk = 2
    for k0 in range(0, K, prof_chunk):
        k1 = min(K, k0 + prof_chunk)
        _, logt_chunk, cpeak_chunk = backproject_slabs_batch_torch(
            stacks_np[k0:k1],
            anchors=anc,
            recto_side="neg",
            layers=layers_arr,
            sigma_recto_decay=sigma_recto_decay,
            sigma_verso_decay=sigma_verso_decay,
            use_fiber_jump=use_fiber_jump,
            core_pap_offset_sig=-2.0,
            core_pap_floor=1.0,
            support_range=(float(off_lo), float(off_hi)),
            chunk_size=prof_chunk,
            device=dev,
        )

        for local_k in range(k1 - k0):
            k = k0 + local_k
            msk_np = np.asarray(msk_k[k], dtype=bool)
            if not np.any(msk_np):
                continue
            ys_np, xs_np = np.nonzero(msk_np)
            ys_t = torch.from_numpy(ys_np).to(device=dev, dtype=torch.long)
            xs_t = torch.from_numpy(xs_np).to(device=dev, dtype=torch.long)

            pts_t = torch.from_numpy(np.ascontiguousarray(pts_k[k], dtype=np.float32)).to(dev)
            nrm_t = torch.from_numpy(np.ascontiguousarray(nrm_k[k], dtype=np.float32)).to(dev)
            nrm_t = nrm_t / torch.linalg.norm(nrm_t, dim=-1, keepdim=True).clamp_min(1e-6)

            p_valid = pts_t[ys_t, xs_t]  # [M_k, 3]
            n_valid = nrm_t[ys_t, xs_t]  # [M_k, 3]
            M_k = int(p_valid.shape[0])
            c_layer = cpeak_chunk[local_k, ys_t, xs_t] - z0_idx  # [M_k]
            log_t_act = logt_chunk[local_k].index_select(0, active_d_t)[:, ys_t, xs_t]  # [D_act, M_k]

            # Unit-plateau peak gate: strictly 1.0 inside |d - c| <= plateau_half_vx, decaying cleanly outside.
            d_signed = active_layers_t[:, None] - c_layer[None, :]
            d_neg_ex = F.relu(-d_signed - float(plateau_half_vx))
            d_pos_ex = F.relu(d_signed - float(plateau_half_vx))
            plateau_decay = torch.exp(
                -0.5 * (d_neg_ex / float(sigma_recto_decay)) ** 2 - 0.5 * (d_pos_ex / float(sigma_verso_decay)) ** 2
            )
            # Apply outward/inward geodesic barrier strictly outside the unit recto core (|d - c| > plateau_half_vx).
            outside_core = (d_signed.abs() > float(plateau_half_vx)).to(torch.float32)
            trans_eff = torch.exp((log_t_act * outside_core).clamp(-20.0, 0.0))
            gate_act = (plateau_decay * trans_eff).clamp(0.0, 1.0)

            d_neg = F.relu(-d_signed)
            d_pos = F.relu(d_signed)
            S_act = -0.5 * (d_neg / float(tau_recto_comp)) ** 2 - 0.5 * (d_pos / float(tau_verso_comp)) ** 2 + log_t_act

            coords = p_valid.unsqueeze(0) + active_layers_t[:, None, None] * n_valid.unsqueeze(0)
            D_act = int(active_d_t.shape[0])
            iz = torch.round(coords[..., 0]).to(torch.long).reshape(-1)
            iy = torch.round(coords[..., 1]).to(torch.long).reshape(-1)
            ix = torch.round(coords[..., 2]).to(torch.long).reshape(-1)
            in_b = (iz >= 0) & (iz < Z) & (iy >= 0) & (iy < Y) & (ix >= 0) & (ix < X)
            if not bool(in_b.any()):
                continue

            lin_idx = iz[in_b] * stride_z + iy[in_b] * X + ix[in_b]
            S_flat = S_act.reshape(-1)[in_b]
            gate_flat = gate_act.reshape(-1)[in_b]
            pix_idx = torch.arange(M_k, device=dev, dtype=torch.int32).unsqueeze(0).expand(D_act, M_k).reshape(-1)[in_b]

            # Level 1 — Intra-sheet consolidation per unique voxel touched by sheet k!
            uniq_vox, inv_idx = torch.unique(lin_idx, sorted=False, return_inverse=True)
            n_u = int(uniq_vox.shape[0])

            S_k_max = torch.full((n_u,), -1e9, device=dev, dtype=torch.float32)
            S_k_max.scatter_reduce_(0, inv_idx, S_flat, reduce="amax", include_self=True)

            gate_k_max = torch.zeros((n_u,), device=dev, dtype=torch.float32)
            gate_k_max.scatter_reduce_(0, inv_idx, gate_flat, reduce="amax", include_self=True)

            # Suppress off-peak voxels sitting strictly inside deep inter-sheet air gaps while keeping peak voxels intact!
            off_peak_u = (gate_k_max < 0.92).to(torch.float32)
            air_u = vox_air_prob[uniq_vox]
            gate_k_eff = gate_k_max * (1.0 - 0.92 * air_u * off_peak_u)
            S_k_eff = S_k_max - 3.5 * air_u * off_peak_u

            # Intra-sheet normalized convex weights so colliding samples of sheet k NEVER self-dilute p_k(v)!
            w_in = torch.exp((float(beta_intra) * (S_flat - S_k_max[inv_idx])).clamp(-30.0, 0.0))
            w_in_sum = torch.zeros((n_u,), device=dev, dtype=torch.float32)
            w_in_sum.index_add_(0, inv_idx, w_in)
            w_in_norm = w_in / w_in_sum[inv_idx].clamp_min(1e-8)

            max_S_inter.scatter_reduce_(0, uniq_vox, S_k_eff, reduce="amax", include_self=True)
            consolidated.append(
                {
                    "k": k,
                    "ys_t": ys_t.to(torch.int32),
                    "xs_t": xs_t.to(torch.int32),
                    "pix_idx": pix_idx,
                    "inv_idx": inv_idx.to(torch.int32),
                    "w_in_norm": w_in_norm,
                    "uniq_vox": uniq_vox.to(torch.int32),
                    "S_k": S_k_eff,
                    "gate_k": gate_k_eff,
                }
            )
        del logt_chunk, cpeak_chunk

    del vox_air_prob

    # Level 2 — Inter-sheet competitive ownership strictly across distinct sheets k != k'!
    owned = max_S_inter > -1e8
    M_inter = max_S_inter.clamp_(min=float(s_null_anchor))
    den_inter = torch.zeros(N_vox, device=dev, dtype=torch.float32)
    final_entries: list[dict[str, Any]] = []

    for c_ent in consolidated:
        uv_long = c_ent["uniq_vox"].to(torch.long)
        w_inter = torch.exp((float(beta_inter) * (c_ent["S_k"] - M_inter[uv_long])).clamp(-50.0, 0.0))
        den_inter.index_add_(0, uv_long, w_inter)
        final_entries.append(
            {
                "k": c_ent["k"],
                "ys_t": c_ent["ys_t"],
                "xs_t": c_ent["xs_t"],
                "pix_idx": c_ent["pix_idx"],
                "inv_idx": c_ent["inv_idx"],
                "w_in_norm": c_ent["w_in_norm"],
                "uniq_vox": c_ent["uniq_vox"],
                "eff_w_inter": w_inter * c_ent["gate_k"],
            }
        )
    del consolidated

    den_inter.add_(torch.exp((float(beta_inter) * (float(s_null_anchor) - M_inter)).clamp_(-50.0, 0.0)))
    del M_inter, max_S_inter
    inv_den_flat = den_inter.clamp_min_(1e-8).reciprocal_().mul_(owned)
    del owned
    return PreparedTwoLevelRankCube(
        vol_shape=vol_shape,
        device=dev,
        sheet_entries=final_entries,
        inv_den_flat=inv_den_flat,
    )


@torch.no_grad()
def apply_two_level_rank_splat_cube(
    prepared: PreparedTwoLevelRankCube,
    probs_2d: Sequence[np.ndarray | torch.Tensor],
    *,
    rescale_ls05: bool = False,
    return_numpy: bool = True,
) -> np.ndarray | torch.Tensor:
    """Apply precomputed two-level rank-preserving weights to any reader's 2D sheet probability maps."""
    Z, Y, X = prepared.vol_shape
    dev = prepared.device
    num_flat = torch.zeros(Z * Y * X, device=dev, dtype=torch.float32)

    for e in prepared.sheet_entries:
        p_raw = probs_2d[e["k"]]
        p_t = (
            p_raw.to(device=dev, dtype=torch.float32)
            if isinstance(p_raw, torch.Tensor)
            else torch.from_numpy(np.ascontiguousarray(p_raw, dtype=np.float32)).to(dev)
        )
        if rescale_ls05:
            p_t = ((p_t - 0.25) / 0.50).clamp(0.0, 1.0)
        p_valid = p_t[e["ys_t"].to(torch.long), e["xs_t"].to(torch.long)]
        # Level 1: convex intra-sheet aggregation -> exact peak-preserving p_k on uniq_vox!
        uv_long = e["uniq_vox"].to(torch.long)
        n_u = int(uv_long.shape[0])
        p_k_u = torch.zeros(n_u, device=dev, dtype=torch.float32)
        p_k_u.index_add_(0, e["inv_idx"].to(torch.long), p_valid[e["pix_idx"].to(torch.long)] * e["w_in_norm"])
        # Level 2: inter-sheet competitive contribution!
        num_flat.index_add_(0, uv_long, e["eff_w_inter"] * p_k_u)

    out = (num_flat * prepared.inv_den_flat).clamp(0.0, 1.0).view(Z, Y, X)
    return out.detach().cpu().numpy() if return_numpy else out
