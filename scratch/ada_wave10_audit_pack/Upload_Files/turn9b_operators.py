#!/usr/bin/env python3
"""Google Labs Co-Scientist Round 9B — 3D Ink Sprint Inference (T9-E) & Phase-Contrast Physics (T9-F).

Self-contained, cross-platform (Windows Python 3.12+ / RTX 3080 and Linux Python 3.14 / Colab G4)
PyTorch/NumPy/SciPy reference implementation for Commission 9B with zero backbone retraining:

  - Challenge T9-E (Jan 10, 2027 3D Ink Detection Prize Inference Optimization):
      1. `d4_xy_tta_predict_3d`:
         Exact +Z-preserving D4 dihedral test-time augmentation on single <= 2.50 mm crops
         (k in {1, 2, 4, 8} valid subgroups: C1, Z2 reflection, C4 XY-rotations, full D4),
         memory-safe streaming / optional CPU view offloading, deterministic execution,
         and permutation-invariant aggregation (mean, geomean, logit_mean, median_logit,
         trimmed_logit, epistemic_logit).
      2. `fuse_canonical_3d_logits`:
         Zero-retrain multi-model fusion on identical inputs (`fusion_v2_b20_3reader` vs
         `h7c3_t33_3reader`): single-model baselines (`model_a`, `model_b`), `convex_logit`,
         `power_prob` (temperature/power-calibrated probability blend), and `soft_and_poe`
         (disagreement-gated product-of-experts), paired with matched-recall evaluation so
         uniform probability shrinkage cannot win.
      3. `sharpen_and_blend_3d_cube`:
         Seam-free 3D tile blending (`hann`, `gaussian`, `distance_transform`, `uniform`)
         strictly separated from optional peak-preserving 1D normal-axis sharpening so
         blending and sharpening are ablated independently before combining winners.
         Guarantees exact constant reconstruction, strictly positive weight sums, real
         seam reduction, and non-increasing adjacent-sheet leakage.

  - Challenge T9-F (Propagation Phase-Contrast Dipole-Fringe Physics & Cross-Regime Transfer):
      4. `compute_phase_dipole_fringe_map_3d`:
         Strictly crop-local, physical-um-parameterized 3D TIE-inspired bright-dark
         dipole-fringe detector (`p_fringe`), 3D Hessian spherical high-Z inclusion
         detector (`p_inclusion`), and simple macro-air edge-distance baseline
         (`p_edge_dist`). Defaults strictly to diagnostic output only; preserves raw CT
         and frozen P_3d byte-for-byte (SHA-256 verified).
      5. `normalize_scroll_energy_psf_3d`:
         Zero-learned-parameter, variance-safe two-point air/parenchyma affine transfer
         with bounded gain (`<= max_gain`, preventing Wave-8 H8C-3 noise blowup) and
         approximate forward Gaussian PSF matching (`8.640 -> 9.362 um` without noise-
         amplifying deconvolution). Strictly crop-local by default (`prize_legal=True`);
         any external scroll-wide anchor input is explicitly flagged `prize_legal=False`.

  - Synthetic 3D Phantom Suite & Benchmark CLI:
      Evaluates clean ink, crackle ink, faint ink beside a void, cracked stroke over a
      tear lip, fold contact, isolated high-Z inclusions, TIE air-edge dipole fringes,
      and blank papyrus weave across both 8.640 um / 116 keV and 9.362 um / 113 keV
      regimes, plus `--benchmark-cuda` timing with explicit warmup, median, p95, peak
      memory, batch size, and hardware reporting.

Usage:
    python turn9b_operators.py --benchmark-cuda --save-json turn9b_rtx3080_cuda_verification.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import gc
import hashlib
import json
import math
import platform
import time
import tracemalloc
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import resource  # type: ignore[import-not-found]
except ImportError:
    resource = None  # Windows compatibility

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F


# =============================================================================
# CONSTANTS, SAFETY GUARDS & COORDINATE-FREE HYGIENE
# =============================================================================

FORBIDDEN_COORDINATE_KEYS = frozenset(
    {
        "z0",
        "y0",
        "x0",
        "z_min",
        "z_max",
        "y_min",
        "y_max",
        "x_min",
        "x_max",
        "origin_zyx",
        "crop_origin",
        "crop_origin_zyx",
        "center_yx",
        "scroll_center",
        "umbilicus_xy",
        "umbilicus_yx",
        "theta_min",
        "theta_max",
        "r_min",
        "r_max",
        "bbox_zyx",
        "raw_coords",
        "coordinates",
        "voxel_origin",
    }
)

VALID_D4_VIEW_COUNTS = (1, 2, 4, 8)
VALID_TTA_AGGREGATIONS = (
    "mean",
    "geomean",
    "logit_mean",
    "median_logit",
    "trimmed_logit",
    "epistemic_logit",
)
VALID_FUSION_METHODS = (
    "model_a",
    "model_b",
    "convex_logit",
    "power_prob",
    "soft_and_poe",
)
VALID_WINDOW_TYPES = ("hann", "gaussian", "distance_transform", "uniform")


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Compute SHA-256 digest of a tensor's raw contiguous CPU byte buffer without mutating it."""
    arr = np.ascontiguousarray(tensor.detach().cpu().numpy())
    return hashlib.sha256(arr.tobytes()).hexdigest()


def assert_coordinate_free_dict(obj: Any, path: str = "$") -> None:
    """Recursively verify that no forbidden coordinate/origin keys exist in a nested mapping."""
    if isinstance(obj, Mapping):
        for key, val in obj.items():
            key_l = str(key).strip().lower()
            if key_l in FORBIDDEN_COORDINATE_KEYS:
                raise ValueError(f"Forbidden coordinate key '{key}' detected at {path}.{key}")
            assert_coordinate_free_dict(val, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_coordinate_free_dict(item, f"{path}[{idx}]")


def _safe_logit(prob: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    p = prob.to(torch.float32).clamp(min=eps, max=1.0 - eps)
    return torch.log(p / (1.0 - p))


def _check_crop_extent_mm(shape_zyx: Tuple[int, int, int], voxel_um: Optional[float], max_crop_mm: float) -> Optional[float]:
    if voxel_um is None:
        return None
    if voxel_um <= 0.0:
        raise ValueError(f"voxel_um must be positive, got {voxel_um}")
    extent_mm = float(max(shape_zyx)) * float(voxel_um) / 1000.0
    if extent_mm > float(max_crop_mm) + 1e-9:
        raise ValueError(
            f"Crop extent {extent_mm:.4f} mm exceeds 3D prize limit {max_crop_mm:.4f} mm "
            f"(shape={shape_zyx}, voxel_um={voxel_um})"
        )
    return extent_mm


def _compute_otsu_threshold(values: np.ndarray, n_bins: int = 256) -> float:
    """Deterministic 1D Otsu threshold on finite values."""
    vals = values[np.isfinite(values)]
    if vals.size == 0:
        return 0.0
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmax - vmin < 1e-6:
        return vmin
    hist, bin_edges = np.histogram(vals, bins=n_bins, range=(vmin, vmax))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0.0:
        return 0.5 * (vmin + vmax)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w0 = np.cumsum(hist)
    w1 = total - w0
    mu_cum = np.cumsum(hist * centers)
    mu_total = mu_cum[-1]
    valid = (w0 > 0) & (w1 > 0)
    if not np.any(valid):
        return 0.5 * (vmin + vmax)
    m0 = mu_cum[valid] / w0[valid]
    m1 = (mu_total - mu_cum[valid]) / w1[valid]
    between_var = w0[valid] * w1[valid] * (m0 - m1) ** 2
    best_idx = int(np.argmax(between_var))
    return float(centers[valid][best_idx])


def _safe_quantile_1d(x: torch.Tensor, q: float, max_elems: int = 2_000_000) -> float:
    """Compute quantile on 1D tensor without exceeding PyTorch's 2^24 quantile element cap."""
    flat = x.reshape(-1)
    n = int(flat.numel())
    if n == 0:
        return 0.0
    if n > max_elems:
        stride = max(1, n // max_elems)
        flat = flat[::stride]
    return float(torch.quantile(flat.to(torch.float32), float(q)).item())


def _compute_otsu_threshold_torch(vol: torch.Tensor, n_bins: int = 256) -> float:
    """Deterministic 1D Otsu threshold on device without full-volume CPU transfers."""
    v = vol.detach().to(torch.float32).reshape(-1)
    finite_mask = torch.isfinite(v)
    if not bool(finite_mask.all().item()):
        v = v[finite_mask]
    if v.numel() == 0:
        return 0.0
    vmin = float(v.min().item())
    vmax = float(v.max().item())
    if vmax - vmin < 1e-6:
        return vmin
    hist = torch.histc(v, bins=n_bins, min=vmin, max=vmax).to(torch.float64).cpu().numpy()
    total = float(hist.sum())
    if total <= 0.0:
        return 0.5 * (vmin + vmax)
    bin_edges = np.linspace(vmin, vmax, n_bins + 1, dtype=np.float64)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w0 = np.cumsum(hist)
    w1 = total - w0
    mu_cum = np.cumsum(hist * centers)
    mu_total = mu_cum[-1]
    valid = (w0 > 0) & (w1 > 0)
    if not np.any(valid):
        return 0.5 * (vmin + vmax)
    m0 = mu_cum[valid] / w0[valid]
    m1 = (mu_total - mu_cum[valid]) / w1[valid]
    between_var = w0[valid] * w1[valid] * (m0 - m1) ** 2
    best_idx = int(np.argmax(between_var))
    return float(centers[valid][best_idx])


def _extract_crop_anchors_torch(ct_f: torch.Tensor) -> Dict[str, float]:
    """Compute strictly crop-local air & parenchyma anchors on active device."""
    otsu_tau = _compute_otsu_threshold_torch(ct_f)
    raw_air = ct_f < otsu_tau
    body_vals = ct_f[~raw_air]
    if int(body_vals.numel()) < 32:
        body_vals = ct_f.reshape(-1)
    body_p50 = _safe_quantile_1d(body_vals, 0.50)
    body_p98 = _safe_quantile_1d(body_vals, 0.98)
    body_p99 = _safe_quantile_1d(body_vals, 0.99)
    core_body = body_vals[body_vals <= body_p98]
    if int(core_body.numel()) < 16:
        core_body = body_vals
    core_med = _safe_quantile_1d(core_body, 0.50)
    body_mad = 1.4826 * _safe_quantile_1d(torch.abs(core_body - core_med), 0.50)
    air_vals = ct_f[raw_air]
    air_p50 = _safe_quantile_1d(air_vals, 0.50) if int(air_vals.numel()) > 0 else 0.0
    deep_air_tau = min(otsu_tau, 0.55 * body_p50 + 0.45 * air_p50)
    return {
        "otsu_tau": float(otsu_tau),
        "deep_air_tau": float(deep_air_tau),
        "air_p50": float(air_p50),
        "body_p50": float(body_p50),
        "body_p98": float(body_p98),
        "body_p99": float(body_p99),
        "body_mad": float(body_mad),
    }


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (Mann-Whitney U with midrank tie handling)."""
    y_t = np.asarray(y_true, dtype=np.int64).ravel()
    y_s = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int((y_t == 1).sum())
    n_neg = int((y_t == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_s, kind="mergesort")
    s_sorted = y_s[order]
    t_sorted = y_t[order]
    ranks = np.empty(y_s.size, dtype=np.float64)
    i = 0
    n = y_s.size
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[t_sorted == 1].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def _average_precision_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact step-wise Average Precision (PR-AUC)."""
    y_t = np.asarray(y_true, dtype=np.int64).ravel()
    y_s = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int((y_t == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_s, kind="mergesort")
    t_sorted = y_t[order]
    s_sorted = y_s[order]
    tp = np.cumsum(t_sorted)
    # Evaluate at distinct score thresholds
    distinct = np.r_[np.where(np.diff(s_sorted) != 0)[0], t_sorted.size - 1]
    tp_d = tp[distinct]
    fp_d = (distinct + 1) - tp_d
    rec = tp_d / float(n_pos)
    prec = tp_d / np.maximum(tp_d + fp_d, 1)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


# =============================================================================
# FUNCTION 1 (T9-E / H9E-1): +Z-PRESERVING D4 DIHEDRAL TTA
# =============================================================================


@dataclass(frozen=True)
class D4View:
    """Element of planar dihedral group D4 acting strictly on (Y, X) while fixing +Z."""

    name: str
    rot_k: int  # Number of 90-degree CCW rotations in (Y, X) after optional flip_x
    flip_x: bool


def get_d4_xy_views(k_views: int, flip_axis: str = "x") -> Tuple[D4View, ...]:
    """Return canonical valid subgroup of D4 acting strictly on (Y, X) with +Z fixed.

    - k_views=1: trivial subgroup C1 = {id}
    - k_views=2: reflection subgroup Z2 = {id, flip_x} (or {id, flip_y})
    - k_views=4: cyclic rotation subgroup C4 = {id, rot90, rot180, rot270}
    - k_views=8: full dihedral group D4
    """
    if k_views not in VALID_D4_VIEW_COUNTS:
        raise ValueError(f"k_views must be in {VALID_D4_VIEW_COUNTS}, got {k_views}")
    if k_views == 1:
        return (D4View("id", 0, False),)
    if k_views == 2:
        if flip_axis == "x":
            return (D4View("id", 0, False), D4View("flip_x", 0, True))
        if flip_axis == "y":
            # flip_x followed by rot180 == flip_y, which has exact order 2
            return (D4View("id", 0, False), D4View("flip_y", 2, True))
        raise ValueError(f"flip_axis must be 'x' or 'y', got {flip_axis!r}")
    if k_views == 4:
        return (
            D4View("id", 0, False),
            D4View("rot90", 1, False),
            D4View("rot180", 2, False),
            D4View("rot270", 3, False),
        )
    return (
        D4View("id", 0, False),
        D4View("rot90", 1, False),
        D4View("rot180", 2, False),
        D4View("rot270", 3, False),
        D4View("flip_x", 0, True),
        D4View("flip_x_rot90", 1, True),
        D4View("flip_x_rot180", 2, True),
        D4View("flip_x_rot270", 3, True),
    )


def apply_d4_xy_view(tensor: torch.Tensor, view: D4View) -> torch.Tensor:
    """Apply D4 element strictly to last two axes (Y, X) while preserving +Z exactly."""
    if tensor.ndim < 3:
        raise ValueError(f"Expected >=3D tensor (..., Z, Y, X), got shape {tuple(tensor.shape)}")
    out = tensor
    if view.flip_x:
        out = torch.flip(out, dims=(-1,))
    if view.rot_k % 4 != 0:
        out = torch.rot90(out, k=view.rot_k % 4, dims=(-2, -1))
    return out.contiguous()


def invert_d4_xy_view(tensor: torch.Tensor, view: D4View) -> torch.Tensor:
    """Apply exact inverse of `apply_d4_xy_view` strictly on (Y, X), fixing +Z."""
    if tensor.ndim < 3:
        raise ValueError(f"Expected >=3D tensor (..., Z, Y, X), got shape {tuple(tensor.shape)}")
    out = tensor
    if view.rot_k % 4 != 0:
        out = torch.rot90(out, k=(4 - (view.rot_k % 4)) % 4, dims=(-2, -1))
    if view.flip_x:
        out = torch.flip(out, dims=(-1,))
    return out.contiguous()


@dataclass
class D4TTAResult:
    """Output of `d4_xy_tta_predict_3d`."""

    prediction: torch.Tensor
    view_std_logit: Optional[torch.Tensor]
    k_views: int
    subgroup_name: str
    views_used: Tuple[str, ...]
    aggregation: str
    z_axis_preserved: bool
    crop_extent_mm: Optional[float]
    ct_bytes_mutated: int
    runtime_sec: float
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def d4_xy_tta_predict_3d(
    ct_cube: torch.Tensor,
    predict_fn: Callable[[torch.Tensor], torch.Tensor],
    k_views: int = 1,
    aggregation: str = "mean",
    *,
    flip_axis: str = "x",
    epistemic_lambda: float = 0.5,
    trim_fraction: float = 0.25,
    input_is_logits: bool = False,
    return_logits: bool = False,
    prob_eps: float = 1e-5,
    voxel_um: Optional[float] = None,
    max_crop_mm: float = 2.50,
    chunk_z: Optional[int] = None,
    offload_views_to_cpu: bool = True,
    verify_readonly: bool = True,
) -> D4TTAResult:
    """Run deterministic +Z-preserving D4 XY test-time augmentation on a single 3D crop.

    Operates strictly on `ct_cube` with zero external segmentation, zero umbilicus,
    zero scroll ID, and zero cross-crop statistics.

    For any valid subgroup G in {C1, Z2, C4, D4} and permutation-invariant aggregation,
    the full symmetrized predictor f_bar_G(X) = Agg_{g in G}(g^{-1} f(g X)) is exactly
    G-equivariant even when the single-view model `predict_fn` is NOT equivariant.
    """
    if aggregation not in VALID_TTA_AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {VALID_TTA_AGGREGATIONS}, got {aggregation!r}")
    if ct_cube.ndim not in (3, 4, 5):
        raise ValueError(f"Expected 3D (Z,Y,X), 4D (C,Z,Y,X), or 5D (B,C,Z,Y,X) cube, got {tuple(ct_cube.shape)}")

    t0 = time.perf_counter()
    zyx = (int(ct_cube.shape[-3]), int(ct_cube.shape[-2]), int(ct_cube.shape[-1]))
    crop_extent_mm = _check_crop_extent_mm(zyx, voxel_um, max_crop_mm)
    sha_before = tensor_sha256(ct_cube) if verify_readonly else ""

    views = get_d4_xy_views(k_views, flip_axis=flip_axis)
    subgroup_map = {1: "C1_identity", 2: f"Z2_flip_{flip_axis}", 4: "C4_xy_rotations", 8: "D4_full_xy"}

    streaming_mode = aggregation in ("mean", "geomean", "logit_mean", "epistemic_logit")
    accum_sum: Optional[torch.Tensor] = None
    accum_sq: Optional[torch.Tensor] = None
    stored_logits: List[torch.Tensor] = []
    out_device = ct_cube.device

    with torch.no_grad():
        for view in views:
            ct_view = apply_d4_xy_view(ct_cube, view)
            raw_pred = predict_fn(ct_view)
            if tuple(raw_pred.shape[-3:]) != tuple(ct_view.shape[-3:]):
                raise ValueError(
                    f"predict_fn spatial output shape {tuple(raw_pred.shape[-3:])} "
                    f"does not match view input shape {tuple(ct_view.shape[-3:])}"
                )
            inv_pred = invert_d4_xy_view(raw_pred, view)
            out_device = inv_pred.device

            if streaming_mode:
                if aggregation == "mean":
                    val = torch.sigmoid(inv_pred.to(torch.float32)) if input_is_logits else inv_pred.to(torch.float32)
                    val64 = val.to(torch.float64)
                    accum_sum = val64 if accum_sum is None else (accum_sum + val64)
                elif aggregation == "geomean":
                    p = torch.sigmoid(inv_pred.to(torch.float32)) if input_is_logits else inv_pred.to(torch.float32)
                    logp64 = torch.log(p.clamp(min=prob_eps, max=1.0)).to(torch.float64)
                    accum_sum = logp64 if accum_sum is None else (accum_sum + logp64)
                else:
                    # logit_mean or epistemic_logit: accumulate in float64 for permutation-order exactness
                    lgt = inv_pred.to(torch.float32) if input_is_logits else _safe_logit(inv_pred, eps=prob_eps)
                    lgt64 = lgt.to(torch.float64)
                    accum_sum = lgt64 if accum_sum is None else (accum_sum + lgt64)
                    if aggregation == "epistemic_logit":
                        sq64 = lgt64 * lgt64
                        accum_sq = sq64 if accum_sq is None else (accum_sq + sq64)
            else:
                lgt = inv_pred.to(torch.float32) if input_is_logits else _safe_logit(inv_pred, eps=prob_eps)
                stored_logits.append(lgt.cpu() if offload_views_to_cpu else lgt)

        k_f = float(len(views))
        view_std_logit: Optional[torch.Tensor] = None

        if aggregation == "mean":
            assert accum_sum is not None
            agg_prob = (accum_sum / k_f).to(torch.float32).clamp(0.0, 1.0)
            final_out = _safe_logit(agg_prob, eps=prob_eps) if return_logits else agg_prob
        elif aggregation == "geomean":
            assert accum_sum is not None
            agg_prob = torch.exp((accum_sum / k_f)).to(torch.float32).clamp(0.0, 1.0)
            final_out = _safe_logit(agg_prob, eps=prob_eps) if return_logits else agg_prob
        elif aggregation == "logit_mean":
            assert accum_sum is not None
            agg_logit = (accum_sum / k_f).to(torch.float32)
            final_out = agg_logit if return_logits else torch.sigmoid(agg_logit)
        elif aggregation == "epistemic_logit":
            assert accum_sum is not None and accum_sq is not None
            mean_lgt = accum_sum / k_f
            var_lgt = (accum_sq / k_f - mean_lgt * mean_lgt).clamp(min=0.0)
            std_lgt = torch.sqrt(var_lgt)
            view_std_logit = std_lgt.to(torch.float32)
            penalized = (mean_lgt - float(epistemic_lambda) * std_lgt).to(torch.float32)
            final_out = penalized if return_logits else torch.sigmoid(penalized)
        else:
            # median_logit or trimmed_logit (chunked along Z if requested to keep peak RAM/VRAM bounded)
            z_dim = stored_logits[0].shape[-3]
            step_z = z_dim if (chunk_z is None or chunk_z <= 0) else int(chunk_z)
            out_chunks: List[torch.Tensor] = []
            std_chunks: List[torch.Tensor] = []
            for z_start in range(0, z_dim, step_z):
                z_end = min(z_start + step_z, z_dim)
                stacked = torch.stack([t[..., z_start:z_end, :, :] for t in stored_logits], dim=0)
                sorted_vals, _ = torch.sort(stacked, dim=0)
                n_v = sorted_vals.shape[0]
                if aggregation == "median_logit":
                    if n_v % 2 == 1:
                        agg_c = sorted_vals[n_v // 2]
                    else:
                        agg_c = 0.5 * (sorted_vals[n_v // 2 - 1] + sorted_vals[n_v // 2])
                else:
                    n_trim = int(math.floor(n_v * float(trim_fraction)))
                    if 2 * n_trim >= n_v:
                        n_trim = max(0, (n_v - 1) // 2)
                    kept = sorted_vals[n_trim : n_v - n_trim] if n_trim > 0 else sorted_vals
                    agg_c = kept.to(torch.float64).mean(dim=0).to(torch.float32)
                std_c = stacked.to(torch.float64).std(dim=0, unbiased=False).to(torch.float32)
                out_chunks.append(agg_c)
                std_chunks.append(std_c)
            agg_logit = torch.cat(out_chunks, dim=-3).to(out_device)
            view_std_logit = torch.cat(std_chunks, dim=-3).to(out_device)
            final_out = agg_logit if return_logits else torch.sigmoid(agg_logit)

    ct_mutated = 0
    if verify_readonly:
        sha_after = tensor_sha256(ct_cube)
        ct_mutated = 0 if sha_before == sha_after else int(ct_cube.numel() * ct_cube.element_size())

    runtime_sec = time.perf_counter() - t0
    return D4TTAResult(
        prediction=final_out,
        view_std_logit=view_std_logit,
        k_views=k_views,
        subgroup_name=subgroup_map[k_views],
        views_used=tuple(v.name for v in views),
        aggregation=aggregation,
        z_axis_preserved=True,
        crop_extent_mm=crop_extent_mm,
        ct_bytes_mutated=ct_mutated,
        runtime_sec=float(runtime_sec),
        diagnostics={
            "finite": bool(torch.isfinite(final_out).all().item()),
            "output_min": float(final_out.min().item()),
            "output_max": float(final_out.max().item()),
            "output_mean": float(final_out.mean().item()),
            "streaming_memory_O1": bool(streaming_mode),
        },
    )


# =============================================================================
# FUNCTION 2 (T9-E / H9E-2): CALIBRATED CANONICAL 3D FUSION & MATCHED RECALL
# =============================================================================


@dataclass
class FusionResult:
    """Output of `fuse_canonical_3d_logits`."""

    fused: torch.Tensor
    method: str
    config: Dict[str, Any]
    inputs_identical_shape: bool
    bytes_mutated_a: int
    bytes_mutated_b: int
    runtime_sec: float
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def get_frozen_fusion_config(
    mode: str = "baseline_hold",
) -> Dict[str, Any]:
    """Return frozen fusion configuration shareable with Commission 9A.

    Default `mode='baseline_hold'` retains the verified baseline (`fusion_v2_b20_3reader` alone)
    until real-CT paired-render and matched-recall confirmation passes.
    `mode='candidate_convex_logit'` and `mode='candidate_soft_and_poe'` supply frozen,
    zero-PHerc0841-tuned candidate specs for locked GPU testing.
    """
    if mode == "baseline_hold":
        return {
            "config_id": "t9e_baseline_hold_fusionv2_k1",
            "status": "RECOMMENDED_DEFAULT_HOLD_UNTIL_REAL_CT_GATE",
            "model_a": "fusion_v2_b20_3reader",
            "model_b": None,
            "method": "model_a",
            "k_views": 1,
            "aggregation": "mean",
            "window_type": "hann",
            "apply_sharpen": False,
            "use_umbilicus": False,
            "t9f_modify_p3d": False,
            "max_crop_mm": 2.50,
            "tuned_on_pherc0841": False,
        }
    if mode == "candidate_convex_logit":
        return {
            "config_id": "t9e_candidate_convex_logit_w070",
            "status": "CANDIDATE_NOT_YET_PROMOTED_REQUIRES_REAL_CT_GATE",
            "model_a": "fusion_v2_b20_3reader",
            "model_b": "h7c3_t33_3reader",
            "method": "convex_logit",
            "weight_a": 0.70,
            "temp_a": 1.0,
            "temp_b": 1.0,
            "tuned_on_pherc0841": False,
        }
    if mode == "candidate_soft_and_poe":
        return {
            "config_id": "t9e_candidate_soft_and_poe_w070_b030",
            "status": "CANDIDATE_NOT_YET_PROMOTED_REQUIRES_REAL_CT_GATE",
            "model_a": "fusion_v2_b20_3reader",
            "model_b": "h7c3_t33_3reader",
            "method": "soft_and_poe",
            "weight_a": 0.70,
            "disagreement_beta": 0.30,
            "tuned_on_pherc0841": False,
        }
    raise ValueError(f"Unknown fusion config mode: {mode!r}")


def fuse_canonical_3d_logits(
    pred_a: torch.Tensor,
    pred_b: Optional[torch.Tensor] = None,
    method: str = "convex_logit",
    *,
    weight_a: float = 0.70,
    temp_a: float = 1.0,
    temp_b: float = 1.0,
    power: float = 1.0,
    disagreement_beta: float = 0.30,
    input_is_logits: bool = False,
    return_logits: bool = False,
    prob_eps: float = 1e-5,
    verify_readonly: bool = True,
) -> FusionResult:
    """Fuse two canonical 3D ink predictions (e.g., FusionV2-b20 and H7C-3) on identical inputs.

    Strictly verifies identical shapes and finite values before fusion, never mutates inputs,
    and uses zero learned or PHerc0841-fitted parameters.
    """
    if method not in VALID_FUSION_METHODS:
        raise ValueError(f"method must be one of {VALID_FUSION_METHODS}, got {method!r}")
    if not (0.0 <= float(weight_a) <= 1.0):
        raise ValueError(f"weight_a must be in [0, 1], got {weight_a}")
    if temp_a <= 0.0 or temp_b <= 0.0:
        raise ValueError(f"Temperatures must be positive, got temp_a={temp_a}, temp_b={temp_b}")
    if power <= 0.0:
        raise ValueError(f"power must be positive, got {power}")
    if disagreement_beta < 0.0:
        raise ValueError(f"disagreement_beta must be >= 0, got {disagreement_beta}")

    t0 = time.perf_counter()
    sha_a_before = tensor_sha256(pred_a) if verify_readonly else ""
    sha_b_before = tensor_sha256(pred_b) if (verify_readonly and pred_b is not None) else ""

    if not bool(torch.isfinite(pred_a).all().item()):
        raise ValueError("pred_a contains non-finite values")

    if method != "model_a":
        if pred_b is None:
            raise ValueError(f"pred_b is required for fusion method '{method}' (must exist on identical input)")
        if tuple(pred_a.shape) != tuple(pred_b.shape):
            raise ValueError(
                f"Shape mismatch between pred_a {tuple(pred_a.shape)} and pred_b {tuple(pred_b.shape)}"
            )
        if not bool(torch.isfinite(pred_b).all().item()):
            raise ValueError("pred_b contains non-finite values")
        same_shape = True
    else:
        same_shape = (pred_b is None) or (tuple(pred_a.shape) == tuple(pred_b.shape))

    with torch.no_grad():
        la = pred_a.to(torch.float32) if input_is_logits else _safe_logit(pred_a, eps=prob_eps)
        pa = torch.sigmoid(la) if input_is_logits else pred_a.to(torch.float32).clamp(0.0, 1.0)

        if method == "model_a":
            out_logit = la / float(temp_a)
            out_prob = torch.sigmoid(out_logit) if (temp_a != 1.0 or input_is_logits) else pa
        else:
            assert pred_b is not None
            lb = pred_b.to(torch.float32) if input_is_logits else _safe_logit(pred_b, eps=prob_eps)
            pb = torch.sigmoid(lb) if input_is_logits else pred_b.to(torch.float32).clamp(0.0, 1.0)
            w = float(weight_a)
            if method == "model_b":
                out_logit = lb / float(temp_b)
                out_prob = torch.sigmoid(out_logit) if (temp_b != 1.0 or input_is_logits) else pb
            elif method == "convex_logit":
                out_logit = w * (la / float(temp_a)) + (1.0 - w) * (lb / float(temp_b))
                out_prob = torch.sigmoid(out_logit)
            elif method == "power_prob":
                pa_cal = torch.sigmoid(la / float(temp_a)).clamp(min=prob_eps, max=1.0 - prob_eps)
                pb_cal = torch.sigmoid(lb / float(temp_b)).clamp(min=prob_eps, max=1.0 - prob_eps)
                g = float(power)
                out_prob = (w * (pa_cal ** g) + (1.0 - w) * (pb_cal ** g)).clamp(min=prob_eps) ** (1.0 / g)
                out_prob = out_prob.clamp(0.0, 1.0)
                out_logit = _safe_logit(out_prob, eps=prob_eps)
            else:
                # soft_and_poe: disagreement-gated Product-of-Experts in logit space
                la_t = la / float(temp_a)
                lb_t = lb / float(temp_b)
                out_logit = w * la_t + (1.0 - w) * lb_t - float(disagreement_beta) * torch.abs(la_t - lb_t)
                out_prob = torch.sigmoid(out_logit)

        final_out = out_logit if return_logits else out_prob

    mut_a = 0
    mut_b = 0
    if verify_readonly:
        mut_a = 0 if sha_a_before == tensor_sha256(pred_a) else int(pred_a.numel() * pred_a.element_size())
        if pred_b is not None:
            mut_b = 0 if sha_b_before == tensor_sha256(pred_b) else int(pred_b.numel() * pred_b.element_size())

    runtime_sec = time.perf_counter() - t0
    return FusionResult(
        fused=final_out,
        method=method,
        config={
            "method": method,
            "weight_a": float(weight_a),
            "temp_a": float(temp_a),
            "temp_b": float(temp_b),
            "power": float(power),
            "disagreement_beta": float(disagreement_beta),
            "input_is_logits": bool(input_is_logits),
            "return_logits": bool(return_logits),
        },
        inputs_identical_shape=same_shape,
        bytes_mutated_a=mut_a,
        bytes_mutated_b=mut_b,
        runtime_sec=float(runtime_sec),
        diagnostics={
            "finite": bool(torch.isfinite(final_out).all().item()),
            "output_min": float(final_out.min().item()),
            "output_max": float(final_out.max().item()),
            "output_mean": float(final_out.mean().item()),
            "output_p99": _safe_quantile_1d(final_out, 0.99),
        },
    )


def evaluate_matched_recall_metrics(
    scores: Union[torch.Tensor, np.ndarray],
    labels: Union[torch.Tensor, np.ndarray],
    target_recalls: Sequence[float] = (0.50, 0.70, 0.85),
    neg_sheet_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Evaluate thresholded performance at matched ink recall so shrinking probabilities cannot win.

    Any strictly increasing transformation s' = g(s) (including shrinking p -> c*p) yields
    identical ROC-AUC, AP, precision@recall, FPR@recall, and F1@recall.
    """
    s = scores.detach().cpu().numpy().ravel().astype(np.float64) if isinstance(scores, torch.Tensor) else np.asarray(scores, dtype=np.float64).ravel()
    y = labels.detach().cpu().numpy().ravel().astype(np.int64) if isinstance(labels, torch.Tensor) else np.asarray(labels, dtype=np.int64).ravel()
    if s.size != y.size:
        raise ValueError(f"scores ({s.size}) and labels ({y.size}) length mismatch")

    pos_scores = s[y == 1]
    neg_scores = s[y == 0]
    if pos_scores.size == 0 or neg_scores.size == 0:
        raise ValueError("Both positive and negative labels are required")

    neg_sheet_p99 = float(np.quantile(neg_scores, 0.99))
    if neg_sheet_mask is not None:
        m = neg_sheet_mask.detach().cpu().numpy().ravel().astype(bool) if isinstance(neg_sheet_mask, torch.Tensor) else np.asarray(neg_sheet_mask, dtype=bool).ravel()
        if np.any(m):
            neg_sheet_p99 = float(np.quantile(s[m], 0.99))

    out: Dict[str, Any] = {
        "roc_auc": _roc_auc_binary(y, s),
        "ap": _average_precision_binary(y, s),
        "raw_neg_p99": neg_sheet_p99,
        "matched_recall": {},
    }

    pos_desc = np.sort(pos_scores)[::-1]
    n_pos = pos_scores.size
    n_neg = neg_scores.size
    for r in target_recalls:
        r_f = float(r)
        idx = min(max(int(math.ceil(r_f * n_pos)) - 1, 0), n_pos - 1)
        thr = float(pos_desc[idx])
        pred_pos = s >= thr
        tp = int(np.sum(pred_pos & (y == 1)))
        fp = int(np.sum(pred_pos & (y == 0)))
        actual_recall = tp / float(n_pos)
        precision = tp / float(max(tp + fp, 1))
        fpr = fp / float(n_neg)
        f1 = (2.0 * precision * actual_recall) / max(precision + actual_recall, 1e-12)
        out["matched_recall"][f"r{int(round(r_f * 100))}"] = {
            "target_recall": r_f,
            "threshold": thr,
            "actual_recall": float(actual_recall),
            "precision": float(precision),
            "fpr": float(fpr),
            "f1": float(f1),
        }
    return out


# =============================================================================
# FUNCTION 3 (T9-E / H9E-3): SEAM-FREE BLENDING & OPTIONAL NORMAL SHARPENING
# =============================================================================


def build_3d_blend_window(
    tile_shape: Tuple[int, int, int],
    window_type: str = "hann",
    *,
    gaussian_sigma_frac: float = 0.25,
    window_eps: float = 1e-3,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build strictly positive 3D separable blending weight window for a tile."""
    if window_type not in VALID_WINDOW_TYPES:
        raise ValueError(f"window_type must be in {VALID_WINDOW_TYPES}, got {window_type!r}")
    if window_eps <= 0.0:
        raise ValueError(f"window_eps must be strictly positive, got {window_eps}")
    d, h, w = (int(tile_shape[0]), int(tile_shape[1]), int(tile_shape[2]))
    if min(d, h, w) <= 0:
        raise ValueError(f"tile_shape dimensions must be > 0, got {tile_shape}")

    if window_type == "uniform":
        return torch.ones((d, h, w), device=device, dtype=dtype)

    if window_type == "distance_transform":
        # Strictly positive interior distance to nearest tile face (normalized to (0, 1])
        z_d = np.minimum(np.arange(d) + 0.5, d - (np.arange(d) + 0.5)) / max(0.5 * d, 0.5)
        y_d = np.minimum(np.arange(h) + 0.5, h - (np.arange(h) + 0.5)) / max(0.5 * h, 0.5)
        x_d = np.minimum(np.arange(w) + 0.5, w - (np.arange(w) + 0.5)) / max(0.5 * w, 0.5)
        dist = np.minimum(np.minimum(z_d[:, None, None], y_d[None, :, None]), x_d[None, None, :])
        win_np = window_eps + (1.0 - window_eps) * np.clip(dist, 0.0, 1.0)
        return torch.from_numpy(win_np.astype(np.float32)).to(device=device, dtype=dtype)

    axes_1d: List[torch.Tensor] = []
    for n in (d, h, w):
        coords = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / float(n)
        if window_type == "hann":
            # Raised cosine (Hann) half-voxel centered + strictly positive floor
            w1 = 0.5 * (1.0 - torch.cos(2.0 * math.pi * coords))
            w1 = float(window_eps) + (1.0 - float(window_eps)) * w1
        else:
            # Gaussian centered at 0.5
            sig = max(float(gaussian_sigma_frac), 1e-3)
            w1 = torch.exp(-0.5 * ((coords - 0.5) / sig) ** 2)
            w1 = float(window_eps) + (1.0 - float(window_eps)) * w1
        axes_1d.append(w1)

    win = axes_1d[0][:, None, None] * axes_1d[1][None, :, None] * axes_1d[2][None, None, :]
    return win.to(dtype=dtype)


def _gaussian_1d_kernel_torch(
    sigma_vx: float,
    order: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build exact 1D discrete Gaussian (order 0, 1, or 2) correlation kernel for F.conv3d."""
    if order not in (0, 1, 2):
        raise ValueError(f"Gaussian derivative order must be 0, 1, or 2; got {order}")
    s = max(float(sigma_vx), 1e-4)
    trunc = 2.5 if order == 0 else 3.0
    radius = max(1, int(math.ceil(trunc * s)))
    k = torch.arange(-radius, radius + 1, device=device, dtype=torch.float64)
    g0 = torch.exp(-0.5 * (k / s) ** 2)
    g0 = g0 / g0.sum()
    if order == 0:
        ker = g0
    elif order == 1:
        # Cross-correlation sign: sum_k w(k) * v(i + k) = +dv/dx
        ker = k * g0
        denom = float((k * ker).sum().item())
        ker = ker / max(abs(denom), 1e-12)
    else:
        ker = ((k * k) / (s * s) - 1.0) * g0
        ker = ker - ker.mean()
        denom = float((0.5 * (k * k) * ker).sum().item())
        ker = ker / max(abs(denom), 1e-12)
    return ker.to(dtype=dtype)


def _gaussian_filter_3d_torch(
    vol: torch.Tensor,
    sigma_vx: float,
    order: Tuple[int, int, int] = (0, 0, 0),
) -> torch.Tensor:
    """Separable replicate-padded 3D Gaussian (0th/1st/2nd derivative) filter on active device."""
    if sigma_vx <= 1e-4 and order == (0, 0, 0):
        return vol.to(torch.float32)
    dev = vol.device
    v = vol.to(torch.float32)[None, None, ...]
    # Z pass
    kz = _gaussian_1d_kernel_torch(sigma_vx, order[0], dev)
    rz = kz.numel() // 2
    v = F.pad(v, (0, 0, 0, 0, rz, rz), mode="replicate")
    v = F.conv3d(v, kz.view(1, 1, -1, 1, 1))
    # Y pass
    ky = _gaussian_1d_kernel_torch(sigma_vx, order[1], dev)
    ry = ky.numel() // 2
    v = F.pad(v, (0, 0, ry, ry, 0, 0), mode="replicate")
    v = F.conv3d(v, ky.view(1, 1, 1, -1, 1))
    # X pass
    kx = _gaussian_1d_kernel_torch(sigma_vx, order[2], dev)
    rx = kx.numel() // 2
    v = F.pad(v, (rx, rx, 0, 0, 0, 0), mode="replicate")
    v = F.conv3d(v, kx.view(1, 1, 1, 1, -1))
    return v[0, 0]


def _gaussian_smooth_3d_torch(vol: torch.Tensor, sigma_vx: float) -> torch.Tensor:
    """Separable replicate-padded 3D Gaussian smoothing in PyTorch (float32)."""
    return _gaussian_filter_3d_torch(vol, sigma_vx, order=(0, 0, 0))


def _binary_opening_3d_torch(mask_bool: torch.Tensor, radius_vx: int) -> torch.Tensor:
    """Device-native 3D spherical morphological opening via replicate-padded ball conv3d."""
    r = max(1, int(radius_vx))
    dev = mask_bool.device
    coords = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    zz, yy, xx = torch.meshgrid(coords, coords, coords, indexing="ij")
    ball = ((zz * zz + yy * yy + xx * xx) <= float(r * r)).to(torch.float32)
    ball_sum = float(ball.sum().item())
    k_ball = ball[None, None, ...]
    x = mask_bool.to(torch.float32)[None, None, ...]
    # Zero-padded erosion matches scipy.ndimage.binary_opening border_value=0 semantics
    # except we replicate along crop faces so voids touching the crop border stay intact.
    x_pad = F.pad(x, (r, r, r, r, r, r), mode="replicate")
    eroded = (F.conv3d(x_pad, k_ball) >= (ball_sum - 0.5)).to(torch.float32)
    e_pad = F.pad(eroded, (r, r, r, r, r, r), mode="constant", value=0.0)
    opened = F.conv3d(e_pad, k_ball) >= 0.5
    return opened[0, 0]


def _bounded_edt_3d_torch(seed_mask: torch.Tensor, max_radius_vx: int) -> torch.Tensor:
    """Exact 3-pass separable 3D Euclidean distance transform on device for distances <= max_radius_vx."""
    max_r = max(1, int(max_radius_vx))
    inf_val = float((max_r + 1) * (max_r + 1) * 3)
    d2 = torch.where(
        seed_mask,
        torch.zeros(seed_mask.shape, device=seed_mask.device, dtype=torch.float32),
        torch.full(seed_mask.shape, inf_val, device=seed_mask.device, dtype=torch.float32),
    )
    d, h, w = seed_mask.shape
    # Pass 0: Z axis
    src = d2
    out = src.clone()
    for k in range(1, min(max_r + 1, d)):
        k2 = float(k * k)
        out[k:, :, :] = torch.minimum(out[k:, :, :], src[:-k, :, :] + k2)
        out[:-k, :, :] = torch.minimum(out[:-k, :, :], src[k:, :, :] + k2)
    # Pass 1: Y axis
    src = out
    out = src.clone()
    for k in range(1, min(max_r + 1, h)):
        k2 = float(k * k)
        out[:, k:, :] = torch.minimum(out[:, k:, :], src[:, :-k, :] + k2)
        out[:, :-k, :] = torch.minimum(out[:, :-k, :], src[:, k:, :] + k2)
    # Pass 2: X axis
    src = out
    out = src.clone()
    for k in range(1, min(max_r + 1, w)):
        k2 = float(k * k)
        out[:, :, k:] = torch.minimum(out[:, :, k:], src[:, :, :-k] + k2)
        out[:, :, :-k] = torch.minimum(out[:, :, :-k], src[:, :, k:] + k2)
    return torch.sqrt(out.clamp(min=0.0))


def _sym3x3_eigvals_desc(
    a00: torch.Tensor,
    a11: torch.Tensor,
    a22: torch.Tensor,
    a01: torch.Tensor,
    a02: torch.Tensor,
    a12: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form Smith/Cardano symmetric 3x3 eigenvalues (l_max >= l_mid >= l_min).

    Avoids Windows PyTorch cu128 `cusolverDnXsyevBatched` batch-size limits while matching
    `torch.linalg.eigvalsh` to < 1e-6 in float32 across CPU and CUDA.
    """
    d00, d11, d22 = a00.double(), a11.double(), a22.double()
    d01, d02, d12 = a01.double(), a02.double(), a12.double()
    q = (d00 + d11 + d22) / 3.0
    p1 = d01 * d01 + d02 * d02 + d12 * d12
    b00, b11, b22 = d00 - q, d11 - q, d22 - q
    p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * p1
    p = torch.sqrt((p2 / 6.0).clamp(min=0.0))
    inv_p = torch.where(p > 1e-12, 1.0 / p.clamp(min=1e-12), torch.zeros_like(p))
    c00, c11, c22 = b00 * inv_p, b11 * inv_p, b22 * inv_p
    c01, c02, c12 = d01 * inv_p, d02 * inv_p, d12 * inv_p
    det_b = (
        c00 * (c11 * c22 - c12 * c12)
        - c01 * (c01 * c22 - c12 * c02)
        + c02 * (c01 * c12 - c11 * c02)
    )
    r = (0.5 * det_b).clamp(-1.0, 1.0)
    phi = torch.acos(r) / 3.0
    l_max = q + 2.0 * p * torch.cos(phi)
    l_min = q + 2.0 * p * torch.cos(phi + (2.0 * math.pi / 3.0))
    l_mid = 3.0 * q - l_max - l_min
    return l_max.float(), l_mid.float(), l_min.float()


def _sym3x3_principal_evec(
    a00: torch.Tensor,
    a11: torch.Tensor,
    a22: torch.Tensor,
    a01: torch.Tensor,
    a02: torch.Tensor,
    a12: torch.Tensor,
) -> torch.Tensor:
    """Closed-form principal unit eigenvector (..., 3) of a symmetric 3x3 tensor."""
    l_max, _, _ = _sym3x3_eigvals_desc(a00, a11, a22, a01, a02, a12)
    m00, m11, m22 = (a00 - l_max).double(), (a11 - l_max).double(), (a22 - l_max).double()
    m01, m02, m12 = a01.double(), a02.double(), a12.double()
    r0 = torch.stack([m00, m01, m02], dim=-1)
    r1 = torch.stack([m01, m11, m12], dim=-1)
    r2 = torch.stack([m02, m12, m22], dim=-1)
    c01 = torch.linalg.cross(r0, r1, dim=-1)
    c02 = torch.linalg.cross(r0, r2, dim=-1)
    c12 = torch.linalg.cross(r1, r2, dim=-1)
    n01 = (c01 * c01).sum(dim=-1, keepdim=True)
    n02 = (c02 * c02).sum(dim=-1, keepdim=True)
    n12 = (c12 * c12).sum(dim=-1, keepdim=True)
    v = torch.where(n01 >= n02, c01, c02)
    nv = torch.maximum(n01, n02)
    v = torch.where(n12 > nv, c12, v)
    nv = torch.maximum(nv, n12)
    v = v / torch.sqrt(nv.clamp(min=1e-24))
    deg = nv.squeeze(-1) <= 1e-24
    if bool(deg.any().item()):
        v = torch.where(deg.unsqueeze(-1), torch.tensor([1.0, 0.0, 0.0], device=v.device, dtype=v.dtype), v)
    return v.float()


def _estimate_local_normal_3d(
    field_3d: torch.Tensor,
    sigma_deriv: float = 0.85,
    sigma_win: float = 1.6,
    chunk_z: int = 32,
) -> torch.Tensor:
    """Estimate unit local sheet normal n_hat (3, D, H, W) via Z-chunked 3D structure tensor."""
    sm = _gaussian_smooth_3d_torch(field_3d.to(torch.float32), sigma_deriv)
    gz, gy, gx = torch.gradient(sm)
    jzz = _gaussian_smooth_3d_torch(gz * gz, sigma_win)
    jyy = _gaussian_smooth_3d_torch(gy * gy, sigma_win)
    jxx = _gaussian_smooth_3d_torch(gx * gx, sigma_win)
    jzy = _gaussian_smooth_3d_torch(gz * gy, sigma_win)
    jzx = _gaussian_smooth_3d_torch(gz * gx, sigma_win)
    jyx = _gaussian_smooth_3d_torch(gy * gx, sigma_win)

    # Closed-form symmetric 3x3 principal eigenvector in Z-chunks (cu128-safe & fast)
    d, h, w = field_3d.shape
    step_z = max(1, int(chunk_z)) if chunk_z > 0 else d
    n_hat = torch.empty((3, d, h, w), device=field_3d.device, dtype=torch.float32)
    for z0 in range(0, d, step_z):
        z1 = min(z0 + step_z, d)
        evec_max = _sym3x3_principal_evec(
            jzz[z0:z1], jyy[z0:z1], jxx[z0:z1], jzy[z0:z1], jzx[z0:z1], jyx[z0:z1]
        )
        n_hat[:, z0:z1, :, :] = evec_max.permute(3, 0, 1, 2)
    norm = torch.linalg.norm(n_hat, dim=0, keepdim=True).clamp(min=1e-6)
    return (n_hat / norm).contiguous()


def _sample_along_normal_3d(vol: torch.Tensor, n_hat: torch.Tensor, step_vx: float) -> torch.Tensor:
    """Trilinearly sample `vol` (D, H, W) at x + step_vx * n_hat."""
    d, h, w = vol.shape
    dev = vol.device
    zz = torch.arange(d, device=dev, dtype=torch.float32)[:, None, None].expand(d, h, w)
    yy = torch.arange(h, device=dev, dtype=torch.float32)[None, :, None].expand(d, h, w)
    xx = torch.arange(w, device=dev, dtype=torch.float32)[None, None, :].expand(d, h, w)

    pz = zz + float(step_vx) * n_hat[0]
    py = yy + float(step_vx) * n_hat[1]
    px = xx + float(step_vx) * n_hat[2]

    # grid_sample expects normalized coordinates in [-1, 1] ordered (x, y, z)
    gx = 2.0 * (px / max(w - 1, 1)) - 1.0 if w > 1 else torch.zeros_like(px)
    gy = 2.0 * (py / max(h - 1, 1)) - 1.0 if h > 1 else torch.zeros_like(py)
    gz = 2.0 * (pz / max(d - 1, 1)) - 1.0 if d > 1 else torch.zeros_like(pz)
    grid = torch.stack([gx, gy, gz], dim=-1)[None, ...]  # (1, D, H, W, 3)

    sampled = F.grid_sample(
        vol.to(torch.float32)[None, None, ...],
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled[0, 0]


@dataclass
class BlendSharpenResult:
    """Output of `sharpen_and_blend_3d_cube`."""

    output: torch.Tensor
    blended_only: torch.Tensor
    weight_sum: torch.Tensor
    window_type: str
    sharpen_applied: bool
    min_weight_sum: float
    all_voxels_strictly_positive_weight: bool
    tiles_bytes_mutated: int
    ct_bytes_mutated: int
    runtime_sec: float
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def sharpen_and_blend_3d_cube(
    tiles: Sequence[Tuple[Tuple[int, int, int], torch.Tensor]],
    output_shape: Tuple[int, int, int],
    window_type: str = "hann",
    *,
    apply_sharpen: bool = False,
    ct_volume: Optional[torch.Tensor] = None,
    sharpen_alpha: float = 0.35,
    sharpen_step_vx: float = 1.0,
    background_grad_gate: float = 0.20,
    gaussian_sigma_frac: float = 0.25,
    window_eps: float = 1e-3,
    preserve_peak_mass: bool = True,
    verify_readonly: bool = True,
) -> BlendSharpenResult:
    """Blend overlapping 3D prediction tiles and optionally apply skirt-suppressing 1D normal sharpening.

    Blending (`apply_sharpen=False`) and sharpening (`apply_sharpen=True`) are strictly separated
    so both mechanisms can be ablated independently before combining winners.
    - Guarantees exact constant reconstruction (`max_err < 1e-6`).
    - Guarantees strictly positive weight sums everywhere tiles cover (`min_weight_sum > 0`).
    - Optional 1D normal sharpening suppresses convex off-sheet skirts (`L_n > 0`) strictly
      inside low-gradient background regions while clamping `P_sharp <= P_blend` off-peak so
      adjacent-sheet leakage can never increase.
    """
    if not tiles:
        raise ValueError("tiles must be a non-empty sequence of ((z0, y0, x0), tensor) pairs")
    if window_type not in VALID_WINDOW_TYPES:
        raise ValueError(f"window_type must be in {VALID_WINDOW_TYPES}, got {window_type!r}")

    t0 = time.perf_counter()
    shas_before = [tensor_sha256(t) for _, t in tiles] if verify_readonly else []
    ct_sha_before = tensor_sha256(ct_volume) if (verify_readonly and ct_volume is not None) else ""

    out_d, out_h, out_w = (int(output_shape[0]), int(output_shape[1]), int(output_shape[2]))
    dev = tiles[0][1].device
    accum = torch.zeros((out_d, out_h, out_w), device=dev, dtype=torch.float64)
    w_sum = torch.zeros((out_d, out_h, out_w), device=dev, dtype=torch.float64)
    window_cache: Dict[Tuple[int, int, int], torch.Tensor] = {}

    with torch.no_grad():
        for origin, tile in tiles:
            if tile.ndim != 3:
                raise ValueError(f"Each tile must be 3D (D, H, W), got shape {tuple(tile.shape)}")
            oz, oy, ox = (int(origin[0]), int(origin[1]), int(origin[2]))
            td, th, tw = (int(tile.shape[0]), int(tile.shape[1]), int(tile.shape[2]))
            if oz < 0 or oy < 0 or ox < 0 or oz + td > out_d or oy + th > out_h or ox + tw > out_w:
                raise ValueError(
                    f"Tile at origin {(oz, oy, ox)} with shape {(td, th, tw)} exceeds output_shape {output_shape}"
                )
            key = (td, th, tw)
            if key not in window_cache:
                window_cache[key] = build_3d_blend_window(
                    key,
                    window_type=window_type,
                    gaussian_sigma_frac=gaussian_sigma_frac,
                    window_eps=window_eps,
                    device=dev,
                    dtype=torch.float64,
                )
            win = window_cache[key]
            accum[oz : oz + td, oy : oy + th, ox : ox + tw] += tile.to(torch.float64) * win
            w_sum[oz : oz + td, oy : oy + th, ox : ox + tw] += win

        min_w = float(w_sum.min().item())
        all_pos = min_w > 0.0
        if not all_pos:
            raise ValueError(
                f"Uncovered voxels detected in output_shape {output_shape}: min_weight_sum={min_w:.6e} <= 0"
            )
        blended = (accum / w_sum).to(torch.float32)

        if apply_sharpen:
            guide = ct_volume.to(device=dev, dtype=torch.float32) if ct_volume is not None else blended
            if tuple(guide.shape) != (out_d, out_h, out_w):
                raise ValueError(f"ct_volume shape {tuple(guide.shape)} != output_shape {output_shape}")
            n_hat = _estimate_local_normal_3d(guide)
            p_plus = _sample_along_normal_3d(blended, n_hat, step_vx=sharpen_step_vx)
            p_minus = _sample_along_normal_3d(blended, n_hat, step_vx=-sharpen_step_vx)
            # 1D normal Laplacian: positive on convex off-sheet skirts, negative on recto peaks
            lap_n = 0.5 * (p_plus + p_minus) - blended
            grad_n_abs = 0.5 * torch.abs(p_plus - p_minus)
            # Low-gradient background gate: strongest in soft skirts/air tails, near zero on steep stroke edges
            gate = torch.exp(-((grad_n_abs / max(float(background_grad_gate), 1e-4)) ** 2))
            skirt_suppress = float(sharpen_alpha) * gate * torch.clamp(lap_n, min=0.0)
            sharpened = torch.clamp(blended - skirt_suppress, 0.0, 1.0)

            if preserve_peak_mass:
                # Local normal maxima stay strictly >= blended (zero peak attenuation, zero off-sheet boost)
                is_normal_peak = (blended > p_plus) & (blended > p_minus) & (blended > 0.05)
                sharpened = torch.where(is_normal_peak, blended, sharpened)
            final_out = sharpened
        else:
            final_out = blended

    tiles_mutated = 0
    if verify_readonly:
        for sha_b, (_, t) in zip(shas_before, tiles):
            if sha_b != tensor_sha256(t):
                tiles_mutated += int(t.numel() * t.element_size())
    ct_mutated = 0
    if verify_readonly and ct_volume is not None:
        if ct_sha_before != tensor_sha256(ct_volume):
            ct_mutated = int(ct_volume.numel() * ct_volume.element_size())

    runtime_sec = time.perf_counter() - t0
    return BlendSharpenResult(
        output=final_out,
        blended_only=blended,
        weight_sum=w_sum.to(torch.float32),
        window_type=window_type,
        sharpen_applied=bool(apply_sharpen),
        min_weight_sum=min_w,
        all_voxels_strictly_positive_weight=all_pos,
        tiles_bytes_mutated=tiles_mutated,
        ct_bytes_mutated=ct_mutated,
        runtime_sec=float(runtime_sec),
        diagnostics={
            "finite": bool(torch.isfinite(final_out).all().item()),
            "output_min": float(final_out.min().item()),
            "output_max": float(final_out.max().item()),
            "mass_ratio_sharp_to_blend": float(final_out.sum().item() / max(blended.sum().item(), 1e-12)),
            "max_positive_delta_from_blend": float((final_out - blended).max().item()),
        },
    )


# =============================================================================
# FUNCTION 4 (T9-F / H9F-1, H9F-3): TIE PHASE DIPOLE & 3D INCLUSION DIAGNOSTIC
# =============================================================================


@dataclass
class PhaseDipoleDiagnosticResult:
    """Diagnostic-only output of `compute_phase_dipole_fringe_map_3d`."""

    p_fringe: torch.Tensor
    p_inclusion: torch.Tensor
    p_combined: torch.Tensor
    p_edge_dist: torch.Tensor
    w_clean: torch.Tensor
    derived_p3d: Optional[torch.Tensor]
    voxel_um: float
    crop_extent_mm: float
    prize_legal: bool
    ct_bytes_mutated: int
    p3d_bytes_mutated: int
    runtime_sec: float
    crop_anchors: Dict[str, float] = field(default_factory=dict)
    assumptions: Tuple[str, ...] = field(default_factory=tuple)


def _hessian_3d_eigenvalues_masked_torch(
    vol: torch.Tensor,
    sigma_vx: float,
    candidate_mask: torch.Tensor,
    chunk_voxels: int = 262144,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute sorted 3D Hessian eigenvalues (|l1| <= |l2| <= |l3|) on candidate voxels on active device."""
    s = float(sigma_vx)
    hz = _gaussian_filter_3d_torch(vol, s, order=(2, 0, 0))
    hy = _gaussian_filter_3d_torch(vol, s, order=(0, 2, 0))
    hx = _gaussian_filter_3d_torch(vol, s, order=(0, 0, 2))

    # Quick pre-filter: a bright 3D maximum must have negative Laplacian (hz + hy + hx < 0)
    active = candidate_mask & ((hz + hy + hx) < (-0.15 / max(s * s, 1e-4)))
    l1 = torch.zeros_like(vol, dtype=torch.float32)
    l2 = torch.zeros_like(vol, dtype=torch.float32)
    l3 = torch.zeros_like(vol, dtype=torch.float32)
    if not bool(active.any().item()):
        return l1, l2, l3

    hzy = _gaussian_filter_3d_torch(vol, s, order=(1, 1, 0))
    hzx = _gaussian_filter_3d_torch(vol, s, order=(1, 0, 1))
    hyx = _gaussian_filter_3d_torch(vol, s, order=(0, 1, 1))

    scale = float(s * s)
    flat_idx = torch.nonzero(active.reshape(-1), as_tuple=False).squeeze(-1)
    n_act = int(flat_idx.numel())

    hz_f = hz.reshape(-1)[flat_idx] * scale
    hy_f = hy.reshape(-1)[flat_idx] * scale
    hx_f = hx.reshape(-1)[flat_idx] * scale
    hzy_f = hzy.reshape(-1)[flat_idx] * scale
    hzx_f = hzx.reshape(-1)[flat_idx] * scale
    hyx_f = hyx.reshape(-1)[flat_idx] * scale

    l1_flat = l1.reshape(-1)
    l2_flat = l2.reshape(-1)
    l3_flat = l3.reshape(-1)

    step = max(1, int(chunk_voxels))
    for i0 in range(0, n_act, step):
        i1 = min(i0 + step, n_act)
        l_max, l_mid, l_min = _sym3x3_eigvals_desc(
            hz_f[i0:i1], hy_f[i0:i1], hx_f[i0:i1], hzy_f[i0:i1], hzx_f[i0:i1], hyx_f[i0:i1]
        )
        eigvals = torch.stack([l_min, l_mid, l_max], dim=-1)
        abs_order = torch.argsort(torch.abs(eigvals), dim=-1)
        sorted_eigs = torch.gather(eigvals, dim=-1, index=abs_order)
        idx_chunk = flat_idx[i0:i1]
        l1_flat[idx_chunk] = sorted_eigs[:, 0]
        l2_flat[idx_chunk] = sorted_eigs[:, 1]
        l3_flat[idx_chunk] = sorted_eigs[:, 2]

    return l1, l2, l3


def _score_inclusion_at_scale_torch(ct_z: torch.Tensor, sigma_vx: float) -> torch.Tensor:
    """Evaluate 3D spherical high-Z inclusion likelihood at a single Gaussian scale on active device."""
    z_sm = _gaussian_smooth_3d_torch(ct_z, max(0.8, 0.40 * float(sigma_vx)))
    cand = z_sm > 1.5
    if not bool(cand.any().item()):
        return torch.zeros_like(ct_z, dtype=torch.float32)
    l1, l2, l3 = _hessian_3d_eigenvalues_masked_torch(ct_z, float(sigma_vx), cand)
    all_neg = (l1 < 0.0) & (l2 < 0.0) & (l3 < 0.0)
    a1 = torch.abs(l1)
    a2 = torch.abs(l2)
    a3 = torch.abs(l3)
    r_iso = a1 / (a3 + 1e-6)
    r_plane = a1 / (torch.sqrt(a2 * a3) + 1e-6)
    blob_ratio = torch.sqrt(r_iso * r_plane)
    mag = torch.sqrt(l1 * l1 + l2 * l2 + l3 * l3)
    curv_gate = 1.0 - torch.exp(-0.5 * (mag / 0.90) ** 2)
    excess_gate = torch.sigmoid((z_sm - 2.6) / 0.65)
    blob_gate = torch.sigmoid((blob_ratio - 0.28) / 0.06)
    return torch.where(all_neg, blob_gate * curv_gate * excess_gate, torch.zeros_like(ct_z))


def compute_phase_dipole_fringe_map_3d(
    ct_cube: torch.Tensor,
    voxel_um: float = 9.362,
    *,
    p3d_cube: Optional[torch.Tensor] = None,
    return_derived_map: bool = False,
    alpha_attenuate: float = 0.65,
    fringe_dist_um: float = 28.0,
    macro_air_open_um: float = 24.0,
    inclusion_radii_um: Tuple[float, ...] = (32.0, 56.0, 90.0, 125.0),
    coarse_inclusion_radii_um: Tuple[float, ...] = (250.0, 450.0),
    edge_dist_decay_um: float = 48.0,
    max_crop_mm: float = 2.50,
    verify_readonly: bool = True,
) -> PhaseDipoleDiagnosticResult:
    """Compute strictly crop-local, um-scaled 3D TIE dipole-fringe & isotropic inclusion diagnostics.

    Runs 100% device-resident in PyTorch (CPU or CUDA) using separable 3D Gaussian derivative
    convolutions, GPU morphological opening, exact bounded separable 3D EDT, Z-chunked structure
    tensors, and coarse 4x pyramid Hessian scales for ~0.5-1.0 mm PHerc0813 W2-scale inclusions.

    Physics distinction (SCROLL_ANATOMY.md lines 269-308, 325-363):
    - Propagated 2D X-ray intensity follows linearized TIE:
      I_obs ~= (I_0 - (lambda * z_eff / (2*pi)) * nabla_perp^2 phi) * G_{sigma_PSF}.
    - Reconstructed 3D CT voxel intensity is the back-projected output of tomographic
      reconstruction (subject to polychromaticity, partial coherence, non-linear phase
      retrieval or unretrieved FBP, and local PSF blur). Thus `p_fringe` and `p_inclusion`
      are testable physical hypotheses, NOT material-composition ground truth.
    - Separates normal inter-wrap air gaps (parallel to local sheet normal `n_sheet`) from
      lateral tear/void discontinuities (air boundary gradient projected into the local
      sheet tangent plane `n_lat`) so intact recto ink is never confounded with tear fringes.
    - Brightness alone NEVER triggers `p_inclusion` (requires 3D spherical Hessian blobness
      l1 ~= l2 ~= l3 < 0 AND extreme local parenchyma excess) or `p_fringe` (requires a
      paired lateral macro-air trough, bright overshoot crest above inland sheet reference,
      and steep air-papyrus boundary step along `n_lat`).
    - Defaults to diagnostic output only (`return_derived_map=False`); raw CT and frozen
      `P_3d` are preserved byte-for-byte (`0 B` mutated).
    """
    if ct_cube.ndim != 3:
        raise ValueError(f"Expected 3D CT crop (D, H, W), got shape {tuple(ct_cube.shape)}")
    if p3d_cube is not None and tuple(p3d_cube.shape) != tuple(ct_cube.shape):
        raise ValueError(f"p3d_cube shape {tuple(p3d_cube.shape)} != ct_cube shape {tuple(ct_cube.shape)}")

    t0 = time.perf_counter()
    zyx = (int(ct_cube.shape[0]), int(ct_cube.shape[1]), int(ct_cube.shape[2]))
    crop_extent_mm = _check_crop_extent_mm(zyx, voxel_um, max_crop_mm)
    assert crop_extent_mm is not None

    ct_sha_before = tensor_sha256(ct_cube) if verify_readonly else ""
    p3d_sha_before = tensor_sha256(p3d_cube) if (verify_readonly and p3d_cube is not None) else ""

    dev = ct_cube.device
    ct_f = ct_cube.detach().to(torch.float32)

    with torch.no_grad():
        # 1. Strictly crop-local robust air & parenchyma anchors (zero external metadata, device-resident)
        anchors = _extract_crop_anchors_torch(ct_f)
        otsu_tau = anchors["otsu_tau"]
        deep_air_tau = anchors["deep_air_tau"]
        air_p50 = anchors["air_p50"]
        body_p50 = anchors["body_p50"]
        body_mad = anchors["body_mad"]
        body_p99 = anchors["body_p99"]
        body_sigma = max(body_mad, 6.0)

        # 2. Macro-air void mask via physical-um device-native 3D spherical opening (ignores 1-2 vx micro-pores)
        open_rad_vx = max(1, int(round(float(macro_air_open_um) / float(voxel_um))))
        deep_air_mask = ct_f < float(deep_air_tau)
        has_deep_air = bool(deep_air_mask.any().item())
        if has_deep_air:
            macro_air_mask = _binary_opening_3d_torch(deep_air_mask, open_rad_vx)
        else:
            macro_air_mask = torch.zeros_like(deep_air_mask, dtype=torch.bool)
        has_macro_air = bool(macro_air_mask.any().item())
        macro_air_frac = float(macro_air_mask.to(torch.float32).mean().item())

        # 3. Local mesoscale sheet normal `n_sheet` (rotation-invariant, Z-chunked for RTX 3080 VRAM safety)
        sigma_deriv_vx = max(1.0, 12.0 / float(voxel_um))
        sigma_win_vx = max(4.0, 85.0 / float(voxel_um))
        n_sheet = _estimate_local_normal_3d(ct_f, sigma_deriv=sigma_deriv_vx, sigma_win=sigma_win_vx)

        # 4. Separate lateral tear/void boundaries from normal inter-wrap air gaps
        ct_edge = _gaussian_smooth_3d_torch(ct_f, max(0.50, 5.0 / float(voxel_um)))

        if has_macro_air:
            air_field = macro_air_mask.to(torch.float32)
            air_smooth = _gaussian_smooth_3d_torch(air_field, max(1.2, 16.0 / float(voxel_um)))
            az, ay, ax = torch.gradient(air_smooth)
            g_air = torch.stack([az, ay, ax], dim=0)
            g_dot_n = (g_air * n_sheet).sum(dim=0, keepdim=True)
            g_lat = g_air - g_dot_n * n_sheet
            g_lat_norm = torch.linalg.norm(g_lat, dim=0)
            g_lat_um = g_lat_norm / float(voxel_um)

            not_air_bool = ~macro_air_mask
            not_air = not_air_bool.to(torch.float32)
            lat_rim_seed = (g_lat_um > 0.0085) & not_air_bool

            # Simple lateral edge-distance baseline (`p_edge_dist`) in physical um via exact bounded 3D EDT on device
            if bool(lat_rim_seed.any().item()):
                max_edt_um = 4.0 * max(float(fringe_dist_um), float(edge_dist_decay_um))
                max_edt_vx = max(12, int(math.ceil(max_edt_um / float(voxel_um))))
                d_lat_vx = _bounded_edt_3d_torch(lat_rim_seed, max_radius_vx=max_edt_vx)
                d_lat_um = d_lat_vx * float(voxel_um)
                p_edge_t = (
                    torch.exp(-0.5 * (d_lat_um / max(float(edge_dist_decay_um), 1.0)) ** 2) * not_air
                ).clamp(0.0, 1.0)
            else:
                d_lat_um = torch.full_like(ct_f, 1e6)
                p_edge_t = torch.zeros_like(ct_f)

            # Physical TIE bright-dark dipole-fringe likelihood (`p_fringe`) along lateral normal `n_lat`
            n_lat = g_lat / g_lat_norm.clamp(min=1e-6).unsqueeze(0)
            step_air_vx = max(2.5, (float(fringe_dist_um) + 6.0) / float(voxel_um))
            step_inland_vx = max(3.0, (float(fringe_dist_um) + 14.0) / float(voxel_um))
            step_crest_vx = max(1.0, 12.0 / float(voxel_um))

            i_air_side = _sample_along_normal_3d(ct_edge, n_lat, step_vx=step_air_vx)
            i_inland = _sample_along_normal_3d(ct_edge, n_lat, step_vx=-step_inland_vx)
            # Local peak overshoot across +/-12 um along n_lat captures full coherent TIE Fresnel rim (0..28 um)
            # while strictly vanishing inland (>50 um) where neither local voxel nor +/-12 um neighbor has an air trough.
            i_toward_air = _sample_along_normal_3d(ct_edge, n_lat, step_vx=step_crest_vx)
            i_toward_inland = _sample_along_normal_3d(ct_edge, n_lat, step_vx=-step_crest_vx)
            rim_local_peak = torch.maximum(ct_edge, torch.maximum(i_toward_air, i_toward_inland))

            # (a) Paired lateral macro-air trough along n_lat (eliminates fold-contact false positives!)
            trough_strength = torch.sigmoid((float(deep_air_tau) - i_air_side) / max(0.45 * body_sigma, 5.0))
            # (b) Bright rim overshoot strictly exceeding both crop parenchyma median and inland sheet
            ref_inland = torch.maximum(i_inland, torch.full_like(i_inland, float(body_p50)))
            crest_z = (rim_local_peak - ref_inland) / float(body_sigma)
            crest_strength = torch.sigmoid((crest_z - 1.95) / 0.55)
            # (c) Steep step contrast across the air-papyrus boundary
            step_n = (rim_local_peak - i_air_side) / float(body_sigma)
            dipole_strength = torch.sigmoid((step_n - 3.8) / 1.2)
            # (d) Tight lateral interface confinement band (0..~28 um from lateral tear rim)
            rim_band = torch.exp(-0.5 * (d_lat_um / max(0.95 * float(fringe_dist_um), 8.0)) ** 2)
            lat_gate = torch.sigmoid((g_lat_um - 0.0028) / 0.0012)

            p_fringe_t = (
                trough_strength * crest_strength * dipole_strength * rim_band * lat_gate * not_air
            ).clamp(0.0, 1.0)
            p_fringe_t = torch.where(p_fringe_t < 1e-4, torch.zeros_like(p_fringe_t), p_fringe_t)
        else:
            p_edge_t = torch.zeros_like(ct_f)
            p_fringe_t = torch.zeros_like(ct_f)

        # 5. Multi-scale 3D Hessian spherical high-Z inclusion likelihood (`p_inclusion`)
        # Brightness alone is NOT sufficient: requires 3D isotropy (|l1|/|l3| high, all < 0) + high z-score.
        ct_z = (ct_f - float(body_p50)) / float(body_sigma)
        best_inc = torch.zeros_like(ct_f)

        # Fine/meso full-resolution scales (compact mineral grains: ~64-250 um diameter)
        for r_um in inclusion_radii_um:
            sigma_vx = max(1.2, float(r_um) / (1.50 * float(voxel_um)))
            score_s = _score_inclusion_at_scale_torch(ct_z, sigma_vx)
            best_inc = torch.maximum(best_inc, score_s)

        # Coarse 4x avg-pooled pyramid scales (~0.5-1.0 mm PHerc0813 W2-scale inclusions when crop fits >=2.2*r_um)
        min_extent_um = float(min(zyx)) * float(voxel_um)
        active_coarse_radii = [
            float(r_um)
            for r_um in coarse_inclusion_radii_um
            if min(zyx) >= 32 and min_extent_um >= 2.2 * float(r_um)
        ]
        if active_coarse_radii:
            ct_z_c = F.avg_pool3d(ct_z[None, None, ...], kernel_size=4, stride=4)[0, 0]
            voxel_um_c = 4.0 * float(voxel_um)
            best_coarse = torch.zeros_like(ct_z_c)
            for r_um in active_coarse_radii:
                sigma_c = max(1.2, float(r_um) / (1.50 * voxel_um_c))
                score_c = _score_inclusion_at_scale_torch(ct_z_c, sigma_c)
                best_coarse = torch.maximum(best_coarse, score_c)
            if bool((best_coarse > 1e-4).any().item()):
                up_coarse = F.interpolate(
                    best_coarse[None, None, ...],
                    size=zyx,
                    mode="trilinear",
                    align_corners=False,
                )[0, 0]
                best_inc = torch.maximum(best_inc, up_coarse)

        p_inclusion_t = torch.where(best_inc < 1e-4, torch.zeros_like(best_inc), best_inc).clamp(0.0, 1.0)
        p_combined_t = torch.maximum(p_fringe_t, p_inclusion_t).clamp(0.0, 1.0)
        w_clean_t = (1.0 - float(alpha_attenuate) * p_combined_t).clamp(0.0, 1.0)

        derived_p3d: Optional[torch.Tensor] = None
        if return_derived_map and p3d_cube is not None:
            derived_p3d = (p3d_cube.detach().to(torch.float32) * w_clean_t).clamp(0.0, 1.0)

    ct_mut = 0
    p3d_mut = 0
    if verify_readonly:
        ct_mut = 0 if ct_sha_before == tensor_sha256(ct_cube) else int(ct_cube.numel() * ct_cube.element_size())
        if p3d_cube is not None:
            p3d_mut = 0 if p3d_sha_before == tensor_sha256(p3d_cube) else int(p3d_cube.numel() * p3d_cube.element_size())

    runtime_sec = time.perf_counter() - t0
    assumptions = (
        "Linearized paraxial TIE relates 2D propagated intensity to transverse phase Laplacian, not directly to 3D reconstructed CT.",
        "Transfer to 3D CT assumes approximately linear FBP/tomographic reconstruction without full phase retrieval erasing edge dipoles.",
        "Assumes polychromatic beam-hardening and ring artifacts do not mimic single-interface bright-dark dipoles.",
        "Assumes effective spatial resolution is locally stationary within the <=2.50 mm crop (voxel_um != exact effective PSF).",
        "Brightness alone does not identify material composition; p_inclusion requires simultaneous 3D spherical Hessian isotropy and extreme local excess.",
        "Separates normal inter-wrap air gaps from lateral tear/void discontinuities via crop-local mesoscale sheet normals (n_sheet) to protect intact recto carbon ink.",
    )
    return PhaseDipoleDiagnosticResult(
        p_fringe=p_fringe_t.to(dev),
        p_inclusion=p_inclusion_t.to(dev),
        p_combined=p_combined_t.to(dev),
        p_edge_dist=p_edge_t.to(dev),
        w_clean=w_clean_t.to(dev),
        derived_p3d=derived_p3d.to(dev) if derived_p3d is not None else None,
        voxel_um=float(voxel_um),
        crop_extent_mm=float(crop_extent_mm),
        prize_legal=True,
        ct_bytes_mutated=ct_mut,
        p3d_bytes_mutated=p3d_mut,
        runtime_sec=float(runtime_sec),
        crop_anchors={
            "otsu_tau": float(otsu_tau),
            "deep_air_tau": float(deep_air_tau),
            "air_p50": float(air_p50),
            "body_p50": float(body_p50),
            "body_mad": float(body_mad),
            "body_p99": float(body_p99),
            "macro_air_frac": float(macro_air_frac),
            "coarse_pyramid_scales_active": float(len(active_coarse_radii)),
        },
        assumptions=assumptions,
    )


# =============================================================================
# FUNCTION 5 (T9-F / H9F-2): VARIANCE-SAFE CROSS-REGIME RADIOMETRIC & PSF TRANSFER
# =============================================================================


@dataclass
class RadiometricTransferResult:
    """Output of `normalize_scroll_energy_psf_3d`."""

    normalized_ct: torch.Tensor
    src_voxel_um: float
    target_voxel_um: float
    gain_applied: float
    psf_sigma_vx_applied: float
    prize_legal: bool
    warnings: Tuple[str, ...]
    ct_bytes_mutated: int
    runtime_sec: float
    anchor_stats: Dict[str, float] = field(default_factory=dict)


def normalize_scroll_energy_psf_3d(
    ct_cube: torch.Tensor,
    src_voxel_um: float,
    target_voxel_um: float = 9.362,
    *,
    target_body_p50: float = 110.0,
    noise_variance_floor: float = 12.0,
    max_gain: float = 1.15,
    min_gain: float = 0.75,
    match_psf: bool = True,
    psf_match_factor: float = 0.45,
    scroll_anchors: Optional[Mapping[str, float]] = None,
    max_crop_mm: float = 2.50,
    verify_readonly: bool = True,
) -> RadiometricTransferResult:
    """Zero-learned-parameter, variance-safe air/parenchyma affine normalization + approx. PSF match.

    Scientific caveat:
    Across the 13 Grand Prize scrolls, voxel spacing (8.640 vs 9.362 um), X-ray energy
    (116 vs 113 keV), and scroll identity covary 100%. This operator tests cross-regime
    stabilization WITHOUT claiming an isolated effect of beam energy or an exact blur
    deconvolution from voxel spacing.

    Prize compliance:
    - With `scroll_anchors=None` (default), all statistics are computed strictly within the
      single <= 2.50 mm crop (`prize_legal=True`).
    - Passing external `scroll_anchors` sets `prize_legal=False` so non-permitted cross-crop
      metadata can never enter 3D prize inference silently.
    """
    if ct_cube.ndim != 3:
        raise ValueError(f"Expected 3D CT crop (D, H, W), got shape {tuple(ct_cube.shape)}")
    if src_voxel_um <= 0.0 or target_voxel_um <= 0.0:
        raise ValueError(f"Voxel spacings must be positive, got src={src_voxel_um}, target={target_voxel_um}")

    t0 = time.perf_counter()
    zyx = (int(ct_cube.shape[0]), int(ct_cube.shape[1]), int(ct_cube.shape[2]))
    _check_crop_extent_mm(zyx, src_voxel_um, max_crop_mm)
    ct_sha_before = tensor_sha256(ct_cube) if verify_readonly else ""

    ct_f = ct_cube.detach().to(torch.float32)

    warnings_list: List[str] = []
    with torch.no_grad():
        if scroll_anchors is None:
            prize_legal = True
            anchors = _extract_crop_anchors_torch(ct_f)
            otsu_tau = anchors["otsu_tau"]
            body_p50 = anchors["body_p50"]
            body_mad = anchors["body_mad"]
            air_p50 = anchors["air_p50"]
        else:
            prize_legal = False
            warnings_list.append("NON_PRIZE_LEGAL_EXTERNAL_METADATA: scroll_anchors supplied; keep outside 3D prize inference.")
            air_p50 = float(scroll_anchors.get("air_p50", 0.0))
            body_p50 = float(scroll_anchors["body_p50"])
            body_mad = float(scroll_anchors.get("body_mad", 15.0))
            otsu_tau = float(scroll_anchors.get("otsu_tau", 0.8 * body_p50))

        # Variance-safe two-point affine mapping (air_p50 -> 0, body_p50 -> target_body_p50)
        # Bounded gain prevents blank-sheet noise amplification (root cause of Wave-8 H8C-3 failure)
        span = max(body_p50 - air_p50, float(noise_variance_floor) * 2.0)
        raw_gain = float(target_body_p50) / span
        gain_eff = float(np.clip(raw_gain, float(min_gain), float(max_gain)))
        # Shift residual keeps body_p50 centered at target_body_p50 even when gain is clamped
        # while anchoring air near 0 via clamp(0, 255)
        body_center_shift = float(target_body_p50) - gain_eff * (body_p50 - air_p50)
        norm_ct = torch.clamp((ct_f - float(air_p50)) * gain_eff + body_center_shift, 0.0, 255.0)
        # Keep true air voxels anchored near 0 so air-trough physics are preserved
        if abs(body_center_shift) > 1e-4:
            air_blend = torch.sigmoid((ct_f - float(otsu_tau)) / max(0.5 * body_mad, 4.0))
            norm_ct = torch.clamp((ct_f - float(air_p50)) * gain_eff + air_blend * body_center_shift, 0.0, 255.0)

        # Approximate forward isotropic PSF matching (only finer -> coarser; NEVER deconvolve!)
        psf_sigma_vx = 0.0
        if match_psf and float(src_voxel_um) < float(target_voxel_um) - 1e-6:
            delta_um = math.sqrt(max(float(target_voxel_um) ** 2 - float(src_voxel_um) ** 2, 0.0))
            psf_sigma_vx = float(psf_match_factor) * (delta_um / float(src_voxel_um))
            if psf_sigma_vx > 0.05:
                norm_ct = _gaussian_smooth_3d_torch(norm_ct, psf_sigma_vx)
        elif match_psf and float(src_voxel_um) > float(target_voxel_um) + 1e-6:
            warnings_list.append(
                "src_voxel_um > target_voxel_um: skipping inverse deconvolution to prevent noise amplification."
            )

        # Measure output parenchyma stability on active device
        norm_body = norm_ct[ct_f >= float(otsu_tau)]
        if int(norm_body.numel()) < 16:
            norm_body = norm_ct.reshape(-1)
        norm_p50 = _safe_quantile_1d(norm_body, 0.50)
        norm_mad = 1.4826 * _safe_quantile_1d(torch.abs(norm_body - norm_p50), 0.50)

    ct_mut = 0
    if verify_readonly:
        ct_mut = 0 if ct_sha_before == tensor_sha256(ct_cube) else int(ct_cube.numel() * ct_cube.element_size())

    runtime_sec = time.perf_counter() - t0
    return RadiometricTransferResult(
        normalized_ct=norm_ct,
        src_voxel_um=float(src_voxel_um),
        target_voxel_um=float(target_voxel_um),
        gain_applied=float(gain_eff),
        psf_sigma_vx_applied=float(psf_sigma_vx),
        prize_legal=prize_legal,
        warnings=tuple(warnings_list),
        ct_bytes_mutated=ct_mut,
        runtime_sec=float(runtime_sec),
        anchor_stats={
            "src_air_p50": float(air_p50),
            "src_body_p50": float(body_p50),
            "src_body_mad": float(body_mad),
            "dst_body_p50": float(norm_p50),
            "dst_body_mad": float(norm_mad),
            "noise_mad_ratio": float(norm_mad / max(body_mad, 1e-6)),
        },
    )


# =============================================================================
# SYNTHETIC 3D PHANTOM SUITE (ALL AMENDED SUBGROUPS AT 8.640 & 9.362 um)
# =============================================================================


@dataclass
class SyntheticPhantomCase:
    """Self-contained synthetic 3D CT + ground-truth mask for controlled mechanism testing."""

    name: str
    category: str  # "ink" | "artifact" | "blank"
    subgroup: str
    voxel_um: float
    scan_kev_sim: int
    ct_cube: torch.Tensor
    roi_mask: torch.Tensor  # Voxels representing the target feature of interest


def _make_base_papyrus_sheet(
    shape: Tuple[int, int, int],
    voxel_um: float,
    body_p50: float,
    noise_std: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, int]:
    """Generate a synthetic intact papyrus sheet with orthogonal recto/verso fiber weave."""
    d, h, w = shape
    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    z_mid = d // 2
    half_thick_vx = (24.0 / voxel_um)  # ~48 um thick sheet (~5.1-5.6 vx)
    # Continuous papyrus slab around z_mid with realistic fiber weave
    sheet_profile = np.exp(-0.5 * (np.maximum(np.abs(zz - z_mid) - 0.65 * half_thick_vx, 0.0) / max(0.35 * half_thick_vx, 1.0)) ** 2)
    # Orthogonal recto/verso fibers (~120 um spacing)
    pitch_vx = 120.0 / voxel_um
    recto_fiber = np.cos(2.0 * np.pi * yy / pitch_vx) * np.exp(-0.5 * ((zz - (z_mid - 0.6 * half_thick_vx)) / 1.2) ** 2)
    verso_fiber = np.cos(2.0 * np.pi * xx / pitch_vx) * np.exp(-0.5 * ((zz - (z_mid + 0.6 * half_thick_vx)) / 1.2) ** 2)
    # Companion wraps above and below (separated by ~140 um air gap) so crop has realistic air + body
    wrap_pitch_vx = 175.0 / voxel_um
    ct = np.zeros(shape, dtype=np.float32)
    for k_wrap in (-1, 0, 1):
        zc = z_mid + k_wrap * wrap_pitch_vx
        if -half_thick_vx <= zc <= d + half_thick_vx:
            prof = np.exp(-0.5 * (np.maximum(np.abs(zz - zc) - 0.65 * half_thick_vx, 0.0) / max(0.35 * half_thick_vx, 1.0)) ** 2)
            ct = np.maximum(ct, prof * body_p50)
    ct = ct + sheet_profile * (4.5 * recto_fiber + 4.0 * verso_fiber)
    ct = ct + rng.normal(0.0, noise_std, size=shape).astype(np.float32) * (0.25 + 0.75 * (ct > 25.0))
    return np.clip(ct, 0.0, 255.0), z_mid


def build_turn9b_synthetic_phantoms(
    voxel_um: float = 9.362,
    shape: Tuple[int, int, int] = (48, 64, 64),
    seed: int = 42,
) -> Dict[str, SyntheticPhantomCase]:
    """Generate all 8 required Commission 9B synthetic 3D phantoms at a specified scan regime.

    Regime presets grounded in `p4_13scroll_habitat_profile_public.json`:
      - 8.640 um / 116 keV: body_p50=118.0, noise_std=6.5 (representative of PHerc0268/1218/1447)
      - 9.362 um / 113 keV: body_p50=105.0, noise_std=7.0 (representative of PHerc0813/0826/0841)
    """
    rng = np.random.default_rng(seed + int(round(voxel_um * 100)))
    is_864 = abs(voxel_um - 8.64) < 0.3
    body_p50 = 118.0 if is_864 else 105.0
    scan_kev = 116 if is_864 else 113
    noise_std = 6.2 if is_864 else 6.8
    d, h, w = shape
    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )

    cases: Dict[str, SyntheticPhantomCase] = {}
    half_thick_vx = 24.0 / voxel_um
    stroke_w_vx = max(1.5, 45.0 / voxel_um)  # ~45 um stroke half-width

    # 1. Blank intact papyrus weave
    ct_blank, z_mid = _make_base_papyrus_sheet(shape, voxel_um, body_p50, noise_std, rng)
    z_recto = int(round(z_mid - 0.55 * half_thick_vx))
    roi_blank = (np.abs(zz - z_recto) <= 1.5) & (yy >= 16) & (yy < h - 16) & (xx >= 16) & (xx < w - 16)
    cases["blank_weave"] = SyntheticPhantomCase(
        name="blank_weave",
        category="blank",
        subgroup="blank_weave",
        voxel_um=voxel_um,
        scan_kev_sim=scan_kev,
        ct_cube=torch.from_numpy(ct_blank),
        roi_mask=torch.from_numpy(roi_blank),
    )

    # 2. Clean faint flat-sheet carbon ink (thin raised surface deposit on intact parenchyma)
    ct_clean, z_mid = _make_base_papyrus_sheet(shape, voxel_um, body_p50, noise_std, rng)
    # Curved stroke ("Gamma/Pi"-like open strokes) strictly 1-2 vx thick on recto face
    stroke_mask = (
        (np.abs(zz - z_recto) <= 1.2)
        & (
            ((np.abs(yy - h * 0.45) <= stroke_w_vx * 0.55) & (xx >= w * 0.25) & (xx <= w * 0.72))
            | ((np.abs(xx - w * 0.35) <= stroke_w_vx * 0.55) & (yy >= h * 0.30) & (yy <= h * 0.72))
        )
    )
    # Subtle faint carbon ink contrast (+11 uint8 raised thin coating; no air trough, no 3D sphere)
    ct_clean = np.clip(ct_clean + stroke_mask.astype(np.float32) * 11.0, 0.0, 255.0)
    cases["clean_ink"] = SyntheticPhantomCase(
        name="clean_ink",
        category="ink",
        subgroup="clean_ink",
        voxel_um=voxel_um,
        scan_kev_sim=scan_kev,
        ct_cube=torch.from_numpy(ct_clean),
        roi_mask=torch.from_numpy(stroke_mask),
    )

    # 3. Crackle / fragmented ink on intact sheet (micro-cracks ~1 vx wide inside stroke)
    ct_crackle, z_mid = _make_base_papyrus_sheet(shape, voxel_um, body_p50, noise_std, rng)
    crackle_gaps = ((np.floor(xx).astype(int) % 5) == 0) & ((np.floor(yy).astype(int) % 4) == 0)
    crackle_ink = stroke_mask & (~crackle_gaps)
    ct_crackle = np.clip(
        ct_crackle + crackle_ink.astype(np.float32) * 14.0 - (stroke_mask & crackle_gaps).astype(np.float32) * 18.0,
        0.0,
        255.0,
    )
    cases["crackle_ink"] = SyntheticPhantomCase(
        name="crackle_ink",
        category="ink",
        subgroup="crackle_ink",
        voxel_um=voxel_um,
        scan_kev_sim=scan_kev,
        ct_cube=torch.from_numpy(ct_crackle),
        roi_mask=torch.from_numpy(crackle_ink),
    )

    # 4. Faint ink beside a macro-air void (~65 um inland from a sharp void/tear edge)
    ct_beside, z_mid = _make_base_papyrus_sheet(shape, voxel_um, body_p50, noise_std, rng)
    void_x = int(round(w * 0.34))
    void_mask = xx < void_x
    ct_beside[void_mask] = rng.normal(2.0, 1.5, size=int(void_mask.sum())).clip(0.0, 20.0)
    # Add realistic TIE bright-dark fringe strictly along the void edge (0-25 um)
    dx_um = (xx - void_x) * voxel_um
    fringe_crest = np.exp(-0.5 * ((dx_um - 12.0) / 8.0) ** 2) * (dx_um >= 0) * (np.abs(zz - z_mid) <= half_thick_vx)
    ct_beside = np.clip(ct_beside + 38.0 * fringe_crest, 0.0, 255.0)
    # Genuine faint ink stroke sitting ~65-95 um inland from the void
    ink_beside_mask = (
        (np.abs(zz - z_recto) <= 1.2)
        & (dx_um >= 58.0)
        & (dx_um <= 95.0)
        & (yy >= h * 0.25)
        & (yy <= h * 0.75)
    )
    ct_beside = np.clip(ct_beside + ink_beside_mask.astype(np.float32) * 10.5, 0.0, 255.0)
    cases["faint_ink_beside_void"] = SyntheticPhantomCase(
        name="faint_ink_beside_void",
        category="ink",
        subgroup="faint_ink_beside_void",
        voxel_um=voxel_um,
        scan_kev_sim=scan_kev,
        ct_cube=torch.from_numpy(ct_beside),
        roi_mask=torch.from_numpy(ink_beside_mask),
    )

    # 5. Cracked stroke over a tear lip (genuine ink stroke crossing up to a macro tear lip)
    ct_tear_ink, z_mid = _make_base_papyrus_sheet(shape, voxel_um, body_p50, noise_std, rng)
    tear_y = int(round(h * 0.50))
    tear_half_vx = max(3, int(round(32.0 / voxel_um)))
    tear_void = np.abs(yy - tear_y) <= tear_half_vx
    ct_tear_ink[tear_void] = rng.normal(2.0, 1.5, size=int(tear_void.sum())).clip(0.0, 20.0)
    # Mild phase rim at tear lip + genuine cracked stroke running right onto both lips
    dy_lip_um = np.maximum(np.abs(yy - tear_y) - tear_half_vx, 0.0) * voxel_um
    mild_lip_fringe = np.exp(-0.5 * ((dy_lip_um - 10.0) / 8.0) ** 2) * (~tear_void) * (np.abs(zz - z_mid) <= half_thick_vx)
    ct_tear_ink = np.clip(ct_tear_ink + 24.0 * mild_lip_fringe, 0.0, 255.0)
    cracked_lip_stroke = (
        (np.abs(zz - z_recto) <= 1.2)
        & (~tear_void)
        & (dy_lip_um <= 65.0)
        & (np.abs(xx - w * 0.50) <= stroke_w_vx * 0.75)
    )
    ct_tear_ink = np.clip(ct_tear_ink + cracked_lip_stroke.astype(np.float32) * 13.0, 0.0, 255.0)
    cases["cracked_stroke_over_tear_lip"] = SyntheticPhantomCase(
        name="cracked_stroke_over_tear_lip",
        category="ink",
        subgroup="cracked_stroke_over_tear_lip",
        voxel_um=voxel_um,
        scan_kev_sim=scan_kev,
        ct_cube=torch.from_numpy(ct_tear_ink),
        roi_mask=torch.from_numpy(cracked_lip_stroke),
    )

    # 6. TIE air-edge phase-contrast dipole halo (sharp delamination / tear boundary artifact)
    ct_fringe, z_mid = _make_base_papyrus_sheet(shape, voxel_um, body_p50, noise_std, rng)
    void_x_f = int(round(w * 0.45))
    void_f = xx < void_x_f
    ct_fringe[void_f] = rng.normal(1.5, 1.2, size=int(void_f.sum())).clip(0.0, 18.0)
    dxf_um = (xx - void_x_f) * voxel_um
    # Classic bright-dark TIE Fresnel dipole right along the air/papyrus step edge
    in_sheet_f = np.abs(zz - z_mid) <= half_thick_vx
    dipole_crest = np.exp(-0.5 * ((dxf_um - 12.0) / 9.0) ** 2) * (dxf_um >= 0) * in_sheet_f
    ct_fringe = np.clip(ct_fringe + 48.0 * dipole_crest, 0.0, 255.0)
    roi_fringe = (dxf_um >= 0.0) & (dxf_um <= 26.0) & (np.abs(zz - z_recto) <= 1.5) & in_sheet_f & (yy >= 12) & (yy < h - 12)
    cases["tie_air_dipole_fringe"] = SyntheticPhantomCase(
        name="tie_air_dipole_fringe",
        category="artifact",
        subgroup="tie_air_dipole_fringe",
        voxel_um=voxel_um,
        scan_kev_sim=scan_kev,
        ct_cube=torch.from_numpy(ct_fringe),
        roi_mask=torch.from_numpy(roi_fringe),
    )

    # 7. Isolated 3D high-Z mineral / resin inclusion (PHerc0813 W2 analog)
    ct_inc, z_mid = _make_base_papyrus_sheet(shape, voxel_um, body_p50, noise_std, rng)
    rad_inc_um = 68.0  # ~136 um diameter compact 3D sphere (scales identically in physical um!)
    dist_sphere_um = np.sqrt(
        ((zz - z_mid) * voxel_um) ** 2 + ((yy - h * 0.5) * voxel_um) ** 2 + ((xx - w * 0.5) * voxel_um) ** 2
    )
    inc_profile = np.exp(-0.5 * (dist_sphere_um / (0.65 * rad_inc_um)) ** 2)
    # Physical solid high-Z mineral grain has high attenuation everywhere inside the sphere (even if protruding past wrap surface)
    mineral_attenuation = (body_p50 + 105.0) * inc_profile
    ring_halo = -10.0 * np.exp(-0.5 * ((dist_sphere_um - 1.35 * rad_inc_um) / 14.0) ** 2)
    ct_inc = np.clip(np.maximum(ct_inc, mineral_attenuation) + ring_halo * (ct_inc > 30.0), 0.0, 255.0)
    roi_inc = (dist_sphere_um <= 0.60 * rad_inc_um) & (ct_inc > body_p50 + 25.0)
    cases["isolated_inclusion"] = SyntheticPhantomCase(
        name="isolated_inclusion",
        category="artifact",
        subgroup="isolated_inclusion",
        voxel_um=voxel_um,
        scan_kev_sim=scan_kev,
        ct_cube=torch.from_numpy(ct_inc),
        roi_mask=torch.from_numpy(roi_inc),
    )

    # 8. Fold contact / compressed double-sheet ridge (no air trough — distinct from TIE air fringe!)
    ct_fold, z_mid = _make_base_papyrus_sheet(shape, voxel_um, body_p50, noise_std, rng)
    fold_x = w * 0.50
    fold_dist_um = np.abs(xx - fold_x) * voxel_um
    # Two sheets pinched tightly into a 1D bright compressed crease along Y (no air void!)
    fold_ridge = np.exp(-0.5 * (fold_dist_um / 22.0) ** 2) * np.exp(-0.5 * ((zz - z_mid) / (1.4 * half_thick_vx)) ** 2)
    ct_fold = np.clip(ct_fold + 36.0 * fold_ridge, 0.0, 255.0)
    roi_fold = (fold_dist_um <= 22.0) & (np.abs(zz - z_recto) <= 1.5) & (yy >= 12) & (yy < h - 12)
    cases["fold_contact"] = SyntheticPhantomCase(
        name="fold_contact",
        category="artifact",
        subgroup="fold_contact",
        voxel_um=voxel_um,
        scan_kev_sim=scan_kev,
        ct_cube=torch.from_numpy(ct_fold),
        roi_mask=torch.from_numpy(roi_fold),
    )

    return cases


def build_large_inclusion_phantom(
    voxel_um: float = 9.362,
    shape: Tuple[int, int, int] = (96, 128, 128),
    radius_um: float = 300.0,
    seed: int = 42,
) -> SyntheticPhantomCase:
    """Generate a ~0.6-1.0 mm globular high-Z mineral/resin inclusion (PHerc0813 W2 analog)."""
    rng = np.random.default_rng(seed + 777 + int(round(voxel_um * 100)))
    is_864 = abs(voxel_um - 8.64) < 0.3
    body_p50 = 118.0 if is_864 else 105.0
    scan_kev = 116 if is_864 else 113
    noise_std = 6.2 if is_864 else 6.8
    d, h, w = shape
    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    ct_inc, z_mid = _make_base_papyrus_sheet(shape, voxel_um, body_p50, noise_std, rng)
    dist_sphere_um = np.sqrt(
        ((zz - z_mid) * voxel_um) ** 2 + ((yy - h * 0.5) * voxel_um) ** 2 + ((xx - w * 0.5) * voxel_um) ** 2
    )
    inc_profile = np.exp(-0.5 * (dist_sphere_um / (0.65 * float(radius_um))) ** 2)
    mineral_attenuation = (body_p50 + 105.0) * inc_profile
    ct_inc = np.clip(np.maximum(ct_inc, mineral_attenuation), 0.0, 255.0)
    roi_inc = (dist_sphere_um <= 0.55 * float(radius_um)) & (ct_inc > body_p50 + 25.0)
    return SyntheticPhantomCase(
        name="large_inclusion_w2_analog",
        category="artifact",
        subgroup="large_inclusion_w2_analog",
        voxel_um=float(voxel_um),
        scan_kev_sim=scan_kev,
        ct_cube=torch.from_numpy(ct_inc),
        roi_mask=torch.from_numpy(roi_inc),
    )


def evaluate_t9f_ablation_on_phantoms(
    voxel_ums: Sequence[float] = (8.640, 9.362),
    shape: Tuple[int, int, int] = (48, 64, 64),
    seed: int = 42,
    alpha_attenuate: float = 0.65,
) -> Dict[str, Any]:
    """Compare no correction vs edge-distance baseline vs p_fringe vs p_inclusion vs combined across both scales."""
    results_by_scale: Dict[str, Any] = {}
    for v_um in voxel_ums:
        key = f"{v_um:.3f}um"
        cases = build_turn9b_synthetic_phantoms(voxel_um=v_um, shape=shape, seed=seed)
        per_case: Dict[str, Dict[str, float]] = {}
        # Collect voxel-level scores for clean+crackle ink vs TIE fringe+inclusion, AND full subgroup breakdown
        scores_ink_core: Dict[str, List[np.ndarray]] = {m: [] for m in ("none", "edge_dist", "p_fringe", "p_inclusion", "combined")}
        scores_art_core: Dict[str, List[np.ndarray]] = {m: [] for m in ("none", "edge_dist", "p_fringe", "p_inclusion", "combined")}
        scores_ink_all: Dict[str, List[np.ndarray]] = {m: [] for m in ("none", "edge_dist", "p_fringe", "p_inclusion", "combined")}
        scores_art_all: Dict[str, List[np.ndarray]] = {m: [] for m in ("none", "edge_dist", "p_fringe", "p_inclusion", "combined")}

        for cname, case in cases.items():
            diag = compute_phase_dipole_fringe_map_3d(
                case.ct_cube,
                voxel_um=v_um,
                return_derived_map=False,
                alpha_attenuate=alpha_attenuate,
            )
            roi = case.roi_mask.numpy().astype(bool)
            s_map = {
                "none": np.zeros(int(roi.sum()), dtype=np.float64),
                "edge_dist": diag.p_edge_dist.cpu().numpy()[roi].astype(np.float64),
                "p_fringe": diag.p_fringe.cpu().numpy()[roi].astype(np.float64),
                "p_inclusion": diag.p_inclusion.cpu().numpy()[roi].astype(np.float64),
                "combined": diag.p_combined.cpu().numpy()[roi].astype(np.float64),
            }
            per_case[cname] = {
                "category": case.category,
                "n_roi_voxels": int(roi.sum()),
                "mean_edge_dist": float(s_map["edge_dist"].mean()),
                "mean_p_fringe": float(s_map["p_fringe"].mean()),
                "mean_p_inclusion": float(s_map["p_inclusion"].mean()),
                "mean_combined": float(s_map["combined"].mean()),
                "p95_combined": float(np.quantile(s_map["combined"], 0.95)),
                "retention_none": 1.0,
                "retention_edge_dist": float(np.mean(1.0 - alpha_attenuate * s_map["edge_dist"])),
                "retention_p_fringe": float(np.mean(1.0 - alpha_attenuate * s_map["p_fringe"])),
                "retention_p_inclusion": float(np.mean(1.0 - alpha_attenuate * s_map["p_inclusion"])),
                "retention_combined": float(np.mean(1.0 - alpha_attenuate * s_map["combined"])),
            }
            if cname in ("clean_ink", "crackle_ink"):
                for m in s_map:
                    scores_ink_core[m].append(s_map[m])
            if cname in ("tie_air_dipole_fringe", "isolated_inclusion"):
                for m in s_map:
                    scores_art_core[m].append(s_map[m])
            if case.category == "ink":
                for m in s_map:
                    scores_ink_all[m].append(s_map[m])
            elif case.category == "artifact":
                for m in s_map:
                    scores_art_all[m].append(s_map[m])

        summary_methods: Dict[str, Dict[str, float]] = {}
        for m in ("none", "edge_dist", "p_fringe", "p_inclusion", "combined"):
            y_core = np.concatenate([np.ones(sum(a.size for a in scores_art_core[m])), np.zeros(sum(a.size for a in scores_ink_core[m]))])
            s_core = np.concatenate(scores_art_core[m] + scores_ink_core[m])
            y_all = np.concatenate([np.ones(sum(a.size for a in scores_art_all[m])), np.zeros(sum(a.size for a in scores_ink_all[m]))])
            s_all = np.concatenate(scores_art_all[m] + scores_ink_all[m])
            summary_methods[m] = {
                "auc_core_fringe_inc_vs_clean_crackle": _roc_auc_binary(y_core, s_core),
                "auc_all_artifacts_incl_fold_vs_all_ink": _roc_auc_binary(y_all, s_all),
                "clean_ink_retention": per_case["clean_ink"][f"retention_{m}"],
                "crackle_ink_retention": per_case["crackle_ink"][f"retention_{m}"],
                "faint_ink_beside_void_retention": per_case["faint_ink_beside_void"][f"retention_{m}"],
                "cracked_stroke_over_tear_lip_retention": per_case["cracked_stroke_over_tear_lip"][f"retention_{m}"],
            }

        results_by_scale[key] = {
            "voxel_um": float(v_um),
            "per_subgroup": per_case,
            "method_ablation": summary_methods,
        }
    return results_by_scale


# =============================================================================
# DETERMINISTIC NON-EQUIVARIANT SURROGATE MODEL FOR BENCHMARKING & TESTING
# =============================================================================


class AsymmetricSurrogate3D(torch.nn.Module):
    """Lightweight deterministic non-D4-equivariant 3D predictor for testing T9-E operators.

    Deliberately breaks XY rotational and reflection symmetry via an asymmetric directional
    kernel so unit tests verify that `d4_xy_tta_predict_3d` confers exact subgroup equivariance
    WITHOUT requiring the single-view model to be D4-equivariant.
    """

    def __init__(self) -> None:
        super().__init__()
        kernel = torch.tensor(
            [
                [[0.05, 0.10, -0.05], [0.20, 0.40, -0.15], [-0.10, 0.05, 0.12]],
                [[0.15, 0.35, 0.05], [0.50, 1.00, -0.25], [-0.05, 0.25, 0.18]],
                [[-0.08, 0.04, 0.02], [0.10, 0.30, -0.10], [0.02, -0.04, 0.09]],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("weight", (kernel / kernel.abs().sum()).view(1, 1, 3, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_ndim = x.ndim
        v = x.to(torch.float32)
        if orig_ndim == 3:
            v = v[None, None, ...]
        elif orig_ndim == 4:
            v = v[None, ...]
        # Normalize crop intensity gently into logits
        v_norm = (v - 105.0) / 25.0
        out = F.conv3d(F.pad(v_norm, (1, 1, 1, 1, 1, 1), mode="replicate"), self.weight)
        prob = torch.sigmoid(out)
        if orig_ndim == 3:
            return prob[0, 0]
        if orig_ndim == 4:
            return prob[0]
        return prob


# =============================================================================
# BENCHMARK & VERIFICATION CLI (--benchmark-cuda)
# =============================================================================


def _timed_run(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int = 2,
    repeats: int = 5,
) -> Dict[str, Any]:
    """Synchronized benchmark reporting warmup, median, p95, and peak allocated memory."""
    is_cuda = device.type == "cuda"
    for _ in range(warmup):
        _ = fn()
        if is_cuda:
            torch.cuda.synchronize(device)

    times_ms: List[float] = []
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    else:
        tracemalloc.start()

    for _ in range(repeats):
        if is_cuda:
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(device)
            ev_start.record()
            _ = fn()
            ev_end.record()
            torch.cuda.synchronize(device)
            times_ms.append(float(ev_start.elapsed_time(ev_end)))
        else:
            t0 = time.perf_counter()
            _ = fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    if is_cuda:
        peak_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
    else:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mib = float(peak_bytes) / (1024.0 ** 2)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "warmup_iters": int(warmup),
        "timed_iters": int(repeats),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.quantile(arr, 0.95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "peak_allocated_mib": float(peak_mib),
        "measurement_mode": "measured_cuda" if is_cuda else "measured_cpu",
    }


def run_verification_and_benchmark(
    benchmark_cuda: bool = False,
    cube_size: int = 64,
    warmup: int = 2,
    repeats: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run deterministic Commission 9B operator verification and synchronized benchmarks."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    use_cuda = bool(benchmark_cuda and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "none (CPU-only)"

    hw_info = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_used": str(device),
        "gpu_name": gpu_name,
        "resource_module_available": resource is not None,
        "seed": int(seed),
        "batch_size": 1,
        "benchmark_cube_shape": [int(cube_size), int(cube_size), int(cube_size)],
    }

    # --- T9-E Benchmark & Equivariance Checks ---
    surrogate = AsymmetricSurrogate3D().to(device).eval()
    rng = np.random.default_rng(seed)
    cube_np = rng.uniform(0.0, 200.0, size=(cube_size, cube_size, cube_size)).astype(np.float32)
    cube_t = torch.from_numpy(cube_np).to(device)

    # 1. Exact D4 subgroup equivariance check (using asymmetric surrogate on 16x24x24)
    small_cube = torch.from_numpy(rng.uniform(0.0, 200.0, size=(12, 20, 20)).astype(np.float32)).to(device)
    equivariance_report: Dict[str, Dict[str, Any]] = {}
    for k in VALID_D4_VIEW_COUNTS:
        base_res = d4_xy_tta_predict_3d(small_cube, surrogate, k_views=k, aggregation="logit_mean", voxel_um=9.362)
        max_err = 0.0
        for h_view in get_d4_xy_views(k):
            lhs = d4_xy_tta_predict_3d(
                apply_d4_xy_view(small_cube, h_view), surrogate, k_views=k, aggregation="logit_mean", voxel_um=9.362
            ).prediction
            rhs = apply_d4_xy_view(base_res.prediction, h_view)
            max_err = max(max_err, float((lhs - rhs).abs().max().item()))
        equivariance_report[f"k{k}"] = {
            "subgroup": base_res.subgroup_name,
            "max_abs_equivariance_err": max_err,
            "pass_lt_1e5": bool(max_err < 1e-5),
            "z_axis_preserved": base_res.z_axis_preserved,
            "ct_bytes_mutated": base_res.ct_bytes_mutated,
        }

    # 2. Synchronized TTA operator timings for k in {1, 2, 4, 8} (surrogate model ONLY — NOT full DinoVol+reader-v3!)
    tta_bench: Dict[str, Any] = {}
    for k in VALID_D4_VIEW_COUNTS:
        tta_bench[f"k{k}_surrogate_only"] = _timed_run(
            lambda kk=k: d4_xy_tta_predict_3d(
                cube_t, surrogate, k_views=kk, aggregation="epistemic_logit", voxel_um=9.362, verify_readonly=False
            ),
            device=device,
            warmup=warmup,
            repeats=repeats,
        )

    # 3. Fusion ablation on synthetic correlated dual-model predictions with matched-recall check
    n_vox = 16384
    y_bin = (rng.random(n_vox) < 0.08).astype(np.int64)
    # Model A (high recall, moderate blank noise) vs Model B (sharper blank suppression, slight lower recall)
    la_syn = np.where(y_bin == 1, rng.normal(1.2, 0.9, n_vox), rng.normal(-1.8, 1.0, n_vox))
    lb_syn = np.where(y_bin == 1, rng.normal(0.9, 1.0, n_vox), rng.normal(-2.3, 0.85, n_vox))
    # Inject 1% single-model rogue spikes on blank voxels in Model A only
    rogue_mask = (y_bin == 0) & (rng.random(n_vox) < 0.015)
    la_syn[rogue_mask] = rng.normal(2.5, 0.4, int(rogue_mask.sum()))
    pa_t = torch.sigmoid(torch.from_numpy(la_syn.astype(np.float32))).view(16, 32, 32)
    pb_t = torch.sigmoid(torch.from_numpy(lb_syn.astype(np.float32))).view(16, 32, 32)
    fusion_ablation: Dict[str, Any] = {}
    for meth in VALID_FUSION_METHODS:
        fres = fuse_canonical_3d_logits(pa_t, pb_t, method=meth, weight_a=0.70, disagreement_beta=0.30)
        fusion_ablation[meth] = evaluate_matched_recall_metrics(fres.fused, y_bin, target_recalls=(0.50, 0.70, 0.85))
    # Verify probability shrinkage cannot win at matched recall
    shrunk_metrics = evaluate_matched_recall_metrics(pa_t * 0.5, y_bin, target_recalls=(0.50, 0.70, 0.85))
    fusion_ablation["shrunk_model_a_0p5x_control"] = shrunk_metrics

    # 4. Tile blending & optional sharpening evaluated separately
    # Two overlapping tiles with synthetic boundary-glow bias (+0.20 near edges) over a thin sheet
    base_vol = torch.zeros((32, 48, 48), dtype=torch.float32)
    zz_b = torch.arange(32, dtype=torch.float32)[:, None, None]
    sheet_sig = 0.75 * torch.exp(-0.5 * ((zz_b - 16.0) / 1.8) ** 2).expand(32, 48, 48)
    base_vol = sheet_sig.clone()
    tile_h = 32
    t1 = base_vol[:, :, 0:tile_h].clone()
    t2 = base_vol[:, :, 16:48].clone()
    # Add zero-padding border glow artifact on the interior faces (x=31 of t1, x=0 of t2)
    t1[:, :, -2:] = torch.clamp(t1[:, :, -2:] + 0.18, 0.0, 1.0)
    t2[:, :, :2] = torch.clamp(t2[:, :, :2] + 0.18, 0.0, 1.0)

    blend_ablation: Dict[str, Any] = {}
    for wtype in VALID_WINDOW_TYPES:
        bres = sharpen_and_blend_3d_cube([((0, 0, 0), t1), ((0, 0, 16), t2)], (32, 48, 48), window_type=wtype, apply_sharpen=False)
        # Seam step across x=15->16 and x=31->32
        seam_err = float(
            max(
                (bres.output[:, :, 16] - bres.output[:, :, 15]).abs().max().item(),
                (bres.output[:, :, 32] - bres.output[:, :, 31]).abs().max().item(),
            )
        )
        # Constant reconstruction check
        c1 = torch.full((32, 48, tile_h), 0.42, dtype=torch.float32)
        c2 = torch.full((32, 48, tile_h), 0.42, dtype=torch.float32)
        cres = sharpen_and_blend_3d_cube([((0, 0, 0), c1), ((0, 0, 16), c2)], (32, 48, 48), window_type=wtype, apply_sharpen=False)
        const_err = float((cres.output - 0.42).abs().max().item())
        # Adjacent-sheet leakage at z = 16 +/- 6 vx
        nbr_leak_base = float(bres.output[[10, 22], :, :].mean().item())
        sres = sharpen_and_blend_3d_cube([((0, 0, 0), t1), ((0, 0, 16), t2)], (32, 48, 48), window_type=wtype, apply_sharpen=True)
        nbr_leak_sharp = float(sres.output[[10, 22], :, :].mean().item())
        blend_ablation[wtype] = {
            "const_recon_max_err": const_err,
            "min_weight_sum": bres.min_weight_sum,
            "seam_max_step": seam_err,
            "nbr_leak_blend_only": nbr_leak_base,
            "nbr_leak_blend_and_sharpen": nbr_leak_sharp,
            "leak_non_increasing": bool(nbr_leak_sharp <= nbr_leak_base + 1e-6),
            "recto_peak_blend_only": float(bres.output[16, :, :].mean().item()),
            "recto_peak_blend_and_sharpen": float(sres.output[16, :, :].mean().item()),
        }

    # --- T9-F Synthetic Phantom Ablation & Cross-Regime Transfer ---
    t9f_ablation = evaluate_t9f_ablation_on_phantoms(voxel_ums=(8.640, 9.362), shape=(48, 64, 64), seed=seed)

    # Cross-regime radiometric transfer benchmark (8.640/116keV vs 9.362/113keV synthetic clean ink)
    p_864 = build_turn9b_synthetic_phantoms(voxel_um=8.640, shape=(48, 64, 64), seed=seed)["clean_ink"].ct_cube
    p_936 = build_turn9b_synthetic_phantoms(voxel_um=9.362, shape=(48, 64, 64), seed=seed)["clean_ink"].ct_cube
    norm_864 = normalize_scroll_energy_psf_3d(p_864, src_voxel_um=8.640, target_voxel_um=9.362)
    norm_936 = normalize_scroll_energy_psf_3d(p_936, src_voxel_um=9.362, target_voxel_um=9.362)

    t9f_bench = _timed_run(
        lambda: compute_phase_dipole_fringe_map_3d(p_936.to(device), voxel_um=9.362, verify_readonly=False),
        device=device,
        warmup=1,
        repeats=3,
    )
    t9f_cube_bench = _timed_run(
        lambda: compute_phase_dipole_fringe_map_3d(cube_t, voxel_um=9.362, verify_readonly=False),
        device=device,
        warmup=1,
        repeats=max(1, min(3, repeats)),
    )
    t9f_norm_bench = _timed_run(
        lambda: normalize_scroll_energy_psf_3d(cube_t, src_voxel_um=8.640, target_voxel_um=9.362, verify_readonly=False),
        device=device,
        warmup=1,
        repeats=max(1, min(3, repeats)),
    )

    report = {
        "hardware": hw_info,
        "public_safe_no_coordinates": True,
        "frozen_fusion_config_default": get_frozen_fusion_config("baseline_hold"),
        "t9e": {
            "d4_equivariance": equivariance_report,
            "surrogate_tta_timings_note": (
                "Measured on lightweight AsymmetricSurrogate3D ONLY; full prize pipeline "
                "(DinoVol CompassRoPE + atlas-mini-h-allowed + reader-v3 + adapters + splat) "
                "must be measured separately on RTX 3080 / G4 Blackwell."
            ),
            "surrogate_tta_timings": tta_bench,
            "synthetic_fusion_ablation": fusion_ablation,
            "tile_blend_and_sharpen_ablation": blend_ablation,
        },
        "t9f": {
            "synthetic_phantom_ablation": t9f_ablation,
            "cross_regime_normalization": {
                "8p640um_to_9p362um": {
                    "prize_legal": norm_864.prize_legal,
                    "gain_applied": norm_864.gain_applied,
                    "psf_sigma_vx_applied": norm_864.psf_sigma_vx_applied,
                    "anchor_stats": norm_864.anchor_stats,
                },
                "9p362um_to_9p362um": {
                    "prize_legal": norm_936.prize_legal,
                    "gain_applied": norm_936.gain_applied,
                    "psf_sigma_vx_applied": norm_936.psf_sigma_vx_applied,
                    "anchor_stats": norm_936.anchor_stats,
                },
            },
            "dipole_operator_timing_48x64x64": t9f_bench,
            "dipole_operator_timing_benchmark_cube": t9f_cube_bench,
            "radiometric_operator_timing_benchmark_cube": t9f_norm_bench,
        },
    }
    assert_coordinate_free_dict(report)
    gc.collect()
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Commission 9B T9-E / T9-F Verification & Benchmark CLI")
    parser.add_argument("--benchmark-cuda", action="store_true", help="Run CUDA synchronized timing if CUDA is available")
    parser.add_argument("--cube-size", type=int, default=64, help="Benchmark cube side length (default 64; use 256 on GPU)")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations before timing")
    parser.add_argument("--repeats", type=int, default=5, help="Timed iterations for median/p95")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--save-json", type=str, default="", help="Optional output path for coordinate-free JSON report")
    args = parser.parse_args(argv)

    rep = run_verification_and_benchmark(
        benchmark_cuda=args.benchmark_cuda,
        cube_size=args.cube_size,
        warmup=args.warmup,
        repeats=args.repeats,
        seed=args.seed,
    )
    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
