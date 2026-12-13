"""Cross-scroll physical radiometric anchor estimation and CT normalization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class ScrollRadiometricProfile:
    """Empirical physical intensity anchors estimated once per CT scroll volume."""

    scroll_id: str
    volume_uri: str
    energy_kev: float | None
    voxel_um: float | None
    sampled_level: str
    dtype: str
    total_voxels_sampled: int
    nonzero_voxels: int
    otsu_air_papyrus_threshold: float
    air_p50: float
    air_p90: float
    papyrus_p10: float
    papyrus_p25: float
    papyrus_p50: float
    papyrus_p75: float
    papyrus_p90: float
    papyrus_p99: float
    papyrus_iqr: float
    papyrus_mad: float
    papyrus_sigma_iqr: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_otsu_threshold(values: np.ndarray, *, nbins: int = 256) -> float:
    """Pure-NumPy Otsu threshold separating interior air/void from carbonized papyrus."""
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        return 0.0
    vmin, vmax = float(v.min()), float(v.max())
    if vmax <= vmin:
        return vmin

    hist, bin_edges = np.histogram(v, bins=nbins, range=(vmin, vmax))
    hist = hist.astype(np.float64)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    weight1 = np.cumsum(hist)
    weight2 = np.cumsum(hist[::-1])[::-1]
    mean1 = np.cumsum(hist * bin_centers) / np.maximum(weight1, 1e-12)
    mean2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(weight2[::-1], 1e-12))[::-1]

    variance12 = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    idx = int(np.argmax(variance12))
    return float(bin_centers[idx])


def estimate_scroll_anchors(
    sample_voxels: np.ndarray,
    *,
    scroll_id: str = "unknown",
    volume_uri: str = "",
    energy_kev: float | None = None,
    voxel_um: float | None = None,
    sampled_level: str = "auto",
) -> ScrollRadiometricProfile:
    """Estimate invariant Air-floor and Papyrus-body physical intensity anchors for a scroll."""
    arr = np.asarray(sample_voxels)
    flat = arr.ravel()
    nonzero = flat[flat > 0].astype(np.float64, copy=False)
    if nonzero.size < 16:
        raise ValueError(f"Insufficient nonzero voxels ({nonzero.size}) in {scroll_id}")

    otsu = compute_otsu_threshold(nonzero, nbins=256)
    air_vals = nonzero[nonzero <= otsu]
    papyrus_vals = nonzero[nonzero > otsu]
    if air_vals.size < 8:
        air_vals = nonzero[nonzero <= np.percentile(nonzero, 10)]
    if papyrus_vals.size < 8:
        papyrus_vals = nonzero[nonzero >= np.percentile(nonzero, 50)]

    air_p50, air_p90 = [float(x) for x in np.percentile(air_vals, [50, 90])]
    p10, p25, p50, p75, p90, p99 = [
        float(x) for x in np.percentile(papyrus_vals, [10, 25, 50, 75, 90, 99])
    ]
    iqr = max(p75 - p25, 1.0)
    mad = float(np.median(np.abs(papyrus_vals - p50)))
    sigma_iqr = max(iqr / 1.349, 1.0)

    return ScrollRadiometricProfile(
        scroll_id=scroll_id,
        volume_uri=volume_uri,
        energy_kev=energy_kev,
        voxel_um=voxel_um,
        sampled_level=sampled_level,
        dtype=str(arr.dtype),
        total_voxels_sampled=int(flat.size),
        nonzero_voxels=int(nonzero.size),
        otsu_air_papyrus_threshold=round(otsu, 3),
        air_p50=round(air_p50, 3),
        air_p90=round(air_p90, 3),
        papyrus_p10=round(p10, 3),
        papyrus_p25=round(p25, 3),
        papyrus_p50=round(p50, 3),
        papyrus_p75=round(p75, 3),
        papyrus_p90=round(p90, 3),
        papyrus_p99=round(p99, 3),
        papyrus_iqr=round(iqr, 3),
        papyrus_mad=round(mad, 3),
        papyrus_sigma_iqr=round(sigma_iqr, 3),
    )


def normalize_divide_255(crop: np.ndarray) -> np.ndarray:
    """Fixed uint8 scaling (`x / 255.0`)."""
    return np.asarray(crop, dtype=np.float32) / 255.0


def normalize_fixed_global_zscore(
    crop: np.ndarray, *, center: float = 100.0, scale: float = 35.0
) -> np.ndarray:
    """Fixed global z-score baseline (unit-comparable to robust MAD / IQR)."""
    return (np.asarray(crop, dtype=np.float32) - float(center)) / max(float(scale), 1e-6)


def normalize_patch_robust_mad(
    crop: np.ndarray,
    *,
    lower: float = 1.0,
    upper: float = 99.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Replicate upstream per-patch `robust_mad` normalization (`vesuvius.ink_detection`)."""
    arr = np.asarray(crop, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo, hi = np.percentile(arr, [float(lower), float(upper)])
    clipped = np.clip(arr, lo, hi)
    med = float(np.median(clipped))
    mad = float(np.median(np.abs(clipped - med)))
    scale = max(1.4826 * mad, eps)
    return (clipped - med) / scale


def normalize_scroll_anchored(
    crop: np.ndarray,
    profile: ScrollRadiometricProfile,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """Normalize a CT crop using fixed scroll-level physical Air and Papyrus anchors.

    Maps papyrus body median -> 0.0 and papyrus robust sigma (IQR / 1.349) -> 1.0,
    aligning scans across synchrotron energies while remaining 100% invariant to
    per-patch air/crack/delamination void fraction.
    """
    arr = np.asarray(crop, dtype=np.float32)
    if arr.size == 0:
        return arr
    clipped = np.clip(arr, float(profile.air_p50), float(profile.papyrus_p99))
    scale = max(float(profile.papyrus_sigma_iqr), eps)
    return (clipped - float(profile.papyrus_p50)) / scale


def papyrus_masked_local_normalize(
    patch: np.ndarray,
    anchors: ScrollRadiometricProfile | Any,
    *,
    credibility_k: float = 512.0,
    clip_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """Empirical-Bayes papyrus-masked local normalization.

    Computes local patch median and MAD-std strictly over non-air papyrus voxels
    identified by the scroll's global Otsu air threshold (`patch > tau_air` and `< 255`),
    eliminating crack/void distribution shift while tracking slow intra-segment
    beam-hardening gradients (~25 cm sheets). As papyrus voxel count drops in heavily
    cracked patches, statistics shrink smoothly toward the global scroll anchors via
    Buehlmann-Straub credibility weight `w = n_pap / (n_pap + credibility_k)`.
    """
    arr = np.asarray(patch, dtype=np.float32)
    if arr.size == 0:
        return arr

    if hasattr(anchors, "otsu_air_papyrus_threshold"):
        tau_air = float(anchors.otsu_air_papyrus_threshold)
        glob_med = float(anchors.papyrus_p50)
        glob_std = max(float(anchors.papyrus_sigma_iqr), 1.0)
    else:
        tau_air = float(anchors.air_threshold_otsu)
        glob_med = float(anchors.papyrus_median)
        glob_std = max(float(anchors.papyrus_mad_std), 1.0)

    pap_mask = (arr > tau_air) & (arr < 255.0)
    n_pap = int(np.sum(pap_mask))
    if n_pap >= 16:
        pap_vals = arr[pap_mask]
        loc_med = float(np.median(pap_vals))
        loc_mad_std = float(1.4826 * np.median(np.abs(pap_vals - loc_med)))
    else:
        loc_med = glob_med
        loc_mad_std = glob_std

    k = max(float(credibility_k), 0.0)
    w = float(n_pap) / (float(n_pap) + k) if (n_pap + k) > 0 else 0.0
    eff_med = w * loc_med + (1.0 - w) * glob_med
    eff_std = max(w * max(loc_mad_std, 1.0) + (1.0 - w) * glob_std, 1.0)

    out = ((arr - eff_med) / eff_std).astype(np.float32, copy=False)
    if clip_range is not None:
        out = np.clip(out, float(clip_range[0]), float(clip_range[1])).astype(np.float32, copy=False)
    return out


def evaluate_void_fraction_drift(
    papyrus_voxels: np.ndarray,
    air_voxels: np.ndarray,
    profile: ScrollRadiometricProfile,
    *,
    void_fractions: Sequence[float] = (0.0, 0.25, 0.50, 0.70),
    patch_voxels: int = 16384,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure normalized papyrus intensity drift as patch air/crack fraction grows."""
    rng = np.random.default_rng(seed)
    pap = np.asarray(papyrus_voxels, dtype=np.float32).ravel()
    air = np.asarray(air_voxels, dtype=np.float32).ravel()
    if pap.size < 32 or air.size < 32:
        raise ValueError("Need at least 32 papyrus and 32 air voxels for void-drift test")

    # Hold the exact same papyrus sample fixed and vary how much surrounding air/void sits in the patch.
    base_pap_n = max(64, int(patch_voxels * (1.0 - max(void_fractions))))
    base_pap = rng.choice(pap, size=base_pap_n, replace=True)

    rows: list[dict[str, Any]] = []
    ref_mad_med: float | None = None
    ref_mad_iqr: float | None = None
    ref_anc_med: float | None = None
    ref_anc_iqr: float | None = None

    for vf in void_fractions:
        vf_f = float(vf)
        n_pap = int(round(patch_voxels * (1.0 - vf_f)))
        n_air = patch_voxels - n_pap
        pap_part = base_pap[:n_pap] if n_pap <= base_pap.size else np.concatenate(
            [base_pap, rng.choice(pap, size=n_pap - base_pap.size, replace=True)]
        )
        air_part = rng.choice(air, size=n_air, replace=True) if n_air > 0 else np.empty(0, dtype=np.float32)
        patch = np.concatenate([pap_part, air_part])

        norm_mad = normalize_patch_robust_mad(patch)[: base_pap.size if n_pap >= base_pap.size else n_pap]
        norm_anc = normalize_scroll_anchored(patch, profile)[: base_pap.size if n_pap >= base_pap.size else n_pap]

        mad_med = float(np.median(norm_mad))
        mad_iqr = float(np.percentile(norm_mad, 75) - np.percentile(norm_mad, 25))
        anc_med = float(np.median(norm_anc))
        anc_iqr = float(np.percentile(norm_anc, 75) - np.percentile(norm_anc, 25))

        if ref_mad_med is None:
            ref_mad_med, ref_mad_iqr = mad_med, mad_iqr
            ref_anc_med, ref_anc_iqr = anc_med, anc_iqr

        rows.append(
            {
                "void_fraction": vf_f,
                "patch_robust_mad_papyrus_median": round(mad_med, 4),
                "patch_robust_mad_papyrus_iqr": round(mad_iqr, 4),
                "patch_robust_mad_median_drift": round(abs(mad_med - ref_mad_med), 4),
                "scroll_anchored_papyrus_median": round(anc_med, 4),
                "scroll_anchored_papyrus_iqr": round(anc_iqr, 4),
                "scroll_anchored_median_drift": round(abs(anc_med - ref_anc_med), 4),
            }
        )

    return {
        "scroll_id": profile.scroll_id,
        "max_patch_robust_mad_median_drift": max(
            r["patch_robust_mad_median_drift"] for r in rows
        ),
        "max_scroll_anchored_median_drift": max(
            r["scroll_anchored_median_drift"] for r in rows
        ),
        "by_void_fraction": rows,
    }
