"""Stream coarse slices across 9 real S3 OME-Zarr multi-energy scrolls and benchmark physical radiometric anchoring."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zarr
from scipy.stats import wasserstein_distance

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from vesuvius_lab.radiometry import (
    ScrollRadiometricProfile,
    estimate_scroll_anchors,
    evaluate_void_fraction_drift,
    normalize_fixed_global_zscore,
    normalize_scroll_anchored,
)

REPORT_DIR = REPO_ROOT / "reports" / "phase1a_radiometry_and_embargo"
FIGURES_DIR = REPORT_DIR / "figures"

TARGET_VOLUMES: list[dict[str, Any]] = [
    {
        "key": "PHercParis4_74keV",
        "scroll": "PHercParis4",
        "energy_kev": 74.0,
        "voxel_um": 45.532,
        "uri": "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260310170716-45.532um-11.0m-74keV-masked.zarr",
    },
    {
        "key": "PHercParis4_110keV",
        "scroll": "PHercParis4",
        "energy_kev": 110.0,
        "voxel_um": 45.532,
        "uri": "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260310173927-45.532um-11.0m-110keV-masked.zarr",
    },
    {
        "key": "PHercParis4_78keV_2um",
        "scroll": "PHercParis4",
        "energy_kev": 78.0,
        "voxel_um": 2.400,
        "uri": "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr",
    },
    {
        "key": "PHerc0139_77keV",
        "scroll": "PHerc0139",
        "energy_kev": 77.0,
        "voxel_um": 2.403,
        "uri": "s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250820105138-2.403um-0.2m-77keV-masked.zarr",
    },
    {
        "key": "PHerc0139_113keV",
        "scroll": "PHerc0139",
        "energy_kev": 113.0,
        "voxel_um": 9.362,
        "uri": "s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
    },
    {
        "key": "PHerc0009B_77keV",
        "scroll": "PHerc0009B",
        "energy_kev": 77.0,
        "voxel_um": 2.401,
        "uri": "s3://vesuvius-challenge-open-data/PHerc0009B/volumes/20250820154339-2.401um-0.3m-77keV-masked.zarr",
    },
    {
        "key": "PHerc0009B_116keV",
        "scroll": "PHerc0009B",
        "energy_kev": 116.0,
        "voxel_um": 8.640,
        "uri": "s3://vesuvius-challenge-open-data/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr",
    },
    {
        "key": "PHerc1667_59keV",
        "scroll": "PHerc1667",
        "energy_kev": 59.0,
        "voxel_um": 1.129,
        "uri": "s3://vesuvius-challenge-open-data/PHerc1667/volumes/20260323082859-1.129um-0.2m-59keV-masked.zarr",
    },
    {
        "key": "PHerc1667_78keV",
        "scroll": "PHerc1667",
        "energy_kev": 78.0,
        "voxel_um": 2.399,
        "uri": "s3://vesuvius-challenge-open-data/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr",
    },
    {
        "key": "PHerc0172_53keV",
        "scroll": "PHerc0172",
        "energy_kev": 53.0,
        "voxel_um": 7.910,
        "uri": "s3://vesuvius-challenge-open-data/PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr",
    },
]

DUAL_ENERGY_PAIRS: list[tuple[str, str, str]] = [
    ("PHercParis4 (74 vs 110 keV)", "PHercParis4_74keV", "PHercParis4_110keV"),
    ("PHerc0139 (77 vs 113 keV)", "PHerc0139_77keV", "PHerc0139_113keV"),
    ("PHerc0009B (77 vs 116 keV)", "PHerc0009B_77keV", "PHerc0009B_116keV"),
    ("PHerc1667 (59 vs 78 keV)", "PHerc1667_59keV", "PHerc1667_78keV"),
]


def _open_zarr_s3(uri: str) -> zarr.Group:
    store = zarr.storage.FsspecStore.from_url(
        uri, read_only=True, storage_options={"anon": True}
    )
    try:
        return zarr.open_group(store=store, mode="r")
    except Exception:
        return zarr.open_group(store=store, mode="r", zarr_format=2)


def _sample_coarse_slices(uri: str, *, num_z: int = 7) -> tuple[str, np.ndarray]:
    root = _open_zarr_s3(uri)
    keys = sorted(
        list(root.array_keys()),
        key=lambda k: (0, int(k)) if k.isdigit() else (1, k),
    )
    # Pick the finest coarse level whose XY plane <= ~600x600 (keeps transfer ~1-4 MB per volume).
    chosen = keys[-1]
    for k in keys:
        sh = root[k].shape
        if max(sh[1], sh[2]) <= 640:
            chosen = k
            break

    arr = root[chosen]
    z_dim = arr.shape[0]
    z_indices = np.linspace(int(0.2 * z_dim), int(0.8 * z_dim), num=min(num_z, max(1, z_dim)), dtype=int)
    z_indices = sorted(set(int(z) for z in z_indices))

    # For very large coarse levels, crop central 512x512 so each volume streams in seconds.
    cy, cx = arr.shape[1] // 2, arr.shape[2] // 2
    hy, hx = min(256, arr.shape[1] // 2), min(256, arr.shape[2] // 2)
    y0, y1 = max(0, cy - hy), min(arr.shape[1], cy + hy)
    x0, x1 = max(0, cx - hx), min(arr.shape[2], cx + hx)

    slices = [np.asarray(arr[z, y0:y1, x0:x1]) for z in z_indices]
    return chosen, np.stack(slices, axis=0)


def _save_diagnostic_figure(
    profiles: dict[str, ScrollRadiometricProfile],
    papyrus_samples: dict[str, np.ndarray],
    pair_metrics: list[dict[str, Any]],
    void_drift: dict[str, Any],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    fig.patch.set_facecolor("#111318")
    for ax in axes:
        ax.set_facecolor("#181c24")
        ax.tick_params(colors="#d8dee9")
        for spine in ax.spines.values():
            spine.set_color("#4c566a")

    colors = plt.cm.tab10(np.linspace(0, 1, len(profiles)))

    # Panel 1: Raw fixed-scaled papyrus distributions across energies/scrolls
    for idx, (key, prof) in enumerate(profiles.items()):
        raw_vals = papyrus_samples[key]
        fixed_vals = normalize_fixed_global_zscore(raw_vals)
        axes[0].hist(
            fixed_vals,
            bins=60,
            range=(-2.5, 4.0),
            density=True,
            histtype="step",
            linewidth=1.5,
            color=colors[idx],
            label=f"{key} ({prof.energy_kev:.0f} keV)",
        )
    axes[0].set_title("Before: Fixed Global Z-Score\n(Energy & Scroll Drift)", color="white", fontsize=10.5)
    axes[0].set_xlabel("Normalized Intensity", color="#d8dee9")
    axes[0].set_ylabel("Density", color="#d8dee9")
    axes[0].legend(fontsize=7.2, facecolor="#111318", edgecolor="#4c566a", labelcolor="white", loc="upper right")

    # Panel 2: Scroll-Anchored physical normalization
    for idx, (key, prof) in enumerate(profiles.items()):
        raw_vals = papyrus_samples[key]
        anc_vals = normalize_scroll_anchored(raw_vals, prof)
        axes[1].hist(
            anc_vals,
            bins=60,
            range=(-3.0, 3.5),
            density=True,
            histtype="step",
            linewidth=1.5,
            color=colors[idx],
            label=key,
        )
    mean_w_raw = float(np.mean([p["wasserstein_fixed_global"] for p in pair_metrics]))
    mean_w_anc = float(np.mean([p["wasserstein_scroll_anchored"] for p in pair_metrics]))
    axes[1].set_title(
        f"After: Scroll-Anchored Normalization\n"
        f"Mean Dual-Energy W1: {mean_w_raw:.3f} -> {mean_w_anc:.3f}",
        color="white",
        fontsize=10.5,
    )
    axes[1].set_xlabel("Papyrus-Anchored Sigma Units", color="#d8dee9")

    # Panel 3: Crack/delamination void-fraction distortion (per-patch robust_mad vs scroll-anchored)
    vf_rows = void_drift["by_void_fraction"]
    vfs = [r["void_fraction"] * 100.0 for r in vf_rows]
    mad_drifts = [r["patch_robust_mad_median_drift"] for r in vf_rows]
    anc_drifts = [r["scroll_anchored_median_drift"] for r in vf_rows]
    axes[2].plot(vfs, mad_drifts, "o-", color="#bf616a", linewidth=2.4, label="Upstream per-patch robust_mad")
    axes[2].plot(vfs, anc_drifts, "s-", color="#a3be8c", linewidth=2.4, label="Proposed scroll_anchored")
    axes[2].set_title(
        f"Delamination / Crack Void-Fraction Drift\n({void_drift['scroll_id']})",
        color="white",
        fontsize=10.5,
    )
    axes[2].set_xlabel("Air / Void Fraction Inside Patch (%)", color="#d8dee9")
    axes[2].set_ylabel("|Papyrus Median Shift| (sigma)", color="#d8dee9")
    axes[2].legend(fontsize=8.5, facecolor="#111318", edgecolor="#4c566a", labelcolor="white")
    axes[2].grid(alpha=0.2, color="#88c0d0")

    plt.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    profiles: dict[str, ScrollRadiometricProfile] = {}
    papyrus_samples: dict[str, np.ndarray] = {}
    air_samples: dict[str, np.ndarray] = {}
    skipped: list[dict[str, str]] = []

    rng = np.random.default_rng(42)

    for entry in TARGET_VOLUMES:
        key = entry["key"]
        try:
            level, vol = _sample_coarse_slices(entry["uri"], num_z=7)
            prof = estimate_scroll_anchors(
                vol,
                scroll_id=key,
                volume_uri=entry["uri"],
                energy_kev=entry["energy_kev"],
                voxel_um=entry["voxel_um"],
                sampled_level=level,
            )
            profiles[key] = prof
            nz = vol[vol > 0].astype(np.float32)
            pap = nz[nz > prof.otsu_air_papyrus_threshold]
            air = nz[nz <= prof.otsu_air_papyrus_threshold]
            if pap.size > 50000:
                pap = rng.choice(pap, size=50000, replace=False)
            if air.size > 50000:
                air = rng.choice(air, size=50000, replace=False)
            papyrus_samples[key] = pap
            air_samples[key] = air
            print(
                f"[ok] {key:22s} L={level} | air_p50={prof.air_p50:5.1f} | "
                f"otsu={prof.otsu_air_papyrus_threshold:5.1f} | pap_p50={prof.papyrus_p50:5.1f} | "
                f"pap_iqr={prof.papyrus_iqr:5.1f} | pap_p99={prof.papyrus_p99:5.1f}"
            )
        except Exception as exc:
            skipped.append({"key": key, "uri": entry["uri"], "error": str(exc)})
            print(f"[skip] {key}: {exc}")

    pair_metrics: list[dict[str, Any]] = []
    for label, k1, k2 in DUAL_ENERGY_PAIRS:
        if k1 not in profiles or k2 not in profiles:
            continue
        raw1, raw2 = papyrus_samples[k1], papyrus_samples[k2]
        w_fixed = float(
            wasserstein_distance(
                normalize_fixed_global_zscore(raw1),
                normalize_fixed_global_zscore(raw2),
            )
        )
        w_anchored = float(
            wasserstein_distance(
                normalize_scroll_anchored(raw1, profiles[k1]),
                normalize_scroll_anchored(raw2, profiles[k2]),
            )
        )
        reduction_pct = (1.0 - (w_anchored / max(w_fixed, 1e-9))) * 100.0
        pair_metrics.append(
            {
                "pair": label,
                "key_a": k1,
                "key_b": k2,
                "wasserstein_fixed_global": round(w_fixed, 4),
                "wasserstein_scroll_anchored": round(w_anchored, 4),
                "wasserstein_reduction_pct": round(reduction_pct, 2),
            }
        )

    # Evaluate void-fraction drift on a primary high-res ink scroll (PHerc0139_77keV or first available).
    void_key = "PHerc0139_77keV" if "PHerc0139_77keV" in profiles else next(iter(profiles))
    void_drift = evaluate_void_fraction_drift(
        papyrus_samples[void_key],
        air_samples[void_key],
        profiles[void_key],
    )

    _save_diagnostic_figure(
        profiles,
        papyrus_samples,
        pair_metrics,
        void_drift,
        FIGURES_DIR / "radiometric_alignment_and_void_drift.png",
    )

    out_payload = {
        "volumes_profiled": len(profiles),
        "skipped": skipped,
        "profiles": {k: p.to_dict() for k, p in profiles.items()},
        "dual_energy_same_scroll_alignment": pair_metrics,
        "void_fraction_drift_benchmark": void_drift,
    }
    (REPORT_DIR / "radiometric_profiles.json").write_text(
        json.dumps(out_payload, indent=2), encoding="utf-8"
    )
    print("\n=== DUAL-ENERGY ALIGNMENT ===")
    print(json.dumps(pair_metrics, indent=2))
    print("\n=== VOID-FRACTION DRIFT ===")
    print(json.dumps(void_drift, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
