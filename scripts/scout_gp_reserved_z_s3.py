"""Zero-CU anonymous S3 Level-4 reserved-Z scout for eligible 3D Ink Detection Prize scrolls.

Streams only three downsampled Level-4 (16x, ~272 KB) CT slices per scroll from
`s3://vesuvius-challenge-open-data/` strictly inside the reserved top-1/3 Z holdout
(`z >= floor(2*Z/3)`), estimates per-slice umbilicus centers (3D Prize Exception 1 legal),
ranks intact case-free smooth laminar mid-radius winding regions, and plans prize-compliant
2x2x2 (`448^3` ROI = 8 overlapping `256^3` <= 2.5 mm cubes at stride 192) scouting grids.

All outputs are saved strictly inside gitignored `data/phase3_3d_scout/` to preserve
private discovery confidentiality prior to official announcement.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Sequence
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import zarr

from vesuvius_lab.phase3_3d_scout import (
    _otsu_threshold_u8,
    compute_coarse_scroll_foreground_mask,
    estimate_slice_umbilicus_and_candidates,
    fit_elliptical_radial_guide,
    plan_compliant_3d_crop_grid,
    plan_compliant_curved_ribbon_grid,
)
from vesuvius_lab.prize_3d_compliance import (
    RESERVED_SCROLL_INDEX,
    ReservedScrollSpec,
    normalize_scroll_id,
)

DEFAULT_SCOUT_SCROLLS: tuple[str, ...] = (
    "PHerc0125",
    "PHerc0191",
    "PHerc0211",
    "PHerc0257",
    "PHerc0268",
    "PHerc0358",
    "PHerc0800",
    "PHerc0813",
    "PHerc0826",
    "PHerc1203",
    "PHerc1218",
    "PHerc1447",
    "PHerc1545",
)
S3_BUCKET_ROOT = "s3://vesuvius-challenge-open-data"


def _open_ome_zarr_group(uri: str) -> zarr.Group:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*metadata\\.json.*")
        store = zarr.storage.FsspecStore.from_url(
            uri,
            read_only=True,
            storage_options={"anon": True},
        )
        try:
            return zarr.open_group(store=store, mode="r")
        except Exception:
            return zarr.open_group(store=store, mode="r", zarr_format=2)


def _safe_reserved_z_start(spec: ReservedScrollSpec) -> int:
    """Return the strictest reserved-Z floor across primary and same-resolution alt reconstructions."""
    starts = [int(spec.reserved_z_start)]
    for _, (_, alt_um, alt_start) in spec.alt_volumes.items():
        if abs(float(alt_um) - float(spec.voxel_um)) <= 1.0:
            starts.append(int(alt_start))
    return max(starts)


def _clamp_int(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, val))


def scout_scroll_reserved_z(
    scroll: str,
    *,
    level: int = 4,
    crop_side: int = 256,
    stride: int = 192,
    roi_span: int = 448,
    ribbon_arc_mm: float = 38.0,
    ribbon_radial_half_band_mm: float = 1.8,
    ribbon_n_z_steps: int = 3,
    probe_fracs: tuple[float, ...] = (0.25, 0.50, 0.75),
) -> tuple[dict[str, Any], np.ndarray]:
    """Stream Level-`level` reserved-Z slices for one GP scroll and plan compliant 448^3 & curved-ribbon grids."""
    key = normalize_scroll_id(scroll)
    spec = RESERVED_SCROLL_INDEX.get(key)
    if spec is None:
        raise KeyError(f"Scroll {scroll!r} is not in the 13 reserved 8-9 um Grand Prize scrolls.")

    uri = f"{S3_BUCKET_ROOT}/{spec.scroll}/volumes/{spec.zarr_name}"
    root = _open_ome_zarr_group(uri)

    live_shape_l0 = tuple(int(v) for v in root["0"].shape)
    if live_shape_l0 != spec.shape_zyx:
        raise RuntimeError(
            f"Live S3 Level-0 shape mismatch for {spec.scroll}: live={live_shape_l0} vs spec={spec.shape_zyx}"
        )

    available_levels = sorted(int(k) for k in root.array_keys() if str(k).isdigit())
    if not available_levels:
        raise KeyError(f"No integer pyramid levels found in {uri}; keys={sorted(root.array_keys())}")
    actual_level = int(level) if str(int(level)) in root else max(available_levels)
    lvl_key = str(actual_level)

    arr_lvl = root[lvl_key]
    scale_factor = 1 << actual_level
    z_total, y_total, x_total = spec.shape_zyx
    safe_z_start = _safe_reserved_z_start(spec)
    kev_match = re.search(r"-(\d+)keV", spec.zarr_name)
    scan_kev = int(kev_match.group(1)) if kev_match is not None else 0

    z_probe_lo = safe_z_start + 128
    z_probe_hi = z_total - 512
    if z_probe_hi <= z_probe_lo:
        z_probe_lo = safe_z_start
        z_probe_hi = max(safe_z_start + 1, z_total - crop_side)

    probes: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None
    best_slice: np.ndarray | None = None
    best_score = -1.0

    for frac in probe_fracs:
        z_target_s0 = int(round(z_probe_lo + float(frac) * (z_probe_hi - z_probe_lo)))
        z_lvl = _clamp_int(z_target_s0 // scale_factor, 0, int(arr_lvl.shape[0]) - 1)
        z_actual_s0 = _clamp_int(z_lvl * scale_factor, safe_z_start, z_total - 1)
        slice_u8 = np.asarray(arr_lvl[z_lvl, :, :], dtype=np.uint8)

        analysis = estimate_slice_umbilicus_and_candidates(
            slice_u8,
            scale_factor=scale_factor,
            voxel_um_s0=spec.voxel_um,
            crop_side_s0=crop_side,
            top_k=3,
        )
        top_cand = analysis["candidates"][0] if analysis["candidates"] else None
        cand_score = float(top_cand["score"]) if top_cand is not None else 0.0

        probe_record = {
            "probe_fraction": float(frac),
            "z_level_index": int(z_lvl),
            "z_s0": int(z_actual_s0),
            "slice_shape_hw": [int(slice_u8.shape[0]), int(slice_u8.shape[1])],
            **analysis,
        }
        probes.append(probe_record)

        if best_entry is None or cand_score > best_score:
            best_score = cand_score
            best_entry = probe_record
            best_slice = slice_u8

    assert best_entry is not None and best_slice is not None
    if best_entry["candidates"]:
        win_cand = dict(best_entry["candidates"][0])
        fallback_used = False
    else:
        # Deterministic interior fallback offset away from umbilicus if no high-contrast candidate matched.
        umb_y_s0, umb_x_s0 = best_entry["umbilicus_s0_yx"]
        offset = int(round(max(crop_side, 0.45 * float(best_entry["scroll_max_radius_s0"]))))
        y0_fb = _clamp_int(umb_y_s0 + offset - crop_side // 2, 0, y_total - crop_side)
        x0_fb = _clamp_int(umb_x_s0 - crop_side // 2, 0, x_total - crop_side)
        win_cand = {
            "y0_coarse": int(y0_fb // scale_factor),
            "x0_coarse": int(x0_fb // scale_factor),
            "y0_s0": int(y0_fb),
            "x0_s0": int(x0_fb),
            "crop_side_s0": int(crop_side),
            "crop_extent_um": round(float(crop_side) * float(spec.voxel_um), 3),
            "score": 0.0,
            "fill_frac": 0.0,
            "radial_contrast": 0.0,
            "ct_std": 0.0,
            "sat_frac": 0.0,
            "radius_from_umbilicus_s0": float(offset),
            "laminar_coherence": 0.0,
            "radial_alignment": 0.0,
            "radius_frac": 0.45,
        }
        fallback_used = True

    # Build a clamped 448x448x448 (2x2x2 cubes @ 256^3, stride 192) stitched ROI strictly inside reserved Z.
    span = int(roi_span)
    half_span = span // 2
    z_center = int(best_entry["z_s0"])
    y_center = int(win_cand["y0_s0"]) + crop_side // 2
    x_center = int(win_cand["x0_s0"]) + crop_side // 2

    rz0 = _clamp_int(z_center - half_span, safe_z_start, z_total - span)
    ry0 = _clamp_int(y_center - half_span, 0, y_total - span)
    rx0 = _clamp_int(x_center - half_span, 0, x_total - span)
    roi_bounds = ((rz0, rz0 + span), (ry0, ry0 + span), (rx0, rx0 + span))

    crop_grid = plan_compliant_3d_crop_grid(
        spec.scroll,
        roi_bounds,
        crop_side=crop_side,
        stride=stride,
        volume_id=spec.volume_id,
    )
    if int(crop_grid["roi_origin_zyx"][0]) < safe_z_start:
        raise AssertionError(
            f"ROI z0={crop_grid['roi_origin_zyx'][0]} violates safe_reserved_z_start={safe_z_start} for {spec.scroll}"
        )
    for oz, _, _ in crop_grid["crop_origins_zyx"]:
        if int(oz) < safe_z_start:
            raise AssertionError(f"Crop origin z={oz} violates safe_reserved_z_start={safe_z_start} for {spec.scroll}")

    curved_ribbon_grid = plan_compliant_curved_ribbon_grid(
        spec.scroll,
        z_center_s0=z_center,
        umbilicus_yx_s0=best_entry["umbilicus_s0_yx"],
        anchor_yx_s0=(y_center, x_center),
        arc_length_mm=float(ribbon_arc_mm),
        radial_half_band_mm=float(ribbon_radial_half_band_mm),
        n_z_steps=int(ribbon_n_z_steps),
        crop_side=crop_side,
        stride=stride,
        volume_id=spec.volume_id,
    )
    if not bool(curved_ribbon_grid["compliance"]["compliant"]):
        raise AssertionError(f"Curved ribbon grid failed compliance for {spec.scroll}")
    for oz, _, _ in curved_ribbon_grid["crop_origins_zyx"]:
        if int(oz) < safe_z_start:
            raise AssertionError(
                f"Curved ribbon crop z={oz} violates safe_reserved_z_start={safe_z_start} for {spec.scroll}"
            )

    fg_mask = compute_coarse_scroll_foreground_mask(best_slice, dilate_iters=2)
    guide = fit_elliptical_radial_guide(
        best_slice,
        umbilicus_yx_s0=best_entry["umbilicus_s0_yx"],
        anchor_yx_s0=(y_center, x_center),
        coarse_scale_factor=scale_factor,
        n_harmonics=4,
    )
    otsu_tau = float(_otsu_threshold_u8(best_slice))
    ext_mask = ~fg_mask
    if np.any(ext_mask):
        ext_vals = best_slice[ext_mask]
        air_p10, air_p50, air_p90 = (round(float(v), 2) for v in np.percentile(ext_vals, [10.0, 50.0, 90.0]))
    else:
        air_p10, air_p50, air_p90 = (0.0, 0.0, 0.0)
    if np.any(fg_mask):
        body_vals = best_slice[fg_mask]
        body_p10, body_p50, body_p90, body_p99 = (
            round(float(v), 2) for v in np.percentile(body_vals, [10.0, 50.0, 90.0, 99.0])
        )
        mineral_sat_frac_ge_250 = round(float(np.mean(body_vals >= 250)), 5)
        internal_void_frac = round(float(np.mean(body_vals <= max(0.5 * otsu_tau, 12.0))), 5)
    else:
        body_p10, body_p50, body_p90, body_p99 = (0.0, 0.0, 0.0, 0.0)
        mineral_sat_frac_ge_250 = 0.0
        internal_void_frac = 0.0

    habitat_profile: dict[str, Any] = {
        "scroll": spec.scroll,
        "volume_id": spec.volume_id,
        "voxel_um": float(spec.voxel_um),
        "scan_kev": int(scan_kev),
        "available_levels": available_levels,
        "sampled_level": int(actual_level),
        "scale_factor": int(scale_factor),
        "reserved_axial_span_mm": round((z_total - safe_z_start) * float(spec.voxel_um) / 1000.0, 2),
        "cross_section_width_mm": round(max(y_total, x_total) * float(spec.voxel_um) / 1000.0, 2),
        "crop_256_extent_mm": round(float(crop_side) * float(spec.voxel_um) / 1000.0, 3),
        "reserved_upper_third_only": True,
        "all_crops_le_2p5mm": True,
        "eccentricity_ratio": round(float(guide["eccentricity_ratio"]), 4),
        "fg_fill_fraction": round(float(np.mean(fg_mask)), 5),
        "otsu_tau": round(otsu_tau, 2),
        "air_p10": air_p10,
        "air_p50": air_p50,
        "air_p90": air_p90,
        "body_p10": body_p10,
        "body_p50": body_p50,
        "body_p90": body_p90,
        "body_p99": body_p99,
        "mineral_sat_frac_ge_250": mineral_sat_frac_ge_250,
        "internal_void_frac": internal_void_frac,
        "umbilicus_confidence": round(float(best_entry["umbilicus_confidence"]), 4),
        "top_cand_score": round(float(win_cand.get("score", 0.0)), 4),
        "top_laminar_coherence": round(float(win_cand.get("laminar_coherence", 0.0)), 4),
        "top_radial_alignment": round(float(win_cand.get("radial_alignment", 0.0)), 4),
        "top_radius_frac": round(float(win_cand.get("radius_frac", 0.0)), 4),
        "fallback_candidate_used": bool(fallback_used),
    }

    narrow_ribbon_grid = plan_compliant_curved_ribbon_grid(
        spec.scroll,
        z_center_s0=z_center,
        umbilicus_yx_s0=best_entry["umbilicus_s0_yx"],
        anchor_yx_s0=(y_center, x_center),
        arc_length_mm=float(ribbon_arc_mm),
        radial_half_band_mm=0.35,
        n_z_steps=int(ribbon_n_z_steps),
        crop_side=crop_side,
        stride=stride,
        volume_id=spec.volume_id,
        coarse_fg_mask=fg_mask,
        coarse_scale_factor=scale_factor,
        max_xy_cells=30,
    )
    if not bool(narrow_ribbon_grid["compliance"]["compliant"]):
        raise AssertionError(f"Narrow curved ribbon grid failed compliance for {spec.scroll}")
    for oz, _, _ in narrow_ribbon_grid["crop_origins_zyx"]:
        if int(oz) < safe_z_start:
            raise AssertionError(
                f"Narrow ribbon crop z={oz} violates safe_reserved_z_start={safe_z_start} for {spec.scroll}"
            )

    # Build up to 3 distinct compliant 2x2x1 (4-cube 448x448x256) Phase-4A hotspot triage probes.
    triage_probes: list[dict[str, Any]] = []
    probe_pool: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for pr in probes:
        for cand_i in pr.get("candidates", []):
            probe_pool.append((float(cand_i.get("score", 0.0)), pr, cand_i))
    probe_pool.sort(key=lambda item: item[0], reverse=True)
    for sc_val, pr, cand_i in probe_pool:
        if len(triage_probes) >= 3:
            break
        pz = int(pr["z_s0"])
        py_c = int(cand_i["y0_s0"]) + crop_side // 2
        px_c = int(cand_i["x0_s0"]) + crop_side // 2
        if any(
            abs(pz - tp["z_center_s0"]) < 512
            and float(np.hypot(py_c - tp["anchor_yx_s0"][0], px_c - tp["anchor_yx_s0"][1])) < 512.0
            for tp in triage_probes
        ):
            continue
        tp_z0 = _clamp_int(pz - crop_side // 2, safe_z_start, z_total - crop_side)
        tp_y0 = _clamp_int(py_c - half_span, 0, y_total - span)
        tp_x0 = _clamp_int(px_c - half_span, 0, x_total - span)
        tp_grid = plan_compliant_3d_crop_grid(
            spec.scroll,
            ((tp_z0, tp_z0 + crop_side), (tp_y0, tp_y0 + span), (tp_x0, tp_x0 + span)),
            crop_side=crop_side,
            stride=stride,
            volume_id=spec.volume_id,
        )
        if any(int(oz) < safe_z_start for oz, _, _ in tp_grid["crop_origins_zyx"]):
            continue
        triage_probes.append(
            {
                "probe_idx": len(triage_probes),
                "z_center_s0": int(pz),
                "umbilicus_s0_yx": list(pr["umbilicus_s0_yx"]),
                "anchor_yx_s0": [int(py_c), int(px_c)],
                "coarse_score": round(sc_val, 4),
                "laminar_coherence": float(cand_i.get("laminar_coherence", 0.0)),
                "grid": tp_grid,
            }
        )
    if not triage_probes:
        tp_z0 = _clamp_int(z_center - crop_side // 2, safe_z_start, z_total - crop_side)
        tp_grid = plan_compliant_3d_crop_grid(
            spec.scroll,
            ((tp_z0, tp_z0 + crop_side), (ry0, ry0 + span), (rx0, rx0 + span)),
            crop_side=crop_side,
            stride=stride,
            volume_id=spec.volume_id,
        )
        triage_probes.append(
            {
                "probe_idx": 0,
                "z_center_s0": int(z_center),
                "umbilicus_s0_yx": list(best_entry["umbilicus_s0_yx"]),
                "anchor_yx_s0": [int(y_center), int(x_center)],
                "coarse_score": float(win_cand.get("score", 0.0)),
                "laminar_coherence": float(win_cand.get("laminar_coherence", 0.0)),
                "grid": tp_grid,
            }
        )

    record: dict[str, Any] = {
        "scroll": spec.scroll,
        "volume_id": spec.volume_id,
        "s3_uri": uri,
        "live_shape_l0_zyx": list(live_shape_l0),
        "level": int(actual_level),
        "available_levels": available_levels,
        "scale_factor": int(scale_factor),
        "level_shape_zyx": [int(v) for v in arr_lvl.shape],
        "voxel_um": float(spec.voxel_um),
        "scan_kev": int(scan_kev),
        "spec_reserved_z_start": int(spec.reserved_z_start),
        "safe_reserved_z_start": int(safe_z_start),
        "winning_probe_z_s0": int(best_entry["z_s0"]),
        "winning_probe_z_level": int(best_entry["z_level_index"]),
        "umbilicus_coarse_yx": list(best_entry["umbilicus_coarse_yx"]),
        "umbilicus_s0_yx": list(best_entry["umbilicus_s0_yx"]),
        "umbilicus_confidence": float(best_entry["umbilicus_confidence"]),
        "fallback_candidate_used": fallback_used,
        "habitat_profile": habitat_profile,
        "winning_candidate": win_cand,
        "planned_roi_grid": crop_grid,
        "planned_curved_ribbon_grid": curved_ribbon_grid,
        "planned_narrow_ribbon_grid": narrow_ribbon_grid,
        "triage_probes": triage_probes,
        "probes": probes,
    }
    return record, best_slice


def render_scout_contact_sheet(
    records: Sequence[dict[str, Any]],
    slices: Sequence[np.ndarray],
    out_png: Path,
) -> None:
    """Render a multi-panel private contact sheet showing umbilicus + top 256^3 & 448^3 ROI boxes."""
    n = len(records)
    ncols = 4
    nrows = max(1, (n + ncols - 1) // ncols)
    if nrows * ncols == n:
        # Leave 1 dedicated legend/summary tile when grid is completely full.
        nrows += 1

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 4.8 * nrows), dpi=160)
    axes_flat = np.atleast_1d(axes).ravel()
    fig.patch.set_facecolor("#111317")

    for idx, (rec, sl) in enumerate(zip(records, slices)):
        ax = axes_flat[idx]
        ax.set_facecolor("#111317")
        p1, p99 = np.percentile(sl, [1.0, 99.5])
        if p99 <= p1:
            p1, p99 = 0.0, 255.0
        ax.imshow(sl, cmap="gray", vmin=float(p1), vmax=float(p99), interpolation="nearest")

        sf = float(rec["scale_factor"])
        umb_y, umb_x = rec["umbilicus_coarse_yx"]
        ax.plot(umb_x, umb_y, marker="+", color="#00e5ff", markersize=11, markeredgewidth=1.8)

        rib = rec.get("planned_curved_ribbon_grid")
        if rib is not None:
            r_side = float(rib["crop_side"]) / sf
            for oy_r, ox_r in rib.get("xy_origins_yx", []):
                rect_rib = mpatches.Rectangle(
                    (float(ox_r) / sf, float(oy_r) / sf),
                    r_side,
                    r_side,
                    linewidth=0.85,
                    edgecolor="#ff79c6",
                    facecolor="#ff79c6",
                    alpha=0.14,
                )
                ax.add_patch(rect_rib)
                rect_rib_edge = mpatches.Rectangle(
                    (float(ox_r) / sf, float(oy_r) / sf),
                    r_side,
                    r_side,
                    linewidth=0.75,
                    edgecolor="#ff79c6",
                    facecolor="none",
                    alpha=0.78,
                )
                ax.add_patch(rect_rib_edge)

        cand = rec["winning_candidate"]
        c_side = float(cand["crop_side_s0"]) / sf
        rect_crop = mpatches.Rectangle(
            (float(cand["x0_s0"]) / sf, float(cand["y0_s0"]) / sf),
            c_side,
            c_side,
            linewidth=1.8,
            edgecolor="#50fa7b",
            facecolor="none",
        )
        ax.add_patch(rect_crop)

        grid = rec["planned_roi_grid"]
        _, ry0, rx0 = grid["roi_origin_zyx"]
        _, rdy, rdx = grid["roi_shape_zyx"]
        rect_roi = mpatches.Rectangle(
            (float(rx0) / sf, float(ry0) / sf),
            float(rdx) / sf,
            float(rdy) / sf,
            linewidth=1.5,
            linestyle="--",
            edgecolor="#f1fa8c",
            facecolor="none",
        )
        ax.add_patch(rect_roi)

        rib_txt = (
            f" | rib={rib['n_crops']}c ({rib['arc_length_mm_actual']:.1f}mm)"
            if rib is not None
            else ""
        )
        ax.set_title(
            f"{rec['scroll']} ({rec['voxel_um']:.3f} um){rib_txt}\n"
            f"z={rec['winning_probe_z_s0']} >= {rec['safe_reserved_z_start']} | "
            f"sc={cand['score']:.2f} lam={cand.get('laminar_coherence', 0.0):.2f} "
            f"fill={cand['fill_frac']:.2f}",
            color="#f8f8f2",
            fontsize=8.1,
            pad=5,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    # Use the next unused axis as a compact legend/metadata tile; hide any remaining spares.
    if len(axes_flat) > n:
        leg_ax = axes_flat[n]
        leg_ax.set_facecolor("#181b22")
        leg_ax.set_xticks([])
        leg_ax.set_yticks([])
        for sp in leg_ax.spines.values():
            sp.set_edgecolor("#44475a")

        lines = [
            "PRIVATE — DO NOT PUBLISH",
            "Reserved Top-1/3 Z 3D Ink Scout",
            "",
            "Legend:",
            "  Cyan +       : Per-slice umbilicus",
            "  Lime box     : Top 256^3 crop (<=2.5mm)",
            "  Gold dashed  : 448^3 ROI (8 cubes, s=192)",
            "  Magenta cells: ~38mm curved ribbon (3Z)",
            "",
            f"Scrolls scouted: {n}",
            f"All z0 >= safe_reserved_z_start: YES",
            f"Max crop side: {max(r['planned_roi_grid']['crop_extent_um'] for r in records):.1f} um <= 2500 um",
        ]
        leg_ax.text(
            0.07,
            0.92,
            "\n".join(lines),
            va="top",
            ha="left",
            color="#f8f8f2",
            fontsize=9.2,
            family="monospace",
            transform=leg_ax.transAxes,
        )
        for extra_idx in range(n + 1, len(axes_flat)):
            axes_flat[extra_idx].axis("off")

    fig.suptitle(
        "PRIVATE — Reserved Top-1/3 Z 3D Ink Scout (Anonymous S3 Level-4)",
        color="#ff79c6",
        fontsize=13,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stream anonymous S3 Level-4 reserved-Z slices across Grand Prize scrolls and plan 256^3 ROI grids."
    )
    parser.add_argument(
        "--scrolls",
        nargs="*",
        default=None,
        help="Grand Prize scroll IDs to scout (default: all 13 reserved 8-9 um scrolls).",
    )
    parser.add_argument("--level", type=int, default=4, help="OME-Zarr multiscale level (default: 4 -> 16x).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/phase3_3d_scout"),
        help="Private gitignored output directory (default: data/phase3_3d_scout).",
    )
    parser.add_argument(
        "--public-profile-json",
        type=Path,
        default=Path("reports/phase4_wave7b/p4_13scroll_habitat_profile_public.json"),
        help="Coordinate-free public habitat profile JSON path.",
    )
    args = parser.parse_args(argv)

    target_scrolls = tuple(args.scrolls) if args.scrolls else DEFAULT_SCOUT_SCROLLS
    records: list[dict[str, Any]] = []
    slices: list[np.ndarray] = []

    for scroll in target_scrolls:
        rec, sl = scout_scroll_reserved_z(scroll, level=int(args.level))
        records.append(rec)
        slices.append(sl)
        cand = rec["winning_candidate"]
        grid = rec["planned_roi_grid"]
        rib = rec["planned_curved_ribbon_grid"]
        nrib = rec["planned_narrow_ribbon_grid"]
        print(
            f"[scout] {rec['scroll']}: shape={tuple(rec['live_shape_l0_zyx'])} "
            f"safe_z>={rec['safe_reserved_z_start']} z_win={rec['winning_probe_z_s0']} "
            f"umb={rec['umbilicus_s0_yx']} (conf={rec['umbilicus_confidence']:.2f}) "
            f"top_crop=({cand['y0_s0']},{cand['x0_s0']}) score={cand['score']:.2f} "
            f"lam={cand.get('laminar_coherence', 0.0):.2f} rad={cand.get('radial_alignment', 0.0):.2f} "
            f"r_frac={cand.get('radius_frac', 0.0):.2f} fill={cand['fill_frac']:.2f} sat={cand['sat_frac']:.3f} "
            f"roi_origin={grid['roi_origin_zyx']} n_crops={grid['n_crops']} "
            f"wide={rib['n_crops']}c narrow={nrib['n_crops']}c "
            f"(trim={nrib['air_cells_trimmed']}, arc={nrib['arc_length_mm_actual']:.1f}mm) "
            f"triage_probes={len(rec['triage_probes'])} extent={grid['crop_extent_um']:.1f}um",
            flush=True,
        )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = out_dir / "gp_reserved_z_scout_catalog.json"
    preview_path = out_dir / "gp_reserved_z_scout_preview.png"

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "private_notice": "PRIVATE reserved top-1/3 Z 3D Ink Prize scouting catalog; do not publish prior to official announcement.",
        "level": int(args.level),
        "scale_factor": 1 << int(args.level),
        "n_scrolls": len(records),
        "all_compliant": all(
            bool(r["planned_roi_grid"]["compliance"]["compliant"])
            and bool(r["planned_curved_ribbon_grid"]["compliance"]["compliant"])
            for r in records
        ),
        "scrolls": records,
    }
    catalog_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    render_scout_contact_sheet(records, slices, preview_path)

    # Export strictly coordinate-free public habitat profile
    profiles = [dict(r["habitat_profile"]) for r in records]
    public_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "reserved_upper_third_only": True,
        "all_crops_le_2p5mm": True,
        "n_scrolls": len(profiles),
        "n_8p64um_116kev": sum(1 for p in profiles if abs(float(p["voxel_um"]) - 8.640) < 0.05),
        "n_9p362um_113kev": sum(1 for p in profiles if abs(float(p["voxel_um"]) - 9.362) < 0.05),
        "scrolls": profiles,
    }
    args.public_profile_json.parent.mkdir(parents=True, exist_ok=True)
    args.public_profile_json.write_text(json.dumps(public_payload, indent=2) + "\n", encoding="utf-8")

    print(f"[scout] Wrote catalog: {catalog_path}", flush=True)
    print(f"[scout] Wrote preview: {preview_path}", flush=True)
    print(f"[scout] Wrote public coordinate-free profile: {args.public_profile_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
