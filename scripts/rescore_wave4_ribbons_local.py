"""0-CU local re-scoring & 4x paleographic zoom inspection of archived Wave-4 38 mm ribbons.

Re-evaluates all 8 scrolls in gitignored `data/phase3_3d_scout/wave4_ribbons/` using the
Wave-5 pore-filtered `H5B-2` operator (`_filter_macro_voids` + local 10 mm hotspot window),
measures local CT sheet-tangency flatness around each hotspot box, exports private 4x zoom
inspection panels into gitignored `data/phase3_3d_scout/wave4_rescored_zooms/`, and writes
a strictly coordinate-free public metric summary to `reports/phase4_wave5/wave4_rescored_public_metrics.json`.
"""
from __future__ import annotations

import json
import pathlib
from datetime import datetime, timezone
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from vesuvius_lab.turn5_operators import score_greek_column_hotspot

SCROLL_ORDER = [
    "PHerc0125",
    "PHerc1447",
    "PHerc1203",
    "PHerc0826",
    "PHerc1545",
    "PHerc0358",
    "PHerc0211",
    "PHerc0257",
]


def compute_ct_tangency_score(ct_crop: np.ndarray) -> float:
    """Estimate local sheet-tangency flatness [0, 1] inside an unwrapped CT hotspot crop.

    Flat-tangent papyrus faces exhibit high bright-tissue occupancy and lower high-frequency
    cross-sheet whorl gradient variance than oblique cross-sheet slices that traverse air gaps.
    """
    ct = np.asarray(ct_crop, dtype=np.float32)
    pos = ct[ct > 2.0]
    if pos.size < 64:
        return 0.0
    p90 = float(np.percentile(pos, 90))
    if p90 <= 1e-3:
        return 0.0
    ct_n = np.clip(ct / p90, 0.0, 1.5)
    tissue_frac = float(np.mean(ct_n > 0.35))
    gx = ndimage.gaussian_filter(ct_n, sigma=1.5, order=(0, 1), mode="reflect")
    gy = ndimage.gaussian_filter(ct_n, sigma=1.5, order=(1, 0), mode="reflect")
    gmag = float(np.mean(np.hypot(gx, gy)))
    # Smooth tangent sheets have lower gradient energy (~0.05-0.14) than oblique air-gap whorls (~0.18-0.30)
    flatness = float(np.clip((0.24 - gmag) / 0.16, 0.0, 1.0))
    return round(float(np.clip(0.55 * tissue_frac + 0.45 * flatness, 0.0, 1.0)), 4)


def render_4x_zoom_panel(
    *,
    scroll: str,
    voxel_um: float,
    candidates: list[dict[str, Any]],
    out_png: pathlib.Path,
) -> None:
    """Render 3x3 4x zoomed paleographic inspection sheet (CT | Inferno Ink | Overlay)."""
    top3 = candidates[:3]
    n_rows = max(1, len(top3))
    fig, axes = plt.subplots(n_rows, 3, figsize=(17.5, 4.1 * n_rows + 0.9), dpi=165)
    fig.patch.set_facecolor("#111317")
    if n_rows == 1:
        axes = np.asarray([axes])

    for r_idx, cand in enumerate(top3):
        ct_c = cand["ct_crop"]
        ink_c = cand["ink_crop"]
        h_px, w_px = ct_c.shape
        h_mm = h_px * voxel_um / 1000.0
        w_mm = w_px * voxel_um / 1000.0
        ext = [0.0, w_mm, h_mm, 0.0]

        pos_ct = ct_c[ct_c > 2.0]
        p2, p98 = (np.percentile(pos_ct, [2.0, 98.5]) if pos_ct.size >= 32 else (0.0, 255.0))
        if p98 <= p2:
            p2, p98 = 0.0, 255.0
        ct_disp = np.clip((ct_c - float(p2)) / max(float(p98 - p2), 1e-4), 0.0, 1.0)

        # Col 0: Native-resolution CT
        ax0 = axes[r_idx, 0]
        ax0.set_facecolor("#111317")
        ax0.imshow(ct_disp, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
        ax0.set_title(
            f"Rank #{r_idx + 1} | Wrap {cand['wrap_id']} CT ({w_mm:.1f}×{h_mm:.1f} mm) | tangency={cand['tangency']:.2f}",
            color="#8be9fd",
            fontsize=8.8,
            fontweight="bold",
        )
        ax0.set_ylabel("Z (mm)", color="#f8f8f2", fontsize=8.0)

        # Col 1: Ink probability [0, 1]
        ax1 = axes[r_idx, 1]
        ax1.set_facecolor("#111317")
        ax1.imshow(ink_c, cmap="inferno", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
        ax1.set_title(
            f"H5B-2={cand['h5b2_score']:.3f} | stroke={cand['stroke_band_score']:.2f} | "
            f"junc={cand['junction_complexity']:.2f} | rimPen={cand['tear_rim_penalty']:.2f}",
            color="#ff9e64",
            fontsize=8.6,
            fontweight="bold",
        )

        # Col 2: CT + semi-transparent ink overlay with 2 mm scale bar
        ax2 = axes[r_idx, 2]
        ax2.set_facecolor("#111317")
        ax2.imshow(ct_disp, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
        ink_alpha = np.clip((ink_c - 0.18) / 0.62, 0.0, 0.88)
        ax2.imshow(ink_c, cmap="inferno", vmin=0.12, vmax=0.95, alpha=ink_alpha, extent=ext, aspect="equal")
        ax2.set_title(
            f"Overlay (p995={cand['ink_p995']:.3f}, ink≥0.5={cand['ink_frac_ge_05']*100:.2f}%)",
            color="#50fa7b",
            fontsize=8.6,
            fontweight="bold",
        )

        # 2 mm cyan scale bar on all three panels
        bar_mm = min(2.0, 0.35 * w_mm)
        for ax in (ax0, ax1, ax2):
            ax.plot([0.4, 0.4 + bar_mm], [h_mm - 0.35, h_mm - 0.35], color="#00e5ff", lw=2.4)
            ax.text(0.4, max(0.25, h_mm - 0.62), f"{bar_mm:.0f} mm", color="#00e5ff", fontsize=7.6, fontweight="bold")
            ax.set_xlabel("Local Arc Window (mm)", color="#f8f8f2", fontsize=7.8)
            ax.tick_params(colors="#c9d1d9", labelsize=7.5)

    fig.suptitle(
        f"PRIVATE 4x ZOOM — Wave-4 Pore-Filtered H5B-2 Top Hotspots — DO NOT PUBLISH | {scroll} ({voxel_um:.3f} um/vx)",
        color="#ff79c6",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.045, right=0.985, top=0.92, bottom=0.06, wspace=0.14, hspace=0.32)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    w4_dir = pathlib.Path("data/phase3_3d_scout/wave4_ribbons")
    w4_pub = json.loads(
        pathlib.Path("reports/phase4_wave4/p4_wave4_public_aggregate.json").read_text(encoding="utf-8")
    )
    zoom_dir = pathlib.Path("data/phase3_3d_scout/wave4_rescored_zooms")
    zoom_dir.mkdir(parents=True, exist_ok=True)
    pub_out = pathlib.Path("reports/phase4_wave5/wave4_rescored_public_metrics.json")
    pub_out.parent.mkdir(parents=True, exist_ok=True)

    public_results: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "operator": "H5B-2_pore_filtered_v2_local10mm",
        "scrolls": {},
    }
    private_results: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "private_discovery_only": True,
        "scrolls": {},
    }

    for scroll in SCROLL_ORDER:
        npz_path = w4_dir / f"private_ribbon_{scroll}_top_strips.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing Wave-4 NPZ: {npz_path}")
        data = np.load(npz_path)
        wrap_ids = [int(v) for v in data["wrap_ids"]]
        ink_strips = data["ink_strips"]
        ct_strips = data["ct_strips"]
        voxel_um = float(data["voxel_um"][0])
        dx_strip_mm = voxel_um / 1000.0

        before_entry = w4_pub["scrolls"][scroll]
        before_top = before_entry["top4_strips_public_stats"][0]
        before_rim = float(before_top["tear_rim_penalty"])
        before_h5b2 = float(before_entry["top1_ribbon_h5b2_score"])

        strip_recs: list[dict[str, Any]] = []
        zoom_cands: list[dict[str, Any]] = []

        for idx, wid in enumerate(wrap_ids):
            ink_s = ink_strips[idx].astype(np.float32)
            ct_s = ct_strips[idx].astype(np.float32)
            valid_s = ct_s > 2.0
            hs = score_greek_column_hotspot(
                ink_s,
                ct_s,
                valid_s,
                voxel_um=voxel_um,
                mode="ribbon",
                method="H5B-2",
            )
            h_px, w_px = ink_s.shape
            win_w_px = min(w_px, int(round(10.0 / dx_strip_mm)))
            win_h_px = min(h_px, int(round(4.5 / dx_strip_mm)))

            box_tangencies: list[float] = []
            for bx in hs.top_boxes[:2]:
                u_mid_px = int(round(0.5 * (bx.u_min_mm + bx.u_max_mm) / dx_strip_mm))
                z_mid_px = int(round(0.5 * (bx.z_min_mm + bx.z_max_mm) / dx_strip_mm))
                x0 = max(0, min(w_px - win_w_px, u_mid_px - win_w_px // 2))
                y0 = max(0, min(h_px - win_h_px, z_mid_px - win_h_px // 2))
                ct_crop = ct_s[y0 : y0 + win_h_px, x0 : x0 + win_w_px]
                ink_crop = ink_s[y0 : y0 + win_h_px, x0 : x0 + win_w_px]
                tang = compute_ct_tangency_score(ct_crop)
                box_tangencies.append(tang)
                zoom_cands.append(
                    {
                        "wrap_id": wid,
                        "h5b2_score": round(float(hs.hotspot_score), 5),
                        "box_score": round(float(bx.score), 5),
                        "stroke_band_score": round(float(hs.stroke_band_score), 4),
                        "junction_complexity": round(float(hs.junction_complexity), 4),
                        "tear_rim_penalty": round(float(hs.tear_rim_penalty), 4),
                        "line_coherence_score": round(float(hs.line_coherence_score), 4),
                        "tangency": tang,
                        "ink_p995": round(float(np.percentile(ink_crop, 99.5)), 4),
                        "ink_frac_ge_05": round(float(np.mean(ink_crop >= 0.5)), 6),
                        "u_box_mm": [round(float(bx.u_min_mm), 2), round(float(bx.u_max_mm), 2)],
                        "ct_crop": ct_crop,
                        "ink_crop": ink_crop,
                    }
                )

            strip_recs.append(
                {
                    "wrap_id": wid,
                    "h5b2_score": round(float(hs.hotspot_score), 5),
                    "stroke_band_score": round(float(hs.stroke_band_score), 4),
                    "angle_entropy_score": round(float(hs.angle_entropy_score), 4),
                    "junction_complexity": round(float(hs.junction_complexity), 4),
                    "line_coherence_score": round(float(hs.line_coherence_score), 4),
                    "fiber_anisotropy_penalty": round(float(hs.fiber_anisotropy_penalty), 4),
                    "tear_rim_penalty": round(float(hs.tear_rim_penalty), 4),
                    "top_tangency_score": max(box_tangencies) if box_tangencies else 0.0,
                    "ink_frac_ge_05": round(float(np.mean(ink_s >= 0.5)), 6),
                    "ink_p995": round(float(np.percentile(ink_s, 99.5)), 4),
                }
            )

        strip_recs.sort(key=lambda d: (d["h5b2_score"], d["ink_p995"]), reverse=True)
        # De-duplicate zoom candidates across wrap/arc so top 3 show distinct regions/wraps
        zoom_cands.sort(key=lambda d: (d["h5b2_score"] * (0.5 + 0.5 * d["tangency"]), d["ink_p995"]), reverse=True)
        selected_zooms: list[dict[str, Any]] = []
        for cand in zoom_cands:
            dup = False
            for prev in selected_zooms:
                if abs(cand["u_box_mm"][0] - prev["u_box_mm"][0]) < 4.5 and abs(cand["wrap_id"] - prev["wrap_id"]) <= 1:
                    dup = True
                    break
            if not dup:
                selected_zooms.append(cand)
            if len(selected_zooms) >= 3:
                break

        out_png = zoom_dir / f"private_zoom_{scroll}.png"
        render_4x_zoom_panel(scroll=scroll, voxel_um=voxel_um, candidates=selected_zooms, out_png=out_png)

        top1 = strip_recs[0]
        top3_mean = round(float(np.mean([r["h5b2_score"] for r in strip_recs[:3]])), 5)
        public_results["scrolls"][scroll] = {
            "scroll": scroll,
            "voxel_um": round(voxel_um, 3),
            "before_tear_rim_penalty": round(before_rim, 4),
            "after_tear_rim_penalty": top1["tear_rim_penalty"],
            "before_top1_h5b2": round(before_h5b2, 5),
            "after_top1_h5b2": top1["h5b2_score"],
            "after_top3_mean_h5b2": top3_mean,
            "after_stroke_band_score": top1["stroke_band_score"],
            "after_junction_complexity": top1["junction_complexity"],
            "after_line_coherence_score": top1["line_coherence_score"],
            "after_top_tangency_score": top1["top_tangency_score"],
            "top_wrap_ink_p995": top1["ink_p995"],
            "top_wrap_ink_frac_ge_05": top1["ink_frac_ge_05"],
            "strips_ranked": strip_recs,
        }
        private_results["scrolls"][scroll] = {
            "zoom_png": str(out_png),
            "top3_zooms": [
                {k: v for k, v in zc.items() if k not in ("ct_crop", "ink_crop")}
                for zc in selected_zooms
            ],
        }
        print(
            f"[rescore] {scroll}: rimPen {before_rim:.3f}->{top1['tear_rim_penalty']:.3f} | "
            f"H5B-2 {before_h5b2:.4f}->{top1['h5b2_score']:.4f} (top3={top3_mean:.4f}) | "
            f"stroke={top1['stroke_band_score']:.3f} | junc={top1['junction_complexity']:.3f} | "
            f"tang={top1['top_tangency_score']:.3f}",
            flush=True,
        )

    pub_out.write_text(json.dumps(public_results, indent=2), encoding="utf-8")
    (zoom_dir / "private_wave4_rescored_summary.json").write_text(
        json.dumps(private_results, indent=2), encoding="utf-8"
    )
    print(f"[rescore] DONE -> public={pub_out} | zooms={zoom_dir}", flush=True)


if __name__ == "__main__":
    main()
