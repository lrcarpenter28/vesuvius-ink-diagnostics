"""Zero-retrain GPU 3D Fiber-Tensor & 5x5 Oblique-Structure Probe on Public 256^3 Cubes.

Evaluates strictly public `PHerc1447` (8.64 um) and `PHerc0841` (9.366 um) cubes
from `BENCH_ROOT/incrop_data/` using frozen `atlas-mini-h.safetensors`.
ZERO neural training, ZERO unread scrolls, ZERO reserved validation roots, and
ZERO raw cube origins or scroll coordinates emitted in output JSONs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (
    Path("/content/p4_3dfiber/src"),
    Path("/content/villa/vesuvius/src"),
    Path("/content/villa/dinovol"),
    _SCRIPT_DIR.parent / "src",
    _SCRIPT_DIR.parent / "external" / "villa" / "vesuvius" / "src",
    _SCRIPT_DIR.parent / "external" / "villa" / "dinovol",
):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from vesuvius_lab.fiber3d_oblique_probe import (
    DEFAULT_STATIONS_VX,
    evaluate_raw_vs_3dfiber_on_cube,
    sanitize_coordinate_free,
)

RESERVED_ROOTS = (1070000, 1080000)


def _git_head(path: Path) -> str:
    try:
        out = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - 0.5 * (counts - 1))[inv]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fpr_at_recall(scores: np.ndarray, labels: np.ndarray, target_recall: float = 0.70) -> float:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    pos_s = s[y]
    neg_s = s[~y]
    if pos_s.size == 0 or neg_s.size == 0:
        return float("nan")
    thr = float(np.quantile(pos_s, 1.0 - float(target_recall)))
    return float(np.mean(neg_s >= thr))


def _quantiles(vals: list[float]) -> dict[str, float | int | None]:
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p95": None}
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 5),
        "p50": round(float(np.median(arr)), 5),
        "p90": round(float(np.percentile(arr, 90.0)), 5),
        "p95": round(float(np.percentile(arr, 95.0)), 5),
    }


def _aggregate_channel(neg_rows: list[dict[str, Any]], pos_rows: list[dict[str, Any]], channel: str, pos_case: str) -> dict[str, Any]:
    nr = [r for r in neg_rows if r["channel"] == channel]
    pr = [r for r in pos_rows if r["channel"] == channel and r["case"] == pos_case]
    if not nr:
        return {"n_neg": 0, "n_pos": len(pr)}

    def _mat_q(rows: list[dict[str, Any]], key: str, q: float) -> list[list[float | None]]:
        stack = np.asarray([r[key] for r in rows], dtype=np.float64)
        out: list[list[float | None]] = []
        for i in range(stack.shape[1]):
            row_o: list[float | None] = []
            for j in range(stack.shape[2]):
                col = stack[:, i, j]
                col = col[np.isfinite(col)]
                row_o.append(round(float(np.percentile(col, q)), 4) if col.size else None)
            out.append(row_o)
        return out

    s_before = np.array([r["zncc_00"] for r in nr] + [r["zncc_00"] for r in pr], dtype=np.float64)
    s_after = np.array([r["zncc_after_residual_proj"] for r in nr] + [r["zncc_after_residual_proj"] for r in pr], dtype=np.float64)
    s_after_far = np.array([r["zncc_after_far_proj"] for r in nr] + [r["zncc_after_far_proj"] for r in pr], dtype=np.float64)
    y = np.array([0] * len(nr) + [1] * len(pr), dtype=bool)

    return {
        "n_neg": len(nr),
        "n_pos": len(pr),
        "neg_zncc_00": _quantiles([r["zncc_00"] for r in nr]),
        "neg_zncc_after_proj": _quantiles([r["zncc_after_residual_proj"] for r in nr]),
        "neg_zncc_after_far_proj": _quantiles([r["zncc_after_far_proj"] for r in nr]),
        "neg_residual_retention": _quantiles([r["residual_retention"] for r in nr]),
        "neg_residual_retention_far": _quantiles([r["residual_retention_far"] for r in nr]),
        "neg_r2_within_a": _quantiles([r["r2_within_a"] for r in nr]),
        "neg_r2_within_b": _quantiles([r["r2_within_b"] for r in nr]),
        "neg_r2_within_a_far": _quantiles([r["r2_within_a_far"] for r in nr]),
        "neg_r2_within_b_far": _quantiles([r["r2_within_b_far"] for r in nr]),
        "neg_within_a_drift_max": _quantiles([max(r["within_a_drift_um_per_vx"]) for r in nr if r.get("within_a_drift_um_per_vx")]),
        "neg_sym_ratio_min": _quantiles([r["sym_lag_drop_ratio_min"] for r in nr]),
        "neg_has_negative_ratio_frac": round(float(np.mean([bool(r["has_negative_ratio"]) for r in nr])), 4),
        "neg_zncc_5x5_p50": _mat_q(nr, "zncc_5x5", 50.0),
        "neg_zncc_5x5_p90": _mat_q(nr, "zncc_5x5", 90.0),
        "neg_lag_norm_um_5x5_p50": _mat_q(nr, "lag_norm_um_5x5", 50.0),
        "pos_zncc_00": _quantiles([r["zncc_00"] for r in pr]),
        "pos_zncc_after_proj": _quantiles([r["zncc_after_residual_proj"] for r in pr]),
        "pos_zncc_after_far_proj": _quantiles([r["zncc_after_far_proj"] for r in pr]),
        "pos_residual_retention": _quantiles([r["residual_retention"] for r in pr]),
        "pos_residual_retention_far": _quantiles([r["residual_retention_far"] for r in pr]),
        "auroc_before_proj": round(_roc_auc(s_before, y), 4) if pr else None,
        "auroc_after_proj": round(_roc_auc(s_after, y), 4) if pr else None,
        "auroc_after_far_proj": round(_roc_auc(s_after_far, y), 4) if pr else None,
        "fpr_r70_before_proj": round(_fpr_at_recall(s_before, y, 0.70), 4) if pr else None,
        "fpr_r70_after_proj": round(_fpr_at_recall(s_after, y, 0.70), 4) if pr else None,
        "fpr_r70_after_far_proj": round(_fpr_at_recall(s_after_far, y, 0.70), 4) if pr else None,
    }


def _make_figure(summary: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), dpi=140)
    channels = ["raw_ct", "planarity_3d", "linearity_3d", "coherence_3d"]
    labels = ["Raw CT", "Planarity 3D", "Linearity 3D", "Coherence 3D"]

    # Panel 1: Pooled H0 vs H1_real_shift AUROC before vs after within-side residual projection
    ax = axes[0, 0]
    x = np.arange(len(channels))
    pooled_h1 = summary["pooled"]["by_channel_vs_H1_real_shift"]
    b_auc = [pooled_h1.get(c, {}).get("auroc_before_proj") or 0.0 for c in channels]
    a_auc = [pooled_h1.get(c, {}).get("auroc_after_proj") or 0.0 for c in channels]
    f_auc = [pooled_h1.get(c, {}).get("auroc_after_far_proj") or 0.0 for c in channels]
    ax.bar(x - 0.26, b_auc, width=0.25, label="Before proj", color="#5b8db8")
    ax.bar(x, a_auc, width=0.25, label="After >=0.75 vx", color="#2d9d78")
    ax.bar(x + 0.26, f_auc, width=0.25, label="After >=1.75 vx", color="#1b4f72")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("AUROC (H0 real wraps vs H1 shift)")
    ax.set_title("Raw CT vs 3D Structure-Tensor AUROC")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Pooled H0 vs H1_shift_on_oblique AUROC before vs after within-side residual projection
    ax = axes[0, 1]
    pooled_h1o = summary["pooled"]["by_channel_vs_H1_shift_on_oblique"]
    bo_auc = [pooled_h1o.get(c, {}).get("auroc_before_proj") or 0.0 for c in channels]
    ao_auc = [pooled_h1o.get(c, {}).get("auroc_after_proj") or 0.0 for c in channels]
    fo_auc = [pooled_h1o.get(c, {}).get("auroc_after_far_proj") or 0.0 for c in channels]
    ax.bar(x - 0.26, bo_auc, width=0.25, label="Before proj", color="#d9822b")
    ax.bar(x, ao_auc, width=0.25, label="After >=0.75 vx", color="#a64d79")
    ax.bar(x + 0.26, fo_auc, width=0.25, label="After >=1.75 vx", color="#6c3483")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("AUROC (H0 wraps vs H1 shift+oblique)")
    ax.set_title("Oblique-Contaminated H1 Recovery")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: Median 5x5 Cross-Sheet ZNCC Matrix on Real Adjacent Wraps (raw_ct)
    ax = axes[1, 0]
    mat = np.asarray(
        [[np.nan if v is None else v for v in row] for row in pooled_h1.get("raw_ct", {}).get("neg_zncc_5x5_p50", [[np.nan] * 5] * 5)],
        dtype=np.float64,
    )
    im = ax.imshow(mat, vmin=0.0, vmax=max(0.4, float(np.nanmax(mat)) if np.any(np.isfinite(mat)) else 0.4), cmap="viridis")
    ax.set_xticks(range(len(DEFAULT_STATIONS_VX)))
    ax.set_yticks(range(len(DEFAULT_STATIONS_VX)))
    ax.set_xticklabels([f"{s:.2f}" for s in DEFAULT_STATIONS_VX])
    ax.set_yticklabels([f"{s:.2f}" for s in DEFAULT_STATIONS_VX])
    ax.set_xlabel("d_B outward (vx)")
    ax.set_ylabel("d_A outward (vx)")
    ax.set_title("Median 5x5 ZNCC: Real Adjacent Wraps (Raw CT)")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Panel 4: Negative-control median ZNCC before vs after residual projection
    ax = axes[1, 1]
    neg_b = [pooled_h1.get(c, {}).get("neg_zncc_00", {}).get("p50") or 0.0 for c in channels]
    neg_a = [pooled_h1.get(c, {}).get("neg_zncc_after_proj", {}).get("p50") or 0.0 for c in channels]
    ax.bar(x - 0.18, neg_b, width=0.35, label="H0 ZNCC(0,0) before", color="#c0392b")
    ax.bar(x + 0.18, neg_a, width=0.35, label="H0 residual ZNCC after", color="#27ae60")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12)
    ax.set_ylabel("Median Peak ZNCC (Real Distinct Wraps)")
    ax.set_title("False Cross-Wrap Leakage Suppression")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Phase 4 Public 256^3 Probe: 3D Fiber Tensor & <=3.75 vx Oblique Envelope", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-retrain GPU 3D fiber-tensor & 5x5 oblique probe on public 256^3 cubes.")
    ap.add_argument("--bench-root", type=Path, default=Path(os.environ.get("P2_BENCH_ROOT", "data/benchmarks_p2")))
    ap.add_argument("--max-cubes", type=int, default=16, help="Cubes per scroll (default 16 => 32 total).")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", type=Path, default=Path("reports/phase4_3dfiber_oblique_probe"))
    ap.add_argument("--seed", type=int, default=10696199)
    ap.add_argument("--z-chunk", type=int, default=64)
    args = ap.parse_args()

    if int(args.seed) in RESERVED_ROOTS:
        raise ValueError(f"Refusing reserved validation seed {args.seed}!")

    t_start = time.perf_counter()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    repo_dir = args.bench_root / "incrop-3d-ink"
    data_dir = args.bench_root / "incrop_data"
    for p in (repo_dir, repo_dir / "benchmark"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import incrop_3d_ink as tool

    def _open_ct_level0(zarr_dir: Path) -> Any:
        try:
            from vesuvius.ink_detection.volume_io import open_volume
            return open_volume(str(zarr_dir), 0)
        except Exception:
            import zarr
            lvl0 = zarr_dir / "0"
            return zarr.open_array(str(lvl0), mode="r")

    tool.dev = device
    strips = json.loads((repo_dir / "benchmark" / "strips.json").read_text(encoding="utf-8"))
    surface_model = tool.load_surface_model(
        repo_dir / "weights" / "atlas-mini-h.safetensors",
        backbone=repo_dir / "weights" / "dinovol_teacher_backbone.pt",
    )

    rng = np.random.default_rng(int(args.seed))
    channels = ("raw_ct", "planarity_3d", "linearity_3d", "coherence_3d")

    all_neg: list[dict[str, Any]] = []
    all_pos: list[dict[str, Any]] = []
    per_scroll: dict[str, Any] = {}
    cube_times: list[float] = []

    for scroll_name in ("PHerc1447", "PHerc0841"):
        strip = strips[scroll_name]
        voxel_um = float(strip["voxel_um"])
        vol = _open_ct_level0(data_dir / strip["folder"] / "ct.zarr")
        all_cubes = [tuple(int(v) for v in c) for c in strip["cubes"]]
        if len(all_cubes) > args.max_cubes:
            idxs = np.linspace(0, len(all_cubes) - 1, num=args.max_cubes, dtype=int)
            sel_cubes = [all_cubes[int(i)] for i in idxs]
        else:
            sel_cubes = all_cubes

        est_c = tool.estimate_centre(surface_model, lambda o: tool.read_cube(vol, o), sel_cubes[: min(8, len(sel_cubes))])
        centre = est_c["centre_yx"] if isinstance(est_c, dict) else est_c

        s_neg: list[dict[str, Any]] = []
        s_pos: list[dict[str, Any]] = []
        n_sheets_total = 0
        n_adj_pairs_total = 0
        s_times: list[float] = []

        for idx_c, origin in enumerate(sel_cubes):
            tc0 = time.perf_counter()
            raw = tool.read_cube(vol, origin)
            ct = torch.from_numpy(raw.astype(np.float32)).to(device)
            axis = torch.arange(tool.SIDE, device=device).float()
            to_centre = torch.zeros(3, tool.SIDE, tool.SIDE, tool.SIDE, device=device)
            to_centre[1] = (float(centre[0]) - float(origin[1]) - axis)[None, :, None]
            to_centre[2] = (float(centre[1]) - float(origin[2]) - axis)[None, None, :]

            surf_out = tool.predict_surface(surface_model, ct, to_centre)
            sheets = tool.split_sheets(*surf_out)
            if sheets is None:
                dt = time.perf_counter() - tc0
                s_times.append(dt)
                cube_times.append(dt)
                print(f"[probe] {scroll_name} cube {idx_c + 1}/{len(sel_cubes)}: 0 sheets ({dt:.2f}s)", flush=True)
                continue

            pts_k, nrm_k, msk_k = sheets
            cube_res = evaluate_raw_vs_3dfiber_on_cube(
                raw,
                pts_k,
                nrm_k,
                msk_k,
                voxel_um=voxel_um,
                rng=rng,
                z_chunk=args.z_chunk,
                device=device,
            )
            n_sheets_total += int(cube_res["n_sheets"])
            n_adj_pairs_total += int(cube_res["n_adjacent_pairs_total"])
            s_neg.extend(cube_res["negative_pairs"])
            s_pos.extend(cube_res["positive_controls"])
            dt = time.perf_counter() - tc0
            s_times.append(dt)
            cube_times.append(dt)
            print(
                f"[probe] {scroll_name} cube {idx_c + 1}/{len(sel_cubes)}: "
                f"sheets={cube_res['n_sheets']} adj_pairs={cube_res['n_adjacent_pairs_eval']} "
                f"neg_rows={len(cube_res['negative_pairs'])} pos_rows={len(cube_res['positive_controls'])} ({dt:.2f}s)",
                flush=True,
            )

        all_neg.extend(s_neg)
        all_pos.extend(s_pos)

        raw_neg = [r for r in s_neg if r["channel"] == "raw_ct"]
        tilts = [r["ct_mesh_normal_tilt_deg"] for r in raw_neg if np.isfinite(r.get("ct_mesh_normal_tilt_deg", float("nan")))]
        znccs = [r["zncc_00"] for r in raw_neg if np.isfinite(r.get("zncc_00", float("nan")))]
        tilt_corr = float(np.corrcoef(tilts, znccs)[0, 1]) if len(tilts) >= 3 and np.std(tilts) > 1e-6 and np.std(znccs) > 1e-6 else None

        per_scroll[scroll_name] = {
            "voxel_um": voxel_um,
            "n_cubes_eval": len(sel_cubes),
            "n_sheets_total": n_sheets_total,
            "n_adjacent_pairs_total": n_adj_pairs_total,
            "mean_s_per_cube": round(float(np.mean(s_times)), 3) if s_times else None,
            "gap_um": _quantiles([r["median_gap_um"] for r in raw_neg]),
            "disjoint_trilinear_frac": _quantiles([r["disjoint_trilinear_frac"] for r in raw_neg]),
            "ct_mesh_normal_tilt_deg": _quantiles(tilts),
            "tilt_vs_raw_zncc_corr": round(tilt_corr, 4) if tilt_corr is not None else None,
            "by_channel_vs_H1_real_shift": {c: _aggregate_channel(s_neg, s_pos, c, "H1_real_shift") for c in channels},
            "by_channel_vs_H1_shift_on_oblique": {c: _aggregate_channel(s_neg, s_pos, c, "H1_shift_on_oblique") for c in channels},
        }

    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if device.type == "cuda" else 0.0
    total_wall_s = float(time.perf_counter() - t_start)

    repo_root = _SCRIPT_DIR.parent
    villa_dir = Path("/content/villa") if Path("/content/villa").exists() else repo_root / "external" / "villa"

    summary: dict[str, Any] = {
        "experiment": "phase4_3dfiber_oblique_probe",
        "scope": "public_labeled_scrolls_only_zero_retrain_ct_only",
        "scrolls": ["PHerc1447", "PHerc0841"],
        "seed": int(args.seed),
        "stations_vx": list(DEFAULT_STATIONS_VX),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "peak_vram_gb": round(peak_vram_gb, 3),
        "total_wall_s": round(total_wall_s, 2),
        "mean_s_per_cube": round(float(np.mean(cube_times)), 3) if cube_times else None,
        "git_head": _git_head(repo_root),
        "villa_head": _git_head(villa_dir),
        "per_scroll": per_scroll,
        "pooled": {
            "n_neg_rows": len(all_neg),
            "n_pos_rows": len(all_pos),
            "by_channel_vs_H1_real_shift": {c: _aggregate_channel(all_neg, all_pos, c, "H1_real_shift") for c in channels},
            "by_channel_vs_H1_shift_on_oblique": {c: _aggregate_channel(all_neg, all_pos, c, "H1_shift_on_oblique") for c in channels},
        },
    }

    sanitize_coordinate_free(summary)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "p4_3dfiber_oblique_probe_summary.json"
    out_png = args.out_dir / "p4_3dfiber_oblique_probe_summary.png"
    out_json.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    _make_figure(summary, out_png)
    print(f"[probe] DONE in {total_wall_s:.2f}s | peak_vram={peak_vram_gb:.2f} GB | saved {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
