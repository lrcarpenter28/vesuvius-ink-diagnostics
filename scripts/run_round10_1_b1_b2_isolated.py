"""Round 10.1 Track 1 Runner — Isolated `B1` Controls & `B2` `2 × 2` Tournament (`0.00 CU`).

Strictly isolated from `A3`, `A4`, `B3`, `C`, and `D` ownership repairs (`ADA_ROUND10_CORRECTED_BASELINE_REVIEW.md`).
Replays `Ref_0` (archived v2), `Ref_1` (metric validity fix only), and `Ref_2` (symmetric fresh CT+obs grid),
then evaluates the pre-declared `2 × 2` `B2` tournament + independent native `A->B->A` 3D physical cycle
+ `96`-pair synthetic ground-truth benchmark + `B1` 3-mechanism controls.

Writes strictly coordinate-free artifacts to:
  - `reports/round10_1_b1_b2/`
  - `scratch/ada_round10_1_b1_b2_pack/`
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_round10_local_realct_dev_pilot as pilot_mod  # noqa: E402
from vesuvius_lab import phase3_3d_scout as p3  # noqa: E402
from vesuvius_lab import turn10a_operators as op10a  # noqa: E402
from vesuvius_lab.round10_1_b1_b2 import (  # noqa: E402
    B2_ARMS,
    FROZEN_ROUND10_1_CONSTANTS,
    compare_b1_correspondence_mechanisms,
    compute_mask_normalized_dog_2d,
    evaluate_b2_score_surface_both_peak_rules,
    evaluate_native_bidirectional_3d_cycle,
    run_b1_synthetic_controls,
    run_b2_synthetic_ground_truth_benchmark,
)
from vesuvius_lab.round10_integration import (  # noqa: E402
    b1_physical_bidirectional_3d_culled,
    project_neighbor_to_target_physical_grid,
)
from vesuvius_lab.rust_accel import vesuvius_fast_status  # noqa: E402

REPLAY_DIR = pilot_mod.REPLAY_DIR
V2_AUDIT_JSON = REPO_ROOT / "reports/round10_realct_dev_pilot/round10_corrected_per_component_audit.json"
OUT_DIR = REPO_ROOT / "reports/round10_1_b1_b2"
PACK_DIR = REPO_ROOT / "scratch/ada_round10_1_b1_b2_pack"
OBS_FULL_THR = pilot_mod.OBS_FULL_THR


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def _load_ct_and_obs_only(shard_dir: Path) -> dict[str, Any]:
    p1 = json.loads((shard_dir / "_pass1_complete.json").read_text(encoding="utf-8"))
    valid_origins = [tuple(int(v) for v in o) for o in p1["valid_origins"]]
    obs = p3.build_observed_support_volume(valid_origins, side=256)
    ct = p3.SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.uint8)
    for idx_v, org in enumerate(valid_origins):
        with np.load(shard_dir / f"v_{idx_v:03d}_geom.npz") as gz:
            ct.write_subvolume(org, gz["raw_u8"])
    ct.freeze()
    gc.collect()
    return {"valid_origins": valid_origins, "obs_vol": obs, "ct_vol": ct}


def _extract_midplane_surface(
    *,
    wid: int,
    pts_full: np.ndarray,
    nrm_full: np.ndarray,
    dmid_full: np.ndarray,
    obs_full: np.ndarray,
    ct2_full: np.ndarray,
    u0: int,
    u1: int,
    v0: int,
    v1: int,
    origin_local: np.ndarray,
    ct_vol: Any,
    obs_vol: Any,
    voxel_um: float,
    tissue_tau: float,
    use_fresh_trilinear_ct_obs: bool,
) -> op10a.TrackSurface:
    org_i = np.floor(np.asarray(origin_local, dtype=np.float64)).astype(np.int64).astype(np.float64)
    depths = np.array([0.0], dtype=np.float64)
    pts_sub = np.asarray(pts_full[u0:u1, v0:v1, :], dtype=np.float64)
    nrm_sub = np.asarray(nrm_full[u0:u1, v0:v1, :], dtype=np.float64)
    dmid_sub = np.asarray(dmid_full[u0:u1, v0:v1], dtype=np.float64)
    obs2_sub = np.asarray(obs_full[u0:u1, v0:v1], dtype=bool) & np.all(np.isfinite(pts_sub), axis=-1)

    nrm_unit, nrm_ok = pilot_mod._normalize_normals_f64(nrm_sub, obs2_sub, dmid_sub)
    pts_local = pilot_mod.rebase_points_local_frame(pts_sub, nrm_ok, org_i)
    dmid_clean = np.where(nrm_ok, dmid_sub, np.nan)
    nrm_u_safe = np.where(nrm_ok[..., None], nrm_unit, 0.0)
    mid_local = np.where(nrm_ok[..., None], pts_local + dmid_clean[..., None] * nrm_u_safe, np.nan)

    h, w = pts_sub.shape[:2]
    ct_stack = np.full((h, w, 1), np.nan, dtype=np.float32)
    pr_stack = np.full((h, w, 1), np.nan, dtype=np.float32)
    m_acq = np.zeros((h, w, 1), dtype=bool)
    m_sheet = np.broadcast_to(nrm_ok[:, :, None], (h, w, 1)).copy()
    m_interp = np.zeros((h, w, 1), dtype=bool)
    m_tissue = np.zeros((h, w, 1), dtype=bool)

    if use_fresh_trilinear_ct_obs:
        if np.any(nrm_ok):
            us_v, vs_v = np.where(nrm_ok)
            q_glob = mid_local[us_v, vs_v] + org_i[None, :]
            ob_k = obs_vol.sample_points_trilinear(q_glob, fill_value=0.0) >= OBS_FULL_THR
            ct_k = ct_vol.sample_points_trilinear(q_glob, fill_value=0.0).astype(np.float32)
            m_acq[us_v, vs_v, 0] = ob_k
            m_interp[us_v, vs_v, 0] = ob_k
            m_tissue[us_v, vs_v, 0] = ob_k & (ct_k >= float(tissue_tau))
            ct_stack[us_v, vs_v, 0] = np.where(ob_k, ct_k, np.nan)
            pr_stack[us_v, vs_v, 0] = np.where(ob_k, 0.0, np.nan)
    else:
        ct0 = np.asarray(ct2_full[u0:u1, v0:v1], dtype=np.float32)
        ok0 = nrm_ok & np.isfinite(ct0)
        m_acq[:, :, 0] = nrm_ok
        m_interp[:, :, 0] = nrm_ok
        m_tissue[:, :, 0] = ok0 & (ct0 >= float(tissue_tau))
        ct_stack[:, :, 0] = np.where(ok0, ct0, np.nan)
        pr_stack[:, :, 0] = np.where(nrm_ok, 0.0, np.nan)

    return op10a.TrackSurface(
        track_id=f"trk_{wid:03d}",
        track_order_index=int(wid),
        pitch_um=float(voxel_um),
        pos_zyx=pts_local,
        mid_correction_vx=np.where(nrm_ok, dmid_clean, 0.0),
        ct_stack=ct_stack,
        pred_stack=pr_stack,
        depth_offsets_vx=depths,
        mask_acquired=m_acq,
        mask_valid_sheet=m_sheet,
        mask_valid_interp=m_interp,
        mask_tissue=m_tissue,
        sign_convention="inward_toward_scroll_center_nrm_2tan_zyx_midplane",
        unit_normal_zyx=nrm_unit,
        normal_valid_mask=nrm_ok,
    )


def _select_frozen_36_props(wrap_cache: Mapping[int, dict[str, np.ndarray]], band_id: str, voxel_um: float, tissue_tau: float) -> list[dict[str, Any]]:
    dx_mm = voxel_um / 1000.0
    raw_proposals: list[dict[str, Any]] = []
    for wid in sorted(wrap_cache.keys()):
        wc = wrap_cache[wid]
        obs2 = wc["obs2"]
        pr2 = wc["pr2"]
        active = obs2 & np.isfinite(pr2) & (pr2 >= 0.16)
        if not np.any(active):
            continue
        lbl, _ = ndi.label(active)
        slices = ndi.find_objects(lbl)
        wrap_cands = []
        for cid, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            sub_m = (lbl[sl] == cid).copy()
            area_px = int(np.sum(sub_m))
            if area_px < 16:
                continue
            pr_vals = pr2[sl][sub_m]
            p95 = float(np.percentile(pr_vals, 95.0))
            us_l, vs_l = np.where(sub_m)
            cu = int(round(sl[0].start + float(np.mean(us_l))))
            cv = int(round(sl[1].start + float(np.mean(vs_l))))
            wrap_cands.append(
                {
                    "component_id": f"{band_id}_w{wid:02d}_cc{cid:04d}",
                    "wrap_id": int(wid),
                    "comp_local_id": int(cid),
                    "area_px": area_px,
                    "area_mm2": float(area_px) * (dx_mm * dx_mm),
                    "archived_bilat_p95": round(p95, 6),
                    "center_uv": (cu, cv),
                    "bbox_uv": (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop),
                    "cc_mask_bbox": sub_m,
                }
            )
        wrap_cands.sort(key=lambda x: (-x["archived_bilat_p95"], -x["area_px"], x["component_id"]))
        raw_proposals.extend(wrap_cands[:3])

    top_per_wrap: dict[int, dict[str, Any]] = {}
    for prop in raw_proposals:
        w = prop["wrap_id"]
        if w not in top_per_wrap or (prop["archived_bilat_p95"], -prop["comp_local_id"]) > (
            top_per_wrap[w]["archived_bilat_p95"],
            -top_per_wrap[w]["comp_local_id"],
        ):
            top_per_wrap[w] = prop
    selected = sorted(top_per_wrap.values(), key=lambda x: (-x["archived_bilat_p95"], x["component_id"]))
    seen = {p["component_id"] for p in selected}
    for prop in sorted(raw_proposals, key=lambda x: (-x["archived_bilat_p95"], -x["area_px"], x["component_id"])):
        if len(selected) >= 36:
            break
        if prop["component_id"] not in seen:
            selected.append(prop)
            seen.add(prop["component_id"])
    return selected


def _shifts_close(a: Any, b: Any, tol: float = 1e-6) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(float(a[0]) - float(b[0])) <= tol and abs(float(a[1]) - float(b[1])) <= tol


def _render_diagnostics_png(out_path: Path, synth: dict[str, Any], band_arm_summaries: dict[str, Any], b1_synth: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150)
    fig.patch.set_facecolor("#fafafa")
    arm_labels = ["Raw+Leg3", "Raw+Lobe", "DoG+Leg3", "DoG+Lobe"]
    x = np.arange(len(B2_ARMS))

    # Panel A: Synthetic 96-pair B2 ground-truth benchmark
    ax = axes[0, 0]
    corr_pos = [synth["arms"][a]["correct_accept_rate_pos"] * 100.0 for a in B2_ARMS]
    bad_null = [synth["arms"][a]["null_false_accept_rate"] * 100.0 for a in B2_ARMS]
    wrong_acc = [synth["arms"][a]["accepted_but_wrong_rate"] * 100.0 for a in B2_ARMS]
    w = 0.25
    b1 = ax.bar(x - w, corr_pos, w, label="Correct pos (%)", color="#2b6cb0")
    b2 = ax.bar(x, bad_null, w, label="Null false accept (%)", color="#c53030")
    b3 = ax.bar(x + w, wrong_acc, w, label="Accepted-wrong (%)", color="#d69e2e")
    for bars in (b1, b2, b3):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 1.8, f"{hv:.0f}%", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Rate (%)")
    ax.set_title("A. Synthetic 96-Pair B2 Ground-Truth Accuracy & Safety", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Real-CT Ref_2 2x2 pass counts (out of 67 / 70 indexed sides)
    ax = axes[0, 1]
    bands = list(band_arm_summaries.keys())
    bw = 0.34
    for bi, bid in enumerate(bands):
        vals = [band_arm_summaries[bid]["arms"][a]["n_identifiable"] for a in B2_ARMS]
        n_idx = band_arm_summaries[bid]["n_indexed_sides"]
        pcts = [100.0 * v / max(1, n_idx) for v in vals]
        offset = -bw / 2 if bi == 0 else bw / 2
        col = "#2f855a" if bi == 0 else "#6b46c1"
        bars = ax.bar(x + offset, pcts, bw, label=f"{bid} (n={n_idx} idx)", color=col)
        for bar, v in zip(bars, vals):
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 1.5, f"{v}/{n_idx}", ha="center", va="bottom", fontsize=7.2)
    ax.axhline(50.0, color="#c53030", linestyle="--", linewidth=1.1, label="50% pass stop-check")
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Indexed Sides Passing (%)")
    ax.set_title("B. Frozen Ref_2 Real-CT 2×2 Pass Rates (0 B3 Coupling)", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Synthetic B1 collision ratio across 6 regimes
    ax = axes[1, 0]
    regs = list(b1_synth.keys())
    rx = np.arange(len(regs))
    nn_c = [(b1_synth[r]["discrete_nearest"]["multiplicity"]["collision_ratio"] or 0.0) for r in regs]
    lm_c = [(b1_synth[r]["local_metric"]["multiplicity"]["collision_ratio"] or 0.0) for r in regs]
    tr_c = [(b1_synth[r]["continuous_triangle"]["multiplicity"]["collision_ratio"] or 0.0) for r in regs]
    ax.bar(rx - 0.25, nn_c, 0.25, label="Discrete nearest", color="#c53030")
    ax.bar(rx, lm_c, 0.25, label="Local metric", color="#2b6cb0")
    ax.bar(rx + 0.25, tr_c, 0.25, label="Continuous tri", color="#2f855a")
    ax.axhline(0.45, color="#4a5568", linestyle=":", linewidth=1.1, label="0.45 flag")
    ax.set_xticks(rx)
    ax.set_xticklabels(["eq1", "uneq2", "sub0.5", "obl25", "holes", "sfold"], fontsize=8.5)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Multiplicity Collision Ratio")
    ax.set_title("C. B1 Correspondence Collision Ratios (Synthetic Controls)", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel D: Synthetic B1 forward-backward 3D error (median um)
    ax = axes[1, 1]
    nn_fb = [(b1_synth[r]["discrete_nearest"]["fb_error_median_um"] or 0.0) for r in regs]
    lm_fb = [(b1_synth[r]["local_metric"]["fb_error_median_um"] or 0.0) for r in regs]
    tr_fb = [(b1_synth[r]["continuous_triangle"]["fb_error_median_um"] or 0.0) for r in regs]
    ax.bar(rx - 0.25, nn_fb, 0.25, label="Discrete nearest", color="#c53030")
    ax.bar(rx, lm_fb, 0.25, label="Local metric", color="#2b6cb0")
    ax.bar(rx + 0.25, tr_fb, 0.25, label="Continuous tri", color="#2f855a")
    ax.set_xticks(rx)
    ax.set_xticklabels(["eq1", "uneq2", "sub0.5", "obl25", "holes", "sfold"], fontsize=8.5)
    ax.set_ylabel("Median 3D F->B->A Error (um)")
    ax.set_title("D. B1 Physical Forward-Backward Error (Synthetic Controls)", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Round 10.1 Track 1 — Isolated B1 Controls & B2 2×2 Tournament (0.00 CU · Coordinate-Free)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    v2_data = json.loads(V2_AUDIT_JSON.read_text(encoding="utf-8"))
    v2_by_id = {r["component_id"]: r for r in v2_data["rows"]}

    print("[r10.1-t1] Running 96-pair synthetic B2 ground-truth benchmark (seed=42)...", flush=True)
    b2_synth = run_b2_synthetic_ground_truth_benchmark(pitch_um=8.640, seed=42)
    print("[r10.1-t1] Running 6-regime synthetic B1 mechanism controls...", flush=True)
    b1_synth = run_b1_synthetic_controls(pitch_um=8.640)

    ledger_rows: list[dict[str, Any]] = []
    band_summaries: dict[str, Any] = {}
    ref0_mismatches: list[str] = []
    b1_real_agg: dict[str, list[dict[str, Any]]] = {"PHerc0800_B04": [], "PHerc0813_B02": []}
    p1115_checks: list[dict[str, Any]] = []
    symmetry_stats: dict[str, dict[str, Any]] = {}

    for spec in pilot_mod.BAND_SPECS:
        band_id = str(spec["band_id"])
        voxel_um = float(spec["voxel_um"])
        archive_npz = REPLAY_DIR / str(spec["archive_npz"])
        exact_dir = REPLAY_DIR / str(spec["exact_shards"])
        print(f"[r10.1-t1] === {band_id} (CT + obs only, zero predictions in B2) ===", flush=True)
        vp = _load_ct_and_obs_only(exact_dir)
        ct_vol, obs_vol = vp["ct_vol"], vp["obs_vol"]
        _, tissue_tau = pilot_mod._estimate_band_air_reference(exact_dir, len(vp["valid_origins"]))

        wrap_cache: dict[int, dict[str, np.ndarray]] = {}
        with np.load(archive_npz, allow_pickle=False) as arc:
            wids = sorted({int(k[1:3]) for k in arc.files if k.endswith("_pts_zyx")})
            for wid in wids:
                pfx = f"w{wid:02d}_"
                wrap_cache[wid] = {
                    "pts": arc[pfx + "pts_zyx"],
                    "nrm": arc[pfx + "nrm_2tan_zyx"],
                    "dmid": arc[pfx + "delta_mid_vx"],
                    "obs2": np.asarray(arc[pfx + "obs_mid_2d"], dtype=np.uint8) > 0,
                    "ct2": np.asarray(arc[pfx + "ct_mid_2d"], dtype=np.float32),
                    "pr2": np.asarray(arc[pfx + "p_champ_2d"], dtype=np.float32),
                }

        selected_props = _select_frozen_36_props(wrap_cache, band_id, voxel_um, tissue_tau)
        assert len(selected_props) == 36
        for prop in selected_props:
            assert prop["component_id"] in v2_by_id, f"Component mismatch: {prop['component_id']}"

        wrap_mid4_trees: dict[int, tuple[cKDTree, np.ndarray, np.ndarray]] = {}
        for wid, wc in wrap_cache.items():
            pts4 = wc["pts"][::4, ::4].astype(np.float64)
            nrm4 = wc["nrm"][::4, ::4].astype(np.float64)
            dmid4 = wc["dmid"][::4, ::4].astype(np.float64)
            obs4 = wc["obs2"][::4, ::4] & np.all(np.isfinite(pts4), axis=-1)
            nrm4_u, ok4 = pilot_mod._normalize_normals_f64(nrm4, obs4, dmid4)
            us4, vs4 = np.where(ok4)
            if us4.size > 0:
                wrap_mid4_trees[wid] = (cKDTree(pts4[us4, vs4] + dmid4[us4, vs4, None] * nrm4_u[us4, vs4]), us4 * 4, vs4 * 4)

        sym_abs_diffs: list[float] = []
        sym_obs_lost = 0
        sym_tot_nrm_ok = 0

        for ci, prop in enumerate(selected_props):
            comp_id = str(prop["component_id"])
            wid = int(prop["wrap_id"])
            wc = wrap_cache[wid]
            h_w, w_w = wc["obs2"].shape
            cu, cv = prop["center_uv"]
            bu0, bu1, bv0, bv1 = prop["bbox_uv"]
            sub_m = prop["cc_mask_bbox"]
            halo_min = 80
            req_h = max(160, min(512, (bu1 - bu0) + 2 * halo_min))
            req_w = max(160, min(512, (bv1 - bv0) + 2 * halo_min))
            bc_u, bc_v = (bu0 + bu1) // 2, (bv0 + bv1) // 2
            u0 = max(0, min(h_w - req_h, bc_u - req_h // 2)) if h_w >= req_h else 0
            u1 = min(h_w, u0 + req_h)
            v0 = max(0, min(w_w - req_w, bc_v - req_w // 2)) if w_w >= req_w else 0
            v1 = min(w_w, v0 + req_w)
            comp_mask = np.zeros((u1 - u0, v1 - v0), dtype=bool)
            iu0, iu1 = max(bu0, u0), min(bu1, u1)
            iv0, iv1 = max(bv0, v0), min(bv1, v1)
            if iu0 < iu1 and iv0 < iv1:
                comp_mask[iu0 - u0 : iu1 - u0, iv0 - v0 : iv1 - v0] = sub_m[iu0 - bu0 : iu1 - bu0, iv0 - bv0 : iv1 - bv0]

            pts_patch = wc["pts"][u0:u1, v0:v1].astype(np.float64)
            obs_patch = wc["obs2"][u0:u1, v0:v1] & np.all(np.isfinite(pts_patch), axis=-1)
            patch_lo_glob = np.floor(np.min(pts_patch[obs_patch], axis=0) - 28.0).astype(np.int64).astype(np.float64)
            patch_hi_glob = np.ceil(np.max(pts_patch[obs_patch], axis=0) + 28.0).astype(np.int64).astype(np.float64)

            surf_a_fresh = _extract_midplane_surface(
                wid=wid, pts_full=wc["pts"], nrm_full=wc["nrm"], dmid_full=wc["dmid"], obs_full=wc["obs2"], ct2_full=wc["ct2"],
                u0=u0, u1=u1, v0=v0, v1=v1, origin_local=patch_lo_glob, ct_vol=ct_vol, obs_vol=obs_vol,
                voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
            )

            center_3d_glob = wc["pts"][cu, cv].astype(np.float64) + float(wc["dmid"][cu, cv]) * wc["nrm"][cu, cv].astype(np.float64)
            search_vx = 350.0 / voxel_um
            wide_h, wide_w = u1 - u0 + 128, v1 - v0 + 128
            local_surfs_cached: list[op10a.TrackSurface] = [surf_a_fresh]
            nbr_cached_map: dict[str, op10a.TrackSurface] = {}
            nbr_fresh_map: dict[str, op10a.TrackSurface] = {}
            art_border_masks: dict[str, np.ndarray] = {}

            for nb_w, (tree4, us4, vs4) in wrap_mid4_trees.items():
                if nb_w == wid:
                    continue
                d_near, idx_near = tree4.query(center_3d_glob, k=1, distance_upper_bound=search_vx + 20.0)
                if not np.isfinite(d_near) or idx_near >= us4.size:
                    continue
                nb_wc = wrap_cache[nb_w]
                nh, nw = nb_wc["obs2"].shape
                nu_c, nv_c = int(us4[idx_near]), int(vs4[idx_near])
                nu0 = max(0, min(nh - min(nh, wide_h), nu_c - wide_h // 2))
                nu1 = min(nh, nu0 + min(nh, wide_h))
                nv0 = max(0, min(nw - min(nw, wide_w), nv_c - wide_w // 2))
                nv1 = min(nw, nv0 + min(nw, wide_w))
                if (nu1 - nu0) < 16 or (nv1 - nv0) < 16:
                    continue
                s_c = _extract_midplane_surface(
                    wid=nb_w, pts_full=nb_wc["pts"], nrm_full=nb_wc["nrm"], dmid_full=nb_wc["dmid"], obs_full=nb_wc["obs2"], ct2_full=nb_wc["ct2"],
                    u0=nu0, u1=nu1, v0=nv0, v1=nv1, origin_local=patch_lo_glob, ct_vol=ct_vol, obs_vol=obs_vol,
                    voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=False,
                )
                s_f = _extract_midplane_surface(
                    wid=nb_w, pts_full=nb_wc["pts"], nrm_full=nb_wc["nrm"], dmid_full=nb_wc["dmid"], obs_full=nb_wc["obs2"], ct2_full=nb_wc["ct2"],
                    u0=nu0, u1=nu1, v0=nv0, v1=nv1, origin_local=patch_lo_glob, ct_vol=ct_vol, obs_vol=obs_vol,
                    voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
                )
                # Track support symmetry between cached ct2 vs fresh trilinear CT+obs
                mc_ok = s_c.valid_surface_2d & np.isfinite(s_c.ct_stack[:, :, 0])
                mf_ok = s_f.valid_surface_2d & np.isfinite(s_f.ct_stack[:, :, 0])
                sym_tot_nrm_ok += int(np.sum(mc_ok))
                sym_obs_lost += int(np.sum(mc_ok & (~mf_ok)))
                both_ok = mc_ok & mf_ok
                if np.any(both_ok):
                    sym_abs_diffs.append(float(np.median(np.abs(s_c.ct_stack[:, :, 0][both_ok] - s_f.ct_stack[:, :, 0][both_ok]))))

                bm = np.zeros(s_c.shape_uv, dtype=bool)
                if nu0 > 0:
                    bm[:2, :] = True
                if nu1 < nh:
                    bm[-2:, :] = True
                if nv0 > 0:
                    bm[:, :2] = True
                if nv1 < nw:
                    bm[:, -2:] = True
                local_surfs_cached.append(s_c)
                nbr_cached_map[s_c.track_id] = s_c
                nbr_fresh_map[s_f.track_id] = s_f
                art_border_masks[s_c.track_id] = bm

            # P 1115 centroid pre-screen vs full-component bbox/vertex check on 6 components/band
            if ci < 6:
                cen_found = set(nbr_cached_map.keys())
                comp_nrm_u, comp_ok = pilot_mod._normalize_normals_f64(
                    wc["nrm"][u0:u1, v0:v1], comp_mask & obs_patch, wc["dmid"][u0:u1, v0:v1]
                )
                comp_us, comp_vs = np.where(comp_ok)
                comp_pts = (wc["pts"][u0:u1, v0:v1][comp_us, comp_vs].astype(np.float64)
                            + wc["dmid"][u0:u1, v0:v1][comp_us, comp_vs, None].astype(np.float64)
                            * comp_nrm_u[comp_us, comp_vs])
                # Subsample up to 400 evenly spaced points across full component footprint
                if comp_pts.shape[0] > 400:
                    sel_i = np.linspace(0, comp_pts.shape[0] - 1, 400, dtype=int)
                    comp_pts = comp_pts[sel_i]
                full_found = set()
                for nb_w, (tree4, us4, vs4) in wrap_mid4_trees.items():
                    if nb_w == wid:
                        continue
                    ds_f, id_f = tree4.query(comp_pts, k=1, distance_upper_bound=search_vx + 20.0)
                    if np.any(np.isfinite(ds_f) & (id_f < us4.size)):
                        full_found.add(f"trk_{nb_w:03d}")
                missed_tracks = sorted(full_found - cen_found)
                p1115_checks.append({
                    "component_id": comp_id,
                    "band_id": band_id,
                    "n_centroid_screen_tracks": len(cen_found),
                    "n_full_footprint_tracks": len(full_found),
                    "n_missed_by_centroid_screen": len(missed_tracks),
                    "missed_track_ids": missed_tracks,
                })

            is_edge_wrap = wid == 0 or wid == (len(wrap_cache) - 1) or len(local_surfs_cached) < 3
            ct_box = pilot_mod._sample_local_ct_box(ct_vol, patch_lo_glob, patch_hi_glob) if is_edge_wrap else None
            b1_res = b1_physical_bidirectional_3d_culled(
                surf_a_fresh, local_surfs_cached, comp_mask, ct_volume_zyx=ct_box,
                max_search_um=350.0, max_tangential_um=120.0, cand_artificial_border_masks=art_border_masks,
            )

            v2_row = v2_by_id[comp_id]
            ct_a2 = surf_a_fresh.ct_stack[:, :, 0]
            ma2 = surf_a_fresh.valid_surface_2d & np.isfinite(ct_a2)
            dog_a2, m_dog_a2 = compute_mask_normalized_dog_2d(ct_a2, ma2, voxel_um)

            for side in ("plus_side", "minus_side"):
                v2_side = v2_row["sides"][side]
                nb_tid = b1_res["neighbor_track_ids"].get(side)
                if nb_tid is None or nb_tid not in nbr_cached_map:
                    if v2_side["neighbor_track_id"] is not None:
                        ref0_mismatches.append(f"{comp_id}:{side}:neighbor_mismatch:{nb_tid}!={v2_side['neighbor_track_id']}")
                    ledger_rows.append({
                        "component_id": comp_id,
                        "band_id": band_id,
                        "track_id": f"trk_{wid:03d}",
                        "side": side,
                        "neighbor_track_id": None,
                        "unordered_track_pair": None,
                        "indexed": False,
                        "unindexed_reason": b1_res["neighbor_side_reasons"].get(side),
                        "ref0_status": "no_indexed_neighbor",
                        "ref0_applied_shift_px": None,
                        "ref0_matches_v2": bool(v2_side["registration_stratum"] == "no_indexed_neighbor"),
                        "ref1_status": "no_indexed_neighbor",
                        "ref1_applied_shift_px": None,
                        "ref2_status": "no_indexed_neighbor",
                        "ref2_applied_shift_px": None,
                        "ref2_proj_diagnostics": None,
                        "arms": None,
                        "native_cycle_raw": None,
                        "native_cycle_dog": None,
                    })
                    continue

                s_c = nbr_cached_map[nb_tid]
                s_f = nbr_fresh_map[nb_tid]
                bm = art_border_masks[nb_tid]
                pair_key = "|".join(sorted((f"trk_{wid:03d}", nb_tid)))

                # Ref_0: exact archived v2 replay (nearest fallback allowed + cached neighbor CT)
                p0 = project_neighbor_to_target_physical_grid(
                    surf_a_fresh, s_c, max_search_um=350.0, max_tangential_um=120.0,
                    b_artificial_border_mask=bm, allow_nearest_fallback_in_fit=True,
                )
                r0 = op10a.b2_ct_bidirectional_true_inverse(
                    np.nan_to_num(ct_a2, nan=0.0), ma2,
                    np.nan_to_num(p0["ct_b_on_a"], nan=0.0), p0["proj_valid_mask"] & np.isfinite(p0["ct_b_on_a"]),
                    pitch_um=voxel_um, search_radius_um=250.0,
                )
                r0_ok = (r0["status"] == v2_side["b2_status"]) and _shifts_close(r0["applied_shift_uv_px"], v2_side.get("applied_shift_uv_px"))
                if not r0_ok:
                    ref0_mismatches.append(f"{comp_id}:{side}:status={r0['status']} vs v2={v2_side['b2_status']}")

                # Ref_1: metric projection validity fix ONLY (cached neighbor CT)
                p1 = project_neighbor_to_target_physical_grid(
                    surf_a_fresh, s_c, max_search_um=350.0, max_tangential_um=120.0,
                    b_artificial_border_mask=bm, allow_nearest_fallback_in_fit=False,
                )
                r1 = op10a.b2_ct_bidirectional_true_inverse(
                    np.nan_to_num(ct_a2, nan=0.0), ma2,
                    np.nan_to_num(p1["ct_b_on_a"], nan=0.0), p1["proj_valid_mask"] & np.isfinite(p1["ct_b_on_a"]),
                    pitch_um=voxel_um, search_radius_um=250.0,
                )

                # Ref_2: frozen symmetric fresh trilinear CT+obs metric grid
                p2 = project_neighbor_to_target_physical_grid(
                    surf_a_fresh, s_f, max_search_um=350.0, max_tangential_um=120.0,
                    b_artificial_border_mask=bm, allow_nearest_fallback_in_fit=False,
                )
                ct_b2 = p2["ct_b_on_a"]
                mb2 = p2["proj_valid_mask"] & np.isfinite(ct_b2)
                raw_both = evaluate_b2_score_surface_both_peak_rules(ct_a2, ma2, ct_b2, mb2, voxel_um, precomputed_prefix="Raw_CT")
                dog_b2, m_dog_b2 = compute_mask_normalized_dog_2d(ct_b2, mb2, voxel_um)
                dog_both = evaluate_b2_score_surface_both_peak_rules(dog_a2, m_dog_a2, dog_b2, m_dog_b2, voxel_um, precomputed_prefix="MaskNorm_DoG")

                # Independent native B -> A projection + reverse shift for true 3D physical cycle!
                p2_ba = project_neighbor_to_target_physical_grid(
                    s_f, surf_a_fresh, max_search_um=350.0, max_tangential_um=120.0,
                    allow_nearest_fallback_in_fit=False,
                )
                ct_b_nat = s_f.ct_stack[:, :, 0]
                mb_nat = s_f.valid_surface_2d & np.isfinite(ct_b_nat)
                ct_a_on_b = p2_ba["ct_b_on_a"]
                ma_on_b = p2_ba["proj_valid_mask"] & np.isfinite(ct_a_on_b)
                raw_ba = evaluate_b2_score_surface_both_peak_rules(ct_b_nat, mb_nat, ct_a_on_b, ma_on_b, voxel_um, precomputed_prefix="Raw_CT")
                dog_bn, m_dog_bn = compute_mask_normalized_dog_2d(ct_b_nat, mb_nat, voxel_um)
                dog_anb, m_dog_anb = compute_mask_normalized_dog_2d(ct_a_on_b, ma_on_b, voxel_um)
                dog_ba = evaluate_b2_score_surface_both_peak_rules(dog_bn, m_dog_bn, dog_anb, m_dog_anb, voxel_um, precomputed_prefix="MaskNorm_DoG")

                cyc_raw = evaluate_native_bidirectional_3d_cycle(
                    surf_a_fresh, s_f, p2, p2_ba,
                    raw_both["distinct_outside_lobe"]["fitted_shift_uv_px"],
                    raw_ba["distinct_outside_lobe"]["fitted_shift_uv_px"],
                    use_dog=False,
                )
                cyc_dog = evaluate_native_bidirectional_3d_cycle(
                    surf_a_fresh, s_f, p2, p2_ba,
                    dog_both["distinct_outside_lobe"]["fitted_shift_uv_px"],
                    dog_ba["distinct_outside_lobe"]["fitted_shift_uv_px"],
                    use_dog=True,
                )

                # B1 3-mechanism comparison on this real-CT side
                b1_cmp = compare_b1_correspondence_mechanisms(surf_a_fresh, s_f, comp_mask, max_search_um=350.0, max_tangential_um=120.0)
                b1_real_agg[band_id].append({
                    "component_id": comp_id,
                    "side": side,
                    "nn_coll": b1_cmp["discrete_nearest"]["multiplicity"]["collision_ratio"],
                    "nn_fb_med_um": b1_cmp["discrete_nearest"]["fb_error_median_um"],
                    "nn_cov": b1_cmp["discrete_nearest"]["coverage"],
                    "lm_coll": b1_cmp["local_metric"]["multiplicity"]["collision_ratio"],
                    "lm_fb_med_um": b1_cmp["local_metric"]["fb_error_median_um"],
                    "lm_cov": b1_cmp["local_metric"]["coverage"],
                    "lm_ar_med": b1_cmp["local_metric"]["area_ratio_target_over_source"]["median"],
                    "tr_coll": b1_cmp["continuous_triangle"]["multiplicity"]["collision_ratio"],
                    "tr_fb_med_um": b1_cmp["continuous_triangle"]["fb_error_median_um"],
                    "tr_cov": b1_cmp["continuous_triangle"]["coverage"],
                    "tr_ar_med": b1_cmp["continuous_triangle"]["area_ratio_target_over_source"]["median"],
                })

                ledger_rows.append({
                    "component_id": comp_id,
                    "band_id": band_id,
                    "track_id": f"trk_{wid:03d}",
                    "side": side,
                    "neighbor_track_id": nb_tid,
                    "unordered_track_pair": pair_key,
                    "indexed": True,
                    "unindexed_reason": None,
                    "ref0_status": r0["status"],
                    "ref0_applied_shift_px": r0["applied_shift_uv_px"],
                    "ref0_matches_v2": bool(r0_ok),
                    "ref1_status": r1["status"],
                    "ref1_applied_shift_px": r1["applied_shift_uv_px"],
                    "ref2_status": raw_both["legacy_3px"]["status"],
                    "ref2_applied_shift_px": raw_both["legacy_3px"]["applied_shift_uv_px"],
                    "ref2_proj_diagnostics": p2["diagnostics"],
                    "ref2_raw_surface_stats": raw_both["score_surface_stats"],
                    "ref2_dog_surface_stats": dog_both["score_surface_stats"],
                    "arms": {
                        "Raw_CT+Legacy_3px": raw_both["legacy_3px"],
                        "Raw_CT+Distinct_Outside_Lobe": raw_both["distinct_outside_lobe"],
                        "MaskNorm_DoG+Legacy_3px": dog_both["legacy_3px"],
                        "MaskNorm_DoG+Distinct_Outside_Lobe": dog_both["distinct_outside_lobe"],
                    },
                    "native_cycle_raw": cyc_raw,
                    "native_cycle_dog": cyc_dog,
                })

            if (ci + 1) % 9 == 0 or (ci + 1) == len(selected_props):
                print(f"[r10.1-t1] {band_id} progress: {ci+1}/36 ({time.perf_counter()-t_start:.1f}s)", flush=True)

        symmetry_stats[band_id] = {
            "n_cached_valid_px_sum": sym_tot_nrm_ok,
            "n_lost_by_fresh_obs_thr": sym_obs_lost,
            "frac_lost_by_fresh_obs_thr": round(sym_obs_lost / max(1, sym_tot_nrm_ok), 6),
            "median_patch_ct_abs_diff": round(float(np.median(sym_abs_diffs)), 4) if sym_abs_diffs else None,
        }
        del vp, ct_vol, obs_vol, wrap_cache, wrap_mid4_trees
        gc.collect()

    assert len(ledger_rows) == 144, f"Expected 144 side slots, got {len(ledger_rows)}"
    ref0_match_count = sum(1 for r in ledger_rows if r["ref0_matches_v2"])

    # Summarize per-band transitions, arms, paired event counts, and B1 real-CT mechanisms
    for spec in pilot_mod.BAND_SPECS:
        bid = str(spec["band_id"])
        b_rows = [r for r in ledger_rows if r["band_id"] == bid]
        idx_rows = [r for r in b_rows if r["indexed"]]
        ref_trans = {
            "ref0_identifiable": sum(1 for r in idx_rows if r["ref0_applied_shift_px"] is not None),
            "ref1_identifiable": sum(1 for r in idx_rows if r["ref1_applied_shift_px"] is not None),
            "ref2_identifiable": sum(1 for r in idx_rows if r["ref2_applied_shift_px"] is not None),
            "ref0_to_ref1_lost": sum(1 for r in idx_rows if r["ref0_applied_shift_px"] is not None and r["ref1_applied_shift_px"] is None),
            "ref0_to_ref1_gained": sum(1 for r in idx_rows if r["ref0_applied_shift_px"] is None and r["ref1_applied_shift_px"] is not None),
            "ref1_to_ref2_lost": sum(1 for r in idx_rows if r["ref1_applied_shift_px"] is not None and r["ref2_applied_shift_px"] is None),
            "ref1_to_ref2_gained": sum(1 for r in idx_rows if r["ref1_applied_shift_px"] is None and r["ref2_applied_shift_px"] is not None),
            "total_nearest_only_diag_hits": sum(int(r["ref2_proj_diagnostics"]["n_nearest_only_diagnostic"]) for r in idx_rows),
            "total_clip_1p5_hits": sum(int(r["ref2_proj_diagnostics"]["n_clip_1p5_hits"]) for r in idx_rows),
            "total_high_cond_rejected": sum(int(r["ref2_proj_diagnostics"]["n_high_metric_cond"]) for r in idx_rows),
            "total_missing_deriv_rejected": sum(int(r["ref2_proj_diagnostics"]["n_missing_deriv_stencil"]) for r in idx_rows),
            "sides_with_nearest_only_diag": sum(1 for r in idx_rows if int(r["ref2_proj_diagnostics"]["n_nearest_only_diagnostic"]) > 0),
        }
        arm_sum: dict[str, Any] = {}
        for arm in B2_ARMS:
            a_list = [r["arms"][arm] for r in idx_rows]
            passed = [r for r in idx_rows if r["arms"][arm]["identifiable"]]
            reason_c = Counter(tok for a in a_list if not a["identifiable"] for tok in a["reasons"])
            margins = [a["peak_margin"] for a in a_list if a["peak_margin"] is not None]
            cycs = [a["cycle_error_um"] for a in a_list if a["cycle_error_um"] is not None]
            arm_sum[arm] = {
                "n_identifiable": len(passed),
                "pass_rate_indexed": round(len(passed) / max(1, len(idx_rows)), 4),
                "rejection_rate_indexed": round(1.0 - len(passed) / max(1, len(idx_rows)), 4),
                "passes_le50pct_rejection_stopcheck": bool((1.0 - len(passed) / max(1, len(idx_rows))) <= 0.50),
                "distinct_targets_passing": len({r["component_id"] for r in passed}),
                "distinct_unordered_track_pairs_passing": len({r["unordered_track_pair"] for r in passed}),
                "median_peak_margin": round(float(np.median(margins)), 4) if margins else None,
                "median_cycle_err_um": round(float(np.median(cycs)), 4) if cycs else None,
                "failure_reason_counts": dict(reason_c),
            }

        def _med(vals: list[Any]) -> float | None:
            xs = [float(v) for v in vals if v is not None]
            return round(float(np.median(xs)), 4) if xs else None

        b1_l = b1_real_agg[bid]
        b1_real_sum = {
            "n_indexed_sides": len(b1_l),
            "discrete_nearest": {
                "median_collision_ratio": _med([x["nn_coll"] for x in b1_l]),
                "median_fb_err_um": _med([x["nn_fb_med_um"] for x in b1_l]),
                "median_coverage": _med([x["nn_cov"] for x in b1_l]),
            },
            "local_metric": {
                "median_collision_ratio": _med([x["lm_coll"] for x in b1_l]),
                "median_fb_err_um": _med([x["lm_fb_med_um"] for x in b1_l]),
                "median_coverage": _med([x["lm_cov"] for x in b1_l]),
                "median_area_ratio": _med([x["lm_ar_med"] for x in b1_l]),
            },
            "continuous_triangle": {
                "median_collision_ratio": _med([x["tr_coll"] for x in b1_l]),
                "median_fb_err_um": _med([x["tr_fb_med_um"] for x in b1_l]),
                "median_coverage": _med([x["tr_cov"] for x in b1_l]),
                "median_area_ratio": _med([x["tr_ar_med"] for x in b1_l]),
            },
        }
        # Disjoint withheld-moat summary
        raw_wh = [r["native_cycle_raw"]["withheld_zncc_disjoint"] for r in idx_rows if r["native_cycle_raw"]["withheld_zncc_disjoint"] is not None]
        dog_wh = [r["native_cycle_dog"]["withheld_zncc_disjoint"] for r in idx_rows if r["native_cycle_dog"]["withheld_zncc_disjoint"] is not None]
        raw_3d = [r["native_cycle_raw"]["native_cycle_3d_err_median_um"] for r in idx_rows if r["native_cycle_raw"]["native_cycle_3d_err_median_um"] is not None]
        dog_3d = [r["native_cycle_dog"]["native_cycle_3d_err_median_um"] for r in idx_rows if r["native_cycle_dog"]["native_cycle_3d_err_median_um"] is not None]
        band_summaries[bid] = {
            "n_components": 36,
            "n_side_slots": 72,
            "n_indexed_sides": len(idx_rows),
            "n_unindexed_sides": 72 - len(idx_rows),
            "support_symmetry": symmetry_stats[bid],
            "reference_transitions": ref_trans,
            "arms": arm_sum,
            "native_cycle_raw_median_3d_err_um": round(float(np.median(raw_3d)), 4) if raw_3d else None,
            "native_cycle_dog_median_3d_err_um": round(float(np.median(dog_3d)), 4) if dog_3d else None,
            "withheld_moat_raw_n": len(raw_wh),
            "withheld_moat_raw_median_zncc": round(float(np.median(raw_wh)), 4) if raw_wh else None,
            "withheld_moat_dog_n": len(dog_wh),
            "withheld_moat_dog_median_zncc": round(float(np.median(dog_wh)), 4) if dog_wh else None,
            "b1_real_ct_mechanisms": b1_real_sum,
        }

    # Write 144-slot side ledger FIRST (JSON + CSV)
    ledger_json = {
        "schema_version": "round10_1_b1_b2_side_ledger_v1",
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "frozen_constants": FROZEN_ROUND10_1_CONSTANTS,
        "ref0_exact_match_count": ref0_match_count,
        "ref0_mismatches": ref0_mismatches,
        "rows": ledger_rows,
    }
    p_led_json = OUT_DIR / "round10_1_side_ledger_144.json"
    p_led_json.write_text(json.dumps(ledger_json, indent=2), encoding="utf-8")

    p_led_csv = OUT_DIR / "round10_1_side_ledger_144.csv"
    csv_fields = [
        "component_id", "band_id", "track_id", "side", "neighbor_track_id", "unordered_track_pair", "indexed",
        "ref0_status", "ref0_matches_v2", "ref1_status", "ref2_status",
        "ref2_n_nearest_only_diag", "ref2_n_clip_1p5", "ref2_n_high_cond",
        "arm_raw_leg_id", "arm_raw_lobe_id", "arm_dog_leg_id", "arm_dog_lobe_id",
        "arm_raw_leg_margin", "arm_raw_lobe_margin", "arm_dog_leg_margin", "arm_dog_lobe_margin",
        "native_cyc_raw_3d_um", "native_cyc_dog_3d_um", "withheld_raw_zncc", "withheld_dog_zncc",
    ]
    with p_led_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in ledger_rows:
            d = r["ref2_proj_diagnostics"] or {}
            arms = r["arms"] or {}
            w.writerow({
                "component_id": r["component_id"], "band_id": r["band_id"], "track_id": r["track_id"],
                "side": r["side"], "neighbor_track_id": r["neighbor_track_id"] or "",
                "unordered_track_pair": r["unordered_track_pair"] or "", "indexed": r["indexed"],
                "ref0_status": r["ref0_status"], "ref0_matches_v2": r["ref0_matches_v2"],
                "ref1_status": r["ref1_status"], "ref2_status": r["ref2_status"],
                "ref2_n_nearest_only_diag": d.get("n_nearest_only_diagnostic", ""),
                "ref2_n_clip_1p5": d.get("n_clip_1p5_hits", ""),
                "ref2_n_high_cond": d.get("n_high_metric_cond", ""),
                "arm_raw_leg_id": "" if not arms else arms["Raw_CT+Legacy_3px"]["identifiable"],
                "arm_raw_lobe_id": "" if not arms else arms["Raw_CT+Distinct_Outside_Lobe"]["identifiable"],
                "arm_dog_leg_id": "" if not arms else arms["MaskNorm_DoG+Legacy_3px"]["identifiable"],
                "arm_dog_lobe_id": "" if not arms else arms["MaskNorm_DoG+Distinct_Outside_Lobe"]["identifiable"],
                "arm_raw_leg_margin": "" if not arms else arms["Raw_CT+Legacy_3px"]["peak_margin"],
                "arm_raw_lobe_margin": "" if not arms else arms["Raw_CT+Distinct_Outside_Lobe"]["peak_margin"],
                "arm_dog_leg_margin": "" if not arms else arms["MaskNorm_DoG+Legacy_3px"]["peak_margin"],
                "arm_dog_lobe_margin": "" if not arms else arms["MaskNorm_DoG+Distinct_Outside_Lobe"]["peak_margin"],
                "native_cyc_raw_3d_um": "" if not r["native_cycle_raw"] else r["native_cycle_raw"]["native_cycle_3d_err_median_um"],
                "native_cyc_dog_3d_um": "" if not r["native_cycle_dog"] else r["native_cycle_dog"]["native_cycle_3d_err_median_um"],
                "withheld_raw_zncc": "" if not r["native_cycle_raw"] else r["native_cycle_raw"]["withheld_zncc_disjoint"],
                "withheld_dog_zncc": "" if not r["native_cycle_dog"] else r["native_cycle_dog"]["withheld_zncc_disjoint"],
            })

    wall_s = round(time.perf_counter() - t_start, 3)
    summary_payload = {
        "schema_version": "round10_1_b1_b2_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "wall_s": wall_s,
        "peak_rss_mb": pilot_mod._get_process_peak_rss_mb(),
        "wave10_locked_code_digest": pilot_mod.w10.compute_runner_code_digest(),
        "project_head": _git_head(REPO_ROOT),
        "villa_head": _git_head(REPO_ROOT / "external/villa"),
        "rust_status": vesuvius_fast_status(),
        "b3_b4_c_d_a3_a4_included": False,
        "frozen_constants": FROZEN_ROUND10_1_CONSTANTS,
        "ref0_exact_match_144": f"{ref0_match_count}/144",
        "ref0_mismatches": ref0_mismatches,
        "b2_synthetic_96_pair_benchmark": b2_synth,
        "b1_synthetic_6_regime_controls": b1_synth,
        "p1115_centroid_prescreen_checks": p1115_checks,
        "bands": band_summaries,
    }

    p_sum = OUT_DIR / "round10_1_b1_b2_summary.json"
    p_sum.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    p_png = OUT_DIR / "round10_1_b1_b2_diagnostics.png"
    _render_diagnostics_png(p_png, b2_synth, band_summaries, b1_synth)

    md_lines = [
        "# Round 10.1 Track 1 — Isolated `B1` Controls & `B2` `2 × 2` Tournament",
        "",
        f"- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU:** `0.00 CU` · **Wall:** `{wall_s:.1f} s` · **Peak RSS:** `{summary_payload['peak_rss_mb']} MiB`",
        f"- **Isolation:** Zero `B3`, `B4`, `C`, `D`, `A3`, or `A4` couplings. Frozen `v2` snapshot untouched.",
        f"- **`Ref_0` Replay Parity vs Frozen `v2`:** `{ref0_match_count}/144` exact matches (`{len(ref0_mismatches)}` mismatches).",
        "",
        "## 1. Synthetic `96`-Pair `B2` Ground-Truth Benchmark (`seed=42`)",
        "",
        "| Arm | Correct Pos | Accepted-Wrong | Null FA | Periodic FA | Hard-Neg FA | Edge-Trunc FA | Med Err (µm) | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm in B2_ARMS:
        st = b2_synth["arms"][arm]
        md_lines.append(
            f"| `{arm}` | {st['n_correct_accepts']}/{st['n_pos']} ({100*st['correct_accept_rate_pos']:.1f}%) | "
            f"{st['n_accepted_but_wrong']} ({100*st['accepted_but_wrong_rate']:.1f}%) | {st['n_false_accepts_null']}/{st['n_null']} | "
            f"{st['n_false_accepts_periodic']} | {st['n_false_accepts_hard_neg']} | {st['n_false_accepts_edge_trunc']} | "
            f"{st['median_error_um']} | {'PASS' if st['promotion_gate_pass'] else 'HOLD'} |"
        )
    md_lines.extend(["", "## 2. Real-CT Reference Transition Table (`Ref_0 -> Ref_1 -> Ref_2`)", ""])
    md_lines.append("| Band | Indexed | Ref_0 Pass | Ref_1 Pass | Ref_2 Pass | 0→1 Lost | 1→2 Lost | NN-Diag Hits | `±1.5` Clip | Fresh Obs Lost % |")
    md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for bid, bs in band_summaries.items():
        rt = bs["reference_transitions"]
        md_lines.append(
            f"| `{bid}` | {bs['n_indexed_sides']}/72 | {rt['ref0_identifiable']} | {rt['ref1_identifiable']} | {rt['ref2_identifiable']} | "
            f"{rt['ref0_to_ref1_lost']} | {rt['ref1_to_ref2_lost']} | {rt['total_nearest_only_diag_hits']} | "
            f"{rt['total_clip_1p5_hits']} | {100*bs['support_symmetry']['frac_lost_by_fresh_obs_thr']:.3f}% |"
        )
    md_lines.extend(["", "## 3. Frozen `Ref_2` Real-CT `2 × 2` Tournament & Native 3D Cycle", ""])
    for bid, bs in band_summaries.items():
        md_lines.append(f"### `{bid}` (`{bs['n_indexed_sides']}` indexed sides, `{bs['n_unindexed_sides']}` unindexed)")
        md_lines.append("| Arm | Passing Sides | Rejection % | Targets | Unordered Pairs | Med Margin | Med Cycle (µm) |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for arm in B2_ARMS:
            a = bs["arms"][arm]
            md_lines.append(
                f"| `{arm}` | {a['n_identifiable']}/{bs['n_indexed_sides']} | {100*a['rejection_rate_indexed']:.1f}% | "
                f"{a['distinct_targets_passing']} | {a['distinct_unordered_track_pairs_passing']} | "
                f"{a['median_peak_margin']} | {a['median_cycle_err_um']} |"
            )
        md_lines.append(
            f"- Native `A→B→A` 3D Cycle median error: Raw=`{bs['native_cycle_raw_median_3d_err_um']} µm`, DoG=`{bs['native_cycle_dog_median_3d_err_um']} µm`. "
            f"Disjoint withheld-moat ZNCC: Raw=`{bs['withheld_moat_raw_median_zncc']}` (`n={bs['withheld_moat_raw_n']}`), DoG=`{bs['withheld_moat_dog_median_zncc']}` (`n={bs['withheld_moat_dog_n']}`)."
        )
        b1s = bs["b1_real_ct_mechanisms"]
        md_lines.append(
            f"- Real-CT `B1` medians (`n={b1s['n_indexed_sides']}`): Nearest coll=`{b1s['discrete_nearest']['median_collision_ratio']}` / FB=`{b1s['discrete_nearest']['median_fb_err_um']} µm`; "
            f"Local metric coll=`{b1s['local_metric']['median_collision_ratio']}` / FB=`{b1s['local_metric']['median_fb_err_um']} µm` / AR=`{b1s['local_metric']['median_area_ratio']}`; "
            f"Continuous tri coll=`{b1s['continuous_triangle']['median_collision_ratio']}` / FB=`{b1s['continuous_triangle']['median_fb_err_um']} µm` / AR=`{b1s['continuous_triangle']['median_area_ratio']}`."
        )
        md_lines.append("")
    md_lines.extend([
        "## 4. `P 1115` Centroid Pre-Screen Audit (`6` components/band)",
        f"- Total missed tracks across `{len(p1115_checks)}` components: `{sum(x['n_missed_by_centroid_screen'] for x in p1115_checks)}`.",
    ])
    md_text = "\n".join(md_lines) + "\n"
    p_md = OUT_DIR / "ROUND10_1_B1_B2_REPORT.md"
    p_md.write_text(md_text, encoding="utf-8")

    # Coordinate-free enforcement across ALL outputs
    pilot_mod.assert_coordinate_free_outputs(summary_payload, [md_text, p_led_csv.read_text(encoding="utf-8")])
    pilot_mod.assert_coordinate_free_outputs(ledger_json, [md_text])

    # Provenance manifest with exact source & extension hashes
    src_files = (
        "src/vesuvius_lab/round10_1_b1_b2.py",
        "src/vesuvius_lab/round10_integration.py",
        "src/vesuvius_lab/turn10a_operators.py",
        "src/vesuvius_lab/turn10b_operators.py",
        "scripts/run_round10_1_b1_b2_isolated.py",
        "crates/vesuvius_fast/src/lib.rs",
        ".venv/Lib/site-packages/vesuvius_fast/vesuvius_fast.pyd",
    )
    out_files = (p_led_json, p_led_csv, p_sum, p_md, p_png)
    manifest = {
        "schema_version": "round10_1_b1_b2_manifest_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "project_head": summary_payload["project_head"],
        "villa_head": summary_payload["villa_head"],
        "wave10_locked_code_digest": summary_payload["wave10_locked_code_digest"],
        "seed": 42,
        "cloud_cu_spent": 0.0,
        "cli": "scripts/run_round10_1_b1_b2_isolated.py",
        "source_sha256": {rel: _sha256(REPO_ROOT / rel) for rel in src_files},
        "output_sha256": {p.name: _sha256(p) for p in out_files},
    }
    p_man = OUT_DIR / "manifest.json"
    p_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Stage Ada review pack (strictly separated from Track 2!)
    for p in (*out_files, p_man):
        shutil.copy2(p, PACK_DIR / p.name)
    note_text = (
        "# Note to Ada — Round 10.1 Track 1 (`B1` Controls & `B2` `2 × 2` Isolated Return)\n\n"
        "21 December 2026 · Private · `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · `0.00 CU`\n\n"
        "This pack contains ONLY the isolated common-grid repair (`keep = inv_ok & tang_ok & interp_ok`), "
        "`Ref_0 -> Ref_1 -> Ref_2` transition ledger across all 144 side slots, the pre-declared `B2` `2 × 2` "
        "tournament (96-pair synthetic ground truth + frozen `Ref_2` real CT + independent native `A->B->A` 3D cycle "
        "and moat-separated withheld strips), and the `B1` 3-mechanism comparison + `P 1115` pre-screen audit. "
        "`A3`, `A4`, ownership state-machine, `D` grouping, and Python caching repairs live strictly in the "
        "separate `scratch/ada_round10_1_companion_hygiene_pack/`.\n"
    )
    (PACK_DIR / "00_NOTE_TO_ADA_ROUND10_1_B1_B2.md").write_text(note_text, encoding="utf-8")
    print(f"[r10.1-t1] DONE in {wall_s:.2f}s | Ref_0 parity={ref0_match_count}/144 | outputs -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
