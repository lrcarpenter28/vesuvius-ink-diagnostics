"""Round 10.2 Track 1 Runner — Two-Direction `B2`, Pre-Split Zero-Shared-Footprint Transfer,
Local-Distortion Landmark Test, Partial-Copy Decoy Control, and Vectorized `B1` Common Bins (`0.00 CU`).

Strictly preserves every historical file and manifest hash. Writes strictly coordinate-free outputs to:
  - `reports/round10_2_registration/`
  - `scratch/ada_round10_2_registration_pack/`
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_round10_1_b1_b2_isolated as t1_101  # noqa: E402
import run_round10_local_realct_dev_pilot as pilot_mod  # noqa: E402
from vesuvius_lab import turn10a_operators as op10a  # noqa: E402
from vesuvius_lab.round10_1_b1_b2 import B2_ARMS, FROZEN_ROUND10_1_CONSTANTS  # noqa: E402
from vesuvius_lab.round10_2_registration import (  # noqa: E402
    compare_b1_mechanisms_common_bins,
    evaluate_presplit_zero_shared_footprint_transfer,
    evaluate_realct_known_local_distortion_benchmark,
    evaluate_two_direction_b2_and_component_cycle,
    run_b2_synthetic_spatial_landmark_and_partial_copy_benchmark,
)
from vesuvius_lab.round10_integration import (  # noqa: E402
    b1_physical_bidirectional_3d_culled,
    project_neighbor_to_target_physical_grid,
)
from vesuvius_lab.rust_accel import vesuvius_fast_status  # noqa: E402

REPLAY_DIR = pilot_mod.REPLAY_DIR
V2_AUDIT_JSON = REPO_ROOT / "reports/round10_realct_dev_pilot/round10_corrected_per_component_audit.json"
OUT_DIR = REPO_ROOT / "reports/round10_2_registration"
PACK_DIR = REPO_ROOT / "scratch/ada_round10_2_registration_pack"


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def _render_diagnostics_png(out_path: Path, band_sums: dict[str, Any], local_dist: dict[str, Any], synth_up: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), dpi=150)
    fig.patch.set_facecolor("#fafafa")
    bands = list(band_sums.keys())
    x = np.arange(len(bands))
    w = 0.19

    # Panel A: Forward vs Two-Direction Native Pass Counts (Raw vs DoG, Distinct)
    ax = axes[0, 0]
    rf = [band_sums[b]["two_direction"]["Raw_CT+Distinct_Outside_Lobe"]["n_forward_pass"] for b in bands]
    rt = [band_sums[b]["two_direction"]["Raw_CT+Distinct_Outside_Lobe"]["n_two_dir_pass"] for b in bands]
    df = [band_sums[b]["two_direction"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["n_forward_pass"] for b in bands]
    dt = [band_sums[b]["two_direction"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["n_two_dir_pass"] for b in bands]
    for off, vals, lab, col in ((-1.5 * w, rf, "Raw fwd", "#90cdf4"), (-0.5 * w, rt, "Raw 2-dir", "#2b6cb0"), (0.5 * w, df, "DoG fwd", "#9ae6b4"), (1.5 * w, dt, "DoG 2-dir", "#2f855a")):
        bars = ax.bar(x + off, vals, w, label=lab, color=col)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.8, f"{int(hv)}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(bands, fontsize=9)
    ax.set_ylim(0, 52)
    ax.set_ylabel("Indexed Sides Passing")
    ax.set_title("A. Forward vs Independent Two-Direction Passes", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Real-CT Known Local-Distortion Landmark Test (24 patches)
    ax = axes[0, 1]
    labels_b = ["Raw+Lobe", "DoG+Lobe"]
    arms_b = ["Raw_CT+Distinct_Outside_Lobe", "MaskNorm_DoG+Distinct_Outside_Lobe"]
    xb = np.arange(2)
    acc_r = [local_dist["arms"][a]["accept_rate"] * 100.0 for a in arms_b]
    wrong_r = [local_dist["arms"][a]["accepted_but_wrong_rate"] * 100.0 for a in arms_b]
    b1 = ax.bar(xb - 0.18, acc_r, 0.34, label="Accept rate (%)", color="#2b6cb0")
    b2 = ax.bar(xb + 0.18, wrong_r, 0.34, label="Accepted-wrong >25 µm (%)", color="#c53030")
    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 1.8, f"{hv:.0f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=9)
    ax.set_ylim(0, 134)
    ax.set_ylabel("Rate (%)")
    ax.set_title(f"B. Real-CT Known Elastic Warp Test (n={local_dist['n_patches']})", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Partial-Copy Decoy Control (Family 9, 12 pairs)
    ax = axes[1, 0]
    pc = synth_up["family9_partial_copy_decoy_control"]["arms"]
    wp_acc = [pc[a]["whole_patch_accepted"] for a in arms_b]
    flagged = [pc[a]["flagged_by_consistency_guard"] for a in arms_b]
    c1 = ax.bar(xb - 0.18, wp_acc, 0.34, label="Whole-patch decoy accept", color="#d69e2e")
    c2 = ax.bar(xb + 0.18, flagged, 0.34, label="Flagged by target guard", color="#2f855a")
    for bars in (c1, c2):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.3, f"{int(hv)}/12", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=9)
    ax.set_ylim(0, 15.2)
    ax.set_ylabel("Decoy Pairs (out of 12)")
    ax.set_title("C. Family 9 Partial-Copy Target Mismatch Guard", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel D: B1 Common Floor-Anchored Bins Collision Ratio (Matched Coverage)
    ax = axes[1, 1]
    nn_c = [band_sums[b]["b1_common_bins"]["nn_coll_med"] for b in bands]
    lm_c = [band_sums[b]["b1_common_bins"]["lm_coll_med"] for b in bands]
    tr_c = [band_sums[b]["b1_common_bins"]["tr_coll_med"] for b in bands]
    for off, vals, lab, col in ((-0.24, nn_c, "Discrete nearest", "#c53030"), (0.0, lm_c, "Local metric", "#2b6cb0"), (0.24, tr_c, "Continuous tri", "#2f855a")):
        bars = ax.bar(x + off, vals, 0.22, label=lab, color=col)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.015, f"{hv:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(bands, fontsize=9)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Median Common-Bin Collision")
    ax.set_title("D. B1 Matched-Coverage Floor-Anchored Bin Reuse", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Round 10.2 Track 1 — Two-Direction B2, Pre-Split Transfer, Local Warp & B1 Common Bins (0.00 CU)", fontsize=11.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    v2_data = json.loads(V2_AUDIT_JSON.read_text(encoding="utf-8"))
    v2_by_id = {r["component_id"]: r for r in v2_data["rows"]}

    print("[r10.2-t1] Running upgraded synthetic landmarks + Family 9 partial-copy control...", flush=True)
    synth_up = run_b2_synthetic_spatial_landmark_and_partial_copy_benchmark(pitch_um=8.640, seed=42)

    ledger_rows: list[dict[str, Any]] = []
    real_ct_warp_patches: list[dict[str, Any]] = []
    band_summaries: dict[str, Any] = {}
    discordant_dog_cases: list[dict[str, Any]] = []
    b1_agg: dict[str, list[dict[str, Any]]] = {"PHerc0800_B04": [], "PHerc0813_B02": []}

    for spec in pilot_mod.BAND_SPECS:
        band_id = str(spec["band_id"])
        voxel_um = float(spec["voxel_um"])
        archive_npz = REPLAY_DIR / str(spec["archive_npz"])
        exact_dir = REPLAY_DIR / str(spec["exact_shards"])
        print(f"[r10.2-t1] === {band_id} ===", flush=True)
        vp = t1_101._load_ct_and_obs_only(exact_dir)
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

        selected_props = t1_101._select_frozen_36_props(wrap_cache, band_id, voxel_um, tissue_tau)
        assert len(selected_props) == 36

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
            vol_shape_local = tuple(int(v) for v in np.maximum(np.ceil(patch_hi_glob - patch_lo_glob) + 4, 32))

            surf_a = t1_101._extract_midplane_surface(
                wid=wid, pts_full=wc["pts"], nrm_full=wc["nrm"], dmid_full=wc["dmid"], obs_full=wc["obs2"], ct2_full=wc["ct2"],
                u0=u0, u1=u1, v0=v0, v1=v1, origin_local=patch_lo_glob, ct_vol=ct_vol, obs_vol=obs_vol,
                voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
            )

            # Collect 12 CT-only real patches per band for known local-distortion benchmark
            if ci < 12:
                real_ct_warp_patches.append({
                    "component_id": comp_id,
                    "band_id": band_id,
                    "pitch_um": voxel_um,
                    "ct_mid": surf_a.ct_stack[:, :, 0].copy(),
                    "valid_mask": surf_a.valid_surface_2d.copy(),
                    "comp_mask": comp_mask.copy(),
                })

            v2_row = v2_by_id[comp_id]
            center_3d_glob = wc["pts"][cu, cv].astype(np.float64) + float(wc["dmid"][cu, cv]) * wc["nrm"][cu, cv].astype(np.float64)
            search_vx = 350.0 / voxel_um
            wide_h, wide_w = u1 - u0 + 128, v1 - v0 + 128

            for side in ("plus_side", "minus_side"):
                v2_s = v2_row["sides"][side]
                nb_tid = v2_s.get("neighbor_track_id")
                if nb_tid is None:
                    ledger_rows.append({
                        "component_id": comp_id, "band_id": band_id, "track_id": f"trk_{wid:03d}", "side": side,
                        "neighbor_track_id": None, "unordered_track_pair": None, "indexed": False,
                        "unindexed_reason": v2_s.get("reason"), "arms": None, "presplit_raw": None, "presplit_dog": None, "b1": None,
                    })
                    continue

                nb_w = int(nb_tid.split("_")[1])
                tree4, us4, vs4 = wrap_mid4_trees[nb_w]
                _, idx_near = tree4.query(center_3d_glob, k=1, distance_upper_bound=search_vx + 20.0)
                nb_wc = wrap_cache[nb_w]
                nh, nw = nb_wc["obs2"].shape
                nu_c, nv_c = int(us4[idx_near]), int(vs4[idx_near])
                nu0 = max(0, min(nh - min(nh, wide_h), nu_c - wide_h // 2))
                nu1 = min(nh, nu0 + min(nh, wide_h))
                nv0 = max(0, min(nw - min(nw, wide_w), nv_c - wide_w // 2))
                nv1 = min(nw, nv0 + min(nw, wide_w))
                surf_b = t1_101._extract_midplane_surface(
                    wid=nb_w, pts_full=nb_wc["pts"], nrm_full=nb_wc["nrm"], dmid_full=nb_wc["dmid"], obs_full=nb_wc["obs2"], ct2_full=nb_wc["ct2"],
                    u0=nu0, u1=nu1, v0=nv0, v1=nv1, origin_local=patch_lo_glob, ct_vol=ct_vol, obs_vol=obs_vol,
                    voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
                )
                bm = np.zeros(surf_b.shape_uv, dtype=bool)
                if nu0 > 0:
                    bm[:2, :] = True
                if nu1 < nh:
                    bm[-2:, :] = True
                if nv0 > 0:
                    bm[:, :2] = True
                if nv1 < nw:
                    bm[:, -2:] = True

                proj_ab = project_neighbor_to_target_physical_grid(
                    surf_a, surf_b, max_search_um=350.0, max_tangential_um=120.0,
                    b_artificial_border_mask=bm, allow_nearest_fallback_in_fit=False,
                )
                proj_ba = project_neighbor_to_target_physical_grid(
                    surf_b, surf_a, max_search_um=350.0, max_tangential_um=120.0,
                    allow_nearest_fallback_in_fit=False,
                )
                two_dir = evaluate_two_direction_b2_and_component_cycle(surf_a, surf_b, proj_ab, proj_ba, comp_mask)
                ps_raw = evaluate_presplit_zero_shared_footprint_transfer(surf_a, surf_b, proj_ab, proj_ba, comp_mask, use_dog=False, vol_shape_local=vol_shape_local)
                ps_dog = evaluate_presplit_zero_shared_footprint_transfer(surf_a, surf_b, proj_ab, proj_ba, comp_mask, use_dog=True, vol_shape_local=vol_shape_local)
                b1_cmp = compare_b1_mechanisms_common_bins(surf_a, surf_b, proj_ab, proj_ba, comp_mask)

                pair_key = "|".join(sorted((f"trk_{wid:03d}", nb_tid)))
                dog_arm = two_dir["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]
                if dog_arm["discordant_forward_pass_reverse_fail"]:
                    discordant_dog_cases.append({
                        "component_id": comp_id, "band_id": band_id, "side": side, "neighbor_track_id": nb_tid,
                        "forward_status": dog_arm["forward_status"],
                        "reverse_status": dog_arm["reverse_status"],
                        "reverse_reasons": dog_arm["reverse_reasons"],
                        "comp_rt_med_um": None if not dog_arm["diagnostic_roundtrip_component"] else dog_arm["diagnostic_roundtrip_component"]["median_um"],
                        "comp_rt_p95_um": None if not dog_arm["diagnostic_roundtrip_component"] else dog_arm["diagnostic_roundtrip_component"]["p95_um"],
                        "presplit_dog_reserved_zncc": ps_dog["reserved_zncc"],
                        "presplit_shared_vox_a": ps_dog["shared_source_voxel_count_a"],
                        "presplit_shared_vox_b": ps_dog["shared_source_voxel_count_b"],
                    })

                b1_agg[band_id].append(b1_cmp)
                ledger_rows.append({
                    "component_id": comp_id, "band_id": band_id, "track_id": f"trk_{wid:03d}", "side": side,
                    "neighbor_track_id": nb_tid, "unordered_track_pair": pair_key, "indexed": True,
                    "unindexed_reason": None, "component_px": two_dir["component_px"],
                    "arms": two_dir["arms"], "presplit_raw": ps_raw, "presplit_dog": ps_dog, "b1": b1_cmp,
                })

            if (ci + 1) % 9 == 0 or (ci + 1) == len(selected_props):
                print(f"[r10.2-t1] {band_id} progress: {ci+1}/36 ({time.perf_counter()-t_start:.1f}s)", flush=True)

        del vp, ct_vol, obs_vol, wrap_cache, wrap_mid4_trees
        gc.collect()

    print(f"[r10.2-t1] Running real-CT known local-distortion benchmark (n={len(real_ct_warp_patches)})...", flush=True)
    local_dist = evaluate_realct_known_local_distortion_benchmark(real_ct_warp_patches, seed=42)

    # Summarize per-band two-direction, matched shared-side Raw vs DoG, presplit stratified, and B1 common bins
    for bid in ("PHerc0800_B04", "PHerc0813_B02"):
        idx_r = [r for r in ledger_rows if r["band_id"] == bid and r["indexed"]]
        two_sum = {}
        for arm in B2_ARMS:
            fwd_p = [r for r in idx_r if r["arms"][arm]["forward_identifiable"]]
            two_p = [r for r in idx_r if r["arms"][arm]["two_direction_identifiable"]]
            cnt_two = Counter(r["component_id"] for r in two_p)
            comp_meds = [r["arms"][arm]["diagnostic_roundtrip_component"]["median_um"] for r in fwd_p if r["arms"][arm]["diagnostic_roundtrip_component"] and r["arms"][arm]["diagnostic_roundtrip_component"]["median_um"] is not None]
            comp_gt40 = sum(1 for r in fwd_p if r["arms"][arm]["diagnostic_roundtrip_component"] and r["arms"][arm]["diagnostic_roundtrip_component"]["p95_gt_40um"])
            two_sum[arm] = {
                "n_forward_pass": len(fwd_p),
                "n_two_dir_pass": len(two_p),
                "two_dir_rejection_rate": round(1.0 - len(two_p) / max(1, len(idx_r)), 4),
                "passes_le50pct_two_dir": bool((1.0 - len(two_p) / max(1, len(idx_r))) <= 0.50),
                "components_both_sides_two_dir": sum(1 for v in cnt_two.values() if v == 2),
                "median_of_component_medians_um": round(float(np.median(comp_meds)), 4) if comp_meds else None,
                "component_p95_gt_40um_among_fwd": comp_gt40,
            }

        # Matched-support Raw vs DoG paired comparison (Distinct_Outside_Lobe)
        shared_fwd = [r for r in idx_r if r["arms"]["Raw_CT+Distinct_Outside_Lobe"]["forward_identifiable"] and r["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["forward_identifiable"]]
        shared_two = [r for r in idx_r if r["arms"]["Raw_CT+Distinct_Outside_Lobe"]["two_direction_identifiable"] and r["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["two_direction_identifiable"]]
        deltas_fwd = [
            r["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["diagnostic_roundtrip_component"]["median_um"]
            - r["arms"]["Raw_CT+Distinct_Outside_Lobe"]["diagnostic_roundtrip_component"]["median_um"]
            for r in shared_fwd
        ]

        # Pre-split stratified by passing vs rejected (DoG+Distinct)
        ps_pass = [r["presplit_dog"] for r in idx_r if r["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["two_direction_identifiable"] and r["presplit_dog"]["reserved_zncc"] is not None]
        ps_rej = [r["presplit_dog"] for r in idx_r if (not r["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["two_direction_identifiable"]) and r["presplit_dog"]["reserved_zncc"] is not None]
        all_ps = [r["presplit_dog"] for r in idx_r if r["presplit_dog"]["shared_source_voxel_count_a"] is not None]

        # B1 common-bin & clipping summaries
        b1l = b1_agg[bid]
        def _med(xs: list[Any]) -> float | None:
            vs = [float(x) for x in xs if x is not None]
            return round(float(np.median(vs)), 4) if vs else None
        t_inv_sum = sum(int(x["clipping_telemetry"]["target_inv_ok"]) for x in b1l)
        t_clp_sum = sum(int(x["clipping_telemetry"]["target_clip_1p5_hits"]) for x in b1l)
        p_inv_sum = sum(int(x["clipping_telemetry"]["patch_inv_ok"]) for x in b1l)
        p_clp_sum = sum(int(x["clipping_telemetry"]["patch_clip_1p5_hits"]) for x in b1l)

        band_summaries[bid] = {
            "n_indexed": len(idx_r),
            "two_direction": two_sum,
            "matched_shared_sides": {
                "n_shared_fwd": len(shared_fwd),
                "n_shared_two_dir": len(shared_two),
                "dog_reduced_comp_med_count": sum(1 for d in deltas_fwd if d < 0.0),
                "median_paired_delta_um_dog_minus_raw": round(float(np.median(deltas_fwd)), 4) if deltas_fwd else None,
            },
            "presplit_zero_shared_dog_stratified": {
                "max_shared_vox_a": max((int(p["shared_source_voxel_count_a"]) for p in all_ps), default=0),
                "max_shared_vox_b": max((int(p["shared_source_voxel_count_b"] or 0) for p in all_ps), default=0),
                "min_realized_sep_a_um": min((float(p["realized_min_3d_separation_a_um"]) for p in all_ps if p["realized_min_3d_separation_a_um"] is not None), default=None),
                "two_dir_pass_n": len(ps_pass),
                "two_dir_pass_med_reserved_zncc": _med([p["reserved_zncc"] for p in ps_pass]),
                "two_dir_pass_med_reserved_3d_um": _med([p["reserved_3d_cycle_median_um"] for p in ps_pass]),
                "two_dir_rej_n": len(ps_rej),
                "two_dir_rej_med_reserved_zncc": _med([p["reserved_zncc"] for p in ps_rej]),
            },
            "b1_common_bins": {
                "nn_coll_med": _med([x["discrete_nearest"]["common_bin_coll_matched"] for x in b1l]),
                "lm_coll_med": _med([x["local_metric"]["common_bin_coll_matched"] for x in b1l]),
                "tr_coll_med": _med([x["continuous_triangle"]["common_bin_coll_matched"] for x in b1l]),
                "nn_fb_med_um": _med([x["discrete_nearest"]["fb_med_um_matched"] for x in b1l]),
                "lm_fb_med_um": _med([x["local_metric"]["fb_med_um_matched"] for x in b1l]),
                "tr_fb_med_um": _med([x["continuous_triangle"]["fb_med_um_matched"] for x in b1l]),
                "lm_orient_reversals_total": sum(int(x["local_metric"]["signed_distortion"]["orientation_reversals"]) for x in b1l),
                "lm_signed_ar_med": _med([x["local_metric"]["signed_distortion"]["signed_ar_median"] for x in b1l]),
                "target_inv_ok_sum": t_inv_sum,
                "target_clip_1p5_sum": t_clp_sum,
                "target_clip_pct": round(100.0 * t_clp_sum / max(1, t_inv_sum), 3),
                "patch_clip_pct": round(100.0 * p_clp_sum / max(1, p_inv_sum), 3),
                "lm_fb_med_unclipped_target_um": _med([x["local_metric"]["fb_med_um_unclipped_target"] for x in b1l]),
                "lm_fb_med_clipped_target_um": _med([x["local_metric"]["fb_med_um_clipped_target"] for x in b1l]),
            },
        }

    # Regression case PHerc0800_B04_w12_cc0034 check
    reg_34 = [r for r in ledger_rows if r["component_id"] == "PHerc0800_B04_w12_cc0034"]
    cc0034_summary = {
        r["side"]: {
            "dog_fwd_id": r["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["forward_identifiable"],
            "dog_rev_id": r["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["reverse_identifiable"],
            "dog_two_dir_id": r["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["two_direction_identifiable"],
            "dog_rev_reasons": r["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["reverse_reasons"],
            "presplit_dog_reserved_zncc": r["presplit_dog"]["reserved_zncc"],
            "presplit_shared_a": r["presplit_dog"]["shared_source_voxel_count_a"],
            "presplit_shared_b": r["presplit_dog"]["shared_source_voxel_count_b"],
        }
        for r in reg_34 if r["indexed"]
    }

    p_led_json = OUT_DIR / "round10_2_side_ledger_144.json"
    led_payload = {
        "schema_version": "round10_2_registration_side_ledger_v1",
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "frozen_constants": FROZEN_ROUND10_1_CONSTANTS,
        "rows": ledger_rows,
    }
    p_led_json.write_text(json.dumps(led_payload, indent=2), encoding="utf-8")

    p_led_csv = OUT_DIR / "round10_2_side_ledger_144.csv"
    fields = [
        "component_id", "band_id", "track_id", "side", "neighbor_track_id", "indexed",
        "raw_lobe_fwd", "raw_lobe_rev", "raw_lobe_2dir", "dog_lobe_fwd", "dog_lobe_rev", "dog_lobe_2dir",
        "dog_comp_rt_med_um", "dog_comp_rt_p95_um", "presplit_dog_status", "presplit_dog_shared_a",
        "presplit_dog_shared_b", "presplit_dog_res_zncc", "target_clip_pct",
    ]
    with p_led_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in ledger_rows:
            if not r["indexed"]:
                w.writerow({"component_id": r["component_id"], "band_id": r["band_id"], "track_id": r["track_id"], "side": r["side"], "neighbor_track_id": "", "indexed": False})
                continue
            rl = r["arms"]["Raw_CT+Distinct_Outside_Lobe"]
            dl = r["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]
            dc = dl["diagnostic_roundtrip_component"] or {}
            w.writerow({
                "component_id": r["component_id"], "band_id": r["band_id"], "track_id": r["track_id"],
                "side": r["side"], "neighbor_track_id": r["neighbor_track_id"], "indexed": True,
                "raw_lobe_fwd": rl["forward_identifiable"], "raw_lobe_rev": rl["reverse_identifiable"], "raw_lobe_2dir": rl["two_direction_identifiable"],
                "dog_lobe_fwd": dl["forward_identifiable"], "dog_lobe_rev": dl["reverse_identifiable"], "dog_lobe_2dir": dl["two_direction_identifiable"],
                "dog_comp_rt_med_um": dc.get("median_um", ""), "dog_comp_rt_p95_um": dc.get("p95_um", ""),
                "presplit_dog_status": r["presplit_dog"]["status"],
                "presplit_dog_shared_a": r["presplit_dog"]["shared_source_voxel_count_a"],
                "presplit_dog_shared_b": r["presplit_dog"]["shared_source_voxel_count_b"],
                "presplit_dog_res_zncc": r["presplit_dog"]["reserved_zncc"],
                "target_clip_pct": r["b1"]["clipping_telemetry"]["target_clip_pct"],
            })

    wall_s = round(time.perf_counter() - t_start, 3)
    summary_payload = {
        "schema_version": "round10_2_registration_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "wall_s": wall_s,
        "peak_rss_mb": pilot_mod._get_process_peak_rss_mb(),
        "wave10_locked_code_digest": pilot_mod.w10.compute_runner_code_digest(),
        "project_head": _git_head(REPO_ROOT),
        "villa_head": _git_head(REPO_ROOT / "external/villa"),
        "rust_status": vesuvius_fast_status(),
        "discordant_dog_distinct_cases": discordant_dog_cases,
        "regression_case_cc0034": cc0034_summary,
        "synthetic_upgraded_landmarks_and_partial_copy": synth_up,
        "realct_known_local_distortion_benchmark": local_dist,
        "bands": band_summaries,
    }
    p_sum = OUT_DIR / "round10_2_registration_summary.json"
    p_sum.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    p_png = OUT_DIR / "round10_2_registration_diagnostics.png"
    _render_diagnostics_png(p_png, band_summaries, local_dist, synth_up)

    md = [
        "# Round 10.2 Track 1 — Two-Direction `B2`, Pre-Split Transfer, Local Warp & `B1` Common Bins",
        "",
        f"- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU:** `0.00 CU` · **Wall:** `{wall_s:.1f} s` · **Peak RSS:** `{summary_payload['peak_rss_mb']} MiB`",
        f"- **Discordant `DoG+Distinct` cases (fwd pass, native rev fail):** `{len(discordant_dog_cases)}`.",
        "",
        "## 1. Two-Direction Native Decisions & Component Round-Trips",
        "| Band | Arm | Fwd Pass | 2-Dir Pass | 2-Dir Rej % | Both Sides 2-Dir | Med Comp Med (µm) | Comp p95 >40 µm (fwd) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for bid, bs in band_summaries.items():
        for arm in ("Raw_CT+Distinct_Outside_Lobe", "MaskNorm_DoG+Distinct_Outside_Lobe"):
            t = bs["two_direction"][arm]
            md.append(f"| `{bid}` | `{arm}` | {t['n_forward_pass']}/{bs['n_indexed']} | {t['n_two_dir_pass']}/{bs['n_indexed']} | {100*t['two_dir_rejection_rate']:.1f}% | {t['components_both_sides_two_dir']} | {t['median_of_component_medians_um']} | {t['component_p95_gt_40um_among_fwd']} |")
    md.extend(["", "## 2. Pre-Split Zero-Shared-Footprint Transfer (`DoG`, Stratified)"])
    for bid, bs in band_summaries.items():
        ps = bs["presplit_zero_shared_dog_stratified"]
        md.append(f"- **`{bid}`**: max shared vox A=`{ps['max_shared_vox_a']}`, B=`{ps['max_shared_vox_b']}`, min sep A=`{ps['min_realized_sep_a_um']} µm` | 2-dir pass med reserved ZNCC=`{ps['two_dir_pass_med_reserved_zncc']}` (`n={ps['two_dir_pass_n']}`), 2-dir rej=`{ps['two_dir_rej_med_reserved_zncc']}` (`n={ps['two_dir_rej_n']}`).")
    md.extend(["", "## 3. Regression Case `PHerc0800_B04_w12_cc0034`", f"```json\n{json.dumps(cc0034_summary, indent=2)}\n```", "", "## 4. Real-CT Known Local-Distortion Landmark Test", f"- `Raw+Lobe`: accept=`{local_dist['arms']['Raw_CT+Distinct_Outside_Lobe']['accept_rate']}`, med err=`{local_dist['arms']['Raw_CT+Distinct_Outside_Lobe']['median_of_comp_median_err_um']} µm`", f"- `DoG+Lobe`: accept=`{local_dist['arms']['MaskNorm_DoG+Distinct_Outside_Lobe']['accept_rate']}`, med err=`{local_dist['arms']['MaskNorm_DoG+Distinct_Outside_Lobe']['median_of_comp_median_err_um']} µm`"])
    md_text = "\n".join(md) + "\n"
    p_md = OUT_DIR / "ROUND10_2_REGISTRATION_REPORT.md"
    p_md.write_text(md_text, encoding="utf-8")

    pilot_mod.assert_coordinate_free_outputs(summary_payload, [md_text, p_led_csv.read_text(encoding="utf-8")])
    pilot_mod.assert_coordinate_free_outputs(led_payload, [md_text])

    src_files = (
        "src/vesuvius_lab/round10_2_registration.py",
        "src/vesuvius_lab/round10_1_b1_b2.py",
        "src/vesuvius_lab/round10_integration.py",
        "scripts/run_round10_2_registration_isolated.py",
    )
    out_files = (p_led_json, p_led_csv, p_sum, p_md, p_png)
    manifest = {
        "schema_version": "round10_2_registration_manifest_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "project_head": summary_payload["project_head"],
        "villa_head": summary_payload["villa_head"],
        "wave10_locked_code_digest": summary_payload["wave10_locked_code_digest"],
        "seed": 42,
        "cloud_cu_spent": 0.0,
        "source_sha256": {rel: _sha256(REPO_ROOT / rel) for rel in src_files},
        "output_sha256": {p.name: _sha256(p) for p in out_files},
    }
    p_man = OUT_DIR / "manifest.json"
    p_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for p in (*out_files, p_man):
        shutil.copy2(p, PACK_DIR / p.name)
    (PACK_DIR / "00_NOTE_TO_ADA_ROUND10_2_REGISTRATION.md").write_text(
        "# Note to Ada — Round 10.2 Track 1 (Registration & Correspondence Corrections)\n\n"
        "21 December 2026 · Private · `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · `0.00 CU`\n\n"
        "Implements every Track 1 correction from `ADA_ROUND10_1_REVIEW.md` in new versioned files "
        "(zero historical edits, zero threshold tuning): explicit two-direction native decisions, "
        "target-component round-trip metrology, 6 discordant `DoG+Distinct` cases incl. `B04 W12 cc0034`, "
        "strictly pre-split zero-shared-footprint transfer, exact rotated `5×5` landmarks + Family 9 "
        "partial-copy decoy guard, 24-patch real-CT known elastic-warp benchmark, and vectorized `B1` "
        "floor-anchored common bins + signed distortion + target-interior `±1.5` clipping.\n",
        encoding="utf-8",
    )
    print(f"[r10.2-t1] DONE in {wall_s:.2f}s | discordant={len(discordant_dog_cases)} | outputs -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
