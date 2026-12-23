"""Round 10.3 Isolated Local Registration Corrections & Companion Hygiene Addendum (`0.00 CU`).

Executes every correction in `reports/round10_2_ada_review/ADA_ROUND10_2_REVIEW.md` strictly in
new versioned artifacts with ZERO edits to any historical source file or manifest lock:
  - `reports/round10_3_registration/`
  - `scratch/ada_round10_3_registration_pack/`
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_round10_1_b1_b2_isolated as t1_101  # noqa: E402
import run_round10_1_companion_hygiene as t2_101  # noqa: E402
import run_round10_local_realct_dev_pilot as pilot_mod  # noqa: E402
from vesuvius_lab import turn10a_operators as op10a  # noqa: E402
from vesuvius_lab.round10_1_b1_b2 import B2_ARMS, FROZEN_ROUND10_1_CONSTANTS  # noqa: E402
from vesuvius_lab.round10_2_companion import (  # noqa: E402
    build_physical_3d_sheet_halo,
    wire_bidirectional_symmetric_links,
)
from vesuvius_lab.round10_2_registration import (  # noqa: E402
    evaluate_two_direction_b2_and_component_cycle,
)
from vesuvius_lab.round10_3_registration import (  # noqa: E402
    compute_common_two_surface_frame,
    compute_halo_nominal_and_jacobian_physical_areas,
    evaluate_normalized_b1_signed_distortion_and_stencil,
    evaluate_realct_known_local_distortion_benchmark_v2,
    evaluate_repaired_strip_and_target_locality_splits,
    run_b1_orientation_convention_controls,
    run_upgraded_synthetic_and_paired_boundary_benchmark,
    verify_d_full_nomination_shuffle_invariance,
)
from vesuvius_lab.round10_integration import (  # noqa: E402
    b3_max_contributor_attribution_dual,
    compose_registered_neighbor_coords_uv,
    compute_component_joint_exclusivity,
    project_neighbor_to_target_physical_grid,
)
from vesuvius_lab.rust_accel import vesuvius_fast_status  # noqa: E402

REPLAY_DIR = pilot_mod.REPLAY_DIR
V2_AUDIT_JSON = REPO_ROOT / "reports/round10_realct_dev_pilot/round10_corrected_per_component_audit.json"
ADA_TRANSFER_JSON = REPO_ROOT / "reports/round10_2_ada_review/check_transfer.json"
OUT_DIR = REPO_ROOT / "reports/round10_3_registration"
PACK_DIR = REPO_ROOT / "scratch/ada_round10_3_registration_pack"

REGRESSION_OVERLAPS = (
    ("PHerc0800_B04_w05_cc0009", "plus_side"),
    ("PHerc0800_B04_w04_cc0003", "minus_side"),
    ("PHerc0800_B04_w02_cc0299", "plus_side"),
    ("PHerc0800_B04_w03_cc0010", "minus_side"),
    ("PHerc0800_B04_w05_cc0870", "plus_side"),
)
REGRESSION_OOF = (
    ("PHerc0800_B04_w00_cc0428", "minus_side"),
    ("PHerc0800_B04_w03_cc0378", "minus_side"),
)


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def _med(xs: list[Any]) -> float | None:
    vals = [float(x) for x in xs if x is not None and np.isfinite(float(x))]
    return round(float(np.median(vals)), 4) if vals else None


def _render_diagnostics_png(
    out_path: Path,
    stress_tbl: Mapping[str, Any],
    strip_sum: Mapping[str, Any],
    b1_tbl: Mapping[str, Any],
    loc_sum: Mapping[str, Any],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4), dpi=150)
    fig.patch.set_facecolor("#fafafa")

    # Panel A: Seed-42102 28 um Boundary Stress (Integer vs Subpixel Local Guard)
    ax = axes[0, 0]
    r28 = stress_tbl["28um"]
    cats = ["Raw wrong\nkept (/64)", "DoG wrong\nkept (/44)", "DoG correct\nblocked (/20)"]
    vi = [r28["raw"]["int_wrong_kept"], r28["dog"]["int_wrong_kept"], r28["dog"]["int_correct_blocked"]]
    vs = [r28["raw"]["sub_wrong_kept"], r28["dog"]["sub_wrong_kept"], r28["dog"]["sub_correct_blocked"]]
    xa = np.arange(3)
    bi = ax.bar(xa - 0.18, vi, 0.34, label="Integer local", color="#c53030")
    bs = ax.bar(xa + 0.18, vs, 0.34, label="Subpixel local", color="#2b6cb0")
    for bars in (bi, bs):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.3, f"{int(hv)}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xa)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylim(0, max(15.5, max(vi + vs) * 1.42))
    ax.set_ylabel("Conditions (out of denom)")
    ax.set_title("A. Seed-42102 28 µm Boundary Stress (Int vs Subpixel)", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Repaired Zero-Shared Fit-Only Strip Passes vs Target-in-Reserve
    ax = axes[0, 1]
    bands = ["PHerc0800_B04", "PHerc0813_B02"]
    xb = np.arange(2)
    fp = [strip_sum[b]["MaskNorm_DoG+Distinct_Outside_Lobe"]["fit_two_dir_pass"] for b in bands]
    wt = [strip_sum[b]["MaskNorm_DoG+Distinct_Outside_Lobe"]["fit_pass_with_target_raw_gt0"] for b in bands]
    we = [strip_sum[b]["MaskNorm_DoG+Distinct_Outside_Lobe"]["fit_pass_with_target_joint_ge64"] for b in bands]
    for off, vals, lab, col in ((-0.25, fp, "Fit-only 2-dir pass", "#2f855a"), (0.0, wt, "Pass w/ target raw>0", "#d69e2e"), (0.25, we, "Pass w/ target joint≥64", "#2b6cb0")):
        bars = ax.bar(xb + off, vals, 0.23, label=lab, color=col)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.9, f"{int(hv)}", ha="center", va="bottom", fontsize=8.2)
    ax.set_xticks(xb)
    ax.set_xticklabels(bands, fontsize=9)
    ax.set_ylim(0, max(54.0, max(fp) * 1.42))
    ax.set_ylabel("Indexed Sides")
    ax.set_title("B. Repaired 0-Shared Strip Passes & Target Availability (DoG)", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Handedness-Normalized B1 Signed Area Ratio (Neg / Zero / Pos %)
    ax = axes[1, 0]
    row_labels = ["B04\nclipped", "B04\nother", "B02\nclipped", "B02\nother"]
    keys_c = [("PHerc0800_B04", "clipped"), ("PHerc0800_B04", "other"), ("PHerc0813_B02", "clipped"), ("PHerc0813_B02", "other")]
    xc = np.arange(4)
    neg_p, zer_p, pos_p = [], [], []
    for bid, stg in keys_c:
        d = b1_tbl[bid][stg]
        tot = max(1, d["total"])
        neg_p.append(100.0 * d["negative"] / tot)
        zer_p.append(100.0 * d["near_zero"] / tot)
        pos_p.append(100.0 * d["positive"] / tot)
    ax.bar(xc, neg_p, 0.56, label="Negative (<-1e-8)", color="#c53030")
    ax.bar(xc, zer_p, 0.56, bottom=neg_p, label="Near zero (±1e-8)", color="#d69e2e")
    bot2 = [a + b for a, b in zip(neg_p, zer_p)]
    ax.bar(xc, pos_p, 0.56, bottom=bot2, label="Positive (>+1e-8)", color="#2f855a")
    for i in range(4):
        if neg_p[i] >= 6.0:
            ax.text(i, neg_p[i] / 2.0, f"{neg_p[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.6, fontweight="bold")
        if pos_p[i] >= 12.0:
            ax.text(i, bot2[i] + pos_p[i] / 2.0, f"{pos_p[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(row_labels, fontsize=8.8)
    ax.set_ylim(0, 134)
    ax.set_ylabel("Share of Evaluable Vertices (%)")
    ax.set_title("C. Handedness-Normalized B1 Signed Area Ratio", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.6, ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel D: Target-Locality Zero-Shared Flank-Only Passes & Support
    ax = axes[1, 1]
    xd = np.arange(2)
    l_raw = [loc_sum[b]["Raw_CT+Distinct_Outside_Lobe"]["fit_two_dir_pass"] for b in bands]
    l_dog = [loc_sum[b]["MaskNorm_DoG+Distinct_Outside_Lobe"]["fit_two_dir_pass"] for b in bands]
    l_ev = [loc_sum[b]["MaskNorm_DoG+Distinct_Outside_Lobe"]["fit_pass_with_target_joint_ge64"] for b in bands]
    for off, vals, lab, col in ((-0.25, l_raw, "Raw flank pass", "#90cdf4"), (0.0, l_dog, "DoG flank pass", "#2f855a"), (0.25, l_ev, "DoG pass & tar≥64px", "#2b6cb0")):
        bars = ax.bar(xd + off, vals, 0.23, label=lab, color=col)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.8, f"{int(hv)}", ha="center", va="bottom", fontsize=8.2)
    ax.set_xticks(xd)
    ax.set_xticklabels(bands, fontsize=9)
    ax.set_ylim(0, max(32.0, max(l_raw + l_dog + l_ev) * 1.45))
    ax.set_ylabel("Indexed Sides")
    ax.set_title("D. Target-Locality 0-Shared Flank-Only Passes & Support", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Round 10.3 — Exact Truth, 0-Shared Fit-Only Splits, Normalized B1 & Local Guard (0.00 CU)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    v2_data = json.loads(V2_AUDIT_JSON.read_text(encoding="utf-8"))
    v2_by_id = {r["component_id"]: r for r in v2_data["rows"]}
    ada_t = json.loads(ADA_TRANSFER_JSON.read_text(encoding="utf-8"))["rows"]
    ada_t_by_key = {(r["component_id"], r["side"]): r for r in ada_t}

    print("[r10.3] Running Family 3 + Family 9 paired controls + Seed-42102 boundary stress...", flush=True)
    synth_bench = run_upgraded_synthetic_and_paired_boundary_benchmark(seed_landmarks=42, seed_stress=42102, pitch_um=8.640)
    b1_controls = run_b1_orientation_convention_controls()

    # Assert exact Seed-42102 boundary stress match vs Ada's review table
    s28 = synth_bench["seed42102_paired_boundary_stress"]["table"]["28um"]
    assert s28["raw"]["int_wrong_kept"] == 6 and s28["raw"]["sub_wrong_kept"] == 0
    assert s28["dog"]["int_wrong_kept"] == 7 and s28["dog"]["int_correct_blocked"] == 11
    assert s28["dog"]["sub_wrong_kept"] == 4 and s28["dog"]["sub_correct_blocked"] == 5

    ledger_rows: list[dict[str, Any]] = []
    real_ct_warp_patches: list[dict[str, Any]] = []
    discordant_dog_cases: list[dict[str, Any]] = []
    halo_jacobian_rows: list[dict[str, Any]] = []
    cands_after: list[op10a.CandidateComponent] = []
    comp_geom_lookup: dict[str, dict[str, Any]] = {}

    b1_norm_agg: dict[str, dict[str, Any]] = {
        bid: {
            "n_valid": 0,
            "original_negative": 0,
            "hand_negative": 0,
            "hand_near_zero": 0,
            "clipped": {"total": 0, "negative": 0, "near_zero": 0, "positive": 0},
            "other": {"total": 0, "negative": 0, "near_zero": 0, "positive": 0},
            "other_negative_stencil_audit": {
                "stencil_neighbor_clipped": 0,
                "one_sided_or_degeneracy_neighbor": 0,
                "normal_disagreement_le_0": 0,
                "normal_oblique_0_to_0p5": 0,
                "clean_central_stencil_aligned_normals_negative": 0,
            },
        }
        for bid in ("PHerc0800_B04", "PHerc0813_B02")
    }

    max_shared_vox_strip = 0
    max_shared_vox_loc = 0
    max_oof_points = 0

    for spec in pilot_mod.BAND_SPECS:
        band_id = str(spec["band_id"])
        voxel_um = float(spec["voxel_um"])
        archive_npz = REPLAY_DIR / str(spec["archive_npz"])
        exact_dir = REPLAY_DIR / str(spec["exact_shards"])
        print(f"[r10.3] === {band_id} ===", flush=True)

        vp = pilot_mod._load_band_volumes(exact_dir, load_ct=True)
        p3d_vol, ct_vol, obs_vol = vp["p3d_champ"], vp["ct_vol"], vp["obs_vol"]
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

        all_pts_min = np.min(
            np.stack([np.nanmin(wc["pts"].reshape(-1, 3), axis=0) for wc in wrap_cache.values()], axis=0), axis=0
        ).astype(np.float64)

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
            comp_mask_d1 = ndi.binary_dilation(comp_mask, iterations=1)

            pts_patch = wc["pts"][u0:u1, v0:v1].astype(np.float64)
            obs_patch = wc["obs2"][u0:u1, v0:v1] & np.all(np.isfinite(pts_patch), axis=-1)
            a_origin_glob = np.floor(np.min(pts_patch[obs_patch], axis=0) - 28.0).astype(np.int64).astype(np.float64)
            a_hi_glob = np.ceil(np.max(pts_patch[obs_patch], axis=0) + 28.0).astype(np.int64).astype(np.float64)
            a_shape_local = tuple(int(v) for v in np.maximum(np.ceil(a_hi_glob - a_origin_glob) + 4, 32))

            # Collect exact 12 real-CT patches per band for exact-inverse elastic warp benchmark
            if ci < 12:
                sa_warp = t1_101._extract_midplane_surface(
                    wid=wid, pts_full=wc["pts"], nrm_full=wc["nrm"], dmid_full=wc["dmid"], obs_full=wc["obs2"], ct2_full=wc["ct2"],
                    u0=u0, u1=u1, v0=v0, v1=v1, origin_local=a_origin_glob, ct_vol=ct_vol, obs_vol=obs_vol,
                    voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
                )
                real_ct_warp_patches.append({
                    "component_id": comp_id, "band_id": band_id, "pitch_um": voxel_um,
                    "ct_mid": sa_warp.ct_stack[:, :, 0].copy(), "valid_mask": sa_warp.valid_surface_2d.copy(), "comp_mask": comp_mask.copy(),
                })

            # Companion-addendum self surfaces on A-origin (for exact 10-side Jacobian halo area + D invariance)
            sparse_self = t2_101._extract_masked_17_surface(
                wid=wid, pts_full=wc["pts"], nrm_full=wc["nrm"], dmid_full=wc["dmid"], obs_full=wc["obs2"],
                u0=u0, u1=u1, v0=v0, v1=v1, origin_local=a_origin_glob, ct_vol=ct_vol, p3d_vol=p3d_vol, obs_vol=obs_vol,
                voxel_um=voxel_um, tissue_tau=tissue_tau, sample_mask_2d=comp_mask_d1,
            )
            dense_self_mid = t1_101._extract_midplane_surface(
                wid=wid, pts_full=wc["pts"], nrm_full=wc["nrm"], dmid_full=wc["dmid"], obs_full=wc["obs2"], ct2_full=wc["ct2"],
                u0=u0, u1=u1, v0=v0, v1=v1, origin_local=a_origin_glob, ct_vol=ct_vol, obs_vol=obs_vol,
                voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
            )

            v2_row = v2_by_id[comp_id]
            center_3d_glob = wc["pts"][cu, cv].astype(np.float64) + float(wc["dmid"][cu, cv]) * wc["nrm"][cu, cv].astype(np.float64)
            search_vx = 350.0 / voxel_um
            wide_h, wide_w = u1 - u0 + 128, v1 - v0 + 128

            ver_nb_prod: dict[str, op10a.TrackSurface] = {}
            b3_by_side: dict[str, Any] = {"plus_side": None, "minus_side": None}
            n_ids: dict[str, str | None] = {"plus_side": None, "minus_side": None}
            side_outcomes: dict[str, str] = {}

            for side in ("plus_side", "minus_side"):
                v2_s = v2_row["sides"][side]
                nb_tid = v2_s.get("neighbor_track_id")
                n_ids[side] = nb_tid
                if nb_tid is None:
                    side_outcomes[side] = "unresolved_or_unindexed"
                    ledger_rows.append({
                        "component_id": comp_id, "band_id": band_id, "track_id": f"trk_{wid:03d}", "side": side,
                        "neighbor_track_id": None, "unordered_track_pair": None, "indexed": False,
                        "unindexed_reason": v2_s.get("reason"),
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

                # Common two-surface bounding frame (T 238 fix!)
                pair_org, pair_shape = compute_common_two_surface_frame(
                    wc["pts"][u0:u1, v0:v1], wc["nrm"][u0:u1, v0:v1], wc["dmid"][u0:u1, v0:v1], wc["obs2"][u0:u1, v0:v1],
                    nb_wc["pts"][nu0:nu1, nv0:nv1], nb_wc["nrm"][nu0:nu1, nv0:nv1], nb_wc["dmid"][nu0:nu1, nv0:nv1], nb_wc["obs2"][nu0:nu1, nv0:nv1],
                    pad_vx=16.0,
                )
                surf_a = t1_101._extract_midplane_surface(
                    wid=wid, pts_full=wc["pts"], nrm_full=wc["nrm"], dmid_full=wc["dmid"], obs_full=wc["obs2"], ct2_full=wc["ct2"],
                    u0=u0, u1=u1, v0=v0, v1=v1, origin_local=pair_org, ct_vol=ct_vol, obs_vol=obs_vol,
                    voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
                )
                surf_b = t1_101._extract_midplane_surface(
                    wid=nb_w, pts_full=nb_wc["pts"], nrm_full=nb_wc["nrm"], dmid_full=nb_wc["dmid"], obs_full=nb_wc["obs2"], ct2_full=nb_wc["ct2"],
                    u0=nu0, u1=nu1, v0=nv0, v1=nv1, origin_local=pair_org, ct_vol=ct_vol, obs_vol=obs_vol,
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
                splits = evaluate_repaired_strip_and_target_locality_splits(surf_a, surf_b, proj_ab, proj_ba, comp_mask, pair_shape)
                b1_norm = evaluate_normalized_b1_signed_distortion_and_stencil(surf_a, surf_b, proj_ab, comp_mask)

                # Accumulate global audit counters & B1 4-row table
                sa_aud = splits["repaired_strip_split"]["audit"]
                max_shared_vox_strip = max(max_shared_vox_strip, int(sa_aud["shared_input_voxels"]))
                max_oof_points = max(max_oof_points, int(sa_aud["outside_frame_points_a"]), int(sa_aud["outside_frame_points_b"]))
                for ak in ("Raw_CT+Distinct_Outside_Lobe", "MaskNorm_DoG+Distinct_Outside_Lobe"):
                    la = splits["target_locality_split"][ak]
                    if la is not None:
                        max_shared_vox_loc = max(max_shared_vox_loc, int(la["audit"]["shared_input_voxels"]))

                ba_acc = b1_norm_agg[band_id]
                for kf in ("n_valid", "original_negative", "hand_negative", "hand_near_zero"):
                    ba_acc[kf] += int(b1_norm[kf])
                for grp in ("clipped", "other"):
                    for kf in ("total", "negative", "near_zero", "positive"):
                        ba_acc[grp][kf] += int(b1_norm[grp][kf])
                for kf, val in b1_norm["other_negative_stencil_audit"].items():
                    ba_acc["other_negative_stencil_audit"][kf] += int(val)

                pair_key = "|".join(sorted((f"trk_{wid:03d}", nb_tid)))
                dog_arm = two_dir["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]
                if dog_arm["discordant_forward_pass_reverse_fail"]:
                    rs = splits["repaired_strip_split"]["MaskNorm_DoG+Distinct_Outside_Lobe"]
                    discordant_dog_cases.append({
                        "component_id": comp_id, "band_id": band_id, "side": side, "neighbor_track_id": nb_tid,
                        "reverse_reasons": dog_arm["reverse_reasons"],
                        "repaired_strip_fit_two_dir_pass": None if rs is None else rs["fit_two_dir_pass"],
                        "repaired_strip_frozen_res_zncc": None if rs is None else rs["reserved_full_zncc"],
                        "repaired_strip_target_raw_px": None if rs is None else rs["reserved_target_raw_px"],
                    })

                ledger_rows.append({
                    "component_id": comp_id, "band_id": band_id, "track_id": f"trk_{wid:03d}", "side": side,
                    "neighbor_track_id": nb_tid, "unordered_track_pair": pair_key, "indexed": True,
                    "unindexed_reason": None, "component_px": int(two_dir["component_px"]),
                    "full_patch_arms": two_dir["arms"],
                    "repaired_strip_split": splits["repaired_strip_split"],
                    "target_locality_split": splits["target_locality_split"],
                    "b1_normalized": b1_norm,
                })

                # Companion addendum: Jacobian halo physical area on the 10 verified sides + D candidates
                if v2_s["registration_stratum"] == "verified_registered":
                    app_shift = tuple(float(x) for x in v2_s["applied_shift_uv_px"])
                    s_nb_lite = pilot_mod._extract_local_track_surface(
                        wid=nb_w, pts_full=nb_wc["pts"], nrm_full=nb_wc["nrm"], dmid_full=nb_wc["dmid"], obs_full=nb_wc["obs2"],
                        ct2_full=nb_wc["ct2"], u0=nu0, u1=nu1, v0=nv0, v1=nv1, origin_local=a_origin_glob,
                        ct_vol=ct_vol, p3d_vol=p3d_vol, obs_vol=obs_vol, voxel_um=voxel_um, tissue_tau=tissue_tau, full_stack_17=False,
                    )
                    proj_pr_a = project_neighbor_to_target_physical_grid(
                        dense_self_mid, s_nb_lite, max_search_um=350.0, max_tangential_um=120.0,
                        b_artificial_border_mask=bm, allow_nearest_fallback_in_fit=False,
                    )
                    ub_pr, vb_pr, ok_pr = compose_registered_neighbor_coords_uv(proj_pr_a["ub0_map"], proj_pr_a["vb0_map"], proj_pr_a["proj_valid_mask"], app_shift, s_nb_lite.shape_uv)
                    halo_p35 = build_physical_3d_sheet_halo(dense_self_mid, comp_mask, radius_um=35.0)
                    nb_al_pr = pilot_mod._extract_aligned_neighbor_surface(
                        nb_w=nb_w, nb_wc=nb_wc, nu0=nu0, nu1=nu1, nv0=nv0, nv1=nv1,
                        ub_reg_local=ub_pr, vb_reg_local=vb_pr, reg_valid=ok_pr, origin_local=a_origin_glob,
                        ct_vol=ct_vol, p3d_vol=p3d_vol, obs_vol=obs_vol, voxel_um=voxel_um, tissue_tau=tissue_tau,
                        sample_mask_2d=comp_mask_d1 | halo_p35,
                    )
                    b3_pr = b3_max_contributor_attribution_dual(sparse_self, nb_al_pr, comp_mask, a_shape_local, shift_uv_px=(0.0, 0.0), window_half_vx=2.0, backend="rust")
                    ver_nb_prod[side] = nb_al_pr
                    b3_by_side[side] = b3_pr
                    side_outcomes[side] = "verified_registered"
                    halo_jacobian_rows.append({
                        "band_id": band_id, "component_id": comp_id, "side": side,
                        **compute_halo_nominal_and_jacobian_physical_areas(sparse_self, nb_al_pr, comp_mask, halo_p35),
                    })
                else:
                    side_outcomes[side] = "failed_registration"

            jpr = compute_component_joint_exclusivity(sparse_self, comp_mask, a_shape_local, ver_nb_prod, side_outcomes=side_outcomes)
            frozen_same_op = float(jpr["frozen_p95_same_op"]) if jpr["frozen_p95_same_op"] is not None else float(v2_row["archived_bilat_p95"])
            new_elig = bool(jpr["ownership_eligible"])
            comp_geom_lookup[comp_id] = {"track_id": f"trk_{wid:03d}", "b3_by_side": b3_by_side, "n_ids": n_ids, "voxel_um": voxel_um}
            cands_after.append(op10a.CandidateComponent(
                component_id=comp_id, block_id=f"blk_{band_id}", band_id=band_id, track_id=f"trk_{wid:03d}",
                pitch_um=voxel_um, center_zyx_vx=tuple(float(v) for v in (center_3d_glob - all_pts_min)),
                area_mm2=float(v2_row["area_mm2"]), frozen_score=frozen_same_op,
                exclusive_score=float(jpr["joint_exclusive_p95"]) if (new_elig and jpr["joint_exclusive_p95"] is not None) else None,
                review_disposition=str(v2_row["a7_disposition"]), neighbor_track_ids=dict(n_ids),
            ))

            if (ci + 1) % 9 == 0 or (ci + 1) == len(selected_props):
                print(f"[r10.3] {band_id} progress: {ci+1}/36 ({time.perf_counter()-t_start:.1f}s)", flush=True)

        del vp, p3d_vol, ct_vol, obs_vol, wrap_cache, wrap_mid4_trees
        gc.collect()

    # Exact-inverse 24-patch real-CT elastic-warp benchmark v2
    print(f"[r10.3] Running exact-inverse real-CT elastic-warp benchmark v2 (n={len(real_ct_warp_patches)})...", flush=True)
    warp_v2 = evaluate_realct_known_local_distortion_benchmark_v2(real_ct_warp_patches, seed=42)
    assert warp_v2["total_target_px"] == 54038 and warp_v2["total_observable_valid_px"] == 53826
    assert warp_v2["max_inverse_residual_px"] < 1e-11
    assert abs(warp_v2["arms"]["Raw_CT+Distinct_Outside_Lobe"]["corrected_median_of_target_medians_um"] - 14.681) <= 0.002
    assert abs(warp_v2["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["corrected_median_of_target_medians_um"] - 14.876) <= 0.002

    # Assert exact normalized B1 4-row table matches Ada's check_transfer.json
    exp_b1 = {
        "PHerc0800_B04": {"clipped": (26464, 14629, 46545), "other": (6393, 1, 202175)},
        "PHerc0813_B02": {"clipped": (4659, 451, 9225), "other": (2580, 0, 148363)},
    }
    for bid, groups in exp_b1.items():
        for grp, (en, ez, ep) in groups.items():
            got = b1_norm_agg[bid][grp]
            assert (got["negative"], got["near_zero"], got["positive"]) == (en, ez, ep), f"B1 mismatch {bid}/{grp}: {got}"

    assert max_shared_vox_strip == 0 and max_shared_vox_loc == 0 and max_oof_points == 0

    # Companion addendum: full 5-invariant D nomination shuffle check
    wire_bidirectional_symmetric_links(cands_after, comp_geom_lookup)
    d_full_inv = verify_d_full_nomination_shuffle_invariance(cands_after, budgets=(240.0, 360.0, 480.0), n_perms=10, base_seed=42)
    assert d_full_inv["invariant"] is True and d_full_inv["mismatches"] == 0

    # Summarize full-patch dual-denominator cycles, repaired strip split, target locality & regressions
    full_patch_summary: dict[str, Any] = {}
    strip_summary: dict[str, Any] = {}
    locality_summary: dict[str, Any] = {}
    for bid in ("PHerc0800_B04", "PHerc0813_B02"):
        idx_r = [r for r in ledger_rows if r["band_id"] == bid and r["indexed"]]
        fp_b: dict[str, Any] = {}
        for arm in ("Raw_CT+Distinct_Outside_Lobe", "MaskNorm_DoG+Distinct_Outside_Lobe"):
            fwd_p = [r for r in idx_r if r["full_patch_arms"][arm]["forward_identifiable"]]
            two_p = [r for r in idx_r if r["full_patch_arms"][arm]["two_direction_identifiable"]]
            cnt_two = Counter(r["component_id"] for r in two_p)
            fp_b[arm] = {
                "n_indexed": len(idx_r),
                "n_forward_pass": len(fwd_p),
                "n_two_dir_pass": len(two_p),
                "two_dir_rejection_rate": round(1.0 - len(two_p) / max(1, len(idx_r)), 4),
                "components_both_sides_two_dir": sum(1 for v in cnt_two.values() if v == 2),
                "distinct_unordered_pairs_two_dir": len({r["unordered_track_pair"] for r in two_p}),
                "cycle_conditioned_on_forward": {
                    "denom": len(fwd_p),
                    "med_comp_med_um": _med([r["full_patch_arms"][arm]["diagnostic_roundtrip_component"]["median_um"] for r in fwd_p if r["full_patch_arms"][arm]["diagnostic_roundtrip_component"]]),
                    "p95_gt_40um": sum(1 for r in fwd_p if r["full_patch_arms"][arm]["diagnostic_roundtrip_component"] and r["full_patch_arms"][arm]["diagnostic_roundtrip_component"]["p95_gt_40um"]),
                },
                "cycle_conditioned_on_two_dir": {
                    "denom": len(two_p),
                    "med_comp_med_um": _med([r["full_patch_arms"][arm]["diagnostic_roundtrip_component"]["median_um"] for r in two_p if r["full_patch_arms"][arm]["diagnostic_roundtrip_component"]]),
                    "p95_gt_40um": sum(1 for r in two_p if r["full_patch_arms"][arm]["diagnostic_roundtrip_component"] and r["full_patch_arms"][arm]["diagnostic_roundtrip_component"]["p95_gt_40um"]),
                },
            }
        # Separate paired DoG - Raw deltas on common forward vs common two-dir sets!
        sh_fwd = [r for r in idx_r if r["full_patch_arms"]["Raw_CT+Distinct_Outside_Lobe"]["forward_identifiable"] and r["full_patch_arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["forward_identifiable"]]
        sh_two = [r for r in idx_r if r["full_patch_arms"]["Raw_CT+Distinct_Outside_Lobe"]["two_direction_identifiable"] and r["full_patch_arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["two_direction_identifiable"]]
        d_fwd = [r["full_patch_arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["diagnostic_roundtrip_component"]["median_um"] - r["full_patch_arms"]["Raw_CT+Distinct_Outside_Lobe"]["diagnostic_roundtrip_component"]["median_um"] for r in sh_fwd]
        d_two = [r["full_patch_arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["diagnostic_roundtrip_component"]["median_um"] - r["full_patch_arms"]["Raw_CT+Distinct_Outside_Lobe"]["diagnostic_roundtrip_component"]["median_um"] for r in sh_two]
        fp_b["paired_dog_minus_raw_common_forward"] = {"n": len(sh_fwd), "dog_lower_count": sum(1 for d in d_fwd if d < 0), "median_delta_um": round(float(np.median(d_fwd)), 5) if d_fwd else None}
        fp_b["paired_dog_minus_raw_common_two_dir"] = {"n": len(sh_two), "dog_lower_count": sum(1 for d in d_two if d < 0), "median_delta_um": round(float(np.median(d_two)), 5) if d_two else None}
        full_patch_summary[bid] = fp_b

        # Repaired strip split & target locality summaries
        for target_dict, split_key in ((strip_summary, "repaired_strip_split"), (locality_summary, "target_locality_split")):
            sb: dict[str, Any] = {}
            for arm in ("Raw_CT+Distinct_Outside_Lobe", "MaskNorm_DoG+Distinct_Outside_Lobe"):
                evs = [r[split_key][arm] for r in idx_r if r[split_key].get(arm) is not None]
                passes = [e for e in evs if e["fit_two_dir_pass"]]
                full_p_map = [r["full_patch_arms"][arm]["two_direction_identifiable"] for r in idx_r if r[split_key].get(arm) is not None]
                fp_tp = sum(1 for fp_ok, e in zip(full_p_map, evs) if fp_ok and e["fit_two_dir_pass"])
                fp_tf = sum(1 for fp_ok, e in zip(full_p_map, evs) if fp_ok and (not e["fit_two_dir_pass"]))
                ff_tp = sum(1 for fp_ok, e in zip(full_p_map, evs) if (not fp_ok) and e["fit_two_dir_pass"])
                ff_tf = sum(1 for fp_ok, e in zip(full_p_map, evs) if (not fp_ok) and (not e["fit_two_dir_pass"]))
                refusals = Counter(e["refusal_stage"] for e in evs if not e["fit_two_dir_pass"])
                tar_status = Counter(e["target_support_status"] for e in passes)
                int_ver = Counter(e["reserved_target_int_local"]["verdict"] for e in passes if e["reserved_target_int_local"] is not None)
                sub_ver = Counter(e["reserved_target_sub_local"]["verdict"] for e in passes if e["reserved_target_sub_local"] is not None)
                sb[arm] = {
                    "n_evaluated": len(evs),
                    "n_unavailable_split": len(idx_r) - len(evs),
                    "fit_two_dir_pass": len(passes),
                    "transitions_vs_full_patch": {"full_pass_fit_pass": fp_tp, "full_pass_fit_fail": fp_tf, "full_fail_fit_pass": ff_tp, "both_fail": ff_tf},
                    "refusal_stages": dict(refusals),
                    "max_shared_input_voxels": max((int(e["audit"]["shared_input_voxels"]) for e in evs), default=0),
                    "fit_pass_med_reserved_full_zncc": _med([e["reserved_full_zncc"] for e in passes]),
                    "fit_pass_with_target_raw_gt0": sum(1 for e in passes if e["reserved_target_raw_px"] > 0),
                    "fit_pass_with_target_joint_ge16": sum(1 for e in passes if e["reserved_target_joint_px"] >= 16),
                    "fit_pass_with_target_joint_ge64": sum(1 for e in passes if e["reserved_target_joint_px"] >= 64),
                    "fit_pass_med_reserved_target_zncc_min64": _med([e["reserved_target_zncc_min64"] for e in passes]),
                    "fit_pass_target_cycle_available": sum(1 for e in passes if e["reserved_target_cycle_available"]),
                    "fit_pass_target_cycle_unavailable": sum(1 for e in passes if not e["reserved_target_cycle_available"]),
                    "fit_pass_med_reserved_target_cycle_um": _med([e["reserved_target_3d_cycle_median_um"] for e in passes]),
                    "target_support_statuses_among_pass": dict(tar_status),
                    "int_local_verdicts_among_pass_ge64": dict(int_ver),
                    "sub_local_verdicts_among_pass_ge64": dict(sub_ver),
                }
            target_dict[bid] = sb

    # Explicit regression table for the 5 B04 overlaps and 2 B04 out-of-frame sides
    led_by_key = {(r["component_id"], r["side"]): r for r in ledger_rows}
    reg_table = []
    for tag, keys_list in (("shared_input_overlap", REGRESSION_OVERLAPS), ("outside_a_frame", REGRESSION_OOF)):
        for cid, side in keys_list:
            pre = ada_t_by_key[(cid, side)]
            post = led_by_key[(cid, side)]
            st_a = post["repaired_strip_split"]["audit"]
            reg_table.append({
                "regression_type": tag,
                "component_id": cid,
                "side": side,
                "pre_shared_input_voxels": int(pre["shared_input_voxels"]),
                "pre_shared_native_proj_b_px": int(pre["shared_native_projection_b_pixels"]),
                "pre_outside_a_frame_b_pts": int(pre["outside_a_frame_used_b_points"]),
                "post_shared_input_voxels": int(st_a["shared_input_voxels"]),
                "post_shared_native_proj_b_px": int(st_a["shared_native_projection_b_pixels"]),
                "post_outside_frame_b_pts": int(st_a["outside_frame_points_b"]),
                "post_strip_dog_fit_two_dir_pass": None if post["repaired_strip_split"]["MaskNorm_DoG+Distinct_Outside_Lobe"] is None else post["repaired_strip_split"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["fit_two_dir_pass"],
            })

    # Regression case B04 W12 cc0034
    cc34 = {}
    for side in ("plus_side", "minus_side"):
        r = led_by_key[("PHerc0800_B04_w12_cc0034", side)]
        dg = r["full_patch_arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]
        rs = r["repaired_strip_split"]["MaskNorm_DoG+Distinct_Outside_Lobe"]
        cc34[side] = {
            "full_two_dir_pass": dg["two_direction_identifiable"],
            "full_rev_reasons": dg["reverse_reasons"],
            "repaired_strip_fit_two_dir_pass": None if rs is None else rs["fit_two_dir_pass"],
            "repaired_strip_shared_vox": r["repaired_strip_split"]["audit"]["shared_input_voxels"],
            "repaired_strip_frozen_res_zncc": None if rs is None else rs["reserved_full_zncc"],
            "repaired_strip_target_raw_px": None if rs is None else rs["reserved_target_raw_px"],
        }

    # Save ledger JSON & CSV
    p_led_json = OUT_DIR / "round10_3_side_ledger_144.json"
    led_payload = {
        "schema_version": "round10_3_registration_side_ledger_v1",
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "frozen_constants": FROZEN_ROUND10_1_CONSTANTS,
        "rows": ledger_rows,
    }
    p_led_json.write_text(json.dumps(led_payload, indent=2), encoding="utf-8")

    p_led_csv = OUT_DIR / "round10_3_side_ledger_144.csv"
    fields = [
        "component_id", "band_id", "track_id", "side", "neighbor_track_id", "indexed",
        "full_raw_2dir", "full_dog_2dir", "strip_shared_vox", "strip_oof_b",
        "strip_dog_fit_pass", "strip_dog_res_full_zncc", "strip_dog_tar_raw_px",
        "loc_shared_vox_dog", "loc_dog_fit_pass", "loc_dog_tar_joint_px", "loc_dog_tar_zncc_min64",
        "b1_other_neg", "b1_other_pos",
    ]
    with p_led_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in ledger_rows:
            if not r["indexed"]:
                w.writerow({"component_id": r["component_id"], "band_id": r["band_id"], "track_id": r["track_id"], "side": r["side"], "neighbor_track_id": "", "indexed": False})
                continue
            sd = r["repaired_strip_split"]["MaskNorm_DoG+Distinct_Outside_Lobe"] or {}
            ld = r["target_locality_split"]["MaskNorm_DoG+Distinct_Outside_Lobe"] or {}
            w.writerow({
                "component_id": r["component_id"], "band_id": r["band_id"], "track_id": r["track_id"],
                "side": r["side"], "neighbor_track_id": r["neighbor_track_id"], "indexed": True,
                "full_raw_2dir": r["full_patch_arms"]["Raw_CT+Distinct_Outside_Lobe"]["two_direction_identifiable"],
                "full_dog_2dir": r["full_patch_arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["two_direction_identifiable"],
                "strip_shared_vox": r["repaired_strip_split"]["audit"]["shared_input_voxels"],
                "strip_oof_b": r["repaired_strip_split"]["audit"]["outside_frame_points_b"],
                "strip_dog_fit_pass": sd.get("fit_two_dir_pass", ""),
                "strip_dog_res_full_zncc": sd.get("reserved_full_zncc", ""),
                "strip_dog_tar_raw_px": sd.get("reserved_target_raw_px", ""),
                "loc_shared_vox_dog": ld.get("audit", {}).get("shared_input_voxels", ""),
                "loc_dog_fit_pass": ld.get("fit_two_dir_pass", ""),
                "loc_dog_tar_joint_px": ld.get("reserved_target_joint_px", ""),
                "loc_dog_tar_zncc_min64": ld.get("reserved_target_zncc_min64", ""),
                "b1_other_neg": r["b1_normalized"]["other"]["negative"],
                "b1_other_pos": r["b1_normalized"]["other"]["positive"],
            })

    wall_s = round(time.perf_counter() - t_start, 3)
    summary_payload = {
        "schema_version": "round10_3_registration_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "wall_s": wall_s,
        "peak_rss_mb": pilot_mod._get_process_peak_rss_mb(),
        "wave10_locked_code_digest": pilot_mod.w10.compute_runner_code_digest(),
        "project_head": _git_head(REPO_ROOT),
        "villa_head": _git_head(REPO_ROOT / "external/villa"),
        "rust_status": vesuvius_fast_status(),
        "global_invariants": {
            "max_shared_input_voxels_strip_137": max_shared_vox_strip,
            "max_shared_input_voxels_locality_137": max_shared_vox_loc,
            "max_outside_frame_points_137": max_oof_points,
        },
        "realct_known_elastic_warp_v2": warp_v2,
        "synthetic_and_paired_boundary_benchmark": synth_bench,
        "full_patch_dual_denominator_summary": full_patch_summary,
        "discordant_dog_distinct_cases": discordant_dog_cases,
        "regression_case_cc0034": cc34,
        "regression_5_overlaps_and_2_oof": reg_table,
        "repaired_strip_split_summary": strip_summary,
        "target_locality_split_summary": locality_summary,
        "b1_normalized_signed_distortion_table": b1_norm_agg,
        "b1_orientation_convention_controls": b1_controls,
        "companion_hygiene_addendum": {
            "halo_3d_euclidean_nominal_vs_jacobian_areas": halo_jacobian_rows,
            "d_full_nomination_shuffle_invariance_10perms": d_full_inv,
        },
    }
    p_sum = OUT_DIR / "round10_3_registration_summary.json"
    p_sum.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    p_png = OUT_DIR / "round10_3_registration_diagnostics.png"
    _render_diagnostics_png(p_png, synth_bench["seed42102_paired_boundary_stress"]["table"], strip_summary, b1_norm_agg, locality_summary)

    # Report Markdown
    md = [
        "# Round 10.3 — Exact Truth, 0-Shared Fit-Only Splits, Target Locality & Normalized `B1`",
        "",
        f"- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU:** `0.00 CU` · **Wall:** `{wall_s:.1f} s` · **Peak RSS:** `{summary_payload['peak_rss_mb']} MiB`",
        f"- **Global invariants across `137/137` indexed sides:** max shared strip voxels=`{max_shared_vox_strip}`, max shared locality voxels=`{max_shared_vox_loc}`, max out-of-frame points=`{max_oof_points}`.",
        "",
        "## 1. Exact Inverse-Warp Benchmark (`y - d(y) = x`, `n=24`, `53,826/54,038` observable px)",
        f"- Max inverse residual: `{warp_v2['max_inverse_residual_px']:.3e} px`; max reference shift change: `{warp_v2['max_reference_change_um']} µm`.",
        "| Method | Orig Med | Exact Med | Med >25 µm | p95 >25 µm | Wrong Kept (Patch / Int / Sub) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for arm in ("Raw_CT+Distinct_Outside_Lobe", "MaskNorm_DoG+Distinct_Outside_Lobe"):
        a = warp_v2["arms"][arm]
        c = a["controls"]
        md.append(f"| `{arm}` | {a['original_median_of_target_medians_um']} µm | {a['corrected_median_of_target_medians_um']} µm | {a['target_med_gt_25um']}/24 | {a['target_p95_gt_25um']}/24 | {c['patch_only']['wrong_kept']}/{c['patch_only']['kept']} · {c['integer_local']['wrong_kept']}/{c['integer_local']['kept']} · {c['subpixel_local']['wrong_kept']}/{c['subpixel_local']['kept']} |")

    md.extend([
        "",
        "## 2. Seed-42102 Paired Boundary Stress (`256` correlated conditions/method)",
        "| Target-Flank Δ | Raw Int (WK / CB) | Raw Sub (WK / CB) | DoG Int (WK / CB) | DoG Sub (WK / CB) |",
        "|---|---:|---:|---:|---:|",
    ])
    for rk in ("0um", "20um", "28um", "40um"):
        tr = synth_bench["seed42102_paired_boundary_stress"]["table"][rk]
        rw, dg = tr["raw"], tr["dog"]
        md.append(f"| `{rk}` | {rw['int_wrong_kept']}/{rw['wrong_n']} · {rw['int_correct_blocked']}/{rw['correct_n']} | {rw['sub_wrong_kept']}/{rw['wrong_n']} · {rw['sub_correct_blocked']}/{rw['correct_n']} | {dg['int_wrong_kept']}/{dg['wrong_n']} · {dg['int_correct_blocked']}/{dg['correct_n']} | {dg['sub_wrong_kept']}/{dg['wrong_n']} · {dg['sub_correct_blocked']}/{dg['correct_n']} |")

    md.extend([
        "",
        "## 3. Full-Patch Coverage & Dual-Denominator Cycles (`Raw` vs `DoG`, Distinct)",
        "| Band | Arm | Fwd Pass | 2-Dir Pass | Both Sides | Pairs | Cycle (Fwd denom) | Cycle (2-Dir denom) |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ])
    for bid in ("PHerc0800_B04", "PHerc0813_B02"):
        for arm in ("Raw_CT+Distinct_Outside_Lobe", "MaskNorm_DoG+Distinct_Outside_Lobe"):
            d = full_patch_summary[bid][arm]
            cf, ct = d["cycle_conditioned_on_forward"], d["cycle_conditioned_on_two_dir"]
            md.append(f"| `{bid}` | `{arm}` | {d['n_forward_pass']}/{d['n_indexed']} | {d['n_two_dir_pass']}/{d['n_indexed']} | {d['components_both_sides_two_dir']} | {d['distinct_unordered_pairs_two_dir']} | {cf['med_comp_med_um']} µm ({cf['p95_gt_40um']}/{cf['denom']} >40) | {ct['med_comp_med_um']} µm ({ct['p95_gt_40um']}/{ct['denom']} >40) |")

    md.extend([
        "",
        "## 4. Repaired 0-Shared Fit-Only Strip Transfer (`DoG`)",
        "| Band | Fit Pass | Full→Fit (P→P / P→F / F→P / F→F) | Med Res ZNCC | Target Raw>0 | Target Joint≥64 | Target Cycle Avail |",
        "|---|---:|---|---:|---:|---:|---:|",
    ])
    for bid in ("PHerc0800_B04", "PHerc0813_B02"):
        s = strip_summary[bid]["MaskNorm_DoG+Distinct_Outside_Lobe"]
        tr = s["transitions_vs_full_patch"]
        md.append(f"| `{bid}` | {s['fit_two_dir_pass']}/{s['n_evaluated']} | {tr['full_pass_fit_pass']} / {tr['full_pass_fit_fail']} / {tr['full_fail_fit_pass']} / {tr['both_fail']} | {s['fit_pass_med_reserved_full_zncc']} | {s['fit_pass_with_target_raw_gt0']} | {s['fit_pass_with_target_joint_ge64']} | {s['fit_pass_target_cycle_available']}/{s['fit_two_dir_pass']} |")

    md.extend([
        "",
        "## 5. Target-Locality 0-Shared Flank-Only Test (`Raw` & `DoG`)",
        "| Band | Arm | Flank Pass | Target Raw>0 | Target Joint≥16 | Target Joint≥64 | Med Target ZNCC (≥64) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for bid in ("PHerc0800_B04", "PHerc0813_B02"):
        for arm in ("Raw_CT+Distinct_Outside_Lobe", "MaskNorm_DoG+Distinct_Outside_Lobe"):
            l = locality_summary[bid][arm]
            md.append(f"| `{bid}` | `{arm}` | {l['fit_two_dir_pass']}/{l['n_evaluated']} | {l['fit_pass_with_target_raw_gt0']} | {l['fit_pass_with_target_joint_ge16']} | {l['fit_pass_with_target_joint_ge64']} | {l['fit_pass_med_reserved_target_zncc_min64']} |")

    md.extend([
        "",
        "## 6. Handedness-Normalized `B1` Signed Area Ratio (`±1e-8`)",
        "| Band & Clipping | Negative | Near Zero | Positive |",
        "|---|---:|---:|---:|",
    ])
    for bid in ("PHerc0800_B04", "PHerc0813_B02"):
        for grp in ("clipped", "other"):
            g = b1_norm_agg[bid][grp]
            md.append(f"| `{bid}` {grp} | {g['negative']} | {g['near_zero']} | {g['positive']} |")
    md.extend([
        "",
        "## 7. Companion Hygiene Addendum",
        f"- **Full 5-invariant `D` shuffle check (`10` perms, `240/360/480 s` per-band & pooled):** `invariant={d_full_inv['invariant']}`, `mismatches={d_full_inv['mismatches']}`.",
        f"- **3D Euclidean midpoint `35 µm` halo (`10` verified sides):** nominal vs integrated two-tangent Jacobian physical areas recorded in `round10_3_registration_summary.json`.",
    ])

    md_text = "\n".join(md) + "\n"
    p_md = OUT_DIR / "ROUND10_3_REGISTRATION_REPORT.md"
    p_md.write_text(md_text, encoding="utf-8")

    pilot_mod.assert_coordinate_free_outputs(summary_payload, [md_text, p_led_csv.read_text(encoding="utf-8")])
    pilot_mod.assert_coordinate_free_outputs(led_payload, [md_text])

    # Comprehensive direct + transitive source SHA-256 lock
    src_files = (
        "src/vesuvius_lab/round10_3_registration.py",
        "src/vesuvius_lab/round10_2_registration.py",
        "src/vesuvius_lab/round10_2_companion.py",
        "src/vesuvius_lab/round10_1_b1_b2.py",
        "src/vesuvius_lab/round10_1_companion_hygiene.py",
        "src/vesuvius_lab/round10_integration.py",
        "src/vesuvius_lab/turn10a_operators.py",
        "src/vesuvius_lab/turn10b_operators.py",
        "src/vesuvius_lab/rust_accel.py",
        "scripts/run_round10_3_registration_isolated.py",
        "scripts/run_round10_1_b1_b2_isolated.py",
        "scripts/run_round10_1_companion_hygiene.py",
        "scripts/run_round10_local_realct_dev_pilot.py",
        "tests/test_round10_3_registration_corrections.py",
        "crates/vesuvius_fast/Cargo.toml",
        "crates/vesuvius_fast/src/lib.rs",
        ".venv/Lib/site-packages/vesuvius_fast/vesuvius_fast.pyd",
        "reports/round10_2_registration/manifest.json",
        "reports/round10_2_companion/manifest.json",
    )
    src_hashes = {rel: _sha256(REPO_ROOT / rel) for rel in src_files}
    out_files = (p_led_json, p_led_csv, p_sum, p_md, p_png)
    manifest = {
        "schema_version": "round10_3_registration_manifest_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "project_head": summary_payload["project_head"],
        "villa_head": summary_payload["villa_head"],
        "wave10_locked_code_digest": summary_payload["wave10_locked_code_digest"],
        "cloud_cu_spent": 0.0,
        "seeds": {"landmarks_and_warps_and_shuffle": 42, "paired_boundary_stress": 42102},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(),
            "vesuvius_fast": summary_payload["rust_status"],
        },
        "exact_commands": [
            '& "c:\\projectVesuvius\\.venv\\Scripts\\python.exe" -B scripts/run_round10_3_registration_isolated.py'
        ],
        "prior_pack_plotting_change_audit": {
            "pack": "reports/round10_2_registration",
            "change": "Panel B y-axis ylim widened from (0, 118) to (0, 134) so 100% bar label clears legend; zero JSON/CSV/data changes.",
            "pre_polish_script_sha256": "2e60dbcb05d4c3d1e059bf87d66bb96606e3f3aa691783c9fa7e0275e40865c8",
            "post_polish_script_sha256": "c159713597361a835a22a5b8d4ee7bad4ab790f31b11d7dd77a825af3657ba2f",
            "pre_polish_png_sha256": "5068a00978600aad83e6fcd630503cbd8f1edcf26c55e0d3b6ed2dea14fa8570",
            "post_polish_png_sha256": "e8414fb4e5d39acce127a3e4c480e89981f0b53cb33ca4c42345dadcf98bc327",
        },
        "source_sha256": src_hashes,
        "direct_and_transitive_source_sha256": src_hashes,
        "output_sha256": {p.name: _sha256(p) for p in out_files},
    }
    p_man = OUT_DIR / "manifest.json"
    p_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for p in (*out_files, p_man):
        shutil.copy2(p, PACK_DIR / p.name)

    (PACK_DIR / "00_NOTE_TO_ADA_ROUND10_3_REGISTRATION.md").write_text(
        "# Note to Ada — Round 10.3 Local Registration Corrections & Companion Addendum\n\n"
        "21 December 2026 · Private · `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · `0.00 CU`\n\n"
        "Implements every correction from `ADA_ROUND10_2_REVIEW.md` in new versioned files "
        "(zero historical edits, zero threshold tuning, zero ownership changes, zero cloud spend):\n"
        "1. Exact inverse-warp truth (`y - d(y) = x`) with Jacobian non-uniqueness checks + local guard separating early refusals, missing local maxima, weak evidence, and contradiction.\n"
        "2. Family 3 renamed `median_of_case_p95_*`, Family 9 paired identical-flank correct controls, and exact Seed-42102 256-condition stress table.\n"
        "3. Common two-surface bounding frame (`0` out-of-frame pts), cross-sheet 3D trilinear voxel trimming, strict permitted-corner reprojection (`0` shared voxels across `137/137` sides), fit-only decisions freezing transforms before reserve/target scoring, regression table on all `5` B04 overlaps & `2` out-of-frame sides, and target-locality flank-only split.\n"
        "4. Handedness-normalized `B1` 4-row table matching `check_transfer.json` + 5-way derivative-stencil audit + synthetic identity/inversion controls.\n"
        "5. Companion addendum: `3d_euclidean_midpoint_radius_35um` nominal vs integrated two-tangent Jacobian physical areas (`10` verified sides) + full 5-invariant `D` shuffle check (`10` perms).\n",
        encoding="utf-8",
    )
    print(f"[r10.3] DONE in {wall_s:.2f}s | max_shared_strip={max_shared_vox_strip} max_shared_loc={max_shared_vox_loc} max_oof={max_oof_points} | outputs -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
