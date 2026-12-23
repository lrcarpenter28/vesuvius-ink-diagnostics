"""Round 10.4 Isolated Runner — Target-Locality Path Parity, Full-Context Reserve & Censoring (`0.00 CU`).

Executes all four items from `reports/round10_3_ada_review/ADA_ROUND10_3_REVIEW.md` strictly in
new versioned files with ZERO edits to any historical file, live Co-Scientist pack, or manifest lock:
  - `reports/round10_4_registration/`
  - `scratch/ada_round10_4_registration_pack/`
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
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_round10_1_b1_b2_isolated as t1_101  # noqa: E402
import run_round10_local_realct_dev_pilot as pilot_mod  # noqa: E402
from vesuvius_lab.round10_1_b1_b2 import FROZEN_ROUND10_1_CONSTANTS  # noqa: E402
from vesuvius_lab.round10_3_registration import compute_common_two_surface_frame  # noqa: E402
from vesuvius_lab.round10_4_registration import (  # noqa: E402
    build_locality_domain_with_availability_audit,
    compute_exact_finite_reserve_radii_px,
    evaluate_locality_domain_with_same_mask_raw_comparators,
    replay_24_warps_three_paths,
    replay_family9_split_three_paths,
    replay_seed42102_boundary_stress_flank_only,
    run_borrowed_context_unrelated_target_benchmark,
)
from vesuvius_lab.round10_integration import project_neighbor_to_target_physical_grid  # noqa: E402
from vesuvius_lab.rust_accel import vesuvius_fast_status  # noqa: E402

REPLAY_DIR = pilot_mod.REPLAY_DIR
V2_AUDIT_JSON = REPO_ROOT / "reports/round10_realct_dev_pilot/round10_corrected_per_component_audit.json"
R10_3_CHECK_JSON = REPO_ROOT / "reports/round10_3_ada_review/check_return.json"
OUT_DIR = REPO_ROOT / "reports/round10_4_registration"
PACK_DIR = REPO_ROOT / "scratch/ada_round10_4_registration_pack"


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def _med(xs: list[Any]) -> float | None:
    vals = [float(x) for x in xs if x is not None and np.isfinite(float(x))]
    return round(float(np.median(vals)), 4) if vals else None


def _summarize_real_arm(rows: list[dict[str, Any]], split_key: str, arm_key: str) -> dict[str, Any]:
    items = [r[split_key][arm_key] for r in rows]
    passes = [x for x in items if x["fit_two_dir_pass"]]
    meas = [x for x in passes if x.get("target_support_status") == "measurable_ge64"]
    refusals = Counter(x.get("refusal_stage") for x in items if not x["fit_two_dir_pass"])
    sup_st = Counter(x.get("target_support_status") for x in passes)
    int_oc = Counter(x["int_local"]["outcome"] for x in meas)
    sub_oc = Counter(x["sub_local"]["outcome"] for x in meas)
    edge_pk = sum(1 for x in meas if x["int_local"]["search_box_edge_peak"])
    nan_pk = sum(1 for x in meas if x["int_local"]["nan_support_edge_peak"])
    cens_pk = sum(1 for x in meas if x["int_local"]["peak_censored"])
    contra_edge = sum(1 for x in meas if x["sub_local"]["contradiction_is_censored_edge"])
    dir_sh = [x["target_view_voxel_sharing"]["direct_center_shared_voxels"] for x in meas if x.get("target_view_voxel_sharing")]
    pw_fr = [x["target_view_voxel_sharing"]["pointwise_shared_frac"] for x in meas if x.get("target_view_voxel_sharing")]
    flt_sh = [x["target_view_voxel_sharing"]["filter_footprint_shared_voxels"] for x in meas if x.get("target_view_voxel_sharing") and x["target_view_voxel_sharing"].get("filter_footprint_shared_voxels") is not None]
    agree_ids = [r["component_id"] for r in rows if r[split_key][arm_key]["fit_two_dir_pass"] and r[split_key][arm_key].get("target_support_status") == "measurable_ge64" and r[split_key][arm_key]["sub_local"]["outcome"] == "agreement"]
    both_nb = sum(1 for v in Counter(agree_ids).values() if v == 2)
    return {
        "n_indexed": len(rows),
        "fit_two_dir_pass": len(passes),
        "refusal_stages": dict(refusals),
        "measurable_ge64": len(meas),
        "support_statuses_among_pass": dict(sup_st),
        "filtered_lt64_among_pass": sum(1 for x in passes if x.get("postfilter_target_px", 0) < 64),
        "filtered_zero_among_pass": sum(1 for x in passes if x.get("postfilter_target_px", 0) == 0),
        "int_outcomes_among_measurable": dict(int_oc),
        "sub_outcomes_among_measurable": dict(sub_oc),
        "sub_agreement_sides": int(sub_oc.get("agreement", 0)),
        "sub_agreement_both_neighbors_comps": both_nb,
        "search_box_edge_peaks_among_measurable": edge_pk,
        "nan_support_edge_peaks_among_measurable": nan_pk,
        "peak_censored_among_measurable": cens_pk,
        "contradictions_on_censored_edge_sub": contra_edge,
        "med_target_zncc_among_measurable": _med([x.get("target_zncc_min64") for x in meas]),
        "med_joint_retained_frac_among_measurable": _med([x.get("joint_retained_frac_of_original") for x in meas]),
        "target_view_sharing_among_measurable": {
            "n_nonzero_direct_center": sum(1 for v in dir_sh if v > 0),
            "med_direct_center_shared_voxels": _med(dir_sh),
            "max_direct_center_shared_voxels": max(dir_sh) if dir_sh else 0,
            "med_pointwise_shared_frac": _med(pw_fr),
            "n_nonzero_filter_footprint": sum(1 for v in flt_sh if v > 0),
            "med_filter_footprint_shared_voxels": _med(flt_sh),
        },
    }


def _render_diagnostics_png(
    out_path: Path,
    warp_sum: Mapping[str, Any],
    bc_sum: Mapping[str, Any],
    real_sum: Mapping[str, Any],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6), dpi=150)
    fig.patch.set_facecolor("#fafafa")

    # Panel A: 24 Real-CT Known Warps — Subpixel Outcome on the 2 Wrong Proposals per Path
    ax = axes[0, 0]
    w_keys = [
        ("Full-patch\nDoG", "full_patch_reference::MaskNorm_DoG"),
        ("Strict\nDoG", "strict_target_only_flank::MaskNorm_DoG"),
        ("Full-Ctx\nDoG", "full_context_buffered_flank::MaskNorm_DoG"),
        ("Full-Ctx\nRaw@DoG", "full_context_buffered_flank::Raw_CT_at_same_DoG_proposal"),
    ]
    xa = np.arange(len(w_keys))
    abs_v = [warp_sum["paths"][k]["subpixel_local"]["wrong_absent_support"] for _, k in w_keys]
    cau_v = [warp_sum["paths"][k]["subpixel_local"]["wrong_caught_or_blocked_weak_contra"] for _, k in w_keys]
    kep_v = [warp_sum["paths"][k]["subpixel_local"]["wrong_kept_agreement"] for _, k in w_keys]
    cen_v = [warp_sum["paths"][k]["subpixel_local"]["wrong_censored_boundary"] for _, k in w_keys]
    ax.bar(xa - 0.27, abs_v, 0.17, label="Absent support", color="#a0aec0")
    ax.bar(xa - 0.09, cau_v, 0.17, label="Caught (weak/contra)", color="#2f855a")
    ax.bar(xa + 0.09, cen_v, 0.17, label="Censored edge", color="#d69e2e")
    ax.bar(xa + 0.27, kep_v, 0.17, label="Wrong kept (agree)", color="#c53030")
    ymax_a = max(3.0, max(abs_v + cau_v + kep_v + cen_v))
    for i in range(len(w_keys)):
        for off, arr in ((-0.27, abs_v), (-0.09, cau_v), (0.09, cen_v), (0.27, kep_v)):
            ax.text(i + off, arr[i] + 0.08, f"{arr[i]}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for lbl, _ in w_keys], fontsize=8.4)
    ax.set_ylim(0, ymax_a * 1.55)
    ax.set_ylabel("Wrong Proposals (count)")
    ax.set_title("A. 24 Real-CT Known Warps — Subpixel Outcome on Wrong Shifts", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.4, ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Borrowed-Context Unrelated Target (224x224, pooled across pitches = 32 draws/size)
    ax = axes[0, 1]
    sizes = (14, 24)
    xb = np.arange(2)
    def _fa_pct(side_px: int, scenario: str, arm_k: str) -> float:
        sub = [v[scenario][arm_k]["sub"] for v in bc_sum["cells"].values() if v["target_side_px"] == side_px]
        return 100.0 * sum(x["false_acceptance_agreement"] for x in sub) / max(1, sum(x["n"] for x in sub))
    b_series = [
        (-0.27, "Strict DoG (match ctx)", [_fa_pct(s, "unrelated_target_matching_context", "strict_target_only_flank::MaskNorm_DoG") for s in sizes], "#a0aec0"),
        (-0.09, "Full-Ctx DoG (match ctx)", [_fa_pct(s, "unrelated_target_matching_context", "full_context_buffered_flank::MaskNorm_DoG") for s in sizes], "#c53030"),
        (0.09, "Full-Ctx Raw@DoG (match ctx)", [_fa_pct(s, "unrelated_target_matching_context", "full_context_buffered_flank::Raw_CT_at_same_DoG_proposal") for s in sizes], "#2b6cb0"),
        (0.27, "Full-Ctx DoG (unrel ctx)", [_fa_pct(s, "unrelated_target_and_unrelated_context", "full_context_buffered_flank::MaskNorm_DoG") for s in sizes], "#2f855a"),
    ]
    max_b = 10.0
    for off, lab, vals, col in b_series:
        max_b = max(max_b, max(vals))
        bars = ax.bar(xb + off, vals, 0.17, label=lab, color=col)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 1.0, f"{hv:.0f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(xb)
    ax.set_xticklabels(["14×14 target\n(196 px, n=32)", "24×24 target\n(576 px, n=32)"], fontsize=8.8)
    ax.set_ylim(0, max(50.0, max_b * 1.48))
    ax.set_ylabel("False-Accept Agreement Rate (%)")
    ax.set_title("B. Borrowed-Context Unrelated Target (Seed 42104, Subpixel)", fontsize=10, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Real-CT 137-Side DoG Flank Passes & Measurability (Strict vs Full-Context)
    ax = axes[1, 0]
    bands = ["PHerc0800_B04", "PHerc0813_B02"]
    xc = np.arange(2)
    c_series = [
        (-0.27, "Strict DoG meas ≥64", [real_sum[b]["strict_target_only_locality"]["MaskNorm_DoG"]["measurable_ge64"] for b in bands], "#90cdf4"),
        (-0.09, "Full-Ctx DoG meas ≥64", [real_sum[b]["full_context_buffered_locality"]["MaskNorm_DoG"]["measurable_ge64"] for b in bands], "#2b6cb0"),
        (0.09, "Full-Ctx DoG edge pk", [real_sum[b]["full_context_buffered_locality"]["MaskNorm_DoG"]["search_box_edge_peaks_among_measurable"] for b in bands], "#d69e2e"),
        (0.27, "Full-Ctx DoG sub agree", [real_sum[b]["full_context_buffered_locality"]["MaskNorm_DoG"]["sub_agreement_sides"] for b in bands], "#2f855a"),
    ]
    max_c = 10.0
    for off, lab, vals, col in c_series:
        max_c = max(max_c, max(vals))
        bars = ax.bar(xc + off, vals, 0.17, label=lab, color=col)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.7, f"{int(hv)}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xc)
    ax.set_xticklabels(bands, fontsize=9)
    ax.set_ylim(0, max(36.0, max_c * 1.45))
    ax.set_ylabel("Indexed Sides")
    ax.set_title("C. Real-CT DoG Target Measurability: Strict vs Full-Context", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.4, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel D: Full-Context Real-CT Same-Mask Comparison (Subpixel Outcomes)
    ax = axes[1, 1]
    d_arms = [
        ("B04 DoG", "PHerc0800_B04", "MaskNorm_DoG"),
        ("B04 Raw@DoG", "PHerc0800_B04", "Raw_CT_at_same_DoG_proposal"),
        ("B02 DoG", "PHerc0813_B02", "MaskNorm_DoG"),
        ("B02 Raw@DoG", "PHerc0813_B02", "Raw_CT_at_same_DoG_proposal"),
    ]
    xd = np.arange(4)
    ag_v = [real_sum[b]["full_context_buffered_locality"][a]["sub_outcomes_among_measurable"].get("agreement", 0) for _, b, a in d_arms]
    wk_v = [real_sum[b]["full_context_buffered_locality"][a]["sub_outcomes_among_measurable"].get("weak_evidence", 0) for _, b, a in d_arms]
    cn_v = [real_sum[b]["full_context_buffered_locality"][a]["sub_outcomes_among_measurable"].get("contradiction", 0) for _, b, a in d_arms]
    ce_v = [real_sum[b]["full_context_buffered_locality"][a]["sub_outcomes_among_measurable"].get("censored_boundary", 0) for _, b, a in d_arms]
    max_d = 10.0
    for off, lab, vals, col in ((-0.27, "Agreement", ag_v, "#2f855a"), (-0.09, "Weak (<0.15)", wk_v, "#a0aec0"), (0.09, "Contradiction", cn_v, "#c53030"), (0.27, "Censored edge", ce_v, "#d69e2e")):
        max_d = max(max_d, max(vals))
        bars = ax.bar(xd + off, vals, 0.17, label=lab, color=col)
        for bar in bars:
            hv = bar.get_height()
            if hv > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.5, f"{int(hv)}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(xd)
    ax.set_xticklabels([l for l, _, _ in d_arms], fontsize=8.4)
    ax.set_ylim(0, max(28.0, max_d * 1.45))
    ax.set_ylabel("Measurable Sides (joint ≥64 px)")
    ax.set_title("D. Full-Context Real-CT Same-Proposal Subpixel Outcomes", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.4, ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Round 10.4 — Flank-Only Path Parity, Full-Context Reserves & Borrowed-Context Risk (0.00 CU)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    v2_data = json.loads(V2_AUDIT_JSON.read_text(encoding="utf-8"))
    v2_by_id = {r["component_id"]: r for r in v2_data["rows"]}
    r10_3_chk = json.loads(R10_3_CHECK_JSON.read_text(encoding="utf-8"))

    print("[r10.4] Running Family 9 split replay (seed=42)...", flush=True)
    fam9 = replay_family9_split_three_paths(seed=42)
    print("[r10.4] Running Seed-42102 flank-only stress (128x128 & 224x224)...", flush=True)
    stress_128 = replay_seed42102_boundary_stress_flank_only(seed=42102, canvas_size=128, include_full_patch_ref=True)
    stress_224 = replay_seed42102_boundary_stress_flank_only(seed=42102, canvas_size=224, include_full_patch_ref=True)
    print("[r10.4] Running Borrowed-Context Unrelated-Target Benchmark (seed=42104, 224x224)...", flush=True)
    borrowed_ctx = run_borrowed_context_unrelated_target_benchmark(seed=42104, canvas_size=224, draws_per_cell=16)

    # Assert exact parity of full-patch Seed-42102 128x128 vs Ada check_guard
    s28_r = stress_128["table"]["28um"]["full_patch_reference::Raw_CT"]
    s28_d = stress_128["table"]["28um"]["full_patch_reference::MaskNorm_DoG"]
    assert s28_r["int"]["wrong_kept_agreement"] == 6 and s28_r["sub"]["wrong_kept_agreement"] == 0
    assert s28_d["int"]["wrong_kept_agreement"] == 7 and s28_d["int"]["correct_caught_or_blocked_weak_contra"] == 11
    assert s28_d["sub"]["wrong_kept_agreement"] == 4 and s28_d["sub"]["correct_caught_or_blocked_weak_contra"] == 5

    ledger_rows: list[dict[str, Any]] = []
    real_ct_warp_patches: list[dict[str, Any]] = []
    max_shared_fit_res = 0
    max_oof = 0

    for spec in pilot_mod.BAND_SPECS:
        band_id = str(spec["band_id"])
        voxel_um = float(spec["voxel_um"])
        rad_d = compute_exact_finite_reserve_radii_px(voxel_um, use_dog_context=True)
        rad_r = compute_exact_finite_reserve_radii_px(voxel_um, use_dog_context=False)
        archive_npz = REPLAY_DIR / str(spec["archive_npz"])
        exact_dir = REPLAY_DIR / str(spec["exact_shards"])
        print(f"[r10.4] === {band_id} (r_dog={rad_d['r_dog_px']}, r_full_b={rad_d['full_context_r_b_on_a_px']}) ===", flush=True)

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

            if ci < 12:
                pts_p = wc["pts"][u0:u1, v0:v1].astype(np.float64)
                obs_p = wc["obs2"][u0:u1, v0:v1] & np.all(np.isfinite(pts_p), axis=-1)
                a_org = np.floor(np.min(pts_p[obs_p], axis=0) - 28.0).astype(np.int64).astype(np.float64)
                sa_w = t1_101._extract_midplane_surface(
                    wid=wid, pts_full=wc["pts"], nrm_full=wc["nrm"], dmid_full=wc["dmid"], obs_full=wc["obs2"], ct2_full=wc["ct2"],
                    u0=u0, u1=u1, v0=v0, v1=v1, origin_local=a_org, ct_vol=ct_vol, obs_vol=obs_vol,
                    voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
                )
                real_ct_warp_patches.append({
                    "component_id": comp_id, "band_id": band_id, "pitch_um": voxel_um,
                    "ct_mid": sa_w.ct_stack[:, :, 0].copy(), "valid_mask": sa_w.valid_surface_2d.copy(), "comp_mask": comp_mask.copy(),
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
                        "neighbor_track_id": None, "indexed": False, "unindexed_reason": v2_s.get("reason"),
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
                proj_ab = project_neighbor_to_target_physical_grid(surf_a, surf_b, max_search_um=350.0, max_tangential_um=120.0, b_artificial_border_mask=bm, allow_nearest_fallback_in_fit=False)
                proj_ba = project_neighbor_to_target_physical_grid(surf_b, surf_a, max_search_um=350.0, max_tangential_um=120.0, allow_nearest_fallback_in_fit=False)

                dom_sd = build_locality_domain_with_availability_audit(surf_a, surf_b, proj_ab, proj_ba, comp_mask, pair_shape, r_a_px=rad_d["strict_r_a_px"], r_b_on_a_px=rad_d["strict_r_b_on_a_px"])
                dom_sr = build_locality_domain_with_availability_audit(surf_a, surf_b, proj_ab, proj_ba, comp_mask, pair_shape, r_a_px=rad_r["strict_r_a_px"], r_b_on_a_px=rad_r["strict_r_b_on_a_px"])
                dom_fc = build_locality_domain_with_availability_audit(surf_a, surf_b, proj_ab, proj_ba, comp_mask, pair_shape, r_a_px=rad_d["full_context_r_a_px"], r_b_on_a_px=rad_d["full_context_r_b_on_a_px"])

                sd_out = evaluate_locality_domain_with_same_mask_raw_comparators(surf_a, surf_b, proj_ab, proj_ba, dom_sd, comp_mask, pair_shape, eval_dog=True, eval_raw=False)
                sr_out = evaluate_locality_domain_with_same_mask_raw_comparators(surf_a, surf_b, proj_ab, proj_ba, dom_sr, comp_mask, pair_shape, eval_dog=False, eval_raw=True)
                fc_out = evaluate_locality_domain_with_same_mask_raw_comparators(surf_a, surf_b, proj_ab, proj_ba, dom_fc, comp_mask, pair_shape, eval_dog=True, eval_raw=True, eval_raw_at_dog_proposal=True)

                for aud in (dom_sd["audit"], dom_sr["audit"], dom_fc["audit"]):
                    max_shared_fit_res = max(max_shared_fit_res, int(aud["shared_input_voxels"]))
                    max_oof = max(max_oof, int(aud["outside_frame_points_a"]), int(aud["outside_frame_points_b"]))

                ledger_rows.append({
                    "component_id": comp_id, "band_id": band_id, "track_id": f"trk_{wid:03d}", "side": side,
                    "neighbor_track_id": nb_tid, "indexed": True, "component_px": int(np.sum(comp_mask)),
                    "strict_target_only_locality": {
                        "dog_audit": dom_sd["audit"],
                        "dog_availability": dom_sd["availability_audit"],
                        "raw_audit": dom_sr["audit"],
                        "MaskNorm_DoG": sd_out["MaskNorm_DoG"],
                        "Raw_CT": sr_out["Raw_CT_on_same_context_masks"],
                    },
                    "full_context_buffered_locality": {
                        "audit": dom_fc["audit"],
                        "availability": dom_fc["availability_audit"],
                        "MaskNorm_DoG": fc_out["MaskNorm_DoG"],
                        "Raw_CT_on_same_context_masks": fc_out["Raw_CT_on_same_context_masks"],
                        "Raw_CT_at_same_DoG_proposal": fc_out["Raw_CT_at_same_DoG_proposal"],
                    },
                })

            if (ci + 1) % 9 == 0 or (ci + 1) == len(selected_props):
                print(f"[r10.4] {band_id} progress: {ci+1}/36 ({time.perf_counter()-t_start:.1f}s)", flush=True)

        del vp, ct_vol, obs_vol, wrap_cache, wrap_mid4_trees
        gc.collect()

    print(f"[r10.4] Replaying 24 real-CT known warps through all 3 paths (n={len(real_ct_warp_patches)})...", flush=True)
    warps_3p = replay_24_warps_three_paths(real_ct_warp_patches, seed=42)
    assert warps_3p["total_target_px"] == 54038 and warps_3p["total_observable_valid_px"] == 53826
    assert warps_3p["analytic_contraction_proven_all"] is True and warps_3p["max_analytic_l_inf_row_sum_bound"] < 0.205
    assert max_shared_fit_res == 0 and max_oof == 0

    real_summary: dict[str, Any] = {}
    for bid in ("PHerc0800_B04", "PHerc0813_B02"):
        idx_b = [r for r in ledger_rows if r["band_id"] == bid and r["indexed"]]
        real_summary[bid] = {
            "strict_target_only_locality": {
                "Raw_CT": _summarize_real_arm(idx_b, "strict_target_only_locality", "Raw_CT"),
                "MaskNorm_DoG": _summarize_real_arm(idx_b, "strict_target_only_locality", "MaskNorm_DoG"),
            },
            "full_context_buffered_locality": {
                "MaskNorm_DoG": _summarize_real_arm(idx_b, "full_context_buffered_locality", "MaskNorm_DoG"),
                "Raw_CT_on_same_context_masks": _summarize_real_arm(idx_b, "full_context_buffered_locality", "Raw_CT_on_same_context_masks"),
                "Raw_CT_at_same_DoG_proposal": _summarize_real_arm(idx_b, "full_context_buffered_locality", "Raw_CT_at_same_DoG_proposal"),
            },
        }
        # Exact parity assertions vs Ada Round 10.3 check_return.json!
        ref_b = r10_3_chk["bands"][bid]
        sr_raw = real_summary[bid]["strict_target_only_locality"]["Raw_CT"]
        sr_dog = real_summary[bid]["strict_target_only_locality"]["MaskNorm_DoG"]
        assert sr_raw["fit_two_dir_pass"] == ref_b["raw"]["flank"] and sr_raw["measurable_ge64"] == ref_b["raw"]["measured"]
        assert sr_dog["fit_two_dir_pass"] == ref_b["dog"]["flank"] and sr_dog["measurable_ge64"] == ref_b["dog"]["measured"]
        assert sr_dog["search_box_edge_peaks_among_measurable"] == ref_b["dog"]["edge_peaks"]
        assert sr_dog["filtered_lt64_among_pass"] == ref_b["dog"]["filtered_lt64"]
        assert sr_dog["filtered_zero_among_pass"] == ref_b["dog"]["filtered_zero"]

    # Explicit recheck table on B02 W01 cc0046 & W02 cc0054 (preserving frozen v2 status!)
    elig_recheck = []
    for cid in ("PHerc0813_B02_w01_cc0046", "PHerc0813_B02_w02_cc0054"):
        for r in ledger_rows:
            if r["component_id"] == cid and r["indexed"]:
                st_d = r["strict_target_only_locality"]["MaskNorm_DoG"]
                fc_d = r["full_context_buffered_locality"]["MaskNorm_DoG"]
                fc_r = r["full_context_buffered_locality"]["Raw_CT_at_same_DoG_proposal"]
                elig_recheck.append({
                    "component_id": cid, "side": r["side"], "frozen_v2_status": "preserved_eligible_ambiguous_development",
                    "orig_px": r["component_px"],
                    "strict_dog_fit_pass": st_d["fit_two_dir_pass"], "strict_dog_postfilter_px": st_d["postfilter_target_px"],
                    "full_ctx_dog_fit_pass": fc_d["fit_two_dir_pass"], "full_ctx_dog_postfilter_px": fc_d["postfilter_target_px"],
                    "full_ctx_dog_joint_px": fc_d["joint_target_px_at_proposal"], "full_ctx_dog_sub_outcome": fc_d["sub_local"]["outcome"],
                    "full_ctx_dog_zncc": fc_d["target_zncc_min64"], "full_ctx_raw_at_dog_sub_outcome": fc_r["sub_local"]["outcome"],
                })

    p_led_json = OUT_DIR / "round10_4_side_ledger_144.json"
    led_payload = {
        "schema_version": "round10_4_registration_side_ledger_v1",
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "frozen_constants": FROZEN_ROUND10_1_CONSTANTS,
        "rows": ledger_rows,
    }
    p_led_json.write_text(json.dumps(led_payload, indent=2), encoding="utf-8")

    p_led_csv = OUT_DIR / "round10_4_side_ledger_144.csv"
    fields = [
        "component_id", "band_id", "track_id", "side", "neighbor_track_id", "indexed",
        "strict_dog_pass", "strict_dog_post_px", "strict_dog_joint_px", "strict_dog_sub_outcome", "strict_dog_edge_pk",
        "fc_shared_vox", "fc_dog_pass", "fc_dog_post_px", "fc_dog_joint_px", "fc_dog_sub_outcome", "fc_dog_edge_pk",
        "fc_dog_tv_dir_shared", "fc_raw_at_dog_sub_outcome",
    ]
    with p_led_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in ledger_rows:
            if not r["indexed"]:
                w.writerow({"component_id": r["component_id"], "band_id": r["band_id"], "track_id": r["track_id"], "side": r["side"], "neighbor_track_id": "", "indexed": False})
                continue
            sd = r["strict_target_only_locality"]["MaskNorm_DoG"]
            fd = r["full_context_buffered_locality"]["MaskNorm_DoG"]
            fr = r["full_context_buffered_locality"]["Raw_CT_at_same_DoG_proposal"]
            tvs = fd.get("target_view_voxel_sharing") or {}
            w.writerow({
                "component_id": r["component_id"], "band_id": r["band_id"], "track_id": r["track_id"],
                "side": r["side"], "neighbor_track_id": r["neighbor_track_id"], "indexed": True,
                "strict_dog_pass": sd["fit_two_dir_pass"], "strict_dog_post_px": sd["postfilter_target_px"],
                "strict_dog_joint_px": sd["joint_target_px_at_proposal"], "strict_dog_sub_outcome": sd["sub_local"]["outcome"],
                "strict_dog_edge_pk": sd["int_local"]["search_box_edge_peak"],
                "fc_shared_vox": r["full_context_buffered_locality"]["audit"]["shared_input_voxels"],
                "fc_dog_pass": fd["fit_two_dir_pass"], "fc_dog_post_px": fd["postfilter_target_px"],
                "fc_dog_joint_px": fd["joint_target_px_at_proposal"], "fc_dog_sub_outcome": fd["sub_local"]["outcome"],
                "fc_dog_edge_pk": fd["int_local"]["search_box_edge_peak"],
                "fc_dog_tv_dir_shared": tvs.get("direct_center_shared_voxels", ""),
                "fc_raw_at_dog_sub_outcome": fr["sub_local"]["outcome"],
            })

    wall_s = round(time.perf_counter() - t_start, 3)
    summary_payload = {
        "schema_version": "round10_4_registration_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "wall_s": wall_s,
        "peak_rss_mb": pilot_mod._get_process_peak_rss_mb(),
        "wave10_locked_code_digest": pilot_mod.w10.compute_runner_code_digest(),
        "project_head": _git_head(REPO_ROOT),
        "villa_head": _git_head(REPO_ROOT / "external/villa"),
        "rust_status": vesuvius_fast_status(),
        "global_invariants": {"max_shared_fit_reserve_voxels_137": max_shared_fit_res, "max_outside_frame_points_137": max_oof},
        "replay_24_warps_three_paths": warps_3p,
        "family9_split_three_paths": fam9,
        "seed42102_flank_only_128x128": stress_128,
        "seed42102_flank_only_224x224": stress_224,
        "borrowed_context_unrelated_target_seed42104": borrowed_ctx,
        "real_ct_137_side_summary": real_summary,
        "b02_eligible_comps_recheck": elig_recheck,
    }
    p_sum = OUT_DIR / "round10_4_registration_summary.json"
    p_sum.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    p_png = OUT_DIR / "round10_4_registration_diagnostics.png"
    _render_diagnostics_png(p_png, warps_3p, borrowed_ctx, real_summary)

    md = [
        "# Round 10.4 — Flank-Only Path Parity, Full-Context Reserves & Borrowed-Context Risk",
        "",
        f"- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU:** `0.00 CU` · **Wall:** `{wall_s:.1f} s` · **Peak RSS:** `{summary_payload['peak_rss_mb']} MiB`",
        f"- **Global fit/reserve invariants (`137/137` sides):** max shared voxels=`{max_shared_fit_res}`, max out-of-frame pts=`{max_oof}`.",
        f"- **Exact sinusoidal contraction bound (`24` warps):** max `L_∞` row sum=`{warps_3p['max_analytic_l_inf_row_sum_bound']} < 0.205 < 1.0` (`53,826/54,038` observable px, max resid `{warps_3p['max_inverse_residual_px']:.3e} px`).",
        "",
        "## 1. 24 Real-CT Known Warps Across All 3 Paths (Subpixel Local Check)",
        "| Path :: Arm | Med Err | Early Ref | Wrong (Abs / Cau / Cen / Kept) | Correct (Abs / Blk / Cen / Kept) |",
        "|---|---:|---:|---|---|",
    ]
    for pk, pv in warps_3p["paths"].items():
        sb = pv["subpixel_local"]
        md.append(f"| `{pk}` | {pv['median_of_target_medians_um']} µm | {sb['early_refusal']} | {sb['wrong_absent_support']} / {sb['wrong_caught_or_blocked_weak_contra']} / {sb['wrong_censored_boundary']} / {sb['wrong_kept_agreement']} | {sb['correct_absent_support']} / {sb['correct_caught_or_blocked_weak_contra']} / {sb['correct_censored_boundary']} / {sb['correct_kept_agreement']} |")

    md.extend([
        "",
        "## 2. Real-CT 137-Side Target Measurability & Outcomes (`Strict` vs `Full-Context`)",
        "| Band | Path :: Arm | Pass | Meas ≥64 | Filt <64 | Edge Pk | Agree (Both Nb) | Contra | Weak | Cens Edge |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ])
    for bid in ("PHerc0800_B04", "PHerc0813_B02"):
        for sk in ("strict_target_only_locality", "full_context_buffered_locality"):
            for ak, d in real_summary[bid][sk].items():
                so = d["sub_outcomes_among_measurable"]
                md.append(f"| `{bid}` | `{sk.split('_')[0]}::{ak}` | {d['fit_two_dir_pass']} | {d['measurable_ge64']} | {d['filtered_lt64_among_pass']} | {d['search_box_edge_peaks_among_measurable']} | {d['sub_agreement_sides']} ({d['sub_agreement_both_neighbors_comps']}) | {so.get('contradiction', 0)} | {so.get('weak_evidence', 0)} | {so.get('censored_boundary', 0)} |")

    md.extend([
        "",
        "## 3. Borrowed-Context Unrelated Target (`224×224`, Seed 42104, Subpixel False-Accept %)",
        "| Target Size | Strict DoG (Match Ctx) | Full-Ctx DoG (Match Ctx) | Full-Ctx Raw@DoG (Match Ctx) | Full-Ctx DoG (Unrel Ctx) |",
        "|---|---:|---:|---:|---:|",
    ])
    for sz in (14, 24):
        def _fa_str(sc: str, ak: str) -> str:
            ss = [v[sc][ak]["sub"] for v in borrowed_ctx["cells"].values() if v["target_side_px"] == sz]
            fa = sum(x["false_acceptance_agreement"] for x in ss)
            nn = sum(x["n"] for x in ss)
            return f"{fa}/{nn} ({100.0*fa/max(1,nn):.1f}%)"
        md.append(f"| `{sz}×{sz}` | {_fa_str('unrelated_target_matching_context', 'strict_target_only_flank::MaskNorm_DoG')} | {_fa_str('unrelated_target_matching_context', 'full_context_buffered_flank::MaskNorm_DoG')} | {_fa_str('unrelated_target_matching_context', 'full_context_buffered_flank::Raw_CT_at_same_DoG_proposal')} | {_fa_str('unrelated_target_and_unrelated_context', 'full_context_buffered_flank::MaskNorm_DoG')} |")

    md_text = "\n".join(md) + "\n"
    p_md = OUT_DIR / "ROUND10_4_REGISTRATION_REPORT.md"
    p_md.write_text(md_text, encoding="utf-8")

    pilot_mod.assert_coordinate_free_outputs(summary_payload, [md_text, p_led_csv.read_text(encoding="utf-8")])
    pilot_mod.assert_coordinate_free_outputs(led_payload, [md_text])

    src_files = (
        "src/vesuvius_lab/round10_4_registration.py",
        "src/vesuvius_lab/round10_3_registration.py",
        "src/vesuvius_lab/round10_2_registration.py",
        "src/vesuvius_lab/round10_1_b1_b2.py",
        "src/vesuvius_lab/round10_integration.py",
        "src/vesuvius_lab/turn10a_operators.py",
        "src/vesuvius_lab/rust_accel.py",
        "scripts/run_round10_4_registration_isolated.py",
        "scripts/run_round10_1_b1_b2_isolated.py",
        "scripts/run_round10_local_realct_dev_pilot.py",
        "tests/test_round10_4_registration_locality.py",
        "crates/vesuvius_fast/Cargo.toml",
        "crates/vesuvius_fast/src/lib.rs",
        ".venv/Lib/site-packages/vesuvius_fast/vesuvius_fast.pyd",
        "reports/round10_3_registration/manifest.json",
        "reports/round10_3_ada_review/check_return.json",
    )
    src_hashes = {rel: _sha256(REPO_ROOT / rel) for rel in src_files}
    out_files = (p_led_json, p_led_csv, p_sum, p_md, p_png)
    manifest = {
        "schema_version": "round10_4_registration_manifest_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "project_head": summary_payload["project_head"],
        "villa_head": summary_payload["villa_head"],
        "wave10_locked_code_digest": summary_payload["wave10_locked_code_digest"],
        "cloud_cu_spent": 0.0,
        "seeds": {"warps_and_family9": 42, "boundary_stress": 42102, "borrowed_context": 42104},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(),
            "vesuvius_fast": summary_payload["rust_status"],
        },
        "exact_commands": ['& "c:\\projectVesuvius\\.venv\\Scripts\\python.exe" -B scripts/run_round10_4_registration_isolated.py'],
        "source_sha256": src_hashes,
        "direct_and_transitive_source_sha256": src_hashes,
        "output_sha256": {p.name: _sha256(p) for p in out_files},
    }
    p_man = OUT_DIR / "manifest.json"
    p_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for p in (*out_files, p_man):
        shutil.copy2(p, PACK_DIR / p.name)

    (PACK_DIR / "00_NOTE_TO_ADA_ROUND10_4_REGISTRATION.md").write_text(
        "# Note to Ada — Round 10.4 Target-Locality Path Parity & Full-Context Reserve Audit\n\n"
        "21 December 2026 · Private · `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · `0.00 CU`\n\n"
        "Implements all 4 items from `ADA_ROUND10_3_REVIEW.md` in new versioned files (zero historical edits, "
        "zero threshold tuning, zero ownership changes, live Co-Scientist pack untouched):\n"
        "1. Unified flank-only replay of the 24 real-CT warps, split Family 9 (`unrelated` vs `discordant_shift` + paired controls), "
        "and Seed-42102 (`128×128` exact & `224×224` matched-halo) with 6-state outcome separation.\n"
        "2. Full-context buffered reserve (`r_a=26/24`, `r_b=56/52`) vs strict target-only comparator, keeping all context contributors "
        "out of fitting, scoring only target centers, plus same-context-mask & same-frozen-DoG-proposal Raw CT comparators and "
        "the Seed-42104 borrowed-context unrelated-target benchmark.\n"
        "3. Explicit prefilter/postfilter/joint target support waterfall, `±14 px` / NaN-border censored-peak flags (exact `9/41` parity on strict DoG), "
        "and direct/pointwise/filter-footprint target-view shared-voxel audits at actual proposals.\n"
        "4. Analytic sinusoidal `L_∞` row-sum contraction bound (`< 0.205 < 1.0`) and local grid-determinant relabeling.\n",
        encoding="utf-8",
    )
    print(f"[r10.4] DONE in {wall_s:.2f}s | max_shared_fit_res={max_shared_fit_res} max_oof={max_oof} | outputs -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
