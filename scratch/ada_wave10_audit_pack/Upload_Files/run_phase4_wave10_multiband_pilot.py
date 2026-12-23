"""Phase 4 Wave 10 — Multi-Band Lower-2/3 Discovery Pilot (Turn-9A + Turn-9B Integration).

Staged, pre-launch auditable Colab G4 runner implementing the full Round 9A/9B verified pipeline:
  1. Explicit Axial-Zone & T9-D Calibration Firewall (`--axial-zone lower_two_thirds` default):
       - Sweeps the previously unscouted lower-2/3 `[0, floor(2*Z/3))` (2x taller than the
         upper-1/3 evaluation zone swept in Waves 4-9; 106.1 mm on PHerc0813, 140.0 mm on PHerc0800)
         with hard `audit_training_region` verification on every crop.
       - Hard-blocks fitting T9-D scroll-local empirical nulls on `z >= safe_reserved_z_start`.
  2. Stage-0 Live Stitched Known-Ink Positive Control (`--stage0-known-ink-control PHerc1447`):
       - Sweeps 1 full stitched `38 mm x 5.53 mm` lower-2/3 ribbon on `PHerc1447` through the exact
         Stage-00 -> T9-A void gate -> Tier-1 FusionV2-b20 -> H5A-3 -> T9-B -> T9-D -> Tier-2 zoom
         pipeline before spending CU on unread `PHerc0813` + `PHerc0800`.
  3. T9-A Adaptive Multi-Band Planner + 3-State Void-Skip Gate + Live 10% Rejected-Cube Audit:
       - `plan_multiband_axial_sweeps` (CT-only axial intactness profile, non-overlapping bands).
       - `gate_cube_for_ink_inference` (`KEEP` / `UNCERTAIN_PASS_THROUGH` / `SKIP`) before `AtlasMiniH`;
         10% deterministic audit sample of `SKIP` cubes runs full Tier-1 sheet inference and
         auto-disables void skipping for remaining bands on that scroll if any audited `SKIP` cube
         triggers a coherent sheet false-skip (`p99 >= 0.45` and `frac05 >= 0.002`).
  4. Tier-1 Single-Model `fusion_v2_b20_3reader` Screening + Tier-2 Top-K Escalation:
       - Grounded in our 32-cube Stage-0 real-CT gate (`fusion_v2_b20_3reader` undefeated on
         matched-recall FPR `0.3733` vs `0.3803`). Tier-1 skips H7C-3 splats across non-escalated
         bands (~35-40% Pass-3/Stage-II speedup); Tier-2 runs H7C-3(T3-3) + read-only T9-F
         `compute_phase_dipole_fringe_map_3d` (`0 B` SHA-256 mutation) on top-ranked/flagged wraps.
  5. T9-B `score_interwrap_decorrelated_prose_v2` + `"WAVE-10"` `validate_ribbon_diagnostics` QA +
     Leave-One-Band-Out (`LOBO`) Cross-Fitted T9-D Scroll-Local Empirical-Null / EVT + `N_eff` FDR.
  6. Offline `--dry-run-synthetic` mode (`0 CU`, `< 5 s`) verifying every firewall and state transition.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
if str(_SCRIPT_DIR.parent / "src") not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR.parent / "src"))

from vesuvius_lab.phase3_3d_scout import (
    compute_coarse_scroll_foreground_mask,
    fit_elliptical_radial_guide,
    get_catalog_scroll_center_yx,
    get_ribbon_grid_origins,
    plan_wave10_ribbon_band,
)
from vesuvius_lab.prize_3d_compliance import (
    RESERVED_SCROLL_INDEX,
    audit_3d_crop_size,
    audit_training_region,
    normalize_scroll_id,
)
from vesuvius_lab.turn9a_operators import (
    assert_coordinate_free_payload,
    classify_unsupervised_ct_stratum,
    fit_scroll_empirical_null,
    gate_cube_for_ink_inference,
    plan_multiband_axial_sweeps,
    score_cluster_fdr_qvalues,
    score_interwrap_decorrelated_prose_v2,
    validate_ribbon_diagnostics,
)
from vesuvius_lab.turn9b_operators import (
    assert_coordinate_free_dict,
    compute_phase_dipole_fringe_map_3d,
)

DEFAULT_WAVE10_PILOT_SCROLLS: tuple[str, ...] = ("PHerc0813", "PHerc0800")
WAVE10_HEADER_TAG: str = "WAVE-10"


# =============================================================================
# 1. PRIZE & STATISTICAL FIREWALL HELPERS (TESTABLE AT 0 CU)
# =============================================================================


def enforce_t9d_axial_zone_firewall(
    *,
    null_axial_zone: str,
    max_z_s0_inclusive: int,
    safe_reserved_z_start: int,
    scroll: str = "",
) -> None:
    """Hard-block fitting T9-D scroll-local empirical null statistics on reserved upper-1/3 voxels."""
    if str(null_axial_zone) != "lower_two_thirds":
        raise RuntimeError(
            f"T9-D CALIBRATION FIREWALL ABORT ({scroll}): empirical null fitting requires "
            f"null_axial_zone='lower_two_thirds', got {null_axial_zone!r}. "
            "Never fit scroll-local null calibration statistics inside upper_reserved_eval!"
        )
    if int(max_z_s0_inclusive) >= int(safe_reserved_z_start):
        raise RuntimeError(
            f"T9-D CALIBRATION FIREWALL ABORT ({scroll}): max_z_s0_inclusive={max_z_s0_inclusive} "
            f">= safe_reserved_z_start={safe_reserved_z_start} enters reserved upper-1/3 holdout!"
        )


def evaluate_band_void_gate_with_audit(
    raw_cubes: Sequence[np.ndarray],
    *,
    voxel_um: float,
    scroll: str,
    band_index: int,
    audit_sample_prob: float = 0.10,
    audit_seed: int = 42,
    void_skip_disabled: bool = False,
    audit_eval_fn: Any = None,
    false_skip_p99_thr: float = 0.45,
    false_skip_frac05_thr: float = 0.002,
    device: Any = None,
) -> dict[str, Any]:
    """Run T9-A 3-state CT-only void gate across a band's cubes with live 10% rejected-cube audit.

    Returns indices to infer (`keep_or_uncertain_indices`), audited-skip results, and whether
    a detected false skip triggered `void_skip_disabled_by_audit` for subsequent bands.
    """
    keep_indices: list[int] = []
    uncertain_indices: list[int] = []
    skipped_unaudited_indices: list[int] = []
    audited_skip_indices: list[int] = []
    audit_records: list[dict[str, Any]] = []
    gate_ms_list: list[float] = []
    false_skip_detected = False

    for ci, raw in enumerate(raw_cubes):
        if void_skip_disabled:
            keep_indices.append(ci)
            continue
        res = gate_cube_for_ink_inference(
            raw,
            voxel_um=voxel_um,
            audit_sample_prob=float(audit_sample_prob),
            audit_seed=int(audit_seed),
            cube_key=f"{scroll}_b{band_index:02d}_c{ci:03d}",
            device=device,
        )
        assert not res.ct_tracking_uses_ink_input, "ZERO-INK VIOLATION in T9-A void gate!"
        gate_ms_list.append(float(res.runtime_ms))

        if res.decision == "KEEP":
            keep_indices.append(ci)
        elif res.decision == "UNCERTAIN_PASS_THROUGH":
            uncertain_indices.append(ci)
        elif res.decision == "SKIP":
            if res.selected_for_audit:
                audited_skip_indices.append(ci)
                if audit_eval_fn is not None:
                    a_out = audit_eval_fn(ci, raw)
                    s_p99 = float(a_out.get("sheet_p99", 0.0))
                    s_f05 = float(a_out.get("sheet_frac05", 0.0))
                    triggered = bool(s_p99 >= false_skip_p99_thr and s_f05 >= false_skip_frac05_thr)
                    if triggered:
                        false_skip_detected = True
                    audit_records.append(
                        {
                            "cube_idx": int(ci),
                            "skip_reason": str(res.skip_reason),
                            "intact_parenchyma_frac": round(float(res.intact_parenchyma_frac), 4),
                            "sheet_p99": round(s_p99, 4),
                            "sheet_frac05": round(s_f05, 6),
                            "false_skip_triggered": triggered,
                        }
                    )
            else:
                skipped_unaudited_indices.append(ci)
        else:
            uncertain_indices.append(ci)

    n_total = len(raw_cubes)
    n_skipped_total = len(skipped_unaudited_indices) + len(audited_skip_indices)
    return {
        "n_cubes_total": n_total,
        "n_keep": len(keep_indices),
        "n_uncertain_pass_through": len(uncertain_indices),
        "n_skip_unaudited": len(skipped_unaudited_indices),
        "n_skip_audited": len(audited_skip_indices),
        "measured_skip_fraction": round(float(n_skipped_total) / max(n_total, 1), 4),
        "effective_inferred_fraction": round(float(len(keep_indices) + len(uncertain_indices)) / max(n_total, 1), 4),
        "gate_median_ms": round(float(np.median(gate_ms_list)), 3) if gate_ms_list else 0.0,
        "infer_indices": sorted(keep_indices + uncertain_indices),
        "audited_skip_indices": audited_skip_indices,
        "audit_records": audit_records,
        "void_skip_disabled_by_audit": bool(void_skip_disabled or false_skip_detected),
        "false_skip_triggered_this_band": bool(false_skip_detected),
    }


def _extract_nonoverlapping_ct_stratified_blocks(
    p_2d: np.ndarray,
    ct_2d: np.ndarray,
    *,
    voxel_um: float,
    block_mm: float = 3.0,
) -> list[dict[str, Any]]:
    """Tile a 2D wrap map into fixed non-overlapping ~3.0 mm x 3.0 mm blocks classified strictly by CT."""
    h, w = p_2d.shape
    dx_mm = float(voxel_um) / 1000.0
    blk_px = max(24, int(round(float(block_mm) / max(dx_mm, 1e-6))))
    if h < blk_px or w < blk_px:
        blk_px = max(16, min(h, w))
    out: list[dict[str, Any]] = []
    for y0 in range(0, h - blk_px + 1, blk_px):
        for x0 in range(0, w - blk_px + 1, blk_px):
            ct_b = ct_2d[y0 : y0 + blk_px, x0 : x0 + blk_px]
            p_b = p_2d[y0 : y0 + blk_px, x0 : x0 + blk_px]
            if float(np.mean(ct_b > 2.0)) < 0.25:
                continue
            # Downsample patch modestly for fast CT-only stratum classification
            st = max(1, blk_px // 48)
            stratum = classify_unsupervised_ct_stratum(ct_b[::st, ::st], voxel_um=voxel_um * float(st))
            # Block score: upper-tail robust activation (p99 of valid papyrus pixels in block)
            valid = ct_b > 2.0
            sc = float(np.percentile(p_b[valid], 99.0)) if np.any(valid) else 0.0
            out.append({"stratum": str(stratum), "block_score": sc})
    return out


def run_lobo_scroll_t9d_fdr(
    *,
    scroll: str,
    voxel_um: float,
    scan_kev: float,
    band_records: Sequence[Mapping[str, Any]],
    null_axial_zone: str,
    max_z_s0_inclusive: int,
    safe_reserved_z_start: int,
    z_total_s0: int,
    min_stratum_blocks: int = 12,
    alpha_primary: float = 0.05,
    evt_flag_threshold: float = 1e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Leave-One-Band-Out (LOBO) cross-fitted T9-D scroll-local empirical-null / EVT + N_eff FDR.

    Each band `b` is calibrated strictly against null blocks drawn from disjoint axial bands `b' != b`
    on the same scroll (`>= 2.0 mm` axial separation, zero self-contamination). If only 1 band is
    present (e.g. Stage-0 positive control), uses a radial inner/outer wrap split (`>= 3` wrap gap)
    and flags `single_band_radial_split_null = True`.
    """
    enforce_t9d_axial_zone_firewall(
        null_axial_zone=null_axial_zone,
        max_z_s0_inclusive=max_z_s0_inclusive,
        safe_reserved_z_start=safe_reserved_z_start,
        scroll=scroll,
    )
    z_frac_max = min(float(max_z_s0_inclusive + 1) / max(float(z_total_s0), 1.0), 2.0 / 3.0)
    n_bands = len(band_records)
    if n_bands == 0:
        return {"scroll": scroll, "n_bands": 0, "band_fdr_results": [], "n_flagged_primary_by": 0, "n_flagged_evt": 0}

    band_fdr_results: list[dict[str, Any]] = []
    total_flagged_by = 0
    total_flagged_evt = 0

    for bi, brec in enumerate(band_records):
        # Gather disjoint null blocks from other bands (LOBO), or radial-split fallback if n_bands == 1
        pooled_by_stratum: dict[str, list[float]] = {"weave": [], "tear_rim": [], "fold_crest": []}
        single_band_split = False
        if n_bands >= 2:
            for bj, orec in enumerate(band_records):
                if bj == bi:
                    continue
                for blk in orec.get("null_blocks", ()):
                    pooled_by_stratum.setdefault(str(blk["stratum"]), []).append(float(blk["block_score"]))
        else:
            single_band_split = True
            blks = list(brec.get("null_blocks", ()))
            # Use the non-top-wrap half (or alternating half) as radial-disjoint null blocks
            for blk in blks[len(blks) // 3 :]:
                pooled_by_stratum.setdefault(str(blk["stratum"]), []).append(float(blk["block_score"]))

        # Clean small-stratum fallback: pool strata with < min_stratum_blocks into 'weave' so live runs never crash
        all_null_vals = [v for vs in pooled_by_stratum.values() for v in vs]
        if len(all_null_vals) < 12:
            band_fdr_results.append(
                {
                    "band_index": int(brec["band_index"]),
                    "insufficient_calibration": True,
                    "reason": f"total_disjoint_null_blocks={len(all_null_vals)}<12",
                    "single_band_radial_split_null": single_band_split,
                    "n_flagged_primary_by": 0,
                    "n_flagged_evt": 0,
                }
            )
            continue

        clean_strata: dict[str, list[float]] = {}
        fallback_strata: list[str] = []
        for s_name, vals in pooled_by_stratum.items():
            if len(vals) >= int(min_stratum_blocks):
                clean_strata[s_name] = vals
            else:
                fallback_strata.append(s_name)
        if not clean_strata:
            clean_strata["weave"] = all_null_vals
            fallback_strata = ["pooled_all_strata_into_weave"]
        elif "weave" not in clean_strata:
            clean_strata["weave"] = all_null_vals

        # Split disjoint null blocks 75/25 into fit + external held-out validation where sufficient
        fit_strata: dict[str, list[float]] = {}
        held_strata: dict[str, list[float]] = {}
        for s_name, vals in clean_strata.items():
            if len(vals) >= 40:
                cut = int(0.75 * len(vals))
                fit_strata[s_name] = vals[:cut]
                held_strata[s_name] = vals[cut:]
            else:
                fit_strata[s_name] = vals

        null_model = fit_scroll_empirical_null(
            scroll_id=f"{scroll}_lobo_b{int(brec['band_index']):02d}",
            stratum_scores=fit_strata,
            voxel_um=voxel_um,
            scan_kev=scan_kev,
            z_frac_max_sampled=z_frac_max,
            heldout_stratum_scores=held_strata if held_strata else None,
            seed=int(seed) + bi,
        )

        cands = list(brec.get("fdr_candidates", ()))
        if not cands:
            band_fdr_results.append(
                {
                    "band_index": int(brec["band_index"]),
                    "insufficient_calibration": True,
                    "reason": "no_candidates_in_band",
                    "single_band_radial_split_null": single_band_split,
                    "n_flagged_primary_by": 0,
                    "n_flagged_evt": 0,
                }
            )
            continue

        fdr = score_cluster_fdr_qvalues(
            null_model,
            cands,
            alpha_primary=float(alpha_primary),
            evt_flag_threshold=float(evt_flag_threshold),
            dependence_mode_primary="BY",
            prds_justified=False,
            voxel_um=voxel_um,
        )
        n_by = int(fdr.n_flagged_primary)
        n_evt = int(fdr.n_flagged_evt)
        total_flagged_by += n_by
        total_flagged_evt += n_evt

        band_fdr_results.append(
            {
                "band_index": int(brec["band_index"]),
                "single_band_radial_split_null": single_band_split,
                "n_disjoint_null_blocks": int(null_model.n_total_null_blocks),
                "strata_block_counts": {k: len(v) for k, v in fit_strata.items()},
                "small_strata_pooled_fallback": fallback_strata,
                "n_candidates": int(fdr.n_clusters),
                "n_flagged_primary_by": n_by,
                "n_flagged_evt": n_evt,
                "insufficient_calibration": bool(fdr.insufficient_calibration),
                "insufficient_calibration_reasons": list(fdr.insufficient_calibration_reasons),
                "top_clusters": [
                    {
                        "cluster_id": str(c.cluster_id),
                        "stratum": str(c.stratum),
                        "raw_score": round(float(c.raw_score), 5),
                        "z_std": round(float(c.standardized_score), 3),
                        "n_eff": round(float(c.n_eff), 3),
                        "p_emp": round(float(c.p_empirical_plus_one), 6),
                        "q_by_emp": round(float(c.q_by_empirical), 6),
                        "q_bh_evt": float(f"{c.q_bh_evt:.3e}"),
                        "flagged_primary_by": bool(c.flagged_primary),
                        "flagged_evt": bool(c.flagged_evt),
                    }
                    for c in sorted(fdr.records, key=lambda x: (x.q_by_empirical, -x.standardized_score))[:4]
                ],
            }
        )

    return {
        "scroll": scroll,
        "null_axial_zone": str(null_axial_zone),
        "z_frac_max_sampled": round(z_frac_max, 5),
        "reserved_upper_third_compliant": True,
        "n_bands": n_bands,
        "n_flagged_primary_by": total_flagged_by,
        "n_flagged_evt": total_flagged_evt,
        "band_fdr_results": band_fdr_results,
    }


# =============================================================================
# 2. WAVE-10 CONTACT SHEET & ZOOM PLATES (WITH MANDATORY QA VALIDATION)
# =============================================================================


def _render_private_wave10_contact_sheet(
    *,
    scroll: str,
    band_index: int,
    axial_zone: str,
    voxel_um: float,
    t7c_champ: Any,
    wrap_metrics: Mapping[int, Mapping[str, Any]],
    out_png: Path,
    metadata_for_qa: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render Wave-10 Tier-1 contact sheet and enforce `validate_ribbon_diagnostics` programmatically."""
    w_recs = list(t7c_champ.wraps)
    w_recs.sort(
        key=lambda w: (
            float(wrap_metrics.get(w.wrap_id, {}).get("prose_score_v2", 0.0)),
            float(wrap_metrics.get(w.wrap_id, {}).get("h8c2_base_score", 0.0)),
            float(w.column_scout_score),
        ),
        reverse=True,
    )
    top_w = w_recs[:4]
    n_show = max(1, len(top_w))
    dx_mm = float(voxel_um) / 1000.0

    header_text = (
        f"PRIVATE — {WAVE10_HEADER_TAG} MULTI-BAND DISCOVERY RIBBON ({axial_zone}) — DO NOT PUBLISH | "
        f"{scroll} Band-{band_index:02d} (fusion_v2_b20_3reader)"
    )

    wrap_tensors_qa: dict[str, np.ndarray] = {}
    displayed_curves_qa: dict[str, np.ndarray] = {}

    fig = plt.figure(figsize=(18.5, 2.2 + 2.6 * n_show), dpi=140)
    fig.patch.set_facecolor("#111317")
    gs = fig.add_gridspec(n_show, 2, width_ratios=[4.3, 1.0], hspace=0.42, wspace=0.14)

    for idx, w in enumerate(top_w):
        ct_2d = np.asarray(w.ct_mid_2d, dtype=np.float32)
        p_ch = np.asarray(w.p_thin_bilat_2d, dtype=np.float32)
        hz, ws = ct_2d.shape
        ext = [0.0, ws * dx_mm, hz * dx_mm, 0.0]
        wm = wrap_metrics.get(w.wrap_id, {})

        pos_ct = ct_2d[ct_2d > 2.0]
        q2, q98 = np.percentile(pos_ct, [2.0, 98.5]) if pos_ct.size >= 32 else (0.0, 255.0)
        ct_n = np.clip((ct_2d - float(q2)) / max(float(q98 - q2), 1e-4), 0.0, 1.0)

        ax0 = fig.add_subplot(gs[idx, 0])
        ax0.set_facecolor("#111317")
        ax0.imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="auto")
        ax0.imshow(
            p_ch,
            cmap="inferno",
            vmin=0.08,
            vmax=0.95,
            alpha=np.clip((p_ch - 0.12) / 0.68, 0.0, 0.86),
            extent=ext,
            aspect="auto",
        )
        ax0.set_title(
            f"Wrap W{w.wrap_id} | {wm.get('review_lane', 'NA')} | T9B_v2={wm.get('prose_score_v2', 0.0):.5f} "
            f"(H8C2={wm.get('h8c2_base_score', 0.0):.4f}, NCC={wm.get('cross_wrap_ncc_2d_max', 0.0):.3f}) | "
            f"p99={w.bilat_p99:.3f} | pitch={wm.get('dominant_pitch_mm', 0.0):.2f}mm",
            color="#50fa7b" if wm.get("review_lane") == "PRIORITY_PROSE" else "#8be9fd",
            fontsize=8.3,
            fontweight="bold",
        )
        ax0.set_ylabel("Z (mm)", color="#f8f8f2", fontsize=7.5)
        if idx == n_show - 1:
            ax0.set_xlabel("Tangential Arc Along Synchronized Wrap (mm)", color="#f8f8f2", fontsize=7.5)
        ax0.tick_params(colors="#c9d1d9", labelsize=7.0)

        # Exact mean axial Z curve matching validate_ribbon_diagnostics contract (zero flat-zero bug!)
        z_curve = np.mean(p_ch.astype(np.float64), axis=1)
        wkey = f"W{w.wrap_id}"
        wrap_tensors_qa[wkey] = p_ch
        displayed_curves_qa[wkey] = z_curve

        axp = fig.add_subplot(gs[idx, 1])
        axp.set_facecolor("#191d24")
        z_ax = np.linspace(0.0, hz * dx_mm, z_curve.size)
        axp.plot(z_curve, z_ax, color="#50fa7b", lw=1.5, label="Champ mean(Z)")
        axp.invert_yaxis()
        axp.set_title(f"W{w.wrap_id} Axial Z Mean", color="#f8f8f2", fontsize=8.0)
        axp.set_xlabel("Mean Prob", color="#c9d1d9", fontsize=7.2)
        axp.tick_params(colors="#c9d1d9", labelsize=7.0)
        axp.legend(loc="lower right", fontsize=6.6, facecolor="#111317", edgecolor="#44475a", labelcolor="#f8f8f2")

    fig.suptitle(header_text, color="#ff79c6", fontsize=11.6, fontweight="bold", y=0.992)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)

    qa_res = validate_ribbon_diagnostics(
        header_text,
        expected_wave_tag=WAVE10_HEADER_TAG,
        wrap_tensors=wrap_tensors_qa,
        displayed_z_curves=displayed_curves_qa,
        metadata_payload=metadata_for_qa,
    )
    if not qa_res.passed:
        raise RuntimeError(f"WAVE-10 RIBBON DIAGNOSTICS QA FAILED on {scroll} Band-{band_index:02d}: {asdict(qa_res)}")
    return asdict(qa_res)


def _render_private_wave10_zoom_6panel(
    *,
    scroll: str,
    band_index: int,
    wrap_id: int,
    nbr_wrap_id: int | None,
    voxel_um: float,
    ct_mid_2d: np.ndarray,
    p_h7c3_bilat: np.ndarray,
    p_champ_bilat: np.ndarray,
    p_nbr_bilat: np.ndarray | None,
    ct_stack_17: np.ndarray,
    p_stack_17: np.ndarray,
    metrics: Mapping[str, Any],
    out_png: Path,
) -> None:
    """Render 2x3 Tier-2 zoomed plate with H7C-3 comparator and read-only T9-F dipole annotations."""
    dx_mm = float(voxel_um) / 1000.0
    hz, ws = ct_mid_2d.shape
    ext = [0.0, ws * dx_mm, hz * dx_mm, 0.0]
    ct_lo = float(np.percentile(ct_mid_2d, 2.0))
    ct_hi = max(float(np.percentile(ct_mid_2d, 98.5)), ct_lo + 1.0)
    ct_n = np.clip((ct_mid_2d - ct_lo) / (ct_hi - ct_lo), 0.0, 1.0)

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 9.8), dpi=140, facecolor="#111317")
    for ax in axes.ravel():
        ax.set_facecolor("#111317")
        ax.tick_params(colors="#c9d1d9", labelsize=7.5)

    axes[0, 0].imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    axes[0, 0].set_title(f"1. CT Mid-Lamina (1.0 vx) | {scroll} B{band_index:02d} W{wrap_id}", color="#f8f8f2", fontsize=9.0, fontweight="bold", pad=7)

    axes[0, 1].imshow(p_h7c3_bilat, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
    axes[0, 1].set_title(
        f"2. Tier-2 H7C-3 Comparator p99={metrics['h7c3_p99']:.3f} f>=.5={metrics['h7c3_frac05']:.4f}",
        color="#8be9fd", fontsize=8.6, fontweight="bold", pad=7,
    )

    axes[0, 2].imshow(p_champ_bilat, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
    axes[0, 2].set_title(
        f"3. CHAMP FusionV2-b20 p99={metrics['champ_p99']:.3f} f>=.5={metrics['champ_frac05']:.4f}",
        color="#50fa7b", fontsize=8.6, fontweight="bold", pad=7,
    )

    p_rescaled = np.clip((p_champ_bilat - 0.025) / 0.90, 0.0, 1.0)
    axes[1, 0].imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    axes[1, 0].imshow(
        p_rescaled, cmap="inferno", vmin=0.05, vmax=0.95,
        alpha=np.clip((p_rescaled - 0.12) / 0.65, 0.0, 0.88), extent=ext, aspect="equal",
    )
    sb = min(2.0, 0.35 * ws * dx_mm)
    axes[1, 0].plot([0.35, 0.35 + sb], [hz * dx_mm - 0.30, hz * dx_mm - 0.30], color="#00e5ff", lw=2.6)
    axes[1, 0].text(0.35, max(0.2, hz * dx_mm - 0.58), f"{sb:.0f} mm", color="#00e5ff", fontsize=8.2, fontweight="bold")
    axes[1, 0].set_title("4. Champ Overlay on CT (1.0 vx)", color="#50fa7b", fontsize=9.0, fontweight="bold", pad=7)

    if p_nbr_bilat is not None and nbr_wrap_id is not None:
        axes[1, 1].imshow(p_nbr_bilat, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
        axes[1, 1].set_title(
            f"5. Adjacent Wrap W{nbr_wrap_id} (NCC_2D={metrics['cross_wrap_ncc_2d_max']:.3f})",
            color="#ffb86c", fontsize=8.8, fontweight="bold", pad=7,
        )
    else:
        pk_r = int(np.argmax(np.mean(p_champ_bilat, axis=1)))
        axes[1, 1].imshow(ct_stack_17[:, pk_r, :], cmap="gray", aspect="auto", extent=[0.0, ws * dx_mm, 8.0, -8.0])
        axes[1, 1].axhline(0.0, color="#00e5ff", lw=0.9, ls="--")
        axes[1, 1].set_title("5. CT Normal Cross-Section", color="#f8f8f2", fontsize=8.8, fontweight="bold", pad=7)

    nu_ax = np.linspace(-8.0, 8.0, ct_stack_17.shape[0])
    w_hot = np.maximum(p_champ_bilat - 0.05, 0.0) ** 2
    if float(w_hot.sum()) > 1e-6:
        w_n = w_hot / float(w_hot.sum())
        p_prof = np.tensordot(p_stack_17, w_n, axes=([1, 2], [0, 1]))
        ct_prof = np.tensordot(ct_stack_17, w_n, axes=([1, 2], [0, 1]))
    else:
        p_prof = np.mean(p_stack_17, axis=(1, 2))
        ct_prof = np.mean(ct_stack_17, axis=(1, 2))
    ct_prof_n = (ct_prof - float(np.min(ct_prof))) / max(float(np.max(ct_prof) - np.min(ct_prof)), 1e-4)
    ax6 = axes[1, 2]
    ax6.set_facecolor("#191d24")
    ax6.axvspan(4.5, 8.0, color="#ff5555", alpha=0.14, label="Bridge Zone")
    ax6.axvspan(-8.0, -4.5, color="#ff5555", alpha=0.14)
    ax6.plot(nu_ax, p_prof, color="#50fa7b", lw=2.1, label="Champ P(nu)")
    ax6.plot(nu_ax, ct_prof_n, color="#8be9fd", lw=1.4, ls="--", label="Norm CT(nu)")
    ax6.axvline(0.0, color="#f8f8f2", lw=0.8, ls=":")
    ax6.set_title("6. Normal-Ray P(nu), T9-B & Read-Only T9-F", color="#50fa7b", fontsize=8.8, fontweight="bold", pad=7)
    ax6.set_xlabel("Normal nu (vx)", color="#c9d1d9", fontsize=8.0)
    ax6.legend(loc="upper right", fontsize=7.0, facecolor="#111317", edgecolor="#44475a", labelcolor="#f8f8f2")
    info_txt = (
        f"Lane: {metrics['review_lane']}\n"
        f"T9-B v2: {metrics['prose_score_v2']:.5f} (H8C2={metrics['h8c2_base_score']:.4f})\n"
        f"NCC={metrics['cross_wrap_ncc_2d_max']:.3f}  BrVeto={metrics['bridge_plunge_veto']:.3f}\n"
        f"T9-F (0 B mut): fringe_p99={metrics.get('t9f_p_fringe_p99', 0.0):.3f} "
        f"inc_p99={metrics.get('t9f_p_inclusion_p99', 0.0):.3f}\n"
        f"p3d_mut: {metrics['p3d_bytes_mutated']} B (SHA-256 OK)"
    )
    ax6.text(
        0.025, 0.96, info_txt, transform=ax6.transAxes, va="top", ha="left",
        family="monospace", fontsize=7.0, color="#f8f8f2",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#111317", edgecolor="#44475a", alpha=0.88),
    )

    fig.suptitle(
        f"PRIVATE — {WAVE10_HEADER_TAG} TIER-2 ZOOM — DO NOT PUBLISH | {scroll} B{band_index:02d} W{wrap_id}",
        color="#ff79c6", fontsize=11.8, fontweight="bold", y=0.985,
    )
    plt.subplots_adjust(wspace=0.18, hspace=0.28, top=0.90, bottom=0.06, left=0.04, right=0.98)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


# =============================================================================
# 3. COORDINATE-FREE SANITIZER & OFFLINE SYNTHETIC DRY-RUN (0 CU)
# =============================================================================


def sanitize_public_wave10_record(priv: Mapping[str, Any]) -> dict[str, Any]:
    """Strip ALL raw coordinates/origins and enforce strict coordinate-free compliance."""
    band_summaries = []
    for b in priv.get("bands", ()):
        band_summaries.append(
            {
                "band_index": int(b["band_index"]),
                "z_frac_start": round(float(b["z_frac_start"]), 5),
                "z_frac_end": round(float(b["z_frac_end"]), 5),
                "axial_height_mm": round(float(b["axial_height_mm"]), 2),
                "arc_length_mm_actual": round(float(b["arc_length_mm_actual"]), 2),
                "n_planned_crops": int(b["n_planned_crops"]),
                "n_inferred_crops": int(b["n_inferred_crops"]),
                "measured_skip_fraction": round(float(b["measured_skip_fraction"]), 4),
                "n_skip_audited": int(b["n_skip_audited"]),
                "void_skip_disabled_by_audit": bool(b["void_skip_disabled_by_audit"]),
                "n_synchronized_wraps": int(b["n_synchronized_wraps"]),
                "non_crossing_preserved": bool(b["non_crossing_preserved"]),
                "p3d_bytes_mutated": int(b["p3d_bytes_mutated"]),
                "top_prose_score_v2": round(float(b["top_prose_score_v2"]), 5),
                "top_review_lane": str(b["top_review_lane"]),
                "ribbon_qa_passed": bool(b["ribbon_qa_passed"]),
                "band_runtime_min": round(float(b["band_runtime_min"]), 2),
            }
        )

    out = {
        "scroll": str(priv["scroll"]),
        "role": str(priv.get("role", "unread_discovery")),
        "axial_zone": str(priv["axial_zone"]),
        "voxel_um": round(float(priv["voxel_um"]), 3),
        "crop_extent_um": round(float(priv["crop_extent_um"]), 1),
        "all_crops_compliant_le_2p5mm": bool(priv["all_crops_compliant_le_2p5mm"]),
        "lower_two_thirds_null_firewall_enforced": bool(priv["lower_two_thirds_null_firewall_enforced"]),
        "champion_name": "fusion_v2_b20_3reader",
        "tier2_comparator_name": "h7c3_t33_3reader",
        "n_bands_swept": len(band_summaries),
        "axial_coverage_fraction": round(float(priv["axial_coverage_fraction"]), 4),
        "bands": band_summaries,
        "lobo_t9d_fdr": priv["lobo_t9d_fdr"],
        "tier2_zoom_metrics": priv.get("tier2_zoom_metrics"),
        "total_scroll_min": round(float(priv["total_scroll_min"]), 2),
    }
    viols = assert_coordinate_free_payload(out)
    if viols:
        raise RuntimeError(f"Coordinate firewall violation in Wave-10 public record: {viols}")
    assert_coordinate_free_dict(out)
    return out


def run_dry_run_synthetic(out_dir: Path, public_json: Path, *, axial_zone: str = "lower_two_thirds") -> dict[str, Any]:
    """Offline 0-CU end-to-end orchestration smoke test exercising every Wave-10 firewall & gate."""
    from types import SimpleNamespace
    from vesuvius_lab.turn9a_operators import build_t9a_cube_phantoms, build_t9b_morphology_phantoms

    out_dir.mkdir(parents=True, exist_ok=True)
    public_json.parent.mkdir(parents=True, exist_ok=True)

    spec = RESERVED_SCROLL_INDEX[normalize_scroll_id("PHerc0813")]
    vox = float(spec.voxel_um)
    lower_span_mm = float(spec.reserved_z_start) * vox / 1000.0
    plan = plan_multiband_axial_sweeps(
        scroll_id="PHerc0813",
        eligible_axial_span_mm=lower_span_mm,
        voxel_um=vox,
        cu_budget=14.84,
        mode="adaptive",
        void_skip_fraction=0.30,
        overhead_fraction=0.12,
        tier1_speedup_factor=1.40,
    )
    assert plan.reserved_upper_third_compliant and plan.non_overlapping

    # Verify compliant lower-2/3 grid placement on first 2 planned bands
    z_max_used = 0
    band_records = []
    cubes_ph = build_t9a_cube_phantoms(voxel_um=vox, cube_size=64, seed=101)
    cube_seq = [
        cubes_ph["intact_multiwrap"],
        cubes_ph["partial_delam_writable"],
        cubes_ph["empty_air_void"],
        cubes_ph["crushed_isotropic_slush"],
    ]
    morph_ph = build_t9b_morphology_phantoms(voxel_um=vox, height_mm=5.5, width_mm=10.0, seed=202)

    void_disabled = False
    public_bands = []
    for bi, b in enumerate(plan.bands[:2]):
        z_mid_s0 = int(round(0.5 * (b.z_frac_start + b.z_frac_end) * float(spec.z_total)))
        rib = plan_wave10_ribbon_band(
            "PHerc0813",
            z_mid_s0,
            (4000.0, 4000.0),
            (4000.0, 5600.0),
            arc_length_mm=38.0,
            n_z_steps=3,
            crop_side=256,
            stride=192,
            max_xy_cells=14,
            axial_zone=axial_zone,
        )
        origins = get_ribbon_grid_origins(rib)
        z_max_used = max(z_max_used, max(oz for oz, _, _ in origins) + 255)

        vg = evaluate_band_void_gate_with_audit(
            cube_seq,
            voxel_um=vox,
            scroll="PHerc0813",
            band_index=bi,
            audit_sample_prob=0.50,
            audit_seed=42,
            void_skip_disabled=void_disabled,
            audit_eval_fn=lambda _ci, _raw: {"sheet_p99": 0.08, "sheet_frac05": 0.0},
            device="cpu",
        )
        void_disabled = bool(vg["void_skip_disabled_by_audit"])

        ph_key = "prose_clean_multiline" if bi == 0 else "artifact_pherc0813_w2_edge_blob"
        ph = morph_ph[ph_key]
        ph_vox = float(ph["voxel_um"])
        res_v2 = score_interwrap_decorrelated_prose_v2(
            ph["p_stacks"],
            ph["ct_stacks"],
            nu_offsets_vx=ph["nu_offsets_vx"],
            voxel_um=ph_vox,
            p3d_volume_for_audit=ph["p_stacks"][0],
        )
        assert res_v2.p3d_bytes_mutated == 0 and res_v2.p3d_sha256_preserved

        p_mid = np.max(ph["p_stacks"][0][6:11], axis=0)
        ct_mid = ph["ct_stacks"][0][8]
        fake_wrap = SimpleNamespace(
            wrap_id=0,
            ct_mid_2d=ct_mid,
            p_thin_bilat_2d=p_mid,
            bilat_p99=float(np.percentile(p_mid, 99.0)),
            column_scout_score=float(res_v2.prose_score_v2),
        )
        t7c_mock = SimpleNamespace(wraps=[fake_wrap])
        wm = {0: asdict(res_v2)}
        qa = _render_private_wave10_contact_sheet(
            scroll="PHerc0813",
            band_index=bi,
            axial_zone=axial_zone,
            voxel_um=ph_vox,
            t7c_champ=t7c_mock,
            wrap_metrics=wm,
            out_png=out_dir / f"dryrun_wave10_ribbon_b{bi:02d}.png",
            metadata_for_qa={"scroll": "PHerc0813", "band_index": bi},
        )
        # Synthesize 28 non-overlapping null blocks per band for LOBO T9-D check
        rng = np.random.default_rng(700 + bi)
        null_blocks = [
            {"stratum": "weave" if i % 2 == 0 else "tear_rim", "block_score": float(rng.beta(1.5, 18.0))}
            for i in range(28)
        ]
        band_records.append(
            {
                "band_index": bi,
                "null_blocks": null_blocks,
                "fdr_candidates": [
                    {
                        "cluster_id": f"b{bi:02d}_W0",
                        "stratum": "weave",
                        "raw_score": float(np.percentile(p_mid, 99.0)),
                        "score_map_2d": p_mid,
                        "map_voxel_um": ph_vox,
                    }
                ],
            }
        )
        public_bands.append(
            {
                "band_index": bi,
                "z_frac_start": b.z_frac_start,
                "z_frac_end": b.z_frac_end,
                "axial_height_mm": float(rib["axial_height_mm"]),
                "arc_length_mm_actual": float(rib["arc_length_mm_actual"]),
                "n_planned_crops": len(origins),
                "n_inferred_crops": len(vg["infer_indices"]),
                "measured_skip_fraction": vg["measured_skip_fraction"],
                "n_skip_audited": vg["n_skip_audited"],
                "void_skip_disabled_by_audit": vg["void_skip_disabled_by_audit"],
                "n_synchronized_wraps": 1,
                "non_crossing_preserved": True,
                "p3d_bytes_mutated": 0,
                "top_prose_score_v2": float(res_v2.prose_score_v2),
                "top_review_lane": str(res_v2.review_lane),
                "ribbon_qa_passed": bool(qa["passed"]),
                "band_runtime_min": 0.01,
            }
        )

    lobo = run_lobo_scroll_t9d_fdr(
        scroll="PHerc0813",
        voxel_um=vox,
        scan_kev=113.0,
        band_records=band_records,
        null_axial_zone=axial_zone,
        max_z_s0_inclusive=z_max_used,
        safe_reserved_z_start=int(spec.reserved_z_start),
        z_total_s0=int(spec.z_total),
    )

    priv_doc = {
        "scroll": "PHerc0813",
        "role": "dry_run_synthetic",
        "axial_zone": axial_zone,
        "voxel_um": vox,
        "crop_extent_um": round(256 * vox, 1),
        "all_crops_compliant_le_2p5mm": True,
        "lower_two_thirds_null_firewall_enforced": True,
        "axial_coverage_fraction": sum(b["axial_height_mm"] for b in public_bands) / lower_span_mm,
        "bands": public_bands,
        "lobo_t9d_fdr": lobo,
        "tier2_zoom_metrics": {"dry_run": True, "p3d_bytes_mutated": 0},
        "total_scroll_min": 0.02,
    }
    pub_rec = sanitize_public_wave10_record(priv_doc)
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "dry_run_synthetic": True,
        "axial_zone": axial_zone,
        "scrolls": {"PHerc0813": pub_rec},
    }
    assert assert_coordinate_free_payload(payload) == []
    assert_coordinate_free_dict(payload)
    public_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# =============================================================================
# 4. LIVE COLAB G4 MULTI-BAND RUNNER (STAGED; DO NOT RUN WITHOUT ADA SIGN-OFF)
# =============================================================================


def _plan_multiband_stage00_live(
    *,
    scroll: str,
    scroll_entry: dict[str, Any],
    axial_zone: str,
    cu_budget: float,
    max_bands: int,
    arc_mm: float,
    n_z_steps: int,
    max_xy_cells: int,
    device: torch.device,
) -> dict[str, Any]:
    """CT-only axial intactness profile -> T9-A adaptive band planner -> H8A-3 Watchdog per band."""
    from colab_run_phase4_wave4_ribbons import S3BrickCacheU8
    from vesuvius_lab.turn8_operators import rank_scroll_literary_habitats_coarse_to_fine

    spec = RESERVED_SCROLL_INDEX[normalize_scroll_id(scroll)]
    voxel_um = float(scroll_entry.get("voxel_um", spec.voxel_um))
    safe_z = max(int(spec.reserved_z_start), int(scroll_entry.get("safe_reserved_z_start", spec.reserved_z_start)))
    shape_l0 = tuple(int(v) for v in scroll_entry.get("live_shape_l0_zyx", spec.shape_zyx))
    center_s0 = get_catalog_scroll_center_yx(scroll_entry)
    ecc = float(scroll_entry.get("habitat_profile", {}).get("eccentricity_ratio", 2.0))
    side = 256

    finding = audit_3d_crop_size((side, side, side), voxel_um, label=f"{scroll}_w10_crop")
    if not finding.compliant:
        raise RuntimeError(finding.message)

    if axial_zone == "lower_two_thirds":
        z_zone_lo, z_zone_hi = side, safe_z - side
        eligible_span_mm = float(safe_z) * voxel_um / 1000.0
    elif axial_zone == "upper_reserved_eval":
        z_zone_lo, z_zone_hi = safe_z + side, shape_l0[0] - side
        eligible_span_mm = float(shape_l0[0] - safe_z) * voxel_um / 1000.0
    else:
        raise ValueError(f"Unsupported axial_zone={axial_zone!r}")

    brick_cache = S3BrickCacheU8(str(scroll_entry["s3_uri"]), brick_size=128, max_workers=8)
    # Measure strictly CT-only axial intactness across 16 Level-4 slices
    z_profile_s0 = [int(round(v)) for v in np.linspace(z_zone_lo, z_zone_hi, 16)]
    intact_prof: list[float] = []
    for zs in z_profile_s0:
        sl_l4 = brick_cache.fetch_coarse_slice(level=4, z_lvl=max(0, zs // 16))
        fg = compute_coarse_scroll_foreground_mask(sl_l4, dilate_iters=1)
        vals = sl_l4[fg]
        if vals.size < 64:
            intact_prof.append(0.1)
            continue
        p50 = float(np.percentile(vals, 50.0))
        iqr = float(np.percentile(vals, 75.0) - np.percentile(vals, 25.0))
        # High foreground fill + coherent mid-intensity parenchyma -> high intactness proxy
        fill = float(np.clip(fg.mean() / 0.35, 0.0, 1.0))
        coh = float(np.clip(1.0 - max(iqr - 22.0, 0.0) / max(p50, 40.0), 0.15, 1.0))
        intact_prof.append(round(fill * coh, 4))

    plan = plan_multiband_axial_sweeps(
        scroll_id=scroll,
        eligible_axial_span_mm=eligible_span_mm,
        voxel_um=voxel_um,
        axial_intactness_profile=intact_prof,
        cu_budget=float(cu_budget),
        mode="adaptive",
        void_skip_fraction=0.30,
        overhead_fraction=0.12,
        tier1_speedup_factor=1.40,
    )
    chosen_bands = plan.bands[: max(1, int(max_bands))]
    center_l2 = None if ecc >= 3.2 else (center_s0[0] / 4.0, center_s0[1] / 4.0)

    planned_bands_live: list[dict[str, Any]] = []
    for bi, b in enumerate(chosen_bands):
        if axial_zone == "lower_two_thirds":
            z_mid = int(round(0.5 * (b.z_frac_start + b.z_frac_end) * float(shape_l0[0])))
            z_mid = max(side, min(safe_z - side, z_mid))
        else:
            rel_mid = 0.5 * (b.z_frac_start + b.z_frac_end) / (2.0 / 3.0)
            z_mid = int(round(float(safe_z) + rel_mid * float(shape_l0[0] - safe_z)))
            z_mid = max(safe_z + side, min(shape_l0[0] - side, z_mid))

        sl_l2 = brick_cache.fetch_coarse_slice(level=2, z_lvl=z_mid // 4)

        def _fetch_l0_128(y0_c: int, x0_c: int, _zm: int = z_mid) -> np.ndarray:
            y0_s0, x0_s0 = int(round(y0_c * 4)), int(round(x0_c * 4))
            oz_lo_b = 0 if axial_zone == "lower_two_thirds" else ((safe_z + 127) // 128) * 128
            oz_hi_b = (safe_z - 128) if axial_zone == "lower_two_thirds" else (shape_l0[0] - 128)
            oz_b = max(oz_lo_b, min(oz_hi_b, (_zm // 128) * 128))
            oy_b = max(0, min(shape_l0[1] - 128, (y0_s0 // 128) * 128))
            ox_b = max(0, min(shape_l0[2] - 128, (x0_s0 // 128) * 128))
            return brick_cache.read_cube((oz_b, oy_b, ox_b), side=128)

        res_h8 = rank_scroll_literary_habitats_coarse_to_fine(
            sl_l2, level0_probes=_fetch_l0_128, voxel_um_s0=voxel_um,
            coarse_scale_factor=4, center_yx=center_l2, window_mm=2.40, top_k=6, method="H8A-3", device=device,
        )
        cands = list(res_h8.candidates)
        if not any((c.micro_score or 0.0) > 0.01 for c in cands):
            res_h8 = rank_scroll_literary_habitats_coarse_to_fine(
                sl_l2, level0_probes=_fetch_l0_128, voxel_um_s0=voxel_um,
                coarse_scale_factor=4, center_yx=None, window_mm=2.40, top_k=10, method="H8A-3", device=device,
            )
            cands = list(res_h8.candidates)
        best_c = max(cands, key=lambda c: ((c.micro_score or 0.0) > 0.01, c.combined_score, c.micro_score or 0.0))
        hot_yx = (float(best_c.y0_s0), float(best_c.x0_s0))

        sl_l4 = brick_cache.fetch_coarse_slice(level=4, z_lvl=z_mid // 16)
        fg_mask = compute_coarse_scroll_foreground_mask(sl_l4, dilate_iters=2)
        guide = fit_elliptical_radial_guide(
            sl_l4, center_s0, hot_yx, coarse_scale_factor=16, n_harmonics=4,
        )
        rib = plan_wave10_ribbon_band(
            scroll, z_mid, center_s0, hot_yx,
            arc_length_mm=arc_mm, radial_half_band_mm=0.35, n_z_steps=n_z_steps, crop_side=side, stride=192,
            volume_id=str(scroll_entry.get("volume_id", spec.volume_id)),
            coarse_fg_mask=fg_mask, coarse_scale_factor=16, max_xy_cells=max_xy_cells,
            r_guide_fn=guide["eval_fn"], axial_zone=axial_zone,
        )
        origins = get_ribbon_grid_origins(rib)
        planned_bands_live.append(
            {
                "band_index": bi,
                "z_frac_start": float(b.z_frac_start),
                "z_frac_end": float(b.z_frac_end),
                "guide": guide,
                "rib_grid": rib,
                "origins": origins,
                "max_z_s0_inclusive": max(oz for oz, _, _ in origins) + side - 1,
            }
        )

    brick_cache.clear()
    return {
        "scroll": scroll,
        "voxel_um": voxel_um,
        "scan_kev": float(scroll_entry.get("scan_kev", 116.0 if voxel_um < 9.0 else 113.0)),
        "safe_reserved_z_start": safe_z,
        "z_total_s0": int(shape_l0[0]),
        "center_s0": center_s0,
        "eligible_span_mm": eligible_span_mm,
        "planned_bands": planned_bands_live,
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-root", type=Path, default=Path(os.environ.get("P2_BENCH_ROOT", str(repo_root / "data" / "benchmarks_p2"))))
    parser.add_argument("--ckpt-root", type=Path, default=repo_root / "data" / "phase4_wave7_ckpts")
    parser.add_argument("--wave8-runs", type=Path, default=repo_root / "data" / "phase4_wave8_runs")
    parser.add_argument("--private-out-dir", type=Path, default=repo_root / "data" / "phase3_3d_scout" / "wave10_ribbons")
    parser.add_argument("--public-out-json", type=Path, default=repo_root / "reports" / "phase4_wave10" / "p4_wave10_multiband_pilot_public.json")
    parser.add_argument("--scrolls", type=str, default=",".join(DEFAULT_WAVE10_PILOT_SCROLLS))
    parser.add_argument("--stage0-known-ink-control", type=str, default="PHerc1447")
    parser.add_argument("--skip-stage0-control", action="store_true")
    parser.add_argument("--axial-zone", type=str, choices=("lower_two_thirds", "upper_reserved_eval"), default="lower_two_thirds")
    parser.add_argument("--cu-budget-per-scroll", type=float, default=14.84)
    parser.add_argument("--max-bands-per-scroll", type=int, default=5)
    parser.add_argument("--arc-mm", type=float, default=38.0)
    parser.add_argument("--n-z-steps", type=int, default=3)
    parser.add_argument("--max-xy-cells", type=int, default=14)
    parser.add_argument("--void-audit-prob", type=float, default=0.10)
    parser.add_argument("--upload-hf-repo", type=str, default="bedraggler/vesuvius-p1-ink-ablation")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run-synthetic", action="store_true", help="Run 0-CU offline synthetic pipeline verification")
    args = parser.parse_args(argv)

    if args.dry_run_synthetic:
        res = run_dry_run_synthetic(args.private_out_dir, args.public_out_json, axial_zone=args.axial_zone)
        print(f"[w10-dryrun] PASSED coordinate-free synthetic pilot -> {args.public_out_json}", flush=True)
        return 0

    # Enforce T9-D calibration firewall upfront before spending any cloud GPU time
    if args.axial_zone != "lower_two_thirds":
        raise RuntimeError(
            "Wave-10 pilot requires --axial-zone lower_two_thirds when fitting T9-D scroll-local empirical nulls. "
            "Upper-1/3 zero-shot evaluation must supply a pre-fitted lower-2/3 null model."
        )

    from colab_eval_phase2 import _load_villa_reader
    from colab_eval_phase3_wave1 import normalize_dense_band_and_normal
    from colab_eval_phase4_wave6_gate import splat_prepared_soft50_air88
    from colab_run_phase4_wave4_ribbons import S3BrickCacheU8
    from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
    from eval_phase4_wave7b_stage1 import apply_h7c3_cube_sheets
    from run_phase4_wave8_discovery_funnel import _build_wrap_surfaces_from_sync
    from train_phase4_wave8_neural import (
        _calibrate_ls_zero_pedestal_np,
        _resolve_t33_checkpoint,
        install_full_local_zarr_shims,
    )
    from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, ScrollAnchorStats, compute_scroll_anchors
    from vesuvius_lab.phase3_3d_scout import SparseRibbonVolume
    from vesuvius_lab.turn4_operators import SingleKernelCubePyramidSampler, prepare_rank_preserving_cube, robust_normalize_3d_masked_torch
    from vesuvius_lab.turn5_operators import synchronize_and_unwrap_ribbon_sheets
    from vesuvius_lab.turn7_operators import scan_thin_shell_ribbon_and_column_periodicity
    from vesuvius_lab.wave3_pipeline import (
        WAVE3B_SPLAT_PRESETS,
        apply_fusion_v2_cube_sheets,
        build_wave3_fusion_v2,
        compute_voxel_papyrus_gate_3d,
        infer_adapter_v2_cube_sheets_batched,
        infer_reader_v3_cube_sheets_batched,
        load_any_dinovol_adapter,
    )

    install_full_local_zarr_shims(repo_root)
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_gib = float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3) if device.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    big_gpu = total_gib >= 30.0
    do_upload = bool(args.upload_hf_repo) and (str(args.upload_hf_repo).strip().lower() not in {"none", "off", "false"})

    catalog_p = repo_root / "data" / "phase3_3d_scout" / "gp_reserved_z_scout_catalog.json"
    if not catalog_p.is_file() and Path("/content/p4w10/data/phase3_3d_scout/gp_reserved_z_scout_catalog.json").is_file():
        catalog_p = Path("/content/p4w10/data/phase3_3d_scout/gp_reserved_z_scout_catalog.json")
    catalog = json.loads(catalog_p.read_text(encoding="utf-8"))
    cat_by_scroll = {str(e["scroll"]): e for e in catalog["scrolls"]}

    repo_dir = args.bench_root / "incrop-3d-ink"
    for p in (repo_dir, repo_dir / "benchmark"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import incrop_3d_ink as tool

    weights_dir = repo_dir / "weights"
    atlas_ckpt = weights_dir / "atlas-mini-h.safetensors"
    backbone_ckpt = weights_dir / "dinovol_teacher_backbone.pt"
    rv3_ckpt = weights_dir / "reader-v3.pth"
    t32_ckpt = args.ckpt_root / "t3_2_flat_physical256" / "swa_final.pth"
    t33_ckpt = _resolve_t33_checkpoint(
        explicit_ckpt=None, work_dir=args.wave8_runs, repo_root=repo_root,
        hf_repo=str(args.upload_hf_repo) if do_upload else "bedraggler/vesuvius-p1-ink-ablation",
    )

    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    bf16_teacher = bool(device.type == "cuda" and not big_gpu and use_bf16)
    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
    layers = np.arange(-8, 9)
    nu17 = np.arange(-8.0, 9.0, 1.0, dtype=np.float32)
    side = 256

    args.private_out_dir.mkdir(parents=True, exist_ok=True)
    args.public_out_json.parent.mkdir(parents=True, exist_ok=True)

    run_queue: list[tuple[str, str, int]] = []
    if (not args.skip_stage0_control) and args.stage0_known_ink_control.strip():
        run_queue.append((args.stage0_known_ink_control.strip(), "stage0_known_ink_positive_control", 1))
    for s in [x.strip() for x in args.scrolls.split(",") if x.strip()]:
        run_queue.append((s, "unread_multiband_discovery", int(args.max_bands_per_scroll)))

    public_scrolls: dict[str, Any] = {}

    def _write_public() -> None:
        payload = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "public_safe_no_coordinates": True,
            "gpu_name": gpu_name,
            "axial_zone": args.axial_zone,
            "champion_name": "fusion_v2_b20_3reader",
            "tier2_comparator_name": "h7c3_t33_3reader",
            "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
            "scrolls": public_scrolls,
        }
        assert assert_coordinate_free_payload(payload) == []
        assert_coordinate_free_dict(payload)
        args.public_out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for scroll, role, max_b_for_scroll in run_queue:
        priv_sum_p = args.private_out_dir / f"private_wave10_summary_{scroll}.json"
        if args.resume and priv_sum_p.is_file():
            priv_rec = json.loads(priv_sum_p.read_text(encoding="utf-8"))
            public_scrolls[scroll] = sanitize_public_wave10_record(priv_rec)
            print(f"[w10] {scroll} ({role}): resumed completed summary", flush=True)
            continue

        t_scroll = time.perf_counter()
        scroll_entry = cat_by_scroll[scroll]
        s0_multi = _plan_multiband_stage00_live(
            scroll=scroll, scroll_entry=scroll_entry, axial_zone=args.axial_zone,
            cu_budget=float(args.cu_budget_per_scroll), max_bands=max_b_for_scroll,
            arc_mm=float(args.arc_mm), n_z_steps=int(args.n_z_steps), max_xy_cells=int(args.max_xy_cells),
            device=device,
        )
        voxel_um = float(s0_multi["voxel_um"])
        center_s0 = tuple(float(v) for v in s0_multi["center_s0"])
        dx_mm = voxel_um / 1000.0

        void_disabled_scroll = False
        band_priv_summaries: list[dict[str, Any]] = []
        lobo_band_records: list[dict[str, Any]] = []
        best_scroll_band_info: dict[str, Any] | None = None
        best_scroll_key = (-1.0, -1.0)
        max_z_scroll = 0

        for band_plan in s0_multi["planned_bands"]:
            bi = int(band_plan["band_index"])
            t_band = time.perf_counter()
            win_origins = band_plan["origins"]
            win_guide = band_plan["guide"]
            win_rib = band_plan["rib_grid"]
            max_z_scroll = max(max_z_scroll, int(band_plan["max_z_s0_inclusive"]))

            tmp_dir = args.private_out_dir / f"_tmp_{scroll}_b{bi:02d}"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)

            # Prefetch S3 bricks & run T9-A 3-state void gate BEFORE AtlasMiniH
            brick_cache = S3BrickCacheU8(str(scroll_entry["s3_uri"]), brick_size=128, max_workers=8)
            brick_cache.prefetch_for_origins(win_origins, side=side)
            raw_cubes = [brick_cache.read_cube(org, side=side) for org in win_origins]
            brick_cache.clear()

            vg = evaluate_band_void_gate_with_audit(
                raw_cubes, voxel_um=voxel_um, scroll=scroll, band_index=bi,
                audit_sample_prob=float(args.void_audit_prob), audit_seed=42,
                void_skip_disabled=void_disabled_scroll, audit_eval_fn=None, device=device,
            )
            inferred_idx = list(vg["infer_indices"])
            audited_idx = list(vg["audited_skip_indices"])
            eval_idx = sorted(set(inferred_idx) | set(audited_idx))

            # Pass 1: AtlasMiniH ONLY on kept/uncertain + 10% audited skip cubes
            surface_model = tool.load_surface_model(atlas_ckpt, backbone=backbone_ckpt)
            cube_shards: list[dict[str, Any]] = []
            valid_map: dict[int, int] = {}
            valid_origins: list[tuple[int, int, int]] = []
            audit_valid_indices: set[int] = set()

            for ci in eval_idx:
                raw = raw_cubes[ci]
                org = win_origins[ci]
                ct = torch.from_numpy(raw.astype(np.float32)).to(device)
                axis = torch.arange(side, device=device).float()
                to_centre = torch.zeros(3, side, side, side, device=device)
                to_centre[1] = (center_s0[0] - float(org[1]) - axis)[None, :, None]
                to_centre[2] = (center_s0[1] - float(org[2]) - axis)[None, None, :]
                surf_out = tool.predict_surface(surface_model, ct, to_centre)
                sheets = tool.split_sheets(*surf_out)
                if sheets is None:
                    del ct, axis, to_centre, surf_out
                    continue
                pts_k, nrm_k, msk_k = sheets
                band_raw = surf_out[0] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 1 else None
                norm_raw = surf_out[1] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 2 else None
                band_3d, normal_3d = normalize_dense_band_and_normal(band_raw, norm_raw, pts_k, nrm_k, msk_k, cube_side=side)
                stacks_u8 = np.stack(
                    [
                        np.clip(
                            (torch.stack([tool.sample(ct, pts_k[k] + float(ly) * nrm_k[k]) for ly in layers]).round() * msk_k[k]).cpu().numpy(),
                            0.0, 255.0,
                        ).astype(np.uint8)
                        for k in range(int(msk_k.shape[0]))
                    ],
                    axis=0,
                )
                anc = compute_scroll_anchors(raw, voxel_size_um=voxel_um)
                idx_v = len(valid_origins)
                valid_map[ci] = idx_v
                valid_origins.append(org)
                pts_np = pts_k.detach().float().cpu().numpy()
                nrm_np = nrm_k.detach().float().cpu().numpy()
                msk_np = msk_k.detach().float().cpu().numpy().astype(bool)
                if ci in audited_idx and ci not in inferred_idx:
                    audit_valid_indices.add(idx_v)
                else:
                    cube_shards.append(
                        {
                            "origin_zyx": org,
                            "pts_k": [pts_np[k, ::2, ::2].astype(np.float32, copy=True) for k in range(msk_np.shape[0])],
                            "nrm_k": [nrm_np[k, ::2, ::2].astype(np.float32, copy=True) for k in range(msk_np.shape[0])],
                            "msk_k": [msk_np[k, ::2, ::2].astype(bool, copy=True) for k in range(msk_np.shape[0])],
                        }
                    )
                np.savez(
                    tmp_dir / f"v_{idx_v:03d}_geom.npz",
                    raw_u8=raw.astype(np.uint8), points_np=pts_np, normals_np=nrm_np, mask_np=msk_np,
                    stacks_u8=stacks_u8,
                    anc_vec=np.array([anc.tau_otsu, anc.mu_global, anc.sigma_global, anc.voxel_size_um], dtype=np.float32),
                )
                kw_s: dict[str, np.ndarray] = {}
                if band_3d is not None:
                    kw_s["band_3d"] = band_3d.astype(np.float16, copy=False)
                if normal_3d is not None:
                    kw_s["normal_3d"] = normal_3d.astype(np.float16, copy=False)
                np.savez(tmp_dir / f"v_{idx_v:03d}_surf.npz", **kw_s)
                del ct, axis, to_centre, surf_out, sheets, pts_k, nrm_k, msk_k, band_3d, normal_3d
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            del raw_cubes
            surface_model.cpu(); del surface_model; gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Pass 2: Shared frozen DinoVol + T3-2 + T3-3
            teacher_encoder, _ = load_frozen_dinovol_teacher(backbone_ckpt, device, rope_mode="physical_256")
            if bf16_teacher:
                teacher_encoder.to(dtype=torch.bfloat16)
                for m_sub in teacher_encoder.modules():
                    if hasattr(m_sub, "periods") and isinstance(m_sub.periods, torch.Tensor):
                        m_sub.periods.data = m_sub.periods.data.float()
                torch.cuda.empty_cache()
            adp_t32, _ = load_any_dinovol_adapter(t32_ckpt, device)
            adp_t33, _ = load_any_dinovol_adapter(t33_ckpt, device)
            adp_map = {"t3_2_so2": adp_t32, "t3_3_hn": adp_t33}
            sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
            normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()

            for idx_v in range(len(valid_origins)):
                with np.load(tmp_dir / f"v_{idx_v:03d}_geom.npz") as gz:
                    raw_u8 = gz["raw_u8"]
                    pts_np, nrm_np, msk_np = gz["points_np"], gz["normals_np"], gz["mask_np"]
                    stacks_u8 = [gz["stacks_u8"][k] for k in range(gz["stacks_u8"].shape[0])]
                    av = gz["anc_vec"]
                anc = ScrollAnchorStats(float(av[0]), float(av[1]), float(av[2]), float(av[3]))
                with torch.inference_mode():
                    cube_t = torch.from_numpy(np.ascontiguousarray(raw_u8, dtype=np.float32)).to(device)
                    cube_norm = robust_normalize_3d_masked_torch(cube_t, auto_detect_constant_pad=False).unsqueeze(0).unsqueeze(0)
                    pyr = extract_teacher_pyramid(
                        teacher_encoder,
                        cube_norm.to(dtype=torch.bfloat16) if bf16_teacher else cube_norm,
                        torch.bfloat16 if bf16_teacher else (torch.bfloat16 if use_bf16 else torch.float16),
                    )
                    del cube_t, cube_norm
                    rd = infer_adapter_v2_cube_sheets_batched(
                        adp_map, None, normalizer, raw_u8, pts_np, nrm_np, msk_np, stacks_u8, anc, device,
                        sampler=sk_sampler, teacher_pyr=pyr, patch_xy=128, overlap=0.5,
                        tile_batch=2 if total_gib < 14.0 else (4 if not big_gpu else 16), min_valid_frac=0.0, return_timings=False,
                    )
                    np.savez(tmp_dir / f"v_{idx_v:03d}_adp.npz", **{k: np.stack(v, axis=0).astype(np.float16) for k, v in rd.items()})
                    del pyr
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            teacher_encoder.cpu(); adp_t32.cpu(); adp_t33.cpu()
            del teacher_encoder, adp_t32, adp_t33, adp_map, sk_sampler
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Pass 3: Tier-1 single-model FusionV2-b20 ONLY (+ live audit check on audited_skip cubes!)
            cm_rv3 = _load_villa_reader(rv3_ckpt, device)
            ribbon_valid_indices: list[int] = []
            for idx_v in range(len(valid_origins)):
                with np.load(tmp_dir / f"v_{idx_v:03d}_geom.npz") as gz:
                    raw_u8 = gz["raw_u8"]
                    pts_np, nrm_np, msk_np = gz["points_np"], gz["normals_np"], gz["mask_np"]
                    stacks_u8 = [gz["stacks_u8"][k] for k in range(gz["stacks_u8"].shape[0])]
                    av = gz["anc_vec"]
                anc = ScrollAnchorStats(float(av[0]), float(av[1]), float(av[2]), float(av[3]))
                with np.load(tmp_dir / f"v_{idx_v:03d}_surf.npz") as sz:
                    b3d = sz["band_3d"] if "band_3d" in sz.files else None
                    n3d = sz["normal_3d"] if "normal_3d" in sz.files else None
                with np.load(tmp_dir / f"v_{idx_v:03d}_adp.npz") as az:
                    p_t32 = [az["t3_2_so2"][k].astype(np.float32) for k in range(az["t3_2_so2"].shape[0])]
                    p_t33 = [az["t3_3_hn"][k].astype(np.float32) for k in range(az["t3_3_hn"].shape[0])]

                p_rv3, _ = infer_reader_v3_cube_sheets_batched(
                    cm_rv3, stacks_u8, msk_np, device, canvas_size=384, batch_size=6 if not big_gpu else 16,
                    q4_align=True, stats_over_valid_box=False, valid_box_mode="dynamic", canvas_pad_mode="none", min_valid_frac=0.0,
                )
                np.savez(tmp_dir / f"v_{idx_v:03d}_rv3.npz", p_rv3=np.stack(p_rv3, axis=0).astype(np.float16))
                p_t33_ls25 = [0.125 + 0.75 * _calibrate_ls_zero_pedestal_np(x, 0.025, 0.925) for x in p_t33]
                f_champ, _ = apply_fusion_v2_cube_sheets(
                    fusion_mod, p_rv3, [0.5 * (a + b) for a, b in zip(p_t32, p_t33_ls25)], stacks_u8, msk_np, pts_np, anc,
                    vol_shape_zyx=(side, side, side), use_tear_rim=True, device=device,
                )

                if idx_v in audit_valid_indices:
                    # Live rejected-cube false-skip audit check!
                    p99_a = max((float(np.percentile(p[m], 99.0)) for p, m in zip(f_champ, msk_np) if np.any(m)), default=0.0)
                    f05_a = max((float(np.mean(p[m] >= 0.5)) for p, m in zip(f_champ, msk_np) if np.any(m)), default=0.0)
                    if p99_a >= 0.45 and f05_a >= 0.002:
                        void_disabled_scroll = True
                        print(f"  [w10-AUDIT-ALERT] {scroll} B{bi:02d}: audited SKIP cube triggered (p99={p99_a:.3f}, f05={f05_a:.4f}) -> disabling void skip!", flush=True)
                    continue

                ribbon_valid_indices.append(idx_v)
                prep = prepare_rank_preserving_cube(
                    pts_np, nrm_np, msk_np, stacks_u8, raw_u8, anchors=anc, band_3d=b3d, normal_3d=n3d,
                    splat_offsets=soft50["splat_offsets"], normal_step=float(soft50["normal_step"]),
                    chunk_size=int(soft50["chunk_size"]), device=device,
                )
                gate_3d = compute_voxel_papyrus_gate_3d(
                    raw_u8, anc, air_suppress=float(soft50["air_suppress"]),
                    tau_shift_sigma=float(soft50["tau_shift_sigma"]), device=device,
                )
                np.save(
                    tmp_dir / f"v_{idx_v:03d}_champ3d.npy",
                    splat_prepared_soft50_air88(prep, gate_3d, f_champ, pts_np, nrm_np, msk_np, side, alpha_t4=float(soft50["alpha_t4"]), device=device).astype(np.float16),
                )
                del prep, gate_3d, b3d, n3d
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            cm_rv3.model.cpu(); del cm_rv3; gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Stage-II Tier-1 Read-Only Assembly & T9-B Prose V2 + LOBO Block Extraction
            ct_vol = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.uint8)
            p3d_champ = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
            for idx_v in ribbon_valid_indices:
                org = valid_origins[idx_v]
                with np.load(tmp_dir / f"v_{idx_v:03d}_geom.npz") as gz:
                    ct_vol.write_subvolume(org, gz["raw_u8"])
                p3d_champ.add_crop(org, np.load(tmp_dir / f"v_{idx_v:03d}_champ3d.npy").astype(np.float32))
            ct_vol.freeze()
            p3d_champ.finalize(free_accumulators=True).freeze()

            th_min, th_max = (float(v) for v in win_rib["theta_range_rad"])
            z_lo_g, z_hi_g = (float(v) for v in win_rib["z_bounds_s0"])
            rho_bounds = (th_min, th_max, -105.0, 105.0, z_lo_g + 8.0, z_hi_g - 8.0)

            sync_out = synchronize_and_unwrap_ribbon_sheets(
                p3d_champ, ct_vol, lambda _z, uy=center_s0[0], ux=center_s0[1]: (uy, ux),
                rho_bounds, cube_shards=cube_shards, method="H5A-3", num_wraps=None, d_min=3.8,
                band_half_width_vx=2, projection="max", arc_step_vx=1.0, z_step_vx=1.0,
                solve_arc_step_vx=8.0, solve_z_step_vx=8.0, solve_r_step_vx=1.0,
                coords_are_global=False, unwrap_strips=True, r_guide_fn=win_guide["eval_fn"],
            )
            p3d_mut = int(sync_out.wrap_jump_risk["p3d_bytes_mutated"])
            non_cross = bool(sync_out.wrap_jump_risk["non_crossing_preserved"])
            if p3d_mut != 0:
                raise RuntimeError(f"READ-ONLY VIOLATION on {scroll} B{bi:02d}!")

            wrap_surfaces = _build_wrap_surfaces_from_sync(sync_out, center_s0)
            t7c_champ = scan_thin_shell_ribbon_and_column_periodicity(
                ct_vol, p3d_champ, wrap_surfaces, voxel_um=voxel_um, method="H7A-3", device=device,
            )
            if t7c_champ.p3d_bytes_mutated != 0 or not t7c_champ.p3d_sha256_preserved:
                raise RuntimeError(f"READ-ONLY VIOLATION (T7-C) on {scroll} B{bi:02d}!")

            wrap_metrics: dict[int, dict[str, Any]] = {}
            band_null_blocks: list[dict[str, Any]] = []
            band_fdr_cands: list[dict[str, Any]] = []
            best_w_id = 0
            best_w_key = (-1.0, -1.0)
            best_roi = (0, 128, 0, 128)
            st_rank = 2
            n_wraps_total = len(t7c_champ.wraps)

            for w in t7c_champ.wraps:
                band_null_blocks.extend(
                    _extract_nonoverlapping_ct_stratified_blocks(w.p_thin_bilat_2d, w.ct_mid_2d, voxel_um=voxel_um, block_mm=3.0)
                )
                surf = wrap_surfaces[w.wrap_id]
                pts_w, nrm_w = surf["pts_zyx"], surf["normals_zyx"]
                hz, ws_len = pts_w.shape[:2]
                win_w = min(ws_len, max(256, int(round(10.0 / dx_mm))))
                win_h = min(hz, max(256, int(round(5.0 / dx_mm))))
                col_e = np.mean(w.p_thin_bilat_2d, axis=0)
                c_pk = int(np.argmax(ndi.uniform_filter1d(col_e, size=min(ws_len, win_w))))
                x0 = max(0, min(ws_len - win_w, c_pk - win_w // 2))
                x1 = min(ws_len, x0 + win_w)
                y0 = max(0, (hz - win_h) // 2)
                y1 = min(hz, y0 + win_h)

                pts_sub = pts_w[y0:y1:st_rank, x0:x1:st_rank]
                nrm_sub = nrm_w[y0:y1:st_rank, x0:x1:st_rank]
                d_mid_sub = w.delta_mid_vx[y0:y1:st_rank, x0:x1:st_rank]
                pts_17 = pts_sub[None] + (d_mid_sub[None] + nu17[:, None, None])[..., None] * nrm_sub[None]
                ct_17 = ct_vol.sample_points_trilinear(pts_17, fill_value=0.0)
                p_17 = p3d_champ.sample_points_trilinear(pts_17, fill_value=0.0)

                nbr_id = (w.wrap_id + 1) if (w.wrap_id + 1 < n_wraps_total) else (w.wrap_id - 1 if w.wrap_id > 0 else w.wrap_id)
                p_pair = [p_17]
                ct_pair = [ct_17]
                if nbr_id != w.wrap_id:
                    wn = t7c_champ.wraps[nbr_id]
                    sn = wrap_surfaces[nbr_id]
                    pn = sn["pts_zyx"][y0:y1:st_rank, x0:x1:st_rank]
                    nn_w = sn["normals_zyx"][y0:y1:st_rank, x0:x1:st_rank]
                    d_mn = wn.delta_mid_vx[y0:y1:st_rank, x0:x1:st_rank]
                    pts_n17 = pn[None] + (d_mn[None] + nu17[:, None, None])[..., None] * nn_w[None]
                    p_pair.append(p3d_champ.sample_points_trilinear(pts_n17, fill_value=0.0))
                    ct_pair.append(ct_vol.sample_points_trilinear(pts_n17, fill_value=0.0))

                res_v2 = score_interwrap_decorrelated_prose_v2(
                    p_pair, ct_pair, nu_offsets_vx=nu17, voxel_um=voxel_um * float(st_rank),
                    p3d_volume_for_audit=(p3d_champ if w.wrap_id == 0 else None),
                )
                assert res_v2.p3d_bytes_mutated == 0 and res_v2.p3d_sha256_preserved
                wm_entry = {
                    "prose_score_v2": float(res_v2.prose_score_v2),
                    "h8c2_base_score": float(res_v2.h8c2_base_score),
                    "cross_wrap_ncc_2d_max": float(res_v2.cross_wrap_ncc_2d_max),
                    "bridge_plunge_veto": float(res_v2.bridge_plunge_veto),
                    "dominant_pitch_mm": float(res_v2.dominant_pitch_mm),
                    "review_lane": str(res_v2.review_lane),
                    "nbr_wrap_id": int(nbr_id) if nbr_id != w.wrap_id else None,
                    "roi_y0y1x0x1": (y0, y1, x0, x1),
                }
                wrap_metrics[w.wrap_id] = wm_entry
                roi_p2d = w.p_thin_bilat_2d[y0:y1:st_rank, x0:x1:st_rank]
                roi_ct2d = w.ct_mid_2d[y0:y1:st_rank, x0:x1:st_rank]
                band_fdr_cands.append(
                    {
                        "cluster_id": f"B{bi:02d}_W{w.wrap_id}",
                        "ct_patch_2d": roi_ct2d,
                        "raw_score": float(np.percentile(roi_p2d[roi_ct2d > 2.0], 99.0)) if np.any(roi_ct2d > 2.0) else 0.0,
                        "score_map_2d": roi_p2d,
                        "map_voxel_um": voxel_um * float(st_rank),
                    }
                )
                k_w = (float(res_v2.prose_score_v2), float(w.bilat_p99))
                if k_w > best_w_key:
                    best_w_key = k_w
                    best_w_id = w.wrap_id
                    best_roi = (y0, y1, x0, x1)

            contact_png = args.private_out_dir / f"private_wave10_ribbon_{scroll}_b{bi:02d}.png"
            qa = _render_private_wave10_contact_sheet(
                scroll=scroll, band_index=bi, axial_zone=args.axial_zone, voxel_um=voxel_um,
                t7c_champ=t7c_champ, wrap_metrics=wrap_metrics, out_png=contact_png,
                metadata_for_qa={"scroll": scroll, "band_index": bi, "axial_zone": args.axial_zone},
            )

            lobo_band_records.append({"band_index": bi, "null_blocks": band_null_blocks, "fdr_candidates": band_fdr_cands})
            band_priv_summaries.append(
                {
                    "band_index": bi,
                    "z_frac_start": band_plan["z_frac_start"],
                    "z_frac_end": band_plan["z_frac_end"],
                    "axial_height_mm": float(win_rib["axial_height_mm"]),
                    "arc_length_mm_actual": float(win_rib["arc_length_mm_actual"]),
                    "n_planned_crops": len(win_origins),
                    "n_inferred_crops": len(ribbon_valid_indices),
                    "measured_skip_fraction": vg["measured_skip_fraction"],
                    "n_skip_audited": len(audit_valid_indices),
                    "void_skip_disabled_by_audit": void_disabled_scroll,
                    "n_synchronized_wraps": n_wraps_total,
                    "non_crossing_preserved": non_cross,
                    "p3d_bytes_mutated": p3d_mut,
                    "top_prose_score_v2": float(wrap_metrics[best_w_id]["prose_score_v2"]),
                    "top_review_lane": str(wrap_metrics[best_w_id]["review_lane"]),
                    "ribbon_qa_passed": bool(qa["passed"]),
                    "band_runtime_min": (time.perf_counter() - t_band) / 60.0,
                }
            )

            # Retain tmp_dir only for the scroll's currently winning band for Tier-2 zoom escalation
            if best_w_key > best_scroll_key:
                if best_scroll_band_info is not None and best_scroll_band_info["tmp_dir"].exists():
                    shutil.rmtree(best_scroll_band_info["tmp_dir"], ignore_errors=True)
                best_scroll_key = best_w_key
                best_scroll_band_info = {
                    "band_index": bi, "wrap_id": best_w_id, "roi": best_roi,
                    "wm": wrap_metrics[best_w_id], "tmp_dir": tmp_dir,
                    "ribbon_valid_indices": ribbon_valid_indices, "valid_origins": valid_origins,
                    "win_rib": win_rib, "win_guide": win_guide, "cube_shards": cube_shards,
                }
            else:
                shutil.rmtree(tmp_dir, ignore_errors=True)

            del p3d_champ, ct_vol, sync_out, wrap_surfaces, t7c_champ
            gc.collect()

        # LOBO T9-D Scroll-Local Empirical-Null / EVT + N_eff Spatial FDR
        lobo_res = run_lobo_scroll_t9d_fdr(
            scroll=scroll, voxel_um=voxel_um, scan_kev=float(s0_multi["scan_kev"]),
            band_records=lobo_band_records, null_axial_zone=args.axial_zone,
            max_z_s0_inclusive=max_z_scroll, safe_reserved_z_start=int(s0_multi["safe_reserved_z_start"]),
            z_total_s0=int(s0_multi["z_total_s0"]),
        )

        # Tier-2 Escalation on Winning Band ONLY: H7C-3(T3-3) Comparator + Read-Only T9-F Dipole Diagnostic
        tier2_zoom_metrics = None
        if best_scroll_band_info is not None:
            binfo = best_scroll_band_info
            bi_w = int(binfo["band_index"])
            wid_w = int(binfo["wrap_id"])
            y0, y1, x0, x1 = binfo["roi"]
            tmp_w = binfo["tmp_dir"]
            r_idxs = binfo["ribbon_valid_indices"]
            v_orgs = binfo["valid_origins"]

            ct_vol = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.uint8)
            p3d_champ = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
            p3d_h7c3 = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)

            t9f_fringe_p99, t9f_inc_p99 = 0.0, 0.0
            mid_idx = r_idxs[len(r_idxs) // 2] if r_idxs else 0
            for idx_v in r_idxs:
                org = v_orgs[idx_v]
                with np.load(tmp_w / f"v_{idx_v:03d}_geom.npz") as gz:
                    raw_u8 = gz["raw_u8"]
                    pts_np, nrm_np, msk_np = gz["points_np"], gz["normals_np"], gz["mask_np"]
                    stacks_u8 = [gz["stacks_u8"][k] for k in range(gz["stacks_u8"].shape[0])]
                    av = gz["anc_vec"]
                anc = ScrollAnchorStats(float(av[0]), float(av[1]), float(av[2]), float(av[3]))
                with np.load(tmp_w / f"v_{idx_v:03d}_surf.npz") as sz:
                    b3d = sz["band_3d"] if "band_3d" in sz.files else None
                    n3d = sz["normal_3d"] if "normal_3d" in sz.files else None
                with np.load(tmp_w / f"v_{idx_v:03d}_adp.npz") as az:
                    p_t32 = [az["t3_2_so2"][k].astype(np.float32) for k in range(az["t3_2_so2"].shape[0])]
                    p_t33 = [az["t3_3_hn"][k].astype(np.float32) for k in range(az["t3_3_hn"].shape[0])]
                with np.load(tmp_w / f"v_{idx_v:03d}_rv3.npz") as rz:
                    p_rv3 = [rz["p_rv3"][k].astype(np.float32) for k in range(rz["p_rv3"].shape[0])]

                f_h7c3 = apply_h7c3_cube_sheets(
                    p_rv3, p_t32, p_t33, stacks_u8, msk_np, pts_np, anc,
                    ls_floors=((0.25, 0.50), (0.125, 0.75), (0.025, 0.925)),
                    vol_shape_zyx=(side, side, side), voxel_um=voxel_um, use_tear_rim=True, method="H7C-3", device=device,
                )["consensus_2d"]
                prep = prepare_rank_preserving_cube(
                    pts_np, nrm_np, msk_np, stacks_u8, raw_u8, anchors=anc, band_3d=b3d, normal_3d=n3d,
                    splat_offsets=soft50["splat_offsets"], normal_step=float(soft50["normal_step"]),
                    chunk_size=int(soft50["chunk_size"]), device=device,
                )
                gate_3d = compute_voxel_papyrus_gate_3d(
                    raw_u8, anc, air_suppress=float(soft50["air_suppress"]),
                    tau_shift_sigma=float(soft50["tau_shift_sigma"]), device=device,
                )
                h7_vol = splat_prepared_soft50_air88(prep, gate_3d, f_h7c3, pts_np, nrm_np, msk_np, side, alpha_t4=float(soft50["alpha_t4"]), device=device)
                ch_vol = np.load(tmp_w / f"v_{idx_v:03d}_champ3d.npy").astype(np.float32)
                ct_vol.write_subvolume(org, raw_u8)
                p3d_champ.add_crop(org, ch_vol)
                p3d_h7c3.add_crop(org, h7_vol)

                if idx_v == mid_idx:
                    ct_t = torch.from_numpy(np.ascontiguousarray(raw_u8, dtype=np.float32)).to(device)
                    ch_t = torch.from_numpy(np.ascontiguousarray(ch_vol, dtype=np.float32)).to(device)
                    t9f_r = compute_phase_dipole_fringe_map_3d(
                        ct_t, voxel_um=voxel_um, p3d_cube=ch_t, return_derived_map=False, verify_readonly=True,
                    )
                    assert t9f_r.ct_bytes_mutated == 0 and t9f_r.p3d_bytes_mutated == 0
                    t9f_fringe_p99 = round(float(torch.quantile(t9f_r.p_fringe.reshape(-1)[::8], 0.99).item()), 4)
                    t9f_inc_p99 = round(float(torch.quantile(t9f_r.p_inclusion.reshape(-1)[::8], 0.99).item()), 4)
                    del ct_t, ch_t, t9f_r
                del prep, gate_3d, h7_vol, ch_vol

            ct_vol.freeze()
            p3d_champ.finalize(free_accumulators=True).freeze()
            p3d_h7c3.finalize(free_accumulators=True).freeze()

            th_min, th_max = (float(v) for v in binfo["win_rib"]["theta_range_rad"])
            z_lo_g, z_hi_g = (float(v) for v in binfo["win_rib"]["z_bounds_s0"])
            rho_b = (th_min, th_max, -105.0, 105.0, z_lo_g + 8.0, z_hi_g - 8.0)
            sync_z = synchronize_and_unwrap_ribbon_sheets(
                p3d_champ, ct_vol, lambda _z, uy=center_s0[0], ux=center_s0[1]: (uy, ux),
                rho_b, cube_shards=binfo["cube_shards"], method="H5A-3", num_wraps=None, d_min=3.8,
                band_half_width_vx=2, projection="max", arc_step_vx=1.0, z_step_vx=1.0,
                solve_arc_step_vx=8.0, solve_z_step_vx=8.0, solve_r_step_vx=1.0,
                coords_are_global=False, unwrap_strips=True, r_guide_fn=binfo["win_guide"]["eval_fn"],
            )
            ws_z = _build_wrap_surfaces_from_sync(sync_z, center_s0)
            t7_ch = scan_thin_shell_ribbon_and_column_periodicity(ct_vol, p3d_champ, ws_z, voxel_um=voxel_um, method="H7A-3", device=device)
            t7_h7 = scan_thin_shell_ribbon_and_column_periodicity(ct_vol, p3d_h7c3, ws_z, voxel_um=voxel_um, method="H7A-3", device=device)

            w_b = t7_ch.wraps[wid_w]
            s_b = ws_z[wid_w]
            pts_17 = s_b["pts_zyx"][y0:y1, x0:x1][None] + (w_b.delta_mid_vx[y0:y1, x0:x1][None] + nu17[:, None, None])[..., None] * s_b["normals_zyx"][y0:y1, x0:x1][None]
            ct_17_z = ct_vol.sample_points_trilinear(pts_17, fill_value=0.0)
            p_ch_17_z = p3d_champ.sample_points_trilinear(pts_17, fill_value=0.0)
            valid_z = ct_17_z[8] > 2.0
            p_ch_z = w_b.p_thin_bilat_2d[y0:y1, x0:x1]
            p_h7_z = t7_h7.wraps[wid_w].p_thin_bilat_2d[y0:y1, x0:x1]
            nbr_wid = binfo["wm"]["nbr_wrap_id"]
            p_nbr_z = t7_ch.wraps[nbr_wid].p_thin_bilat_2d[y0:y1, x0:x1] if nbr_wid is not None else None

            tier2_zoom_metrics = {
                "band_index": bi_w,
                "wrap_id": wid_w,
                "review_lane": str(binfo["wm"]["review_lane"]),
                "prose_score_v2": round(float(binfo["wm"]["prose_score_v2"]), 5),
                "h8c2_base_score": round(float(binfo["wm"]["h8c2_base_score"]), 5),
                "cross_wrap_ncc_2d_max": round(float(binfo["wm"]["cross_wrap_ncc_2d_max"]), 4),
                "bridge_plunge_veto": round(float(binfo["wm"]["bridge_plunge_veto"]), 4),
                "champ_p99": round(float(np.percentile(p_ch_z[valid_z], 99.0)) if np.any(valid_z) else 0.0, 4),
                "champ_frac05": round(float(np.mean(p_ch_z[valid_z] >= 0.5)) if np.any(valid_z) else 0.0, 6),
                "h7c3_p99": round(float(np.percentile(p_h7_z[valid_z], 99.0)) if np.any(valid_z) else 0.0, 4),
                "h7c3_frac05": round(float(np.mean(p_h7_z[valid_z] >= 0.5)) if np.any(valid_z) else 0.0, 6),
                "t9f_p_fringe_p99": t9f_fringe_p99,
                "t9f_p_inclusion_p99": t9f_inc_p99,
                "p3d_bytes_mutated": int(t7_ch.p3d_bytes_mutated + t7_h7.p3d_bytes_mutated),
            }
            _render_private_wave10_zoom_6panel(
                scroll=scroll, band_index=bi_w, wrap_id=wid_w, nbr_wrap_id=nbr_wid, voxel_um=voxel_um,
                ct_mid_2d=w_b.ct_mid_2d[y0:y1, x0:x1], p_h7c3_bilat=p_h7_z, p_champ_bilat=p_ch_z,
                p_nbr_bilat=p_nbr_z, ct_stack_17=ct_17_z, p_stack_17=p_ch_17_z,
                metrics=tier2_zoom_metrics, out_png=args.private_out_dir / f"private_wave10_zoom_{scroll}.png",
            )
            shutil.rmtree(tmp_w, ignore_errors=True)
            del ct_vol, p3d_champ, p3d_h7c3, sync_z, ws_z, t7_ch, t7_h7
            gc.collect()

        priv_rec = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "scroll": scroll,
            "role": role,
            "axial_zone": args.axial_zone,
            "voxel_um": voxel_um,
            "crop_extent_um": round(side * voxel_um, 1),
            "all_crops_compliant_le_2p5mm": True,
            "lower_two_thirds_null_firewall_enforced": True,
            "axial_coverage_fraction": sum(b["axial_height_mm"] for b in band_priv_summaries) / float(s0_multi["eligible_span_mm"]),
            "bands": band_priv_summaries,
            "lobo_t9d_fdr": lobo_res,
            "tier2_zoom_metrics": tier2_zoom_metrics,
            "total_scroll_min": (time.perf_counter() - t_scroll) / 60.0,
        }
        priv_sum_p.write_text(json.dumps(priv_rec, indent=2) + "\n", encoding="utf-8")
        public_scrolls[scroll] = sanitize_public_wave10_record(priv_rec)
        _write_public()

        if do_upload:
            try:
                from huggingface_hub import HfApi

                api_inc = HfApi(token=os.environ.get("HF_TOKEN"))
                info_inc = api_inc.repo_info(repo_id=str(args.upload_hf_repo), repo_type="model")
                assert info_inc.private is True, f"REFUSING UPLOAD: {args.upload_hf_repo} is NOT private!"
                for fp_inc in sorted(args.private_out_dir.glob(f"private_wave10_*_{scroll}*")):
                    api_inc.upload_file(
                        path_or_fileobj=str(fp_inc),
                        path_in_repo=f"phase4_private_ribbons/wave10/{fp_inc.name}",
                        repo_id=str(args.upload_hf_repo),
                        repo_type="model",
                        commit_message=f"Wave 10 {scroll}: {fp_inc.name}",
                    )
                api_inc.upload_file(
                    path_or_fileobj=str(args.public_out_json),
                    path_in_repo="phase4_wave10/p4_wave10_multiband_pilot_public.json",
                    repo_id=str(args.upload_hf_repo),
                    repo_type="model",
                    commit_message=f"Wave 10 incremental public summary ({scroll})",
                )
            except Exception as exc_inc:
                print(f"  [w10] WARNING: incremental HF upload skipped ({exc_inc})", flush=True)

        # Stage-0 Known-Ink Positive Control Hard Kill-Gate!
        if role == "stage0_known_ink_positive_control":
            z_m = tier2_zoom_metrics or {}
            if float(z_m.get("champ_p99", 0.0)) < 0.35:
                raise RuntimeError(
                    f"STAGE-0 POSITIVE CONTROL KILL-GATE TRIGGERED on {scroll}: "
                    f"champ_p99={z_m.get('champ_p99')} < 0.35! Halting before unread scroll spend."
                )
            print(f"[w10] Stage-0 positive control ({scroll}) PASSED (p99={z_m.get('champ_p99'):.3f}, lane={z_m.get('review_lane')})!", flush=True)

    _write_public()
    print(f"[w10] ALL WAVE-10 STAGES COMPLETE -> {args.public_out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
