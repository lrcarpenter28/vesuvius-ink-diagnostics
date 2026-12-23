"""Phase 4 Wave 10 — Hardened Multi-Band Lower-2/3 Discovery Pilot (Post-Ada Audit Revision).

Addresses every blocker in `Wave10_Prelaunch_Audit.md` (`HOLD` -> hardened two-job release):
  1. Isolated Execution Modes (`--mode {control-only, unread-discovery, dry-run-synthetic}`):
       - `control-only` (Job 1): runs strictly on the pinned, SHA-256-locked, 0-atlas-overlap,
         512-vx-embargoed lower-2/3 `PHerc1447` (`w058`) labeled acceptance bundle. Atomically writes
         `RUNNING` -> `FAILED` | `PASS` in `control_gate_manifest.json` (`allow_nan=False`) only after
         verifying pipeline integrity, unrounded finite float64 recall/FPR/AUROC/coverage bounds at
         frozen `tau_ref_r70`, `0 B` mutation, and confirmed private HF upload.
       - `unread-discovery` (Job 2): hard-refuses to open ANY unread S3 store unless a verified
         `control_gate_manifest.json` reports `state == "PASS"` with exact matching runner & 6-ckpt
         SHA-256 digests and all bounds met. Re-validates every saved scroll summary on `--resume`.
       - `dry-run-synthetic`: 0-CU offline pipeline & firewall check.
  2. Exact Stage-0 Reference Model Identity (`fusion_v2_b20_3reader`):
       - Restores `t3_2b_fast_conv3d/best_ema.pth` alongside `T3-2` and `T3-3` off the shared
         `DinoVol` pyramid (`0.5 * (p_t32 + p_t32b)` fused with `reader-v3`, `w=0.20`, `tear_rim`).
       - Shared `fp16 -> fp32` casting helper; NPZ members read once per cube outside sheet loops.
       - Startup CUDA health check (refuses CPU fallback in paid modes), SHA-256 verification of all
         6 pinned checkpoints, and `tf32=False` deterministic settings.
  3. `T9-A` Void Gate in Frozen Shadow Mode:
       - Logs `KEEP` / `UNCERTAIN_PASS_THROUGH` / `WOULD_SKIP` + same-sheet coherent shadow alerts
         + explicit `split_failed_requires_review` while inferring EVERY fetched cube (`0` drops).
  4. Strictly Lower-2/3 CT-Only Geometry & `4 + 1` Realized-Embargo Band Plan:
       - Recomputes umbilicus strictly from lower-2/3 Level-4 CT (zero upper-survey catalog reads).
       - Uses `_strictest_lower_two_thirds_z_limit` (`min(starts)`), `stride_z=208` (`672 vx` ->
         `>= 5.67 mm` usable height at `8.640 um` / `6.14 mm` at `9.362 um`), `4` adaptive bands
         (`max_bands=4` pre-selection cap) + `1` seeded uniform lower sentinel with realized
         post-clamp integer free gap `>= max(ceil(2000/voxel_um), 256)` voxels.
  5. Target-Only `T9-B`, Arc-Length / Observed-Support Mask, & Shared Fixed `3x3 mm` Descriptive `T9-D`:
       - Resamples wraps at uniform `1.0 vx` physical arc length with true surface-tangent normals
         and propagates `obs_vol` (`>= 0.95`). Scores ONLY the nominated target wrap
         (`target_wrap_index=0`) over its full supported axial height (no `5.0 mm` cap).
       - Single shared fixed-origin `3.0 x 3.0 mm` arc-length tile extractor (`>= 90%` observed & CT
         support, finite linear `p99`). Descriptive LOBO empirical percentiles & exact denominators
         only (`UNAVAILABLE_SINGLE_BAND` on 1 band, `ABSTAIN_LT12_REF` without pooling/double-counting,
         `0` discovery flags, `0` EVT flags).
  6. Bounded Disk (`>= 18 GiB` guard), Compact Per-Band Replay & `#1` Primary + `#2` Runner-Up Zooms:
       - Runs Tier-2 `H7C-3(T3-3)` comparator + read-only `T9-F` (`exact CPU quantile`) on the cube
         physically covering the winning ROI centroid before deleting `tmp_dir`.
       - Strips `z_frac_start`/`z_frac_end` from outward JSONs; fails closed on HF privacy checks.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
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
    _strictest_lower_two_thirds_z_limit,
    build_observed_support_volume,
    compute_coarse_scroll_foreground_mask,
    estimate_lower_slice_center_yx,
    fit_elliptical_radial_guide,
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
    gate_cube_for_ink_inference,
    plan_multiband_axial_sweeps,
    score_interwrap_decorrelated_prose_v2,
    validate_ribbon_diagnostics,
)
from vesuvius_lab.turn9b_operators import (
    assert_coordinate_free_dict,
    compute_phase_dipole_fringe_map_3d,
    evaluate_matched_recall_metrics,
)

# =============================================================================
# PINNED IDENTITY REGISTRY
# =============================================================================

DEFAULT_WAVE10_PILOT_SCROLLS: tuple[str, ...] = ("PHerc0813", "PHerc0800")
ALLOWED_PRIVATE_HF_REPO: str = "bedraggler/vesuvius-p1-ink-ablation"
WAVE10_HEADER_TAG: str = "WAVE-10"
PINNED_INCROP_COMMIT: str = "1d6c2bb2cb91495ec5f2242e9f1d2ca6633c406d"
PINNED_VILLA_BASE_COMMIT: str = "f182f60bde294c50583515b7a1e97e44386af848"
PINNED_CHECKPOINT_SHA256: dict[str, str] = {
    "t3_2": "10ff0bf614df9773e7040298fd13658f4857b46931dad61a83a412981019cd86",
    "t3_2b": "ac068f672871525bb8b5dab9399beb0d4d91397507f0b21a74e92cc9b0c30c75",
    "t3_3": "4dec0bea3eb710b9d70bd1d08bfcb8a09e6eaaf853edfa0ec16a1d0fd69ecb85",
    "atlas": "d08057e3e56edddb9e074e906c6e3e8c666eb333bdb0698c87c338f118b91926",
    "dinovol": "e18b358fdefa82ac1940ced74c8487f281099f667bed4872d9105856e918f116",
    "rv3": "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
}


# =============================================================================
# 1. HASHING, ATOMIC JSON, PRIVACY & STARTUP INTEGRITY HELPERS
# =============================================================================


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def compute_torch_state_tensor_digest(path: Path) -> str:
    """Torch-version-independent SHA-256 over sorted tensor names, dtypes, shapes, and raw bytes (matches fetch_weights.py:digest)."""
    tensors = torch.load(path, map_location="cpu", weights_only=True)
    total = hashlib.sha256()
    for name in sorted(tensors):
        arr = tensors[name].detach().cpu().contiguous().numpy()
        total.update(f"{name} {arr.dtype} {arr.shape}".encode("utf-8"))
        total.update(arr.tobytes())
    return total.hexdigest()


def compute_runner_code_digest() -> str:
    """Stable SHA-256 over this runner and core Wave-10 operator modules."""
    h = hashlib.sha256()
    root = _SCRIPT_DIR.parent
    for rel in (
        "scripts/run_phase4_wave10_multiband_pilot.py",
        "src/vesuvius_lab/phase3_3d_scout.py",
        "src/vesuvius_lab/turn9a_operators.py",
        "src/vesuvius_lab/turn9b_operators.py",
    ):
        fp = root / rel
        h.update(rel.encode("utf-8"))
        h.update(sha256_file(fp).encode("utf-8"))
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Strict non-NaN atomic JSON write via temp file + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def cast_fp16_roundtrip_f32(arr_or_list: Any) -> list[np.ndarray]:
    """Shared serialization/casting contract ensuring identical fp16->fp32 inputs in Stage 0, Tier 1 & Tier 2."""
    if isinstance(arr_or_list, np.ndarray):
        a = np.asarray(arr_or_list, dtype=np.float16).astype(np.float32)
        return [a[k] for k in range(a.shape[0])]
    return [np.asarray(x, dtype=np.float16).astype(np.float32) for x in arr_or_list]


def verify_pinned_checkpoints(ckpt_paths: Mapping[str, Path]) -> dict[str, str]:
    verified: dict[str, str] = {}
    for name, expected_sha in PINNED_CHECKPOINT_SHA256.items():
        if name not in ckpt_paths:
            raise RuntimeError(f"Missing pinned checkpoint mapping for {name!r}")
        fp = ckpt_paths[name]
        if not fp.is_file():
            raise FileNotFoundError(f"Pinned checkpoint {name!r} not found at {fp}")
        got = compute_torch_state_tensor_digest(fp) if name == "dinovol" else sha256_file(fp)
        if got != expected_sha:
            raise RuntimeError(f"SHA-256 MISMATCH on checkpoint {name!r}: got={got} expected={expected_sha}")
        verified[name] = got
    return verified


def verify_private_hf_repo(repo_id: str, api: Any | None = None) -> Any:
    """Fail closed unless repo_id exactly matches the allowed private repo and is confirmed private."""
    rid = str(repo_id).strip()
    if rid != ALLOWED_PRIVATE_HF_REPO:
        raise RuntimeError(
            f"PRIVATE HF FIREWALL ABORT: repo_id={rid!r} != allowed {ALLOWED_PRIVATE_HF_REPO!r}"
        )
    if api is None:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN missing; refusing unauthenticated HF operation in fail-closed mode.")
        api = HfApi(token=token)
    info = api.repo_info(repo_id=rid, repo_type="model")
    if getattr(info, "private", None) is not True:
        raise RuntimeError(f"PRIVATE HF FIREWALL ABORT: {rid!r} is NOT private (private={getattr(info, 'private', None)!r})!")
    return api


def upload_allowlisted_files_private_hf(
    *,
    repo_id: str,
    files_with_remote_paths: Sequence[tuple[Path, str]],
    commit_message: str,
    api: Any | None = None,
) -> dict[str, str]:
    """Fail-closed upload of explicit allowlisted current-run files with SHA-256 verification."""
    api_ok = verify_private_hf_repo(repo_id, api=api)
    uploaded: dict[str, str] = {}
    for local_p, remote_p in files_with_remote_paths:
        if not local_p.is_file():
            raise FileNotFoundError(f"Refusing to upload missing allowlisted artifact: {local_p}")
        digest = sha256_file(local_p)
        api_ok.upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=str(remote_p),
            repo_id=str(repo_id),
            repo_type="model",
            commit_message=commit_message,
        )
        uploaded[str(remote_p)] = digest
    return uploaded


def require_cuda_and_pin_determinism(*, allow_cpu: bool, seed: int = 42) -> tuple[torch.device, float, str]:
    """Refuse silent CPU fallback in paid runs and verify live CUDA kernel execution."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if not torch.cuda.is_available():
        if not allow_cpu:
            raise RuntimeError("Paid Wave-10 mode requires healthy CUDA GPU; CPU fallback refused.")
        return torch.device("cpu"), 0.0, "CPU"
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    probe = torch.randn((32, 32), device=dev, dtype=torch.float32)
    check = float((probe @ probe.T).trace().item())
    if not math.isfinite(check) or check <= 0.0:
        raise RuntimeError(f"CUDA kernel health check failed: trace={check!r}")
    torch.cuda.synchronize()
    total_gib = float(torch.cuda.get_device_properties(dev).total_memory) / float(1024**3)
    return dev, total_gib, torch.cuda.get_device_name(0)


def check_free_disk_bytes(target_dir: Path, *, min_free_gib: float = 18.0) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_b = int(shutil.disk_usage(target_dir).free)
    req_b = int(min_free_gib * (1024**3))
    if free_b < req_b:
        raise RuntimeError(
            f"LOW DISK GUARD ABORT: {target_dir} has {free_b / 1024**3:.2f} GiB free < required {min_free_gib:.1f} GiB"
        )
    return free_b


# =============================================================================
# 2. AXIAL-ZONE FIREWALL, REALIZED 4+1 BAND PLANNER & SHADOW VOID GATE
# =============================================================================


def enforce_t9d_axial_zone_firewall(
    *,
    null_axial_zone: str,
    max_z_s0_inclusive: int,
    safe_reserved_z_start: int,
    scroll: str = "",
) -> None:
    """Hard-block any calibration or lower-2/3 sweep entering `[safe_reserved_z_start, z_total)`."""
    if str(null_axial_zone) != "lower_two_thirds":
        raise RuntimeError(
            f"AXIAL-ZONE FIREWALL ABORT ({scroll}): requires 'lower_two_thirds', got {null_axial_zone!r}."
        )
    if int(max_z_s0_inclusive) >= int(safe_reserved_z_start):
        raise RuntimeError(
            f"AXIAL-ZONE FIREWALL ABORT ({scroll}): max_z_s0_inclusive={max_z_s0_inclusive} "
            f">= safe_reserved_z_start={safe_reserved_z_start} enters reserved upper-1/3!"
        )


def compute_embargo_gap_vx(voxel_um: float, *, min_gap_mm: float = 2.0, min_gap_vx: int = 256) -> int:
    """Project embargo gap in integer voxels: max(ceil(2000 um / voxel_um), 256)."""
    return max(int(math.ceil((float(min_gap_mm) * 1000.0) / float(voxel_um))), int(min_gap_vx))


def verify_pairwise_realized_band_gaps(
    intervals_z0_z1_excl: Sequence[tuple[int, int]],
    *,
    min_gap_vx: int,
    strict_lower_z_limit: int,
) -> dict[str, Any]:
    """Verify every realized half-open `[z0, z1)` interval lies in `[0, limit)` and respects embargo gap."""
    if not intervals_z0_z1_excl:
        return {"ok": True, "n_bands": 0, "min_gap_vx": None, "union_length_vx": 0}
    ivs = [(int(a), int(b)) for a, b in intervals_z0_z1_excl]
    for a, b in ivs:
        if a < 0 or b <= a or b > int(strict_lower_z_limit):
            raise RuntimeError(
                f"REALIZED INTERVAL VIOLATION: [{a}, {b}) outside [0, {strict_lower_z_limit})"
            )
    ordered = sorted(ivs)
    min_found = None
    for i in range(len(ordered) - 1):
        gap = ordered[i + 1][0] - ordered[i][1]
        min_found = gap if min_found is None else min(min_found, gap)
        if gap < int(min_gap_vx):
            raise RuntimeError(
                f"REALIZED EMBARGO GAP VIOLATION: {ordered[i]} vs {ordered[i + 1]} has gap={gap} vx < {min_gap_vx} vx"
            )
    union_len = sum(b - a for a, b in ordered)
    return {"ok": True, "n_bands": len(ordered), "min_gap_vx": int(min_found) if min_found is not None else None, "union_length_vx": int(union_len)}


def plan_lower_4plus1_band_intervals(
    *,
    scroll_id: str,
    strict_lower_z_limit: int,
    voxel_um: float,
    axial_intactness_profile: Sequence[float] | None,
    n_adaptive: int = 4,
    include_uniform_sentinel: bool = True,
    band_height_vx: int = 672,
    tangential_arc_mm: float = 38.0,
    seed: int = 20261220,
) -> list[dict[str, Any]]:
    """Plan `4` adaptive CT-intactness bands + `1` seeded uniform lower sentinel with realized >=2.0 mm gaps.

    Applies `max_bands=n_adaptive` BEFORE greedy selection (eliminating lower-Z truncation bias),
    uses true half-open integer intervals `[z0, z0 + band_height_vx)` inside `[0, strict_lower_z_limit)`,
    and deterministically selects the 1 uniform lower sentinel from remaining embargo-disjoint positions.
    """
    limit = int(strict_lower_z_limit)
    h_vx = int(band_height_vx)
    if h_vx <= 0 or h_vx > limit:
        raise ValueError(f"band_height_vx={h_vx} cannot fit in lower zone [0, {limit})")
    gap_vx = compute_embargo_gap_vx(voxel_um, min_gap_mm=2.0, min_gap_vx=256)
    gap_mm = (float(gap_vx) * float(voxel_um)) / 1000.0
    h_mm = (float(h_vx) * float(voxel_um)) / 1000.0
    span_mm = (float(limit) * float(voxel_um)) / 1000.0

    # Enforce sufficient extra spacing so greedy binning + integer rounding never breaks realized gap_vx
    t9a_plan = plan_multiband_axial_sweeps(
        scroll_id=scroll_id,
        eligible_axial_span_mm=span_mm,
        voxel_um=float(voxel_um),
        band_height_mm=h_mm,
        tangential_arc_mm=float(tangential_arc_mm),
        cu_budget=100.0,  # cap strictly via max_bands so greedy priority is preserved!
        cu_per_band_baseline=3.71,
        axial_intactness_profile=axial_intactness_profile,
        mode="adaptive",
        void_skip_fraction=0.0,
        overhead_fraction=0.0,
        tier1_speedup_factor=1.0,
        min_gap_mm=gap_mm + 0.50,
        max_bands=int(n_adaptive),
    )
    cap_frac = 2.0 / 3.0
    realized: list[dict[str, Any]] = []
    used_intervals: list[tuple[int, int]] = []

    def _conflicts(z0_c: int) -> bool:
        z1_c = z0_c + h_vx
        if z0_c < 0 or z1_c > limit:
            return True
        for ua, ub in used_intervals:
            if not (z1_c + gap_vx <= ua or z0_c >= ub + gap_vx):
                return True
        return False

    for b in t9a_plan.bands:
        rel_mid = (0.5 * (float(b.z_frac_start) + float(b.z_frac_end))) / cap_frac
        z_mid = int(round(rel_mid * float(limit)))
        z0 = max(0, min(limit - h_vx, z_mid - h_vx // 2))
        if _conflicts(z0):
            # Snap to nearest non-conflicting integer start within +-2 * gap_vx if rounding nudged a boundary
            found = None
            for d in range(1, max(2 * gap_vx, 512) + 1):
                for cand in (z0 - d, z0 + d):
                    if not _conflicts(cand):
                        found = cand
                        break
                if found is not None:
                    break
            if found is None:
                continue
            z0 = found
        used_intervals.append((z0, z0 + h_vx))
        realized.append(
            {
                "band_role": "adaptive_ct_intactness",
                "z0_s0": int(z0),
                "z1_s0_excl": int(z0 + h_vx),
                "z_center_s0": int(z0 + h_vx // 2),
                "intactness_score": float(b.intactness_score),
            }
        )

    # Seeded uniform lower-2/3 sentinel drawn from all remaining embargo-compliant integer z0 positions
    if include_uniform_sentinel:
        valid_starts = [z0 for z0 in range(0, limit - h_vx + 1, 16) if not _conflicts(z0)]
        if valid_starts:
            rng = np.random.default_rng(int(seed) + sum(ord(ch) for ch in scroll_id))
            pick = int(valid_starts[int(rng.integers(0, len(valid_starts)))])
            used_intervals.append((pick, pick + h_vx))
            realized.append(
                {
                    "band_role": "uniform_lower_sentinel",
                    "z0_s0": int(pick),
                    "z1_s0_excl": int(pick + h_vx),
                    "z_center_s0": int(pick + h_vx // 2),
                    "intactness_score": None,
                }
            )

    realized.sort(key=lambda d: int(d["z0_s0"]))
    for bi, item in enumerate(realized):
        item["band_index"] = int(bi)
    verify_pairwise_realized_band_gaps(
        [(int(d["z0_s0"]), int(d["z1_s0_excl"])) for d in realized],
        min_gap_vx=gap_vx,
        strict_lower_z_limit=limit,
    )
    return realized


def evaluate_band_void_gate_shadow(
    raw_cubes: Sequence[np.ndarray],
    *,
    voxel_um: float,
    scroll: str,
    band_index: int,
    device: Any = None,
) -> dict[str, Any]:
    """T9-A CT-only void gate in FROZEN SHADOW MODE: logs WOULD_SKIP decisions while inferring ALL cubes."""
    decisions: list[dict[str, Any]] = []
    n_keep = 0
    n_unc = 0
    n_would_skip = 0
    gate_ms: list[float] = []

    for ci, raw in enumerate(raw_cubes):
        res = gate_cube_for_ink_inference(
            raw,
            voxel_um=float(voxel_um),
            audit_sample_prob=0.0,
            audit_seed=42,
            cube_key=f"{scroll}_b{band_index:02d}_c{ci:03d}",
            device=device,
        )
        if res.ct_tracking_uses_ink_input:
            raise RuntimeError("ZERO-INK VIOLATION in T9-A shadow void gate!")
        gate_ms.append(float(res.runtime_ms))
        if res.decision == "KEEP":
            n_keep += 1
            shadow_dec = "KEEP"
        elif res.decision == "UNCERTAIN_PASS_THROUGH":
            n_unc += 1
            shadow_dec = "UNCERTAIN_PASS_THROUGH"
        else:
            n_would_skip += 1
            shadow_dec = "WOULD_SKIP"
        decisions.append(
            {
                "cube_idx": int(ci),
                "shadow_decision": shadow_dec,
                "skip_reason": str(res.skip_reason),
                "intact_parenchyma_frac": float(res.intact_parenchyma_frac),
                "sheet_continuity_score": float(res.sheet_continuity_score),
            }
        )

    return {
        "shadow_mode_frozen": True,
        "n_cubes_total": len(raw_cubes),
        "n_keep": n_keep,
        "n_uncertain_pass_through": n_unc,
        "n_would_skip": n_would_skip,
        "would_skip_fraction": float(n_would_skip) / max(len(raw_cubes), 1),
        "infer_indices": list(range(len(raw_cubes))),
        "gate_median_ms": float(np.median(gate_ms)) if gate_ms else 0.0,
        "decisions": decisions,
    }


def compute_same_sheet_shadow_alert(
    f_champ_sheets: Sequence[np.ndarray],
    msk_sheets: Sequence[np.ndarray],
    *,
    p99_thr: float = 0.45,
    frac05_thr: float = 0.002,
) -> dict[str, Any]:
    """Evaluate sensitive same-sheet alert (`p99 >= thr OR frac05 >= thr` on the same sheet k)."""
    sheet_alerts = 0
    max_p99 = 0.0
    max_f05 = 0.0
    for p_s, m_s in zip(f_champ_sheets, msk_sheets):
        mb = np.asarray(m_s, dtype=bool)
        if not np.any(mb):
            continue
        vals = np.asarray(p_s, dtype=np.float64)[mb]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        p99 = float(np.quantile(vals, 0.99))
        f05 = float(np.mean(vals >= 0.5))
        max_p99 = max(max_p99, p99)
        max_f05 = max(max_f05, f05)
        if p99 >= float(p99_thr) or f05 >= float(frac05_thr):
            sheet_alerts += 1
    return {
        "triggered": bool(sheet_alerts > 0),
        "n_sheets_alerted": int(sheet_alerts),
        "max_sheet_p99": float(max_p99),
        "max_sheet_frac05": float(max_f05),
    }


# =============================================================================
# 3. PHYSICAL ARC-LENGTH WRAP SURFACES & SHARED FIXED 3x3 MM DESCRIPTIVE T9-D
# =============================================================================


def build_arclength_wrap_surfaces_from_sync(
    sync_out: Any,
    center_yx: tuple[float, float],
    *,
    target_arc_step_vx: float = 1.0,
) -> list[dict[str, Any]]:
    """Resample synchronized wrap surfaces onto uniform physical arc length with true surface normals."""
    z_grid = np.asarray(sync_out.z_grid, dtype=np.float64)
    th_grid = np.asarray(sync_out.theta_grid, dtype=np.float64)
    r_surfs = np.asarray(sync_out.r_surfaces, dtype=np.float64)
    uy, ux = float(center_yx[0]), float(center_yx[1])
    cos_t = np.cos(th_grid)
    sin_t = np.sin(th_grid)

    out: list[dict[str, Any]] = []
    for m_id in range(r_surfs.shape[0]):
        r_m = r_surfs[m_id]  # (Z, Theta)
        r_med = np.median(r_m, axis=0)
        ys_med = uy + r_med * sin_t
        xs_med = ux + r_med * cos_t
        ds_seg = np.hypot(np.diff(ys_med), np.diff(xs_med))
        cum_s = np.concatenate([[0.0], np.cumsum(ds_seg)])
        total_s = float(cum_s[-1])
        if total_s < 4.0:
            continue
        n_s = max(4, int(round(total_s / max(float(target_arc_step_vx), 0.5))) + 1)
        s_uni = np.linspace(0.0, total_s, n_s, dtype=np.float64)
        th_uni = np.interp(s_uni, cum_s, th_grid)

        # Interpolate r_m onto uniform physical arc-length columns row-wise
        r_uni = np.empty((z_grid.size, n_s), dtype=np.float64)
        for zi in range(z_grid.size):
            r_uni[zi] = np.interp(th_uni, th_grid, r_m[zi])

        yy = uy + r_uni * np.sin(th_uni)[None, :]
        xx = ux + r_uni * np.cos(th_uni)[None, :]
        zz = np.broadcast_to(z_grid[:, None], (z_grid.size, n_s))
        pts = np.stack([zz, yy, xx], axis=-1).astype(np.float32)

        # True surface-tangent inward normal perpendicular to (dy/ds, dx/ds)
        dy_ds = np.gradient(yy, axis=1)
        dx_ds = np.gradient(xx, axis=1)
        t_norm = np.maximum(np.hypot(dy_ds, dx_ds), 1e-8)
        # Inward candidate = (-dx_ds, +dy_ds) / t_norm, flipped to point toward scroll center
        ny = dx_ds / t_norm
        nx = -dy_ds / t_norm
        to_cy = uy - yy
        to_cx = ux - xx
        dot_in = ny * to_cy + nx * to_cx
        flip = np.where(dot_in < 0.0, -1.0, 1.0)
        nrm = np.zeros_like(pts, dtype=np.float32)
        nrm[..., 1] = (ny * flip).astype(np.float32)
        nrm[..., 2] = (nx * flip).astype(np.float32)

        out.append(
            {
                "wrap_id": int(m_id),
                "pts_zyx": pts,
                "normals_zyx": nrm,
                "arc_length_vx": float(total_s),
                "actual_ds_vx": float(total_s / max(n_s - 1, 1)),
            }
        )
    return out


def extract_fixed_3mm_arc_tiles(
    p_2d: np.ndarray,
    ct_2d: np.ndarray,
    obs_2d: np.ndarray,
    *,
    scroll: str,
    band_index: int,
    band_role: str,
    z0_s0: int,
    z1_s0_excl: int,
    wrap_id: int,
    voxel_um: float,
    tile_mm: float = 3.0,
    min_support_frac: float = 0.90,
) -> dict[str, Any]:
    """Single shared fixed-origin 3.0 x 3.0 mm non-overlapping arc-length tile extractor.

    Never shrinks partial tiles; requires `>= min_support_frac` observed & CT tissue support;
    rejects non-finite tiles explicitly; assigns unique opaque IDs and CT-only strata at native pitch.
    """
    p = np.asarray(p_2d, dtype=np.float64)
    ct = np.asarray(ct_2d, dtype=np.float64)
    obs = np.asarray(obs_2d, dtype=bool)
    if p.shape != ct.shape or p.shape != obs.shape:
        raise ValueError(f"Shape mismatch in tile extractor: p={p.shape}, ct={ct.shape}, obs={obs.shape}")

    h, w = p.shape
    dx_mm = float(voxel_um) / 1000.0
    tile_px = max(1, int(round(float(tile_mm) / max(dx_mm, 1e-6))))
    tiles: list[dict[str, Any]] = []
    n_excluded_partial = 0
    n_excluded_low_support = 0
    n_excluded_nonfinite = 0

    if h < tile_px or w < tile_px:
        return {
            "tiles": [],
            "tile_px": tile_px,
            "n_excluded_partial": 1,
            "n_excluded_low_support": 0,
            "n_excluded_nonfinite": 0,
        }

    # Count edge remainders explicitly without shrinking
    if h % tile_px != 0 or w % tile_px != 0:
        n_excluded_partial += 1

    for r_idx, y0 in enumerate(range(0, h - tile_px + 1, tile_px)):
        for c_idx, x0 in enumerate(range(0, w - tile_px + 1, tile_px)):
            p_b = p[y0 : y0 + tile_px, x0 : x0 + tile_px]
            ct_b = ct[y0 : y0 + tile_px, x0 : x0 + tile_px]
            obs_b = obs[y0 : y0 + tile_px, x0 : x0 + tile_px]
            if not (np.all(np.isfinite(p_b)) and np.all(np.isfinite(ct_b))):
                n_excluded_nonfinite += 1
                continue
            valid = obs_b & (ct_b > 2.0)
            supp_frac = float(np.mean(valid))
            if supp_frac < float(min_support_frac):
                n_excluded_low_support += 1
                continue
            stratum = classify_unsupervised_ct_stratum(ct_b, voxel_um=float(voxel_um))
            score = float(np.quantile(p_b[valid], 0.99, method="linear"))
            if not math.isfinite(score):
                n_excluded_nonfinite += 1
                continue
            opaque_id = hashlib.sha256(
                f"{scroll}:b{band_index:02d}:w{wrap_id}:r{r_idx}:c{c_idx}".encode("utf-8")
            ).hexdigest()[:16]
            tiles.append(
                {
                    "tile_id": opaque_id,
                    "band_index": int(band_index),
                    "band_role": str(band_role),
                    "z0_s0": int(z0_s0),
                    "z1_s0_excl": int(z1_s0_excl),
                    "wrap_id": int(wrap_id),
                    "stratum": str(stratum),
                    "support_frac": round(supp_frac, 4),
                    "tile_p99": score,
                }
            )
    return {
        "tiles": tiles,
        "tile_px": tile_px,
        "n_excluded_partial": n_excluded_partial,
        "n_excluded_low_support": n_excluded_low_support,
        "n_excluded_nonfinite": n_excluded_nonfinite,
    }


def compute_lobo_descriptive_tile_percentiles(
    *,
    scroll: str,
    voxel_um: float,
    band_tile_records: Sequence[Mapping[str, Any]],
    strict_lower_z_limit: int,
    min_ref_tiles_per_stratum: int = 12,
) -> dict[str, Any]:
    """Descriptive Leave-One-Band-Out empirical tile percentiles (ZERO inferential q/EVT discovery flags!).

    Verifies unique band IDs, realized `>= max(ceil(2000/voxel_um), 256)` vx disjointness, zero
    synthetic stratum pooling/double-counting, and abstains whenever `< 12` distinct reference tiles.
    """
    n_bands = len(band_tile_records)
    if n_bands < 2:
        return {
            "scroll": scroll,
            "status": "UNAVAILABLE_SINGLE_BAND",
            "mode": "descriptive_only_no_discovery_flags",
            "discovery_flags_enabled": False,
            "evt_enabled": False,
            "n_flagged": 0,
            "n_bands": n_bands,
            "band_results": [],
        }

    # Check unique band indices + physical disjointness across ALL bands
    seen_ids: set[int] = set()
    intervals: list[tuple[int, int]] = []
    for br in band_tile_records:
        bi = int(br["band_index"])
        if bi in seen_ids:
            raise RuntimeError(f"LOBO INTEGRITY ERROR ({scroll}): duplicate band_index={bi}")
        seen_ids.add(bi)
        z0 = int(br["z0_s0"])
        z1 = int(br["z1_s0_excl"])
        enforce_t9d_axial_zone_firewall(
            null_axial_zone="lower_two_thirds",
            max_z_s0_inclusive=z1 - 1,
            safe_reserved_z_start=strict_lower_z_limit,
            scroll=scroll,
        )
        intervals.append((z0, z1))

    gap_vx = compute_embargo_gap_vx(voxel_um, min_gap_mm=2.0, min_gap_vx=256)
    verify_pairwise_realized_band_gaps(intervals, min_gap_vx=gap_vx, strict_lower_z_limit=strict_lower_z_limit)

    band_results: list[dict[str, Any]] = []
    for bi_rec in band_tile_records:
        t_idx = int(bi_rec["band_index"])
        target_tiles = list(bi_rec.get("tiles", ()))
        # Reference tiles strictly from disjoint other bands (deduplicated by tile_id!)
        ref_by_stratum: dict[str, list[float]] = {}
        seen_ref_ids: set[str] = set()
        for oj_rec in band_tile_records:
            if int(oj_rec["band_index"]) == t_idx:
                continue
            for tile in oj_rec.get("tiles", ()):
                tid = str(tile["tile_id"])
                if tid in seen_ref_ids:
                    continue
                val = float(tile["tile_p99"])
                if not math.isfinite(val):
                    continue
                seen_ref_ids.add(tid)
                ref_by_stratum.setdefault(str(tile["stratum"]), []).append(val)

        stratum_summaries: dict[str, Any] = {}
        for s_name in sorted({"weave", "tear_rim", "fold_crest"} | set(ref_by_stratum.keys())):
            refs = np.asarray(ref_by_stratum.get(s_name, []), dtype=np.float64)
            targs = [float(t["tile_p99"]) for t in target_tiles if str(t["stratum"]) == s_name and math.isfinite(float(t["tile_p99"]))]
            if refs.size < int(min_ref_tiles_per_stratum):
                stratum_summaries[s_name] = {
                    "status": "ABSTAIN_LT12_REF",
                    "n_ref_tiles": int(refs.size),
                    "n_target_tiles": len(targs),
                    "best_target_p99": round(max(targs), 5) if targs else None,
                    "empirical_plus_one_tail": None,
                }
                continue
            best_t = max(targs) if targs else None
            emp_tail = (
                float(1 + int(np.sum(refs >= best_t - 1e-12))) / float(refs.size + 1)
                if best_t is not None
                else None
            )
            stratum_summaries[s_name] = {
                "status": "DESCRIPTIVE_OK",
                "n_ref_tiles": int(refs.size),
                "n_target_tiles": len(targs),
                "ref_p50": round(float(np.quantile(refs, 0.50)), 5),
                "ref_p95": round(float(np.quantile(refs, 0.95)), 5),
                "best_target_p99": round(best_t, 5) if best_t is not None else None,
                "empirical_plus_one_tail": round(emp_tail, 6) if emp_tail is not None else None,
            }

        band_results.append(
            {
                "band_index": t_idx,
                "band_role": str(bi_rec.get("band_role", "adaptive_ct_intactness")),
                "n_target_tiles_total": len(target_tiles),
                "n_distinct_ref_tiles_total": len(seen_ref_ids),
                "strata": stratum_summaries,
            }
        )

    return {
        "scroll": scroll,
        "status": "DESCRIPTIVE_OK",
        "mode": "descriptive_only_no_discovery_flags",
        "discovery_flags_enabled": False,
        "evt_enabled": False,
        "n_flagged": 0,
        "min_embargo_gap_vx": gap_vx,
        "n_bands": n_bands,
        "band_results": band_results,
    }


# =============================================================================
# 4. CONTROL-GATE STATE MACHINE (ATOMIC RUNNING -> FAILED | PASS)
# =============================================================================


def evaluate_control_gate_bounds(
    metrics: Mapping[str, Any],
    bounds: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Evaluate unrounded finite float64 PHerc1447 control metrics against frozen bounds."""
    failures: list[str] = []
    required_numeric = (
        "attained_recall",
        "hardneg_fpr",
        "artifact_neg_fpr",
        "fpr_at_r70",
        "auroc",
        "labeled_coverage_frac",
    )
    vals: dict[str, float] = {}
    for k in required_numeric:
        raw = metrics.get(k, None)
        if raw is None or isinstance(raw, bool):
            failures.append(f"missing_or_invalid:{k}")
            continue
        fv = float(raw)
        if not math.isfinite(fv):
            failures.append(f"nonfinite:{k}={raw!r}")
            continue
        vals[k] = fv

    if int(metrics.get("p3d_bytes_mutated", -1)) != 0:
        failures.append(f"p3d_mutated:{metrics.get('p3d_bytes_mutated')!r}")
    if metrics.get("ribbon_qa_passed") is not True:
        failures.append("ribbon_qa_failed")

    if "attained_recall" in vals and vals["attained_recall"] < float(bounds["min_required_recall"]):
        failures.append(f"attained_recall={vals['attained_recall']}<{float(bounds['min_required_recall'])}")
    if "hardneg_fpr" in vals and vals["hardneg_fpr"] > float(bounds["max_allowed_hardneg_fpr"]):
        failures.append(f"hardneg_fpr={vals['hardneg_fpr']}>{float(bounds['max_allowed_hardneg_fpr'])}")
    if "artifact_neg_fpr" in vals and vals["artifact_neg_fpr"] > float(bounds["max_allowed_artifact_fpr"]):
        failures.append(f"artifact_neg_fpr={vals['artifact_neg_fpr']}>{float(bounds['max_allowed_artifact_fpr'])}")
    if "fpr_at_r70" in vals and vals["fpr_at_r70"] > float(bounds["max_allowed_fpr_at_r70"]):
        failures.append(f"fpr_at_r70={vals['fpr_at_r70']}>{float(bounds['max_allowed_fpr_at_r70'])}")
    if "auroc" in vals and vals["auroc"] < float(bounds["min_required_auroc"]):
        failures.append(f"auroc={vals['auroc']}<{float(bounds['min_required_auroc'])}")
    if "labeled_coverage_frac" in vals and vals["labeled_coverage_frac"] < float(bounds["min_labeled_coverage_frac"]):
        failures.append(f"labeled_coverage_frac={vals['labeled_coverage_frac']}<{float(bounds['min_labeled_coverage_frac'])}")

    return len(failures) == 0, failures


def validate_control_gate_manifest(
    manifest_path: Path,
    *,
    expected_code_digest: str,
    expected_ckpt_sha256: Mapping[str, str],
) -> dict[str, Any]:
    """Fail-closed verifier run BEFORE opening any unread S3 store in Job 2."""
    if not manifest_path.is_file():
        raise RuntimeError(f"CONTROL GATE BLOCK: manifest not found at {manifest_path}")
    raw_txt = manifest_path.read_text(encoding="utf-8")
    doc = json.loads(
        raw_txt,
        parse_constant=lambda c: (_ for _ in ()).throw(RuntimeError(f"CONTROL GATE BLOCK: invalid JSON constant {c!r}")),
    )
    if doc.get("state") != "PASS":
        raise RuntimeError(f"CONTROL GATE BLOCK: state={doc.get('state')!r} != 'PASS' (reasons={doc.get('failures')})")
    if doc.get("role") != "stage0_pinned_control_pherc1447":
        raise RuntimeError(f"CONTROL GATE BLOCK: unexpected role={doc.get('role')!r}")
    if doc.get("code_digest") != expected_code_digest:
        raise RuntimeError(
            f"CONTROL GATE BLOCK: code_digest mismatch ({doc.get('code_digest')} != {expected_code_digest})"
        )
    got_ckpts = doc.get("checkpoint_sha256", {})
    for k, exp_sha in expected_ckpt_sha256.items():
        if got_ckpts.get(k) != exp_sha:
            raise RuntimeError(f"CONTROL GATE BLOCK: checkpoint SHA-256 mismatch on {k!r}")
    ok, fails = evaluate_control_gate_bounds(doc.get("metrics", {}), doc.get("acceptance_gate_bounds", {}))
    if not ok:
        raise RuntimeError(f"CONTROL GATE BLOCK: metrics out of bounds: {fails}")
    return doc


# =============================================================================
# 5. CONTACT SHEETS, TIER-2 ZOOM PLATES & COORDINATE-FREE SANITIZER
# =============================================================================


def _render_private_wave10_contact_sheet(
    *,
    scroll: str,
    band_index: int,
    band_role: str,
    voxel_um: float,
    wraps_list: Sequence[Any],
    wrap_metrics: Mapping[int, Mapping[str, Any]],
    out_png: Path,
    metadata_for_qa: Mapping[str, Any],
) -> dict[str, Any]:
    """Render Wave-10 contact sheet strictly bound to target wraps and enforce validate_ribbon_diagnostics."""
    if not wraps_list:
        raise RuntimeError(f"Cannot render contact sheet for empty wraps_list ({scroll} B{band_index:02d})")
    w_recs = sorted(
        list(wraps_list),
        key=lambda w: (
            float(wrap_metrics.get(w.wrap_id, {}).get("prose_score_v2", 0.0)),
            float(wrap_metrics.get(w.wrap_id, {}).get("h8c2_base_score", 0.0)),
        ),
        reverse=True,
    )
    top_w = w_recs[:4]
    n_show = len(top_w)
    dx_mm = float(voxel_um) / 1000.0
    header_text = (
        f"PRIVATE — {WAVE10_HEADER_TAG} LOWER-2/3 ({band_role}) — DO NOT PUBLISH | "
        f"{scroll} Band-{band_index:02d} (fusion_v2_b20_3reader: 0.5*(T3-2+T3-2b))"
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
            p_ch, cmap="inferno", vmin=0.08, vmax=0.95,
            alpha=np.clip((p_ch - 0.12) / 0.68, 0.0, 0.86), extent=ext, aspect="auto",
        )
        ax0.set_title(
            f"Target W{w.wrap_id} | {wm.get('review_lane', 'NA')} | {wm.get('context_class', 'NA')} | "
            f"T9B_v2={wm.get('prose_score_v2', 0.0):.5f} (NCC={wm.get('cross_wrap_ncc_2d_max', 0.0):.3f}) | "
            f"p99={w.bilat_p99:.3f} | obs={wm.get('observed_support_frac', 0.0):.2f}",
            color="#50fa7b" if wm.get("review_lane") == "PRIORITY_PROSE" else "#8be9fd",
            fontsize=8.2, fontweight="bold",
        )
        ax0.set_ylabel("Z (mm)", color="#f8f8f2", fontsize=7.5)
        if idx == n_show - 1:
            ax0.set_xlabel("Uniform Physical Arc Length (mm)", color="#f8f8f2", fontsize=7.5)
        ax0.tick_params(colors="#c9d1d9", labelsize=7.0)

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

    fig.suptitle(header_text, color="#ff79c6", fontsize=11.4, fontweight="bold", y=0.992)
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
        raise RuntimeError(f"WAVE-10 RIBBON DIAGNOSTICS QA FAILED on {scroll} B{band_index:02d}: {asdict(qa_res)}")
    return asdict(qa_res)


def _render_private_wave10_zoom_6panel(
    *,
    scroll: str,
    rank_label: str,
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
    """Render 2x3 Tier-2 zoomed plate with verified SHA-256 status and exact-CPU T9-F diagnostics."""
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
    axes[0, 0].set_title(f"1. CT Mid-Lamina | {scroll} {rank_label} B{band_index:02d} W{wrap_id}", color="#f8f8f2", fontsize=8.8, fontweight="bold", pad=7)

    axes[0, 1].imshow(p_h7c3_bilat, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
    axes[0, 1].set_title(
        f"2. Tier-2 H7C-3(T3-3) p99={metrics['h7c3_p99']:.3f} f>=.5={metrics['h7c3_frac05']:.4f}",
        color="#8be9fd", fontsize=8.5, fontweight="bold", pad=7,
    )

    axes[0, 2].imshow(p_champ_bilat, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
    axes[0, 2].set_title(
        f"3. CHAMP FusionV2-b20(T3-2+T3-2b) p99={metrics['champ_p99']:.3f}",
        color="#50fa7b", fontsize=8.5, fontweight="bold", pad=7,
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
    axes[1, 0].set_title("4. Champ Overlay on CT (1.0 vx arc)", color="#50fa7b", fontsize=8.8, fontweight="bold", pad=7)

    if p_nbr_bilat is not None and nbr_wrap_id is not None:
        axes[1, 1].imshow(p_nbr_bilat, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
        axes[1, 1].set_title(
            f"5. Adjacent Wrap W{nbr_wrap_id} (NCC_2D={metrics['cross_wrap_ncc_2d_max']:.3f})",
            color="#ffb86c", fontsize=8.7, fontweight="bold", pad=7,
        )
    else:
        pk_r = int(np.argmax(np.mean(p_champ_bilat, axis=1)))
        axes[1, 1].imshow(ct_stack_17[:, pk_r, :], cmap="gray", aspect="auto", extent=[0.0, ws * dx_mm, 8.0, -8.0])
        axes[1, 1].axhline(0.0, color="#00e5ff", lw=0.9, ls="--")
        axes[1, 1].set_title("5. CT Normal Cross-Section", color="#f8f8f2", fontsize=8.7, fontweight="bold", pad=7)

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
    ax6.set_title("6. Normal-Ray P(nu), T9-B & Exact T9-F", color="#50fa7b", fontsize=8.6, fontweight="bold", pad=7)
    ax6.set_xlabel("Normal nu (vx)", color="#c9d1d9", fontsize=8.0)
    ax6.legend(loc="upper right", fontsize=7.0, facecolor="#111317", edgecolor="#44475a", labelcolor="#f8f8f2")
    sha_lbl = "SHA-256 VERIFIED" if int(metrics.get("p3d_bytes_mutated", -1)) == 0 else "MUTATION ERROR"
    info_txt = (
        f"Lane: {metrics['review_lane']} ({metrics.get('context_class', 'NA')})\n"
        f"Target T9-B v2: {metrics['prose_score_v2']:.5f}\n"
        f"NCC={metrics['cross_wrap_ncc_2d_max']:.3f}  BrVeto={metrics['bridge_plunge_veto']:.3f}\n"
        f"T9-F ({metrics.get('t9f_cube_label', 'roi_cube')}): fr99={metrics.get('t9f_p_fringe_p99', 0.0):.3f} "
        f"inc99={metrics.get('t9f_p_inclusion_p99', 0.0):.3f}\n"
        f"p3d_mut: {metrics['p3d_bytes_mutated']} B ({sha_lbl})"
    )
    ax6.text(
        0.025, 0.96, info_txt, transform=ax6.transAxes, va="top", ha="left",
        family="monospace", fontsize=6.9, color="#f8f8f2",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#111317", edgecolor="#44475a", alpha=0.88),
    )

    fig.suptitle(
        f"PRIVATE — {WAVE10_HEADER_TAG} TIER-2 {rank_label} — DO NOT PUBLISH | {scroll} B{band_index:02d} W{wrap_id}",
        color="#ff79c6", fontsize=11.6, fontweight="bold", y=0.985,
    )
    plt.subplots_adjust(wspace=0.18, hspace=0.28, top=0.90, bottom=0.06, left=0.04, right=0.98)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def sanitize_public_wave10_record(priv: Mapping[str, Any]) -> dict[str, Any]:
    """Recursive allowlist sanitizer: ZERO raw coordinates, ZERO z_frac_start/end, ZERO non-finite floats."""
    band_summaries = []
    for b in priv.get("bands", ()):
        bs_clean: dict[str, Any] = {
            "band_index": int(b["band_index"]),
            "band_role": str(b["band_role"]),
            "band_status": str(b["band_status"]),
            "axial_height_mm": round(float(b["axial_height_mm"]), 3),
            "supported_height_mm": round(float(b.get("supported_height_mm", 0.0)), 3),
            "context_class": str(b.get("context_class", "NO_DATA")),
            "arc_length_mm_actual": round(float(b.get("arc_length_mm_actual", 0.0)), 3),
            "n_planned_crops": int(b.get("n_planned_crops", 0)),
            "n_inferred_crops": int(b.get("n_inferred_crops", 0)),
            "n_split_failed": int(b.get("n_split_failed", 0)),
            "shadow_n_would_skip": int(b.get("shadow_n_would_skip", 0)),
            "shadow_would_skip_frac": round(float(b.get("shadow_would_skip_frac", 0.0)), 4),
            "shadow_n_alerted_would_skip": int(b.get("shadow_n_alerted_would_skip", 0)),
            "n_synchronized_wraps": int(b.get("n_synchronized_wraps", 0)),
            "non_crossing_preserved": bool(b.get("non_crossing_preserved", False)),
            "p3d_bytes_mutated": int(b.get("p3d_bytes_mutated", 0)),
            "top_prose_score_v2": round(float(b.get("top_prose_score_v2", 0.0)), 5),
            "top_review_lane": str(b.get("top_review_lane", "NO_DATA")),
            "ribbon_qa_passed": bool(b.get("ribbon_qa_passed", False)),
            "band_runtime_min": round(float(b.get("band_runtime_min", 0.0)), 3),
            "no_data_reason": str(b.get("no_data_reason", "")),
        }
        band_summaries.append(bs_clean)

    out = {
        "scroll": str(priv["scroll"]),
        "role": str(priv.get("role", "unread_multiband_discovery")),
        "state": str(priv.get("state", "PASS")),
        "axial_zone": "lower_two_thirds",
        "voxel_um": round(float(priv["voxel_um"]), 3),
        "crop_extent_um": round(float(priv["crop_extent_um"]), 1),
        "all_crops_compliant_le_2p5mm": bool(priv["all_crops_compliant_le_2p5mm"]),
        "lower_two_thirds_firewall_enforced": bool(priv["lower_two_thirds_firewall_enforced"]),
        "champion_name": "fusion_v2_b20_3reader",
        "adapter_formula": "0.5 * (p_t32 + p_t32b)",
        "tier2_comparator_name": "h7c3_t33_3reader",
        "shadow_void_gate_mode": "frozen_shadow_all_cubes_inferred",
        "n_bands_total": len(band_summaries),
        "n_bands_valid": sum(1 for b in band_summaries if b["band_status"] == "VALID"),
        "n_bands_no_data": sum(1 for b in band_summaries if b["band_status"] == "NO_DATA"),
        "n_bands_adaptive": sum(1 for b in band_summaries if b["band_role"] == "adaptive_ct_intactness"),
        "n_bands_uniform_sentinel": sum(1 for b in band_summaries if b["band_role"] == "uniform_lower_sentinel"),
        "union_axial_length_mm": round(float(priv["union_axial_length_mm"]), 3),
        "axial_coverage_fraction": round(float(priv["axial_coverage_fraction"]), 4),
        "supported_sheet_area_cm2": round(float(priv.get("supported_sheet_area_cm2", 0.0)), 3),
        "bands": band_summaries,
        "lobo_descriptive_t9d": priv["lobo_descriptive_t9d"],
        "tier2_primary_metrics": priv.get("tier2_primary_metrics"),
        "tier2_runnerup_metrics": priv.get("tier2_runnerup_metrics"),
        "total_scroll_min": round(float(priv["total_scroll_min"]), 3),
    }
    # Assert zero forbidden coordinate keys and zero z_frac keys anywhere in serialized payload
    json.dumps(out, allow_nan=False)
    for bad_key in ("z_frac_start", "z_frac_end"):
        if bad_key in json.dumps(out):
            raise RuntimeError(f"Privacy firewall violation: forbidden {bad_key!r} leaked into outward summary!")
    viols = assert_coordinate_free_payload(out)
    if viols:
        raise RuntimeError(f"Coordinate firewall violation in Wave-10 public record: {viols}")
    assert_coordinate_free_dict(out)
    return out


# =============================================================================
# 6. OFFLINE SYNTHETIC DRY-RUN (0 CU)
# =============================================================================


def run_dry_run_synthetic(out_dir: Path, public_json: Path) -> dict[str, Any]:
    from types import SimpleNamespace
    from vesuvius_lab.turn9a_operators import build_t9a_cube_phantoms, build_t9b_morphology_phantoms

    out_dir.mkdir(parents=True, exist_ok=True)
    public_json.parent.mkdir(parents=True, exist_ok=True)
    spec = RESERVED_SCROLL_INDEX[normalize_scroll_id("PHerc0813")]
    vox = float(spec.voxel_um)
    strict_lim, _, _ = _strictest_lower_two_thirds_z_limit(spec)

    band_plans = plan_lower_4plus1_band_intervals(
        scroll_id="PHerc0813",
        strict_lower_z_limit=strict_lim,
        voxel_um=vox,
        axial_intactness_profile=np.linspace(1.0, 0.0, 16) ** 6,
        n_adaptive=4,
        include_uniform_sentinel=True,
        band_height_vx=672,
    )
    cubes_ph = build_t9a_cube_phantoms(voxel_um=vox, cube_size=64, seed=101)
    cube_seq = [cubes_ph["intact_multiwrap"], cubes_ph["partial_delam_writable"], cubes_ph["empty_air_void"], cubes_ph["crushed_isotropic_slush"]]
    morph_ph = build_t9b_morphology_phantoms(voxel_um=vox, height_mm=6.0, width_mm=10.0, seed=202)

    band_priv: list[dict[str, Any]] = []
    tile_recs: list[dict[str, Any]] = []
    for bp in band_plans[:2]:
        bi = int(bp["band_index"])
        rib = plan_wave10_ribbon_band(
            "PHerc0813", int(bp["z_center_s0"]), (4000.0, 4000.0), (4000.0, 5600.0),
            arc_length_mm=38.0, n_z_steps=3, crop_side=256, stride=192, stride_z=208,
            max_xy_cells=14, axial_zone="lower_two_thirds",
        )
        origins = get_ribbon_grid_origins(rib)
        enforce_t9d_axial_zone_firewall(
            null_axial_zone="lower_two_thirds",
            max_z_s0_inclusive=max(oz for oz, _, _ in origins) + 255,
            safe_reserved_z_start=strict_lim,
            scroll="PHerc0813",
        )
        vg = evaluate_band_void_gate_shadow(cube_seq, voxel_um=vox, scroll="PHerc0813", band_index=bi, device="cpu")
        ph_key = "prose_clean_multiline" if bi == 0 else "artifact_pherc0813_w2_edge_blob"
        ph = morph_ph[ph_key]
        ph_vox = float(ph["voxel_um"])
        res_v2 = score_interwrap_decorrelated_prose_v2(
            ph["p_stacks"], ph["ct_stacks"], nu_offsets_vx=ph["nu_offsets_vx"], voxel_um=ph_vox,
            p3d_volume_for_audit=ph["p_stacks"][0], target_wrap_index=0,
        )
        if res_v2.p3d_bytes_mutated != 0 or not res_v2.p3d_sha256_preserved:
            raise RuntimeError("READ-ONLY VIOLATION in dry-run!")

        p_mid = np.max(ph["p_stacks"][0][6:11], axis=0)
        ct_mid = ph["ct_stacks"][0][8]
        obs_mid = np.ones_like(ct_mid, dtype=bool)
        t_out = extract_fixed_3mm_arc_tiles(
            p_mid, ct_mid, obs_mid, scroll="PHerc0813", band_index=bi, band_role=bp["band_role"],
            z0_s0=int(bp["z0_s0"]), z1_s0_excl=int(bp["z1_s0_excl"]), wrap_id=0, voxel_um=ph_vox,
        )
        tile_recs.append(
            {
                "band_index": bi,
                "band_role": bp["band_role"],
                "z0_s0": int(bp["z0_s0"]),
                "z1_s0_excl": int(bp["z1_s0_excl"]),
                "tiles": t_out["tiles"],
            }
        )
        wm = {0: {**asdict(res_v2), "context_class": "FULL_CONTEXT_GE_5P5MM", "observed_support_frac": 1.0}}
        wrap_mock = SimpleNamespace(wrap_id=0, ct_mid_2d=ct_mid, p_thin_bilat_2d=p_mid, bilat_p99=float(np.quantile(p_mid, 0.99)))
        qa = _render_private_wave10_contact_sheet(
            scroll="PHerc0813", band_index=bi, band_role=bp["band_role"], voxel_um=ph_vox,
            wraps_list=[wrap_mock], wrap_metrics=wm,
            out_png=out_dir / f"dryrun_wave10_ribbon_b{bi:02d}.png",
            metadata_for_qa={"scroll": "PHerc0813", "band_index": bi},
        )
        band_priv.append(
            {
                "band_index": bi,
                "band_role": bp["band_role"],
                "band_status": "VALID",
                "axial_height_mm": float(rib["axial_height_mm"]),
                "supported_height_mm": 6.0,
                "context_class": "FULL_CONTEXT_GE_5P5MM",
                "arc_length_mm_actual": float(rib["arc_length_mm_actual"]),
                "n_planned_crops": len(origins),
                "n_inferred_crops": len(vg["infer_indices"]),
                "n_split_failed": 0,
                "shadow_n_would_skip": vg["n_would_skip"],
                "shadow_would_skip_frac": vg["would_skip_fraction"],
                "shadow_n_alerted_would_skip": 0,
                "n_synchronized_wraps": 1,
                "non_crossing_preserved": True,
                "p3d_bytes_mutated": 0,
                "top_prose_score_v2": float(res_v2.prose_score_v2),
                "top_review_lane": str(res_v2.review_lane),
                "ribbon_qa_passed": bool(qa["passed"]),
                "band_runtime_min": 0.01,
            }
        )

    lobo_desc = compute_lobo_descriptive_tile_percentiles(
        scroll="PHerc0813", voxel_um=vox, band_tile_records=tile_recs, strict_lower_z_limit=strict_lim,
    )
    priv_doc = {
        "scroll": "PHerc0813",
        "role": "dry_run_synthetic",
        "state": "PASS",
        "voxel_um": vox,
        "crop_extent_um": round(256 * vox, 1),
        "all_crops_compliant_le_2p5mm": True,
        "lower_two_thirds_firewall_enforced": True,
        "union_axial_length_mm": sum(b["axial_height_mm"] for b in band_priv),
        "axial_coverage_fraction": sum(b["axial_height_mm"] for b in band_priv) / (float(strict_lim) * vox / 1000.0),
        "supported_sheet_area_cm2": 1.2,
        "bands": band_priv,
        "lobo_descriptive_t9d": lobo_desc,
        "tier2_primary_metrics": {"dry_run": True, "p3d_bytes_mutated": 0},
        "tier2_runnerup_metrics": None,
        "total_scroll_min": 0.02,
    }
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "dry_run_synthetic": True,
        "scrolls": {"PHerc0813": sanitize_public_wave10_record(priv_doc)},
    }
    atomic_write_json(public_json, payload)
    return payload


# =============================================================================
# 7. SHARED 3-PASS INFERENCE & BAND EXECUTION ENGINE
# =============================================================================


def _run_band_3pass_inference(
    *,
    raw_cubes: list[np.ndarray],
    origins_zyx: list[tuple[int, int, int]],
    center_s0: tuple[float, float],
    voxel_um: float,
    scroll: str,
    band_index: int,
    tmp_dir: Path,
    tool: Any,
    ckpts: Mapping[str, Path],
    fusion_mod: Any,
    soft50: Mapping[str, Any],
    device: torch.device,
    total_gib: float,
    big_gpu: bool,
    use_bf16: bool,
    bf16_teacher: bool,
    shadow_decisions: Sequence[Mapping[str, Any]] | None = None,
    compute_t33_and_h7c3: bool = True,
) -> dict[str, Any]:
    """Run Pass-1 AtlasMiniH, Pass-2 DinoVol+(T3-2, T3-2b, T3-3), Pass-3 reader-v3+exact FusionV2-b20."""
    from colab_eval_phase2 import _load_villa_reader
    from colab_eval_phase3_wave1 import normalize_dense_band_and_normal
    from colab_eval_phase4_wave6_gate import splat_prepared_soft50_air88
    from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
    from eval_phase4_wave7b_stage1 import apply_h7c3_cube_sheets
    from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, ScrollAnchorStats, compute_scroll_anchors
    from vesuvius_lab.turn4_operators import SingleKernelCubePyramidSampler, prepare_rank_preserving_cube, robust_normalize_3d_masked_torch
    from vesuvius_lab.wave3_pipeline import (
        apply_fusion_v2_cube_sheets,
        compute_voxel_papyrus_gate_3d,
        infer_adapter_v2_cube_sheets_batched,
        infer_reader_v3_cube_sheets_batched,
        load_any_dinovol_adapter,
    )

    check_free_disk_bytes(tmp_dir.parent, min_free_gib=18.0)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    side = 256
    layers = np.arange(-8, 9)

    shadow_by_ci = {int(d["cube_idx"]): str(d["shadow_decision"]) for d in (shadow_decisions or ())}

    # Pass 1: AtlasMiniH on ALL fetched cubes (shadow mode infers everything!)
    surface_model = tool.load_surface_model(ckpts["atlas"], backbone=ckpts["dinovol"])
    cube_shards: list[dict[str, Any]] = []
    valid_origins: list[tuple[int, int, int]] = []
    valid_src_ci: list[int] = []
    n_split_failed = 0
    split_failed_would_skip = 0

    for ci, (raw, org) in enumerate(zip(raw_cubes, origins_zyx)):
        ct = torch.from_numpy(raw.astype(np.float32)).to(device)
        axis = torch.arange(side, device=device).float()
        to_centre = torch.zeros(3, side, side, side, device=device)
        to_centre[1] = (center_s0[0] - float(org[1]) - axis)[None, :, None]
        to_centre[2] = (center_s0[1] - float(org[2]) - axis)[None, None, :]
        surf_out = tool.predict_surface(surface_model, ct, to_centre)
        sheets = tool.split_sheets(*surf_out)
        if sheets is None:
            n_split_failed += 1
            if shadow_by_ci.get(ci) == "WOULD_SKIP":
                split_failed_would_skip += 1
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
        valid_origins.append(org)
        valid_src_ci.append(ci)
        pts_np = pts_k.detach().float().cpu().numpy()
        nrm_np = nrm_k.detach().float().cpu().numpy()
        msk_np = msk_k.detach().float().cpu().numpy().astype(bool)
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
            raw_u8=raw.astype(np.uint8),
            points_np=pts_np,
            normals_np=nrm_np,
            mask_np=msk_np,
            stacks_u8=stacks_u8,
            anc_vec=np.array([anc.tau_otsu, anc.mu_global, anc.sigma_global, anc.voxel_size_um, anc.sat_hi, anc.sat_lo], dtype=np.float32),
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

    surface_model.cpu()
    del surface_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not valid_origins:
        return {
            "valid_origins": [],
            "cube_shards": [],
            "n_split_failed": n_split_failed,
            "split_failed_would_skip": split_failed_would_skip,
            "shadow_alerted_would_skip": 0,
        }

    # Pass 2: Shared frozen DinoVol + exact reference pair (T3-2 + T3-2b) + optional T3-3
    teacher_encoder, _ = load_frozen_dinovol_teacher(ckpts["dinovol"], device, rope_mode="physical_256")
    if bf16_teacher:
        teacher_encoder.to(dtype=torch.bfloat16)
        for m_sub in teacher_encoder.modules():
            if hasattr(m_sub, "periods") and isinstance(m_sub.periods, torch.Tensor):
                m_sub.periods.data = m_sub.periods.data.float()
        torch.cuda.empty_cache()
    adp_t32, _ = load_any_dinovol_adapter(ckpts["t3_2"], device)
    adp_t32b, _ = load_any_dinovol_adapter(ckpts["t3_2b"], device)
    adp_map: dict[str, Any] = {"t3_2_so2": adp_t32, "t3_2b_conv": adp_t32b}
    adp_t33 = None
    if compute_t33_and_h7c3:
        adp_t33, _ = load_any_dinovol_adapter(ckpts["t3_3"], device)
        adp_map["t3_3_hn"] = adp_t33
    sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()
    adp_tile_batch = 4 if (0.0 < total_gib < 14.0) else (8 if big_gpu else 4)

    for idx_v in range(len(valid_origins)):
        with np.load(tmp_dir / f"v_{idx_v:03d}_geom.npz") as gz:
            raw_u8 = gz["raw_u8"]
            pts_np, nrm_np, msk_np = gz["points_np"], gz["normals_np"], gz["mask_np"]
            st_all = gz["stacks_u8"]
            stacks_u8 = [st_all[k] for k in range(st_all.shape[0])]
            av = gz["anc_vec"]
        anc = ScrollAnchorStats(float(av[0]), float(av[1]), float(av[2]), float(av[3]), float(av[4]), float(av[5]))
        with torch.inference_mode():
            cube_t = torch.from_numpy(np.ascontiguousarray(raw_u8, dtype=np.float32)).to(device)
            cube_norm = robust_normalize_3d_masked_torch(cube_t, auto_detect_constant_pad=False).unsqueeze(0).unsqueeze(0)
            pyr = extract_teacher_pyramid(
                teacher_encoder,
                cube_norm.to(dtype=torch.bfloat16) if bf16_teacher else cube_norm,
                torch.bfloat16 if use_bf16 else torch.float16,
            )
            del cube_t, cube_norm
            rd = infer_adapter_v2_cube_sheets_batched(
                adp_map, None, normalizer, raw_u8, pts_np, nrm_np, msk_np, stacks_u8, anc, device,
                sampler=sk_sampler, teacher_pyr=pyr, patch_xy=128, overlap=0.5,
                tile_batch=adp_tile_batch, min_valid_frac=0.0, return_timings=False,
            )
            np.savez(
                tmp_dir / f"v_{idx_v:03d}_adp.npz",
                **{k: np.stack(v, axis=0).astype(np.float16) for k, v in rd.items()},
            )
            del pyr
        if device.type == "cuda":
            torch.cuda.empty_cache()

    teacher_encoder.cpu()
    adp_t32.cpu()
    adp_t32b.cpu()
    if adp_t33 is not None:
        adp_t33.cpu()
    del teacher_encoder, adp_t32, adp_t32b, adp_t33, adp_map, sk_sampler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Pass 3: reader-v3 + EXACT Stage-0 reference FusionV2-b20 (`0.5 * (p_t32 + p_t32b)`) + optional H7C-3
    cm_rv3 = _load_villa_reader(ckpts["rv3"], device)
    rv3_batch = 6 if (0.0 < total_gib < 14.0) else 8
    shadow_alerted_would_skip = 0

    for idx_v in range(len(valid_origins)):
        with np.load(tmp_dir / f"v_{idx_v:03d}_geom.npz") as gz:
            raw_u8 = gz["raw_u8"]
            pts_np, nrm_np, msk_np = gz["points_np"], gz["normals_np"], gz["mask_np"]
            st_all = gz["stacks_u8"]
            stacks_u8 = [st_all[k] for k in range(st_all.shape[0])]
            av = gz["anc_vec"]
        anc = ScrollAnchorStats(float(av[0]), float(av[1]), float(av[2]), float(av[3]), float(av[4]), float(av[5]))
        with np.load(tmp_dir / f"v_{idx_v:03d}_surf.npz") as sz:
            b3d = sz["band_3d"] if "band_3d" in sz.files else None
            n3d = sz["normal_3d"] if "normal_3d" in sz.files else None
        with np.load(tmp_dir / f"v_{idx_v:03d}_adp.npz") as az:
            p_t32 = cast_fp16_roundtrip_f32(az["t3_2_so2"])
            p_t32b = cast_fp16_roundtrip_f32(az["t3_2b_conv"])
            p_t33 = cast_fp16_roundtrip_f32(az["t3_3_hn"]) if (compute_t33_and_h7c3 and "t3_3_hn" in az.files) else None

        p_rv3_raw, _ = infer_reader_v3_cube_sheets_batched(
            cm_rv3, stacks_u8, msk_np, device,
            canvas_size=384, batch_size=rv3_batch, q4_align=True,
            stats_over_valid_box=False, valid_box_mode="dynamic", canvas_pad_mode="none", min_valid_frac=0.0,
        )
        rv3_fp16 = np.stack(p_rv3_raw, axis=0).astype(np.float16)
        p_rv3 = cast_fp16_roundtrip_f32(rv3_fp16)

        # Exact verified Stage-0 champion formula: 0.5 * (p_t32 + p_t32b)
        p_adp_ref = [0.5 * (a + b) for a, b in zip(p_t32, p_t32b)]
        f_champ, _ = apply_fusion_v2_cube_sheets(
            fusion_mod, p_rv3, p_adp_ref, stacks_u8, msk_np, pts_np, anc,
            vol_shape_zyx=(side, side, side), use_tear_rim=True, device=device,
        )
        if shadow_by_ci.get(valid_src_ci[idx_v]) == "WOULD_SKIP":
            al = compute_same_sheet_shadow_alert(f_champ, msk_np)
            if al["triggered"]:
                shadow_alerted_would_skip += 1

        prep = prepare_rank_preserving_cube(
            pts_np, nrm_np, msk_np, stacks_u8, raw_u8, anchors=anc, band_3d=b3d, normal_3d=n3d,
            splat_offsets=soft50["splat_offsets"], normal_step=float(soft50["normal_step"]),
            chunk_size=int(soft50["chunk_size"]), device=device,
        )
        gate_3d = compute_voxel_papyrus_gate_3d(
            raw_u8, anc, air_suppress=float(soft50["air_suppress"]),
            tau_shift_sigma=float(soft50["tau_shift_sigma"]), device=device,
        )
        champ3d = splat_prepared_soft50_air88(
            prep, gate_3d, f_champ, pts_np, nrm_np, msk_np, side, alpha_t4=float(soft50["alpha_t4"]), device=device,
        )
        np.save(tmp_dir / f"v_{idx_v:03d}_champ3d.npy", champ3d.astype(np.float16))

        if compute_t33_and_h7c3 and p_t33 is not None:
            f_h7c3 = apply_h7c3_cube_sheets(
                p_rv3, p_t32, p_t33, stacks_u8, msk_np, pts_np, anc,
                ls_floors=((0.25, 0.50), (0.125, 0.75), (0.025, 0.925)),
                vol_shape_zyx=(side, side, side), voxel_um=voxel_um, use_tear_rim=True, method="H7C-3", device=device,
            )["consensus_2d"]
            h7c3_3d = splat_prepared_soft50_air88(
                prep, gate_3d, f_h7c3, pts_np, nrm_np, msk_np, side, alpha_t4=float(soft50["alpha_t4"]), device=device,
            )
            np.save(tmp_dir / f"v_{idx_v:03d}_h7c3_3d.npy", h7c3_3d.astype(np.float16))

        del prep, gate_3d, b3d, n3d, champ3d
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cm_rv3.model.cpu()
    del cm_rv3
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "valid_origins": valid_origins,
        "cube_shards": cube_shards,
        "n_split_failed": n_split_failed,
        "split_failed_would_skip": split_failed_would_skip,
        "shadow_alerted_would_skip": shadow_alerted_would_skip,
    }


def _compute_exact_t9f_cpu_quantiles(raw_u8: np.ndarray, ch_vol: np.ndarray, voxel_um: float, device: torch.device) -> tuple[float, float, int]:
    """Read-only T9-F dipole check with EXACT NumPy CPU 99th percentiles (no stride-8 aliasing!)."""
    ct_t = torch.from_numpy(np.ascontiguousarray(raw_u8, dtype=np.float32)).to(device)
    ch_t = torch.from_numpy(np.ascontiguousarray(ch_vol, dtype=np.float32)).to(device)
    t9f_r = compute_phase_dipole_fringe_map_3d(
        ct_t, voxel_um=float(voxel_um), p3d_cube=ch_t, return_derived_map=False, verify_readonly=True,
    )
    mut = int(t9f_r.ct_bytes_mutated + t9f_r.p3d_bytes_mutated)
    if mut != 0:
        raise RuntimeError(f"T9-F READ-ONLY VIOLATION: bytes_mutated={mut}")
    fr99 = float(np.quantile(t9f_r.p_fringe.detach().float().cpu().numpy().ravel(), 0.99))
    inc99 = float(np.quantile(t9f_r.p_inclusion.detach().float().cpu().numpy().ravel(), 0.99))
    del ct_t, ch_t, t9f_r
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return fr99, inc99, mut


# =============================================================================
# 8. JOB 1 (`--mode control-only`): PINNED LOWER-2/3 PHerc1447 w058 CONTROL
# =============================================================================


def run_job1_pinned_control(args: argparse.Namespace) -> int:
    from colab_run_phase4_wave4_ribbons import S3BrickCacheU8
    from vesuvius_lab.phase3_3d_scout import SparseRibbonVolume
    from vesuvius_lab.turn5_operators import synchronize_and_unwrap_ribbon_sheets
    from vesuvius_lab.turn7_operators import scan_thin_shell_ribbon_and_column_periodicity
    from vesuvius_lab.wave3_pipeline import WAVE3B_SPLAT_PRESETS, build_wave3_fusion_v2

    repo_root = Path(__file__).resolve().parent.parent
    args.private_out_dir.mkdir(parents=True, exist_ok=True)
    args.public_out_json.parent.mkdir(parents=True, exist_ok=True)
    manifest_p = args.control_gate_manifest
    spec_p = args.control_dir / "pherc1447_control_manifest_spec.json"
    bundle_p = args.control_dir / "pherc1447_w058_control_bundle.npz"

    code_digest = compute_runner_code_digest()
    dev, total_gib, gpu_name = require_cuda_and_pin_determinism(allow_cpu=bool(args.allow_cpu_dryrun), seed=42)
    big_gpu = total_gib >= 30.0
    use_bf16 = bool(dev.type == "cuda" and torch.cuda.is_bf16_supported())
    bf16_teacher = bool(dev.type == "cuda" and not big_gpu and use_bf16)

    # Atomic RUNNING state BEFORE any work
    state_doc: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "state": "RUNNING",
        "role": "stage0_pinned_control_pherc1447",
        "gpu_name": gpu_name,
        "code_digest": code_digest,
        "checkpoint_sha256": dict(PINNED_CHECKPOINT_SHA256),
        "failures": [],
        "metrics": {},
        "acceptance_gate_bounds": {},
    }
    atomic_write_json(manifest_p, state_doc)

    t0 = time.perf_counter()
    try:
        spec = json.loads(spec_p.read_text(encoding="utf-8"))
        if sha256_file(bundle_p) != str(spec["bundle_sha256"]):
            raise RuntimeError("PHerc1447 control bundle SHA-256 mismatch!")
        state_doc["acceptance_gate_bounds"] = dict(spec["acceptance_gate_bounds"])
        state_doc["checkpoint_sha256"] = verify_pinned_checkpoints(_resolve_ckpts(args))
        do_upload = bool(args.upload_hf_repo) and str(args.upload_hf_repo).strip().lower() not in {"none", "off", "false"}
        if do_upload:
            verify_private_hf_repo(str(args.upload_hf_repo))

        with np.load(bundle_p) as bz:
            origins_zyx = [tuple(int(v) for v in row) for row in bz["cube_origins_zyx"]]
            pts_gt = bz["points_zyx"].astype(np.float32)
            nrm_gt = bz["normals_zyx"].astype(np.float32)
            eval_mask = bz["eval_mask"].astype(bool)
            ink_mask = bz["ink_mask"].astype(bool)
            hardneg_mask = bz["hardneg_mask"].astype(bool)

        strict_lim = int(spec["strict_lower_z_limit"])
        voxel_um = float(spec["voxel_um"])
        enforce_t9d_axial_zone_firewall(
            null_axial_zone="lower_two_thirds",
            max_z_s0_inclusive=max(o[0] for o in origins_zyx) + 255,
            safe_reserved_z_start=strict_lim,
            scroll="PHerc1447",
        )

        # Fetch pinned cubes from S3 (zero upper-1/3 voxels!)
        brick_cache = S3BrickCacheU8(str(spec["s3_uri"]), brick_size=128, max_workers=8)
        brick_cache.prefetch_for_origins(origins_zyx, side=256)
        raw_cubes = [brick_cache.read_cube(org, side=256) for org in origins_zyx]
        brick_cache.clear()

        # Shadow-mode void gate (ALL cubes inferred!)
        vg = evaluate_band_void_gate_shadow(raw_cubes, voxel_um=voxel_um, scroll="PHerc1447", band_index=0, device=dev)

        # Compute lower-CT-only scroll center from one lower-2/3 Level-4 slice
        z_mid = int(round(np.mean([o[0] for o in origins_zyx]) + 128))
        bc_l4 = S3BrickCacheU8(str(spec["s3_uri"]), brick_size=128, max_workers=4)
        sl_l4 = bc_l4.fetch_coarse_slice(level=4, z_lvl=max(0, z_mid // 16))
        bc_l4.clear()
        center_s0, _ = estimate_lower_slice_center_yx(sl_l4, scale_factor=16, voxel_um_s0=voxel_um, crop_side_s0=256)

        # Import incrop-3d-ink
        repo_dir = args.bench_root / "incrop-3d-ink"
        for p in (repo_dir, repo_dir / "benchmark"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        import incrop_3d_ink as tool

        ckpts = _resolve_ckpts(args)
        fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
        soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
        tmp_dir = args.private_out_dir / "_tmp_control_pherc1447"

        res_p = _run_band_3pass_inference(
            raw_cubes=raw_cubes, origins_zyx=origins_zyx, center_s0=center_s0, voxel_um=voxel_um,
            scroll="PHerc1447", band_index=0, tmp_dir=tmp_dir, tool=tool, ckpts=ckpts,
            fusion_mod=fusion_mod, soft50=soft50, device=dev, total_gib=total_gib,
            big_gpu=big_gpu, use_bf16=use_bf16, bf16_teacher=bf16_teacher,
            shadow_decisions=vg["decisions"], compute_t33_and_h7c3=False,
        )
        valid_origins = res_p["valid_origins"]
        if not valid_origins:
            raise RuntimeError("PHerc1447 control returned ZERO valid AtlasMiniH sheets!")

        # Build frozen Hann^3 sparse champion volume + observed support volume
        p3d_champ = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
        ct_vol = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.uint8)
        for idx_v, org in enumerate(valid_origins):
            with np.load(tmp_dir / f"v_{idx_v:03d}_geom.npz") as gz:
                ct_vol.write_subvolume(org, gz["raw_u8"])
            p3d_champ.add_crop(org, np.load(tmp_dir / f"v_{idx_v:03d}_champ3d.npy").astype(np.float32))
        ct_vol.freeze()
        p3d_champ.finalize(free_accumulators=True).freeze()
        obs_vol = build_observed_support_volume(valid_origins, side=256)
        sha_before = p3d_champ.bytes_sha256()

        # Evaluate strictly on PINNED w058 labeled surface points (`bandmax4` across nu in [-4..+4])
        ev_pts = pts_gt[eval_mask]
        ev_nrm = nrm_gt[eval_mask]
        ev_y = ink_mask[eval_mask].astype(np.int64)
        ev_neg = hardneg_mask[eval_mask]
        scores_9 = np.stack(
            [p3d_champ.sample_points_trilinear(ev_pts + float(off) * ev_nrm, fill_value=-1.0) for off in range(-4, 5)],
            axis=1,
        )
        obs_9 = np.stack(
            [obs_vol.sample_points_trilinear(ev_pts + float(off) * ev_nrm, fill_value=0.0) for off in range(-4, 5)],
            axis=1,
        )
        covered_pt = np.any(obs_9 >= 0.95, axis=1) & np.all(np.isfinite(scores_9), axis=1)
        cov_frac = float(np.mean(covered_pt))
        sc_max = np.max(np.where(obs_9 >= 0.95, scores_9, -1.0), axis=1)

        # CT-only gradient at surface point for hard artifact negative submask
        ev_ct_grad = np.zeros(ev_pts.shape[0], dtype=np.float32)
        for idx_v, org in enumerate(valid_origins):
            in_b = (
                (ev_pts[:, 0] >= org[0] + 1) & (ev_pts[:, 0] < org[0] + 255)
                & (ev_pts[:, 1] >= org[1] + 1) & (ev_pts[:, 1] < org[1] + 255)
                & (ev_pts[:, 2] >= org[2] + 1) & (ev_pts[:, 2] < org[2] + 255)
            )
            if not np.any(in_b):
                continue
            with np.load(tmp_dir / f"v_{idx_v:03d}_geom.npz") as gz:
                g_ct = ndi.gaussian_gradient_magnitude(gz["raw_u8"].astype(np.float32), sigma=1.5)
            loc = np.rint(ev_pts[in_b] - np.array(org, dtype=np.float32)).astype(np.int64)
            loc = np.clip(loc, 0, 255)
            ev_ct_grad[in_b] = g_ct[loc[:, 0], loc[:, 1], loc[:, 2]]

        tau_f = float(spec["acceptance_gate_bounds"]["frozen_tau_ref_r70"])
        art_thr = float(spec["acceptance_gate_bounds"]["ct_grad_artifact_threshold"])
        sc_c = sc_max[covered_pt]
        y_c = ev_y[covered_pt]
        neg_c = ev_neg[covered_pt]
        art_neg_c = neg_c & (ev_ct_grad[covered_pt] >= art_thr)

        attained_recall = float(np.mean(sc_c[y_c == 1] >= tau_f)) if np.any(y_c == 1) else float("nan")
        hardneg_fpr = float(np.mean(sc_c[neg_c] >= tau_f)) if np.any(neg_c) else float("nan")
        artifact_neg_fpr = float(np.mean(sc_c[art_neg_c] >= tau_f)) if np.any(art_neg_c) else float("nan")
        mr = evaluate_matched_recall_metrics(sc_c, y_c, target_recalls=(0.50, 0.70, 0.85))
        auroc_val = float(mr["roc_auc"])
        fpr_r70 = float(mr["matched_recall"]["r70"]["fpr"])

        # Pipeline integrity QA: render private w058 control verification plate + exact T9-F check
        sc_img = np.zeros(eval_mask.shape, dtype=np.float32)
        sc_img[eval_mask] = np.clip(sc_max, 0.0, 1.0)
        p_t_map = np.clip(sc_img, 0.0, 1.0)
        header_c = f"PRIVATE — {WAVE10_HEADER_TAG} JOB-1 PINNED CONTROL (PHerc1447 w058) — DO NOT PUBLISH"
        qa_c = validate_ribbon_diagnostics(
            header_c, expected_wave_tag=WAVE10_HEADER_TAG,
            wrap_tensors={"w058_pinned": p_t_map},
            displayed_z_curves={"w058_pinned": np.mean(p_t_map.astype(np.float64), axis=1)},
            metadata_payload={"scroll": "PHerc1447", "role": "pinned_control"},
        )
        ctrl_png = args.private_out_dir / "private_wave10_job1_pherc1447_control.png"
        fig, ax = plt.subplots(1, 2, figsize=(15.0, 5.2), dpi=130, facecolor="#111317")
        ax[0].imshow(ink_mask.astype(np.float32), cmap="gray", aspect="auto")
        ax[0].set_title("PHerc1447 w058 Pinned GT Ink Mask", color="#f8f8f2")
        ax[1].imshow(sc_img, cmap="inferno", vmin=0.0, vmax=0.95, aspect="auto")
        ax[1].set_title(f"FusionV2-b20(T3-2+T3-2b) AUC={auroc_val:.4f} R@tau={attained_recall:.4f}", color="#50fa7b")
        fig.suptitle(header_c, color="#ff79c6", fontweight="bold")
        fig.savefig(ctrl_png, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)

        # Exact T9-F check on middle cube
        mid_v = len(valid_origins) // 2
        with np.load(tmp_dir / f"v_{mid_v:03d}_geom.npz") as gz:
            raw_m = gz["raw_u8"]
        ch_m = np.load(tmp_dir / f"v_{mid_v:03d}_champ3d.npy").astype(np.float32)
        fr99, inc99, t9f_mut = _compute_exact_t9f_cpu_quantiles(raw_m, ch_m, voxel_um, dev)

        sha_after = p3d_champ.bytes_sha256()
        p3d_mut = (0 if sha_before == sha_after else -1) + t9f_mut

        metrics = {
            "n_control_cubes": len(origins_zyx),
            "n_valid_atlas_cubes": len(valid_origins),
            "n_split_failed": int(res_p["n_split_failed"]),
            "shadow_n_would_skip": int(vg["n_would_skip"]),
            "shadow_n_alerted_would_skip": int(res_p["shadow_alerted_would_skip"]),
            "labeled_coverage_frac": cov_frac,
            "eval_pos_points_covered": int(np.sum(y_c == 1)),
            "eval_neg_points_covered": int(np.sum(neg_c)),
            "eval_art_neg_points_covered": int(np.sum(art_neg_c)),
            "frozen_tau_ref_r70": tau_f,
            "attained_recall": attained_recall,
            "hardneg_fpr": hardneg_fpr,
            "artifact_neg_fpr": artifact_neg_fpr,
            "auroc": auroc_val,
            "ap": float(mr["ap"]),
            "fpr_at_r70": fpr_r70,
            "t9f_p_fringe_p99": fr99,
            "t9f_p_inclusion_p99": inc99,
            "p3d_bytes_mutated": int(p3d_mut),
            "ribbon_qa_passed": bool(qa_c.passed),
            "runtime_min": (time.perf_counter() - t0) / 60.0,
        }
        shutil.rmtree(tmp_dir, ignore_errors=True)

        ok, failures = evaluate_control_gate_bounds(metrics, spec["acceptance_gate_bounds"])
        state_doc["metrics"] = metrics
        state_doc["failures"] = failures
        state_doc["state"] = "PASS" if ok else "FAILED"
        state_doc["finished_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(manifest_p, state_doc)

        pub_payload = {
            "generated_utc": state_doc["finished_utc"],
            "public_safe_no_coordinates": True,
            "job": "job1_pinned_control_pherc1447",
            "state": state_doc["state"],
            "failures": failures,
            "gpu_name": gpu_name,
            "code_digest": code_digest,
            "checkpoint_sha256": state_doc["checkpoint_sha256"],
            "metrics": metrics,
        }
        if assert_coordinate_free_payload(pub_payload):
            raise RuntimeError("Coordinate firewall violation in Job 1 public summary!")
        atomic_write_json(args.public_out_json, pub_payload)

        if do_upload:
            upload_allowlisted_files_private_hf(
                repo_id=str(args.upload_hf_repo),
                files_with_remote_paths=[
                    (manifest_p, "phase4_wave10/control_gate_manifest.json"),
                    (args.public_out_json, "phase4_wave10/p4_wave10_job1_control_public.json"),
                    (ctrl_png, "phase4_private_ribbons/wave10/private_wave10_job1_pherc1447_control.png"),
                ],
                commit_message=f"Wave 10 Job 1 control ({state_doc['state']})",
            )

        if not ok:
            print(f"[w10-job1] CONTROL GATE FAILED: {failures}", flush=True)
            return 2
        print(f"[w10-job1] CONTROL GATE PASS: AUC={auroc_val:.4f} R={attained_recall:.4f} FPR={hardneg_fpr:.4f}", flush=True)
        return 0
    except Exception as exc:
        state_doc["state"] = "FAILED"
        state_doc["failures"] = [f"exception:{type(exc).__name__}:{exc}"]
        state_doc["finished_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(manifest_p, state_doc)
        raise


def _resolve_ckpts(args: argparse.Namespace) -> dict[str, Path]:
    wdir = args.bench_root / "incrop-3d-ink" / "weights"
    return {
        "t3_2": args.ckpt_root / "t3_2_flat_physical256" / "swa_final.pth",
        "t3_2b": args.ckpt_root / "t3_2b_fast_conv3d" / "best_ema.pth",
        "t3_3": args.wave8_runs / "t3_3_adapter" / "swa_final.pth",
        "atlas": wdir / "atlas-mini-h.safetensors",
        "dinovol": wdir / "dinovol_teacher_backbone.pt",
        "rv3": wdir / "reader-v3.pth",
    }


# =============================================================================
# 9. JOB 2 (`--mode unread-discovery`): GATED LOWER-2/3 4+1 BAND DISCOVERY
# =============================================================================


def run_job2_unread_discovery(args: argparse.Namespace) -> int:
    from colab_run_phase4_wave4_ribbons import S3BrickCacheU8
    from vesuvius_lab.phase3_3d_scout import SparseRibbonVolume
    from vesuvius_lab.turn5_operators import synchronize_and_unwrap_ribbon_sheets
    from vesuvius_lab.turn7_operators import scan_thin_shell_ribbon_and_column_periodicity
    from vesuvius_lab.turn8_operators import rank_scroll_literary_habitats_coarse_to_fine
    from vesuvius_lab.wave3_pipeline import WAVE3B_SPLAT_PRESETS, build_wave3_fusion_v2

    # HARD GATE: validate Job 1 control PASS + matching code/checkpoint hashes BEFORE touching any unread S3!
    code_digest = compute_runner_code_digest()
    ckpts = _resolve_ckpts(args)
    verified_hashes = verify_pinned_checkpoints(ckpts)
    ctrl_doc = validate_control_gate_manifest(
        args.require_control_pass_json,
        expected_code_digest=code_digest,
        expected_ckpt_sha256=verified_hashes,
    )
    print(f"[w10-job2] Control gate verified PASS (AUC={ctrl_doc['metrics']['auroc']:.4f}).", flush=True)

    dev, total_gib, gpu_name = require_cuda_and_pin_determinism(allow_cpu=bool(args.allow_cpu_dryrun), seed=42)
    big_gpu = total_gib >= 30.0
    use_bf16 = bool(dev.type == "cuda" and torch.cuda.is_bf16_supported())
    bf16_teacher = bool(dev.type == "cuda" and not big_gpu and use_bf16)
    do_upload = bool(args.upload_hf_repo) and str(args.upload_hf_repo).strip().lower() not in {"none", "off", "false"}
    if do_upload:
        verify_private_hf_repo(str(args.upload_hf_repo))

    repo_root = Path(__file__).resolve().parent.parent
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

    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
    nu17 = np.arange(-8.0, 9.0, 1.0, dtype=np.float32)
    side = 256
    t_all = time.perf_counter()

    args.private_out_dir.mkdir(parents=True, exist_ok=True)
    args.public_out_json.parent.mkdir(parents=True, exist_ok=True)
    scroll_list = [s.strip() for s in args.scrolls.split(",") if s.strip()]
    public_scrolls: dict[str, Any] = {}

    def _write_public() -> None:
        payload = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "public_safe_no_coordinates": True,
            "gpu_name": gpu_name,
            "code_digest": code_digest,
            "control_gate_state": "PASS",
            "axial_zone": "lower_two_thirds",
            "champion_name": "fusion_v2_b20_3reader",
            "adapter_formula": "0.5 * (p_t32 + p_t32b)",
            "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 3),
            "scrolls": public_scrolls,
        }
        if assert_coordinate_free_payload(payload):
            raise RuntimeError("Coordinate firewall violation in Job 2 public summary!")
        atomic_write_json(args.public_out_json, payload)

    for scroll in scroll_list:
        priv_sum_p = args.private_out_dir / f"private_wave10_summary_{scroll}.json"
        if args.resume and priv_sum_p.is_file():
            old = json.loads(priv_sum_p.read_text(encoding="utf-8"))
            if old.get("state") == "PASS" and old.get("code_digest") == code_digest:
                public_scrolls[scroll] = sanitize_public_wave10_record(old)
                print(f"[w10-job2] {scroll}: resumed verified PASS summary", flush=True)
                continue
            print(f"[w10-job2] {scroll}: ignoring stale/unverified summary on resume -> re-running", flush=True)

        t_scroll = time.perf_counter()
        spec = RESERVED_SCROLL_INDEX[normalize_scroll_id(scroll)]
        entry = cat_by_scroll[scroll]
        vol_id = str(entry.get("volume_id", spec.volume_id))
        strict_lim, z_total_spec, voxel_um = _strictest_lower_two_thirds_z_limit(spec, volume_id=vol_id)
        shape_l0 = tuple(int(v) for v in entry.get("live_shape_l0_zyx", spec.shape_zyx))
        if shape_l0[0] != int(z_total_spec):
            raise RuntimeError(f"VOLUME SHAPE MISMATCH ({scroll}): catalog Z={shape_l0[0]} != spec Z={z_total_spec}")
        s3_uri = str(entry["s3_uri"])

        # Recompute axial intactness profile STRICTLY inside lower-2/3 `[side, strict_lim - side]`
        bc = S3BrickCacheU8(s3_uri, brick_size=128, max_workers=8)
        z_prof_s0 = [int(round(v)) for v in np.linspace(side, strict_lim - side, 16)]
        intact_prof: list[float] = []
        for zs in z_prof_s0:
            sl4 = bc.fetch_coarse_slice(level=4, z_lvl=max(0, zs // 16))
            fg = compute_coarse_scroll_foreground_mask(sl4, dilate_iters=1)
            vals = sl4[fg]
            if vals.size < 64:
                intact_prof.append(0.1)
            else:
                p50 = float(np.percentile(vals, 50.0))
                iqr = float(np.percentile(vals, 75.0) - np.percentile(vals, 25.0))
                fill = float(np.clip(fg.mean() / 0.35, 0.0, 1.0))
                coh = float(np.clip(1.0 - max(iqr - 22.0, 0.0) / max(p50, 40.0), 0.15, 1.0))
                intact_prof.append(round(fill * coh, 4))

        band_plans = plan_lower_4plus1_band_intervals(
            scroll_id=scroll, strict_lower_z_limit=strict_lim, voxel_um=voxel_um,
            axial_intactness_profile=intact_prof, n_adaptive=4, include_uniform_sentinel=True,
            band_height_vx=672, tangential_arc_mm=float(args.arc_mm),
        )

        band_priv_summaries: list[dict[str, Any]] = []
        lobo_tile_recs: list[dict[str, Any]] = []
        band_candidates_for_zoom: list[dict[str, Any]] = []
        total_supported_area_cm2 = 0.0

        for bp in band_plans:
            bi = int(bp["band_index"])
            b_role = str(bp["band_role"])
            z_mid = int(bp["z_center_s0"])
            z0_b = int(bp["z0_s0"])
            z1_b = int(bp["z1_s0_excl"])
            t_band = time.perf_counter()

            # Compute scroll center & eccentricity STRICTLY from lower-2/3 Level-4 CT (ZERO upper-catalog coords!)
            sl_l4 = bc.fetch_coarse_slice(level=4, z_lvl=max(0, z_mid // 16))
            center_s0, _ = estimate_lower_slice_center_yx(sl_l4, scale_factor=16, voxel_um_s0=voxel_um, crop_side_s0=side)
            sl_l2 = bc.fetch_coarse_slice(level=2, z_lvl=max(0, z_mid // 4))

            def _fetch_l0_128(y0_c: int, x0_c: int, _zm: int = z_mid) -> np.ndarray:
                y0_s0, x0_s0 = int(round(y0_c * 4)), int(round(x0_c * 4))
                oz_b = max(0, min(strict_lim - 128, (_zm // 128) * 128))
                oy_b = max(0, min(shape_l0[1] - 128, (y0_s0 // 128) * 128))
                ox_b = max(0, min(shape_l0[2] - 128, (x0_s0 // 128) * 128))
                return bc.read_cube((oz_b, oy_b, ox_b), side=128)

            res_h8 = rank_scroll_literary_habitats_coarse_to_fine(
                sl_l2, level0_probes=_fetch_l0_128, voxel_um_s0=voxel_um, coarse_scale_factor=4,
                center_yx=None, window_mm=2.40, top_k=8, method="H8A-3", device=dev,
            )
            cands = list(res_h8.candidates)
            if not cands:
                band_priv_summaries.append(
                    {
                        "band_index": bi, "band_role": b_role, "band_status": "NO_DATA",
                        "axial_height_mm": 672.0 * voxel_um / 1000.0, "no_data_reason": "empty_h8a3_candidates",
                    }
                )
                continue
            best_c = max(cands, key=lambda c: ((c.micro_score or 0.0) > 0.01, c.combined_score, c.micro_score or 0.0))
            hot_yx = (float(best_c.y0_s0), float(best_c.x0_s0))
            fg_mask = compute_coarse_scroll_foreground_mask(sl_l4, dilate_iters=2)
            guide = fit_elliptical_radial_guide(sl_l4, center_s0, hot_yx, coarse_scale_factor=16, n_harmonics=4)
            rib = plan_wave10_ribbon_band(
                scroll, z_mid, center_s0, hot_yx,
                arc_length_mm=float(args.arc_mm), radial_half_band_mm=0.35, n_z_steps=3,
                crop_side=side, stride=192, stride_z=208, volume_id=vol_id,
                coarse_fg_mask=fg_mask, coarse_scale_factor=16, max_xy_cells=int(args.max_xy_cells),
                r_guide_fn=guide["eval_fn"], axial_zone="lower_two_thirds",
            )
            origins = get_ribbon_grid_origins(rib)
            if not origins:
                band_priv_summaries.append(
                    {
                        "band_index": bi, "band_role": b_role, "band_status": "NO_DATA",
                        "axial_height_mm": 672.0 * voxel_um / 1000.0, "no_data_reason": "empty_ribbon_origins",
                    }
                )
                continue
            enforce_t9d_axial_zone_firewall(
                null_axial_zone="lower_two_thirds",
                max_z_s0_inclusive=max(o[0] for o in origins) + side - 1,
                safe_reserved_z_start=strict_lim,
                scroll=scroll,
            )

            bc.prefetch_for_origins(origins, side=side)
            raw_cubes = [bc.read_cube(org, side=side) for org in origins]
            vg = evaluate_band_void_gate_shadow(raw_cubes, voxel_um=voxel_um, scroll=scroll, band_index=bi, device=dev)

            tmp_dir = args.private_out_dir / f"_tmp_{scroll}_b{bi:02d}"
            res_p = _run_band_3pass_inference(
                raw_cubes=raw_cubes, origins_zyx=origins, center_s0=center_s0, voxel_um=voxel_um,
                scroll=scroll, band_index=bi, tmp_dir=tmp_dir, tool=tool, ckpts=ckpts,
                fusion_mod=fusion_mod, soft50=soft50, device=dev, total_gib=total_gib,
                big_gpu=big_gpu, use_bf16=use_bf16, bf16_teacher=bf16_teacher,
                shadow_decisions=vg["decisions"], compute_t33_and_h7c3=True,
            )
            del raw_cubes
            valid_origins = res_p["valid_origins"]
            if not valid_origins:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                band_priv_summaries.append(
                    {
                        "band_index": bi, "band_role": b_role, "band_status": "NO_DATA",
                        "axial_height_mm": float(rib["axial_height_mm"]), "n_planned_crops": len(origins),
                        "n_split_failed": int(res_p["n_split_failed"]), "no_data_reason": "zero_valid_atlas_sheets",
                    }
                )
                continue

            ct_vol = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.uint8)
            p3d_champ = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
            p3d_h7c3 = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
            for idx_v, org in enumerate(valid_origins):
                with np.load(tmp_dir / f"v_{idx_v:03d}_geom.npz") as gz:
                    ct_vol.write_subvolume(org, gz["raw_u8"])
                p3d_champ.add_crop(org, np.load(tmp_dir / f"v_{idx_v:03d}_champ3d.npy").astype(np.float32))
                p3d_h7c3.add_crop(org, np.load(tmp_dir / f"v_{idx_v:03d}_h7c3_3d.npy").astype(np.float32))
            ct_vol.freeze()
            p3d_champ.finalize(free_accumulators=True).freeze()
            p3d_h7c3.finalize(free_accumulators=True).freeze()
            obs_vol = build_observed_support_volume(valid_origins, side=side)

            th_min, th_max = (float(v) for v in rib["theta_range_rad"])
            z_lo_g, z_hi_g = (float(v) for v in rib["z_bounds_s0"])
            rho_bounds = (th_min, th_max, -105.0, 105.0, z_lo_g + 8.0, z_hi_g - 8.0)

            sync_out = synchronize_and_unwrap_ribbon_sheets(
                p3d_champ, ct_vol, lambda _z, uy=center_s0[0], ux=center_s0[1]: (uy, ux),
                rho_bounds, cube_shards=res_p["cube_shards"], method="H5A-3", num_wraps=None, d_min=3.8,
                band_half_width_vx=2, projection="max", arc_step_vx=1.0, z_step_vx=1.0,
                solve_arc_step_vx=8.0, solve_z_step_vx=8.0, solve_r_step_vx=1.0,
                coords_are_global=False, unwrap_strips=True, r_guide_fn=guide["eval_fn"],
            )
            p3d_mut = int(sync_out.wrap_jump_risk["p3d_bytes_mutated"])
            non_cross = bool(sync_out.wrap_jump_risk["non_crossing_preserved"])
            if p3d_mut != 0 or not non_cross:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise RuntimeError(f"UNWRAP INTEGRITY VIOLATION ({scroll} B{bi:02d}): mut={p3d_mut} non_cross={non_cross}")

            wrap_surfaces = build_arclength_wrap_surfaces_from_sync(sync_out, center_s0, target_arc_step_vx=1.0)
            if not wrap_surfaces:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                band_priv_summaries.append(
                    {
                        "band_index": bi, "band_role": b_role, "band_status": "NO_DATA",
                        "axial_height_mm": float(rib["axial_height_mm"]), "n_planned_crops": len(origins),
                        "n_inferred_crops": len(valid_origins), "no_data_reason": "empty_arclength_wraps",
                    }
                )
                continue

            t7_ch = scan_thin_shell_ribbon_and_column_periodicity(ct_vol, p3d_champ, wrap_surfaces, voxel_um=voxel_um, method="H7A-3", device=dev)
            t7_h7 = scan_thin_shell_ribbon_and_column_periodicity(ct_vol, p3d_h7c3, wrap_surfaces, voxel_um=voxel_um, method="H7A-3", device=dev)
            if int(t7_ch.p3d_bytes_mutated + t7_h7.p3d_bytes_mutated) != 0:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise RuntimeError(f"T7-C READ-ONLY VIOLATION on {scroll} B{bi:02d}!")

            wrap_metrics: dict[int, dict[str, Any]] = {}
            band_tiles: list[dict[str, Any]] = []
            best_w_idx = 0
            best_key = (-1.0, -1.0)
            dx_mm = voxel_um / 1000.0
            band_supp_area_cm2 = 0.0

            for li, (w_ch, surf) in enumerate(zip(t7_ch.wraps, wrap_surfaces)):
                pts_w, nrm_w = surf["pts_zyx"], surf["normals_zyx"]
                obs_2d = obs_vol.sample_points_trilinear(pts_w, fill_value=0.0) >= 0.95
                band_supp_area_cm2 += float(np.sum(obs_2d)) * (dx_mm * dx_mm) / 100.0
                t_out = extract_fixed_3mm_arc_tiles(
                    w_ch.p_thin_bilat_2d, w_ch.ct_mid_2d, obs_2d,
                    scroll=scroll, band_index=bi, band_role=b_role, z0_s0=z0_b, z1_s0_excl=z1_b,
                    wrap_id=int(w_ch.wrap_id), voxel_um=voxel_um, tile_mm=3.0, min_support_frac=0.90,
                )
                band_tiles.extend(t_out["tiles"])

                # Score TARGET wrap strictly over its FULL supported axial height (NO 5.0 mm cap!)
                hz, ws_len = pts_w.shape[:2]
                supp_h_mm = float(hz - 1) * dx_mm
                ctx_class = "FULL_CONTEXT_GE_5P5MM" if supp_h_mm >= 5.50 else "SHORT_CONTEXT"
                st_rank = 2
                pts_sub = pts_w[::st_rank, ::st_rank]
                nrm_sub = nrm_w[::st_rank, ::st_rank]
                d_mid_sub = w_ch.delta_mid_vx[::st_rank, ::st_rank]
                pts_17 = pts_sub[None] + (d_mid_sub[None] + nu17[:, None, None])[..., None] * nrm_sub[None]
                p_pair = [p3d_champ.sample_points_trilinear(pts_17, fill_value=0.0)]
                ct_pair = [ct_vol.sample_points_trilinear(pts_17, fill_value=0.0)]
                nbr_li = (li + 1) if (li + 1 < len(t7_ch.wraps)) else (li - 1 if li > 0 else None)
                if nbr_li is not None:
                    wn = t7_ch.wraps[nbr_li]
                    sn = wrap_surfaces[nbr_li]
                    pn = sn["pts_zyx"][::st_rank, ::st_rank]
                    nn_w = sn["normals_zyx"][::st_rank, ::st_rank]
                    d_mn = wn.delta_mid_vx[::st_rank, ::st_rank]
                    pts_n17 = pn[None] + (d_mn[None] + nu17[:, None, None])[..., None] * nn_w[None]
                    p_pair.append(p3d_champ.sample_points_trilinear(pts_n17, fill_value=0.0))
                    ct_pair.append(ct_vol.sample_points_trilinear(pts_n17, fill_value=0.0))

                res_v2 = score_interwrap_decorrelated_prose_v2(
                    p_pair, ct_pair, nu_offsets_vx=nu17, voxel_um=voxel_um * float(st_rank),
                    p3d_volume_for_audit=(p3d_champ if li == 0 else None), target_wrap_index=0,
                )
                if res_v2.p3d_bytes_mutated != 0 or not res_v2.p3d_sha256_preserved:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    raise RuntimeError(f"T9-B READ-ONLY VIOLATION on {scroll} B{bi:02d} W{w_ch.wrap_id}")
                wm = {
                    "prose_score_v2": float(res_v2.prose_score_v2),
                    "h8c2_base_score": float(res_v2.h8c2_base_score),
                    "cross_wrap_ncc_2d_max": float(res_v2.cross_wrap_ncc_2d_max),
                    "bridge_plunge_veto": float(res_v2.bridge_plunge_veto),
                    "dominant_pitch_mm": float(res_v2.dominant_pitch_mm),
                    "review_lane": str(res_v2.review_lane),
                    "context_class": ctx_class,
                    "supported_height_mm": supp_h_mm,
                    "observed_support_frac": float(np.mean(obs_2d)),
                    "nbr_li": nbr_li,
                    "nbr_wrap_id": int(t7_ch.wraps[nbr_li].wrap_id) if nbr_li is not None else None,
                }
                wrap_metrics[int(w_ch.wrap_id)] = wm
                kw = (float(res_v2.prose_score_v2), float(w_ch.bilat_p99))
                if kw > best_key:
                    best_key = kw
                    best_w_idx = li

            total_supported_area_cm2 += band_supp_area_cm2
            contact_png = args.private_out_dir / f"private_wave10_ribbon_{scroll}_b{bi:02d}.png"
            qa = _render_private_wave10_contact_sheet(
                scroll=scroll, band_index=bi, band_role=b_role, voxel_um=voxel_um,
                wraps_list=t7_ch.wraps, wrap_metrics=wrap_metrics, out_png=contact_png,
                metadata_for_qa={"scroll": scroll, "band_index": bi, "band_role": b_role},
            )

            # Extract compact Tier-2 replay ROI for this band's winning wrap BEFORE deleting tmp_dir!
            w_win = t7_ch.wraps[best_w_idx]
            s_win = wrap_surfaces[best_w_idx]
            wm_win = wrap_metrics[int(w_win.wrap_id)]
            hz_w, ws_w = s_win["pts_zyx"].shape[:2]
            roi_w = min(ws_w, max(128, int(round(10.0 / dx_mm))))
            col_e = np.mean(w_win.p_thin_bilat_2d, axis=0)
            c_pk = int(np.argmax(ndi.uniform_filter1d(col_e, size=min(ws_w, roi_w))))
            x0 = max(0, min(ws_w - roi_w, c_pk - roi_w // 2))
            x1 = min(ws_w, x0 + roi_w)
            pts_roi = s_win["pts_zyx"][:, x0:x1]
            nrm_roi = s_win["normals_zyx"][:, x0:x1]
            dm_roi = w_win.delta_mid_vx[:, x0:x1]
            pts_17_roi = pts_roi[None] + (dm_roi[None] + nu17[:, None, None])[..., None] * nrm_roi[None]
            ct_17_roi = ct_vol.sample_points_trilinear(pts_17_roi, fill_value=0.0)
            p_17_roi = p3d_champ.sample_points_trilinear(pts_17_roi, fill_value=0.0)
            p_ch_roi = w_win.p_thin_bilat_2d[:, x0:x1]
            p_h7_roi = t7_h7.wraps[best_w_idx].p_thin_bilat_2d[:, x0:x1]
            p_nbr_roi = t7_ch.wraps[wm_win["nbr_li"]].p_thin_bilat_2d[:, x0:x1] if wm_win["nbr_li"] is not None else None
            valid_roi = (obs_vol.sample_points_trilinear(pts_roi, fill_value=0.0) >= 0.95) & (ct_17_roi[8] > 2.0)

            # Pick the cube PHYSICALLY covering the winning ROI centroid for exact T9-F diagnostic
            roi_cent_zyx = np.mean(pts_roi.reshape(-1, 3), axis=0)
            best_cube_v = min(
                range(len(valid_origins)),
                key=lambda iv: float(np.linalg.norm(roi_cent_zyx - (np.array(valid_origins[iv], dtype=np.float64) + 128.0))),
            )
            with np.load(tmp_dir / f"v_{best_cube_v:03d}_geom.npz") as gz:
                raw_cov = gz["raw_u8"]
            ch_cov = np.load(tmp_dir / f"v_{best_cube_v:03d}_champ3d.npy").astype(np.float32)
            fr99, inc99, t9f_mut = _compute_exact_t9f_cpu_quantiles(raw_cov, ch_cov, voxel_um, dev)

            replay_npz = args.private_out_dir / f"private_wave10_replay_{scroll}_b{bi:02d}.npz"
            np.savez_compressed(
                replay_npz,
                ct_mid_2d=w_win.ct_mid_2d[:, x0:x1].astype(np.float32),
                p_champ_bilat=p_ch_roi.astype(np.float32),
                p_h7c3_bilat=p_h7_roi.astype(np.float32),
                p_nbr_bilat=(p_nbr_roi.astype(np.float32) if p_nbr_roi is not None else np.zeros((0, 0), dtype=np.float32)),
                ct_stack_17=ct_17_roi.astype(np.float16),
                p_stack_17=p_17_roi.astype(np.float16),
            )
            t2_metrics = {
                "band_index": bi,
                "band_role": b_role,
                "wrap_id": int(w_win.wrap_id),
                "review_lane": str(wm_win["review_lane"]),
                "context_class": str(wm_win["context_class"]),
                "prose_score_v2": round(float(wm_win["prose_score_v2"]), 5),
                "cross_wrap_ncc_2d_max": round(float(wm_win["cross_wrap_ncc_2d_max"]), 4),
                "bridge_plunge_veto": round(float(wm_win["bridge_plunge_veto"]), 4),
                "champ_p99": round(float(np.quantile(p_ch_roi[valid_roi], 0.99)) if np.any(valid_roi) else 0.0, 4),
                "champ_frac05": round(float(np.mean(p_ch_roi[valid_roi] >= 0.5)) if np.any(valid_roi) else 0.0, 6),
                "h7c3_p99": round(float(np.quantile(p_h7_roi[valid_roi], 0.99)) if np.any(valid_roi) else 0.0, 4),
                "h7c3_frac05": round(float(np.mean(p_h7_roi[valid_roi] >= 0.5)) if np.any(valid_roi) else 0.0, 6),
                "t9f_cube_label": f"roi_nearest_v{best_cube_v:03d}",
                "t9f_p_fringe_p99": round(fr99, 4),
                "t9f_p_inclusion_p99": round(inc99, 4),
                "p3d_bytes_mutated": int(p3d_mut + t7_ch.p3d_bytes_mutated + t7_h7.p3d_bytes_mutated + t9f_mut),
            }
            band_candidates_for_zoom.append(
                {"band_index": bi, "score_key": best_key, "metrics": t2_metrics, "nbr_wrap_id": wm_win["nbr_wrap_id"], "replay_npz": replay_npz}
            )
            lobo_tile_recs.append({"band_index": bi, "band_role": b_role, "z0_s0": z0_b, "z1_s0_excl": z1_b, "tiles": band_tiles})
            band_priv_summaries.append(
                {
                    "band_index": bi, "band_role": b_role, "band_status": "VALID",
                    "axial_height_mm": float(rib["axial_height_mm"]), "supported_height_mm": float(wm_win["supported_height_mm"]),
                    "context_class": str(wm_win["context_class"]), "arc_length_mm_actual": float(rib["arc_length_mm_actual"]),
                    "n_planned_crops": len(origins), "n_inferred_crops": len(valid_origins),
                    "n_split_failed": int(res_p["n_split_failed"]),
                    "shadow_n_would_skip": int(vg["n_would_skip"]),
                    "shadow_would_skip_frac": float(vg["would_skip_fraction"]),
                    "shadow_n_alerted_would_skip": int(res_p["shadow_alerted_would_skip"]),
                    "n_synchronized_wraps": len(t7_ch.wraps),
                    "non_crossing_preserved": non_cross,
                    "p3d_bytes_mutated": int(t2_metrics["p3d_bytes_mutated"]),
                    "top_prose_score_v2": float(wm_win["prose_score_v2"]),
                    "top_review_lane": str(wm_win["review_lane"]),
                    "ribbon_qa_passed": bool(qa["passed"]),
                    "band_runtime_min": (time.perf_counter() - t_band) / 60.0,
                }
            )
            # Immediate disk reclaim after saving compact replay npz!
            shutil.rmtree(tmp_dir, ignore_errors=True)
            del ct_vol, p3d_champ, p3d_h7c3, obs_vol, sync_out, wrap_surfaces, t7_ch, t7_h7
            gc.collect()

        bc.clear()

        # Render 2x3 zoomed review plates for #1 PRIMARY + #2 PHYSICALLY DISJOINT RUNNER-UP
        band_candidates_for_zoom.sort(key=lambda d: d["score_key"], reverse=True)
        tier2_primary = None
        tier2_runnerup = None
        for r_idx, (r_lbl, out_name) in enumerate((("PRIMARY", f"private_wave10_zoom_{scroll}_primary.png"), ("RUNNERUP", f"private_wave10_zoom_{scroll}_runnerup.png"))):
            if r_idx >= len(band_candidates_for_zoom):
                break
            bc_z = band_candidates_for_zoom[r_idx]
            with np.load(bc_z["replay_npz"]) as rz:
                p_nbr_arr = rz["p_nbr_bilat"] if rz["p_nbr_bilat"].size > 0 else None
                _render_private_wave10_zoom_6panel(
                    scroll=scroll, rank_label=r_lbl, band_index=int(bc_z["band_index"]),
                    wrap_id=int(bc_z["metrics"]["wrap_id"]), nbr_wrap_id=bc_z["nbr_wrap_id"],
                    voxel_um=voxel_um, ct_mid_2d=rz["ct_mid_2d"], p_h7c3_bilat=rz["p_h7c3_bilat"],
                    p_champ_bilat=rz["p_champ_bilat"], p_nbr_bilat=p_nbr_arr,
                    ct_stack_17=rz["ct_stack_17"].astype(np.float32), p_stack_17=rz["p_stack_17"].astype(np.float32),
                    metrics=bc_z["metrics"], out_png=args.private_out_dir / out_name,
                )
            if r_idx == 0:
                tier2_primary = bc_z["metrics"]
            else:
                tier2_runnerup = bc_z["metrics"]

        lobo_desc = compute_lobo_descriptive_tile_percentiles(
            scroll=scroll, voxel_um=voxel_um, band_tile_records=lobo_tile_recs, strict_lower_z_limit=strict_lim,
        )
        union_mm = sum(float(b["axial_height_mm"]) for b in band_priv_summaries if b["band_status"] == "VALID")
        elig_mm = float(strict_lim) * voxel_um / 1000.0
        priv_rec = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "state": "PASS",
            "code_digest": code_digest,
            "scroll": scroll,
            "role": "unread_multiband_discovery",
            "voxel_um": voxel_um,
            "crop_extent_um": round(side * voxel_um, 1),
            "all_crops_compliant_le_2p5mm": True,
            "lower_two_thirds_firewall_enforced": True,
            "union_axial_length_mm": union_mm,
            "axial_coverage_fraction": union_mm / max(elig_mm, 1e-6),
            "supported_sheet_area_cm2": total_supported_area_cm2,
            "bands": band_priv_summaries,
            "lobo_descriptive_t9d": lobo_desc,
            "tier2_primary_metrics": tier2_primary,
            "tier2_runnerup_metrics": tier2_runnerup,
            "total_scroll_min": (time.perf_counter() - t_scroll) / 60.0,
        }
        atomic_write_json(priv_sum_p, priv_rec)
        public_scrolls[scroll] = sanitize_public_wave10_record(priv_rec)
        _write_public()

        if do_upload:
            files_up: list[tuple[Path, str]] = [
                (args.public_out_json, "phase4_wave10/p4_wave10_multiband_pilot_public.json"),
                (priv_sum_p, f"phase4_private_ribbons/wave10/{priv_sum_p.name}"),
            ]
            for p_png in sorted(args.private_out_dir.glob(f"private_wave10_ribbon_{scroll}_b*.png")):
                files_up.append((p_png, f"phase4_private_ribbons/wave10/{p_png.name}"))
            for p_z in sorted(args.private_out_dir.glob(f"private_wave10_zoom_{scroll}_*.png")):
                files_up.append((p_z, f"phase4_private_ribbons/wave10/{p_z.name}"))
            upload_allowlisted_files_private_hf(
                repo_id=str(args.upload_hf_repo),
                files_with_remote_paths=files_up,
                commit_message=f"Wave 10 Job 2 unread lower-2/3 ({scroll})",
            )

    _write_public()
    print(f"[w10-job2] ALL UNREAD DISCOVERY COMPLETE -> {args.public_out_json}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("control-only", "unread-discovery", "dry-run-synthetic"), required=True)
    parser.add_argument("--axial-zone", choices=("lower_two_thirds",), default="lower_two_thirds")
    parser.add_argument("--bench-root", type=Path, default=Path(os.environ.get("P2_BENCH_ROOT", str(repo_root / "data" / "benchmarks_p2"))))
    parser.add_argument("--ckpt-root", type=Path, default=repo_root / "data" / "phase4_wave7_ckpts")
    parser.add_argument("--wave8-runs", type=Path, default=repo_root / "data" / "phase4_wave7b_runs")
    parser.add_argument("--control-dir", type=Path, default=repo_root / "data" / "phase3_3d_scout" / "wave10_control_private")
    parser.add_argument("--control-gate-manifest", type=Path, default=repo_root / "data" / "phase3_3d_scout" / "wave10_ribbons" / "control_gate_manifest.json")
    parser.add_argument("--require-control-pass-json", type=Path, default=repo_root / "data" / "phase3_3d_scout" / "wave10_ribbons" / "control_gate_manifest.json")
    parser.add_argument("--private-out-dir", type=Path, default=repo_root / "data" / "phase3_3d_scout" / "wave10_ribbons")
    parser.add_argument("--public-out-json", type=Path, default=repo_root / "reports" / "phase4_wave10" / "p4_wave10_multiband_pilot_public.json")
    parser.add_argument("--scrolls", type=str, default=",".join(DEFAULT_WAVE10_PILOT_SCROLLS))
    parser.add_argument("--arc-mm", type=float, default=38.0)
    parser.add_argument("--max-xy-cells", type=int, default=14)
    parser.add_argument("--upload-hf-repo", type=str, default=ALLOWED_PRIVATE_HF_REPO)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-cpu-dryrun", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "dry-run-synthetic":
        run_dry_run_synthetic(args.private_out_dir, args.public_out_json)
        print(f"[w10-dryrun] PASSED coordinate-free hardened pilot -> {args.public_out_json}", flush=True)
        return 0
    if args.mode == "control-only":
        return run_job1_pinned_control(args)
    return run_job2_unread_discovery(args)


if __name__ == "__main__":
    raise SystemExit(main())
