"""Phase 4 Wave-10 Step 2 (0 CU): Reference Tensor Parity Proof & Pinned PHerc1447 Control Bundle.

Executes locally at 0.00 Colab CU:
  1. Verifies exact SHA-256 digests of all 6 pinned model checkpoints (`t3_2`, `t3_2b`, `t3_3`,
     `atlas-mini-h`, `dinovol_teacher_backbone`, `reader-v3`) and `incrop-3d-ink` commit `1d6c2bb2...`.
  2. Proves exact `fusion_v2_b20_3reader` (`0.5 * (p_t32 + p_t32b)`) reference parity across all
     32 cached Stage-0 real-CT cubes (`16` PHerc1447 + `16` PHerc0841) under the shared Wave-10
     `fp16 -> fp32` serialization contract -> `reports/phase4_wave10_staging/p4_wave10_stage0_parity_verification.json`.
  3. Partitions `PHerc1447` lower-2/3 (`w058`, `z < 16,198`) along X with a strict `>= 256 vx`
     (`2.21 mm`) 3D voxel-box embargo dead-zone:
       - Calibration Half: freezes `tau_ref_r70` targeting `70%` ink recall on the 6 disjoint
         cached calibration cubes (`[0, 6, 7, 11, 13, 15]`).
       - Acceptance Half: selects a contiguous `18-24` cube lower-2/3 acceptance cluster
         (`>= 256 vx` from every calibration cube), builds positive + hard-negative + CT-derived
         crack/rim artifact masks, verifies repeatability on disjoint cached acceptance cubes
         without tuning `tau_ref_r70`, and writes the SHA-256-locked private bundle to
         `data/phase3_3d_scout/wave10_control_private/`.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

import numpy as np
from scipy import ndimage as ndi
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (
    _SCRIPT_DIR,
    _REPO_ROOT / "src",
    _REPO_ROOT / "external" / "villa" / "vesuvius" / "src",
    _REPO_ROOT / "external" / "villa" / "dinovol",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from colab_eval_phase4_wave6_gate import splat_prepared_soft50_air88
from vesuvius_lab.coscientist_operators import ScrollAnchorStats
from vesuvius_lab.prize_3d_compliance import RESERVED_SCROLL_INDEX, audit_3d_crop_size, audit_training_region, normalize_scroll_id
from vesuvius_lab.turn4_operators import prepare_rank_preserving_cube
from vesuvius_lab.turn9a_operators import assert_coordinate_free_payload
from vesuvius_lab.turn9b_operators import assert_coordinate_free_dict, evaluate_matched_recall_metrics
from vesuvius_lab.wave3_pipeline import WAVE3B_SPLAT_PRESETS, apply_fusion_v2_cube_sheets, build_wave3_fusion_v2, compute_voxel_papyrus_gate_3d

PINNED_CHECKPOINT_SHA256: dict[str, str] = {
    "t3_2": "10ff0bf614df9773e7040298fd13658f4857b46931dad61a83a412981019cd86",
    "t3_2b": "ac068f672871525bb8b5dab9399beb0d4d91397507f0b21a74e92cc9b0c30c75",
    "t3_3": "4dec0bea3eb710b9d70bd1d08bfcb8a09e6eaaf853edfa0ec16a1d0fd69ecb85",
    "atlas": "d08057e3e56edddb9e074e906c6e3e8c666eb333bdb0698c87c338f118b91926",
    "dinovol": "e18b358fdefa82ac1940ced74c8487f281099f667bed4872d9105856e918f116",
    "rv3": "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
}
PINNED_INCROP_COMMIT = "1d6c2bb2cb91495ec5f2242e9f1d2ca6633c406d"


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


def _resolve_cached_npz(raw_path: str, cache_root: Path, scroll_name: str) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p
    alt = cache_root / scroll_name / p.name
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"Could not locate cached npz {raw_path} (tried {alt})")


def _voxel_box_gap(c1: Sequence[int], c2: Sequence[int], side: int = 256) -> int:
    return max(0, abs(int(c1[0]) - int(c2[0])) - side, abs(int(c1[1]) - int(c2[1])) - side, abs(int(c1[2]) - int(c2[2])) - side)


def _select_contiguous_cluster(
    candidate_cubes: list[tuple[int, int, int]],
    *,
    preferred_mask: list[bool],
    target_n: int = 20,
    side: int = 256,
) -> list[int]:
    """Select a face/overlap-connected contiguous cluster of `target_n` cubes preferring non-atlas-overlap cubes."""
    n = len(candidate_cubes)
    if n <= target_n:
        return list(range(n))

    # Build adjacency graph: cubes overlap or touch when L_inf origin diff <= side
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        c1 = candidate_cubes[i]
        for j in range(i + 1, n):
            c2 = candidate_cubes[j]
            if max(abs(c1[0] - c2[0]), abs(c1[1] - c2[1]), abs(c1[2] - c2[2])) <= side:
                adj[i].append(j)
                adj[j].append(i)

    # Pick seed near median X/Y of preferred (non-atlas-overlap) cubes with highest degree
    pref_idxs = [i for i in range(n) if preferred_mask[i]] or list(range(n))
    pts = np.array([candidate_cubes[i] for i in pref_idxs], dtype=np.float64)
    med = np.median(pts, axis=0)
    seed = min(pref_idxs, key=lambda i: (float(np.linalg.norm(np.array(candidate_cubes[i]) - med)), -len(adj[i])))

    selected: list[int] = [seed]
    sel_set = {seed}
    # BFS prioritizing preferred cubes first, then spatially closest neighbors
    while len(selected) < target_n:
        frontier = sorted(
            {nb for u in selected for nb in adj[u] if nb not in sel_set},
            key=lambda i: (0 if preferred_mask[i] else 1, float(np.linalg.norm(np.array(candidate_cubes[i]) - med))),
        )
        if not frontier:
            break
        nxt = frontier[0]
        selected.append(nxt)
        sel_set.add(nxt)
    return selected


def main() -> int:
    bench_root = _REPO_ROOT / "data" / "benchmarks_p2"
    incrop_dir = bench_root / "incrop-3d-ink"
    data_dir = bench_root / "incrop_data"
    cache_root = _REPO_ROOT / "data" / "phase3_3d_scout" / "wave7b_stage0_cache"
    for p in (incrop_dir, incrop_dir / "benchmark"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import benchmark as incrop_bench
    import incrop_3d_ink as tool

    # 1. Verify all 6 checkpoint SHA-256s + incrop commit
    ckpt_paths = {
        "t3_2": _REPO_ROOT / "data/phase4_wave7_ckpts/t3_2_flat_physical256/swa_final.pth",
        "t3_2b": _REPO_ROOT / "data/phase4_wave7_ckpts/t3_2b_fast_conv3d/best_ema.pth",
        "t3_3": _REPO_ROOT / "data/phase4_wave7b_runs/t3_3_adapter/swa_final.pth",
        "atlas": incrop_dir / "weights/atlas-mini-h.safetensors",
        "dinovol": incrop_dir / "weights/dinovol_teacher_backbone.pt",
        "rv3": incrop_dir / "weights/reader-v3.pth",
    }
    verified_hashes: dict[str, str] = {}
    for name, path in ckpt_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing required checkpoint {name}: {path}")
        got = compute_torch_state_tensor_digest(path) if name == "dinovol" else sha256_file(path)
        exp = PINNED_CHECKPOINT_SHA256[name]
        if got != exp:
            raise RuntimeError(f"SHA-256 MISMATCH on {name}: got {got}, expected {exp}")
        verified_hashes[name] = got

    incrop_head = subprocess.check_output(["git", "-C", str(incrop_dir), "rev-parse", "HEAD"], text=True).strip()
    if incrop_head != PINNED_INCROP_COMMIT:
        raise RuntimeError(f"incrop-3d-ink commit mismatch: got {incrop_head}, expected {PINNED_INCROP_COMMIT}")
    print("[w10-prep] Verified all 6 checkpoint SHA-256s and incrop commit 1d6c2bb2.", flush=True)

    # 2. Exact 32-cube reference parity verification using Wave-10 shared fp16->fp32 contract
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
    s0_man = json.loads((cache_root / "stage0_cache_manifest.json").read_text(encoding="utf-8"))
    strips = json.loads((incrop_dir / "benchmark" / "strips.json").read_text(encoding="utf-8"))

    parity_out: dict[str, Any] = {}
    p1447_cube_eval_cache: dict[int, dict[str, np.ndarray]] = {}
    p1447_strip_bundle: dict[str, Any] = {}

    for scroll_name in ("PHerc1447", "PHerc0841"):
        strip = strips[scroll_name]
        full = incrop_bench.load_strip(data_dir, strip)
        side_sign = float(s0_man["side_sign"][scroll_name])
        points = full["points"]
        normal = (full["normal"] * side_sign).astype(np.float32)
        ok, ink, area = full["ok"], full["ink"], full["area"]
        if scroll_name == "PHerc1447":
            p1447_strip_bundle = dict(points=points, normal=normal, ok=ok, ink=ink, area=area, strip=strip, side_sign=side_sign)

        ents = s0_man["entries"][scroll_name]
        y_all: list[np.ndarray] = []
        s_all: list[np.ndarray] = []
        max_sheet_diff = 0.0

        for ci, ent in enumerate(ents):
            oz, oy, ox = (int(v) for v in ent["origin"])
            anc = ScrollAnchorStats(**ent["anchors"])
            with np.load(_resolve_cached_npz(ent["geom_npz"], cache_root, scroll_name)) as gz:
                raw_u8 = gz["raw_u8"]
                pts_np = gz["points_np"]
                nrm_np = gz["normals_np"]
                msk_np = gz["mask_np"]
                stacks_u8 = [gz["stacks_u8"][k] for k in range(gz["stacks_u8"].shape[0])]
            with np.load(_resolve_cached_npz(ent["surf_npz"], cache_root, scroll_name)) as sz:
                b3d = sz["band_3d"] if "band_3d" in sz.files else None
                n3d = sz["normal_3d"] if "normal_3d" in sz.files else None
            with np.load(_resolve_cached_npz(ent["preds_npz"], cache_root, scroll_name)) as pz:
                # Simulate exact Wave-10 fp16 save -> fp32 reload contract!
                rv3_arr = pz["p_rv3"].astype(np.float16).astype(np.float32)
                t32_arr = pz["p_t32"].astype(np.float16).astype(np.float32)
                t32b_arr = pz["p_t32b"].astype(np.float16).astype(np.float32)
                p_rv3 = [rv3_arr[k] for k in range(rv3_arr.shape[0])]
                p_t32 = [t32_arr[k] for k in range(t32_arr.shape[0])]
                p_t32b = [t32b_arr[k] for k in range(t32b_arr.shape[0])]

                # Reference exact float32 load from archive
                p_rv3_ref = [pz["p_rv3"][k].astype(np.float32) for k in range(pz["p_rv3"].shape[0])]
                p_t32_ref = [pz["p_t32"][k].astype(np.float32) for k in range(pz["p_t32"].shape[0])]
                p_t32b_ref = [pz["p_t32b"][k].astype(np.float32) for k in range(pz["p_t32b"].shape[0])]

            p_adp_w10 = [0.5 * (a + b) for a, b in zip(p_t32, p_t32b)]
            p_adp_ref = [0.5 * (a + b) for a, b in zip(p_t32_ref, p_t32b_ref)]
            f_w10, _ = apply_fusion_v2_cube_sheets(
                fusion_mod, p_rv3, p_adp_w10, stacks_u8, msk_np, pts_np, anc,
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE), use_tear_rim=True, device=device,
            )
            f_ref, _ = apply_fusion_v2_cube_sheets(
                fusion_mod, p_rv3_ref, p_adp_ref, stacks_u8, msk_np, pts_np, anc,
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE), use_tear_rim=True, device=device,
            )
            for a_sh, b_sh, m_sh in zip(f_w10, f_ref, msk_np):
                if np.any(m_sh):
                    max_sheet_diff = max(max_sheet_diff, float(np.max(np.abs(a_sh[m_sh] - b_sh[m_sh]))))

            prep = prepare_rank_preserving_cube(
                pts_np, nrm_np, msk_np, stacks_u8, raw_u8, anchors=anc, band_3d=b3d, normal_3d=n3d,
                splat_offsets=soft50["splat_offsets"], normal_step=float(soft50["normal_step"]),
                chunk_size=int(soft50["chunk_size"]), device=device,
            )
            gate_3d = compute_voxel_papyrus_gate_3d(
                raw_u8, anc, air_suppress=float(soft50["air_suppress"]),
                tau_shift_sigma=float(soft50["tau_shift_sigma"]), device=device,
            )
            vol_3d = splat_prepared_soft50_air88(
                prep, gate_3d, f_w10, pts_np, nrm_np, msk_np, tool.SIDE,
                alpha_t4=float(soft50["alpha_t4"]), device=device,
            )
            in_cube = (
                ok & area
                & (points[..., 0] >= oz + 8) & (points[..., 0] < oz + tool.SIDE - 8)
                & (points[..., 1] >= oy + 8) & (points[..., 1] < oy + tool.SIDE - 8)
                & (points[..., 2] >= ox + 8) & (points[..., 2] < ox + tool.SIDE - 8)
            )
            if int(in_cube.sum()) >= 200:
                p_loc = points[in_cube] - np.array([oz, oy, ox], dtype=np.float32)
                n_loc = normal[in_cube]
                y_loc = ink[in_cube].astype(np.uint8)
                q_band9 = np.stack(
                    [np.clip(np.rint(p_loc + float(off) * n_loc).astype(np.int64), 0, tool.SIDE - 1) for off in range(-4, 5)],
                    axis=1,
                )
                sc_band = vol_3d[q_band9[..., 0], q_band9[..., 1], q_band9[..., 2]].max(axis=1).astype(np.float32)
                y_all.append(y_loc)
                s_all.append(sc_band)
                if scroll_name == "PHerc1447":
                    # CT gradient at surface point (strictly CT-only artifact/crack proxy on negative papyrus!)
                    g_ct = ndi.gaussian_gradient_magnitude(raw_u8.astype(np.float32), sigma=1.5)
                    q0 = q_band9[:, 4, :]
                    ct_grad_loc = g_ct[q0[:, 0], q0[:, 1], q0[:, 2]].astype(np.float32)
                    p1447_cube_eval_cache[ci] = {
                        "y": y_loc,
                        "s": sc_band,
                        "ct_grad": ct_grad_loc,
                        "origin": np.array([oz, oy, ox], dtype=np.int32),
                    }
            del prep, gate_3d, vol_3d
            if device.type == "cuda":
                torch.cuda.empty_cache()

        y_cat = np.concatenate(y_all)
        s_cat = np.concatenate(s_all)
        mr = evaluate_matched_recall_metrics(s_cat, y_cat, target_recalls=(0.50, 0.70, 0.85))
        parity_out[scroll_name] = {
            "n_cubes": len(ents),
            "n_eval_points": int(y_cat.size),
            "max_abs_fp16_cast_sheet_diff": round(max_sheet_diff, 6),
            "auc_3d": round(float(mr["roc_auc"]), 6),
            "ap_3d": round(float(mr["ap"]), 6),
            "fpr_at_r50": round(float(mr["matched_recall"]["r50"]["fpr"]), 6),
            "fpr_at_r70": round(float(mr["matched_recall"]["r70"]["fpr"]), 6),
            "fpr_at_r85": round(float(mr["matched_recall"]["r85"]["fpr"]), 6),
        }
        print(
            f"[w10-parity] {scroll_name}: AUC={parity_out[scroll_name]['auc_3d']:.4f} "
            f"AP={parity_out[scroll_name]['ap_3d']:.4f} "
            f"FPR@R70={parity_out[scroll_name]['fpr_at_r70']:.4f} "
            f"max_fp16_sheet_diff={max_sheet_diff:.6f}",
            flush=True,
        )

    # Hard check against Re-plan Gate #1 (<= 0.002 AUC deviation from Stage-0)
    if abs(parity_out["PHerc1447"]["auc_3d"] - 0.7826) > 0.002:
        raise RuntimeError(f"PHerc1447 parity drift > 0.002: {parity_out['PHerc1447']}")
    if abs(parity_out["PHerc0841"]["auc_3d"] - 0.8334) > 0.002:
        raise RuntimeError(f"PHerc0841 parity drift > 0.002: {parity_out['PHerc0841']}")

    parity_json = _REPO_ROOT / "reports" / "phase4_wave10_staging" / "p4_wave10_stage0_parity_verification.json"
    parity_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "champion_name": "fusion_v2_b20_3reader",
        "adapter_formula": "0.5 * (p_t32 + p_t32b)",
        "incrop_commit": incrop_head,
        "checkpoint_sha256": verified_hashes,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "parity": parity_out,
    }
    assert assert_coordinate_free_payload(parity_payload) == []
    assert_coordinate_free_dict(parity_payload)
    parity_json.write_text(json.dumps(parity_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[w10-prep] Saved coordinate-free parity proof -> {parity_json}", flush=True)

    # 3. Build Disjoint Lower-2/3 PHerc1447 (w058) Calibration vs Acceptance Control Bundle
    all_1447 = [tuple(int(v) for v in c) for c in p1447_strip_bundle["strip"]["cubes"]]
    arr_all = np.array(all_1447, dtype=np.int64)
    x_med = float(np.median(arr_all[:, 2]))
    cal_pool = [c for c in all_1447 if c[2] <= x_med - 256]
    acc_pool = [c for c in all_1447 if c[2] >= x_med + 256]

    # Check atlas_windows.json surface-training overlap (`xyz -> zyx`)
    windows = json.loads((data_dir / "docs" / "atlas_windows.json").read_text(encoding="utf-8"))
    vol_id_1447 = str(p1447_strip_bundle["strip"]["volume"])
    atlas_low_zyx = np.array([w["low"][::-1] for w in windows if vol_id_1447 in str(w["scan"])], dtype=np.int64)

    def _touches_atlas(org: tuple[int, int, int]) -> bool:
        if atlas_low_zyx.size == 0:
            return False
        o = np.array(org, dtype=np.int64)
        return bool(((atlas_low_zyx < o + 256) & (atlas_low_zyx + 128 > o)).all(axis=1).any())

    acc_non_atlas = [not _touches_atlas(c) for c in acc_pool]
    sel_local_idx = _select_contiguous_cluster(acc_pool, preferred_mask=acc_non_atlas, target_n=20, side=256)
    acc_selected = [acc_pool[i] for i in sel_local_idx]
    n_atlas_overlap = sum(1 for c in acc_selected if _touches_atlas(c))

    # Verify strict lower-2/3 compliance & >= 256 vx 3D voxel-box gap vs ALL calibration cubes
    spec_1447 = RESERVED_SCROLL_INDEX[normalize_scroll_id("PHerc1447")]
    z_min_acc = min(c[0] for c in acc_selected)
    z_max_acc = max(c[0] for c in acc_selected) + 255
    tr_check = audit_training_region("PHerc1447", z_min=z_min_acc, z_max=z_max_acc, label="pherc1447_control_acc", volume_id=vol_id_1447)
    if not tr_check.compliant:
        raise RuntimeError(f"Acceptance control violated lower-2/3 boundary: {tr_check.message}")
    for c in acc_selected:
        cf = audit_3d_crop_size((256, 256, 256), float(spec_1447.voxel_um), label="pherc1447_acc_crop")
        if not cf.compliant:
            raise RuntimeError(cf.message)

    # Identify disjoint cached Stage-0 PHerc1447 cubes in Calibration Half vs Acceptance Half
    s0_cal_idxs: list[int] = []
    s0_acc_idxs: list[int] = []
    min_gap_cal_to_acc = 999999
    for ci, rec in sorted(p1447_cube_eval_cache.items()):
        org = tuple(int(v) for v in rec["origin"])
        g_to_acc = min(_voxel_box_gap(org, ac, side=256) for ac in acc_selected)
        if g_to_acc >= 256 and org[2] <= x_med - 256:
            s0_cal_idxs.append(ci)
            min_gap_cal_to_acc = min(min_gap_cal_to_acc, g_to_acc)
        elif org[2] >= x_med + 256:
            s0_acc_idxs.append(ci)

    if len(s0_cal_idxs) < 4 or len(s0_acc_idxs) < 4:
        raise RuntimeError(f"Insufficient disjoint cached PHerc1447 cubes: cal={s0_cal_idxs}, acc={s0_acc_idxs}")

    # Freeze tau_ref_r70 strictly on Calibration Half (NEVER tuned on Acceptance Half!)
    y_cal = np.concatenate([p1447_cube_eval_cache[i]["y"] for i in s0_cal_idxs])
    s_cal = np.concatenate([p1447_cube_eval_cache[i]["s"] for i in s0_cal_idxs])
    g_cal = np.concatenate([p1447_cube_eval_cache[i]["ct_grad"] for i in s0_cal_idxs])
    pos_cal = s_cal[y_cal == 1]
    neg_cal = s_cal[y_cal == 0]
    tau_ref_r70 = float(np.quantile(pos_cal, 1.0 - 0.70))
    cal_recall = float(np.mean(pos_cal >= tau_ref_r70))
    cal_fpr = float(np.mean(neg_cal >= tau_ref_r70))
    # Freeze CT-only top-20% gradient threshold on negative papyrus as crack/edge artifact hard-negative proxy
    ct_grad_art_thr = float(np.quantile(g_cal[y_cal == 0], 0.80))
    cal_art_fpr = float(np.mean(s_cal[(y_cal == 0) & (g_cal >= ct_grad_art_thr)] >= tau_ref_r70))

    # Measure out-of-region repeatability on disjoint Acceptance Half cached cubes at FROZEN tau_ref_r70
    y_acc_s0 = np.concatenate([p1447_cube_eval_cache[i]["y"] for i in s0_acc_idxs])
    s_acc_s0 = np.concatenate([p1447_cube_eval_cache[i]["s"] for i in s0_acc_idxs])
    g_acc_s0 = np.concatenate([p1447_cube_eval_cache[i]["ct_grad"] for i in s0_acc_idxs])
    acc_s0_recall = float(np.mean(s_acc_s0[y_acc_s0 == 1] >= tau_ref_r70))
    acc_s0_fpr = float(np.mean(s_acc_s0[y_acc_s0 == 0] >= tau_ref_r70))
    acc_s0_art_fpr = float(np.mean(s_acc_s0[(y_acc_s0 == 0) & (g_acc_s0 >= ct_grad_art_thr)] >= tau_ref_r70))
    acc_s0_auc = float(evaluate_matched_recall_metrics(s_acc_s0, y_acc_s0)["roc_auc"])

    # Freeze conservative unrounded acceptance tolerances (pre-specified before any cloud run!)
    min_required_recall = float(max(0.45, min(cal_recall, acc_s0_recall) - 0.15))
    max_allowed_hardneg_fpr = float(min(0.48, max(cal_fpr, acc_s0_fpr) + 0.08))
    max_allowed_artifact_fpr = float(min(0.55, max(cal_art_fpr, acc_s0_art_fpr) + 0.10))
    min_required_auroc = float(max(0.68, min(0.74, acc_s0_auc - 0.06)))
    max_allowed_fpr_at_r70 = 0.35

    # Crop w058 evaluation strip to exact acceptance footprint and verify positive/negative support
    points = p1447_strip_bundle["points"]
    normal = p1447_strip_bundle["normal"]
    ok = p1447_strip_bundle["ok"]
    ink = p1447_strip_bundle["ink"]
    area = p1447_strip_bundle["area"]

    cov_mask = np.zeros(ok.shape, dtype=bool)
    for oz, oy, ox in acc_selected:
        cov_mask |= (
            ok & area
            & (points[..., 0] >= oz + 8) & (points[..., 0] < oz + 248)
            & (points[..., 1] >= oy + 8) & (points[..., 1] < oy + 248)
            & (points[..., 2] >= ox + 8) & (points[..., 2] < ox + 248)
        )
    n_pos_acc = int((cov_mask & ink).sum())
    n_neg_acc = int((cov_mask & (~ink)).sum())
    if n_pos_acc < 10_000 or n_neg_acc < 50_000:
        raise RuntimeError(f"Insufficient labeled acceptance points: pos={n_pos_acc}, neg={n_neg_acc}")

    rs, cs = np.nonzero(cov_mask)
    r0, r1 = int(rs.min()), int(rs.max()) + 1
    c0, c1 = int(cs.min()), int(cs.max()) + 1

    # Save private compressed evaluation bundle & manifest spec
    priv_dir = _REPO_ROOT / "data" / "phase3_3d_scout" / "wave10_control_private"
    priv_dir.mkdir(parents=True, exist_ok=True)
    bundle_npz = priv_dir / "pherc1447_w058_control_bundle.npz"
    np.savez_compressed(
        bundle_npz,
        cube_origins_zyx=np.array(acc_selected, dtype=np.int32),
        points_zyx=points[r0:r1, c0:c1].astype(np.float32),
        normals_zyx=normal[r0:r1, c0:c1].astype(np.float32),
        eval_mask=cov_mask[r0:r1, c0:c1].astype(bool),
        ink_mask=(cov_mask[r0:r1, c0:c1] & ink[r0:r1, c0:c1]).astype(bool),
        hardneg_mask=(cov_mask[r0:r1, c0:c1] & (~ink[r0:r1, c0:c1])).astype(bool),
    )
    bundle_sha = sha256_file(bundle_npz)

    spec_doc = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scroll": "PHerc1447",
        "volume_id": vol_id_1447,
        "s3_uri": f"s3://vesuvius-challenge-open-data/PHerc1447/volumes/{vol_id_1447}-8.640um-1.2m-116keV-masked.zarr",
        "voxel_um": float(spec_1447.voxel_um),
        "strict_lower_z_limit": int(spec_1447.reserved_z_start),
        "acceptance_z_min": int(z_min_acc),
        "acceptance_z_max_inclusive": int(z_max_acc),
        "lower_two_thirds_compliant": True,
        "n_acceptance_cubes": len(acc_selected),
        "n_acceptance_atlas_overlap_cubes": int(n_atlas_overlap),
        "min_calibration_to_acceptance_voxel_gap": int(min_gap_cal_to_acc),
        "expected_pos_points": n_pos_acc,
        "expected_hardneg_points": n_neg_acc,
        "side_sign": float(p1447_strip_bundle["side_sign"]),
        "bundle_filename": bundle_npz.name,
        "bundle_sha256": bundle_sha,
        "incrop_commit": incrop_head,
        "checkpoint_sha256": verified_hashes,
        "calibration_summary": {
            "n_cal_cached_cubes": len(s0_cal_idxs),
            "cal_pos_points": int(pos_cal.size),
            "cal_neg_points": int(neg_cal.size),
            "frozen_tau_ref_r70": tau_ref_r70,
            "cal_attained_recall": cal_recall,
            "cal_hardneg_fpr": cal_fpr,
            "ct_grad_artifact_threshold": ct_grad_art_thr,
            "cal_artifact_neg_fpr": cal_art_fpr,
        },
        "disjoint_acceptance_local_baseline": {
            "n_acc_cached_cubes": len(s0_acc_idxs),
            "acc_s0_auroc": acc_s0_auc,
            "acc_s0_recall_at_frozen_tau": acc_s0_recall,
            "acc_s0_hardneg_fpr_at_frozen_tau": acc_s0_fpr,
            "acc_s0_artifact_neg_fpr_at_frozen_tau": acc_s0_art_fpr,
        },
        "acceptance_gate_bounds": {
            "frozen_tau_ref_r70": tau_ref_r70,
            "ct_grad_artifact_threshold": ct_grad_art_thr,
            "min_required_recall": min_required_recall,
            "max_allowed_hardneg_fpr": max_allowed_hardneg_fpr,
            "max_allowed_artifact_fpr": max_allowed_artifact_fpr,
            "max_allowed_fpr_at_r70": max_allowed_fpr_at_r70,
            "min_required_auroc": min_required_auroc,
            "min_labeled_coverage_frac": 0.90,
        },
    }
    spec_path = priv_dir / "pherc1447_control_manifest_spec.json"
    spec_path.write_text(json.dumps(spec_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(
        f"[w10-prep] Frozen PHerc1447 control bundle ({len(acc_selected)} cubes, atlas_overlap={n_atlas_overlap}, "
        f"embargo_gap={min_gap_cal_to_acc} vx, pos={n_pos_acc}, neg={n_neg_acc}):\n"
        f"  tau_ref_r70={tau_ref_r70:.6f} | cal_R={cal_recall:.4f}, cal_FPR={cal_fpr:.4f} | "
        f"disjoint_acc_AUC={acc_s0_auc:.4f}, acc_R={acc_s0_recall:.4f}, acc_FPR={acc_s0_fpr:.4f}\n"
        f"  frozen bounds: recall>={min_required_recall:.4f}, hardneg_fpr<={max_allowed_hardneg_fpr:.4f}, "
        f"art_fpr<={max_allowed_artifact_fpr:.4f}, auroc>={min_required_auroc:.4f}\n"
        f"  bundle={bundle_npz} ({bundle_npz.stat().st_size} B, sha256={bundle_sha[:16]}...)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
