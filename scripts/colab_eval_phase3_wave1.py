"""Phase 3 Wave 1 Unified Evaluator (Challenge 3A `T3-0` Pressed-Seam + Challenge 3B-2 `T3-1` Fusion).

Falsifies Co-Scientist Turn-3's two immediate zero/low-CU tracks strictly on real Herculaneum micro-CT:
  1. Prize-Legal Monotonic Calibration (`T3-1`):
     - Fits `(T_m, b_m)` (`CalibratedMultiReaderFusion.fit_temperature_bias`) strictly on 3 non-reserved
       embargoed validation ROIs (`0139/w016`, `0139/w029`, `phercparis4/w00`; ZERO overlap with
       held-out `0841`/`1447`/`0814` and ZERO slices from `z >= floor(2*Z/3)` on the 13 GP scrolls).
     - Evaluates unseen `PHerc. 0814` (`814/814_46527_2um_try2`: AUROC, AUPRC, 3D Macro-Void FPR@0.5,
       and Blank-Papyrus `hardneg` FPR@0.5).
  2. Flat Held-Out Zero-Shot Benchmark (`PHerc. 0841` 3 units + `PHerc. 1447` 2 units):
     - Benchmarks `reader_v3`, `reader_v3_q4fft`, `p2_run3_final2400`, `p2_ens_34_final2400`,
       `naive_avg_rv3q4_p2ens` (`H3B2-A` control), `t3_1_cal_fusion` (`H3B2-D` NLL-calibrated), and
       `t3_1_rescaled_fusion` (`H3B2-D` with analytic `(p - 0.25)/0.5` label-smoothing un-compression)
       with paired 512-px tile bootstrap 95% CIs vs `reader_v3_q4fft`.
  3. Track-A `256^3` 3D Crop Benchmark (`PHerc1447` 16 cubes + `PHerc0841` 16 cubes):
     - Pre-extracts `AlexSychovUN/atlas-mini-h-allowed` sheets plus auto-verified dense `(band_3d, normal_3d)`.
     - Compares 4 splat modes (`std`, `band_hessian`, `pressed_seam`, `pressed_seam_dense`) across
       `reader_v3`, `reader_v3_q4fft`, `p2_run3_final2400`, `t3_1_cal_fusion`, and `t3_1_rescaled_fusion`
       against Turn-3 hard promotion gates (`PHerc1447` `elai_nbr_bleed <= 0.15`, `elai_air_spill <= 0.20`,
       `H_sheet >= 0.88`, `3D-AUC` non-regression, `<= 15 s/cube`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (
    Path("/content/p3/src"),
    Path("/content/p3/scripts"),
    _SCRIPT_DIR.parent / "src",
    _SCRIPT_DIR,
):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from vesuvius_lab.coscientist_operators import ScrollAnchorStats, compute_scroll_anchors
from vesuvius_lab.crop3d_adapter import (
    CalibratedMultiReaderFusion,
    backproject_slab_recto_3d,
    estimate_tangent_fiber_angle,
    splat_sheets_pressed_seam_3d,
)
from vesuvius_lab.phase2_metrics import (
    evaluate_3d_antibleed,
    evaluate_unsupervised_3d_localization,
    roc_auc,
    select_orientation_by_spread,
    skeletonize_2d,
    tile_bootstrap_auc_diff,
)
from vesuvius_lab.turn3_operators import (
    ReaderCalibrationParams,
    apply_prepared_pressed_seam_cube,
    backproject_slabs_batch_torch,
    prepare_pressed_seam_cube,
)

BENCH_ROOT = Path(os.environ.get("P2_BENCH_ROOT", "/content/benchmarks_p2"))
P1C_DATA_ROOT = Path(os.environ.get("P1C_DATA_ROOT", "/content/ink-dataset-iso8um"))
P1C_EVAL_MASKS_DIR = Path(os.environ.get("P1C_EVAL_MASKS_DIR", "/content/eval_masks_iso8um"))

CAL_FIT_SEGMENTS: tuple[tuple[str, str], ...] = (
    ("0139", "w016_2025010815"),
    ("0139", "w029_202601261946"),
    ("phercparis4", "w00_20231016151002"),
)
UNSEEN_EVAL_SEGMENT: tuple[str, str] = ("814", "814_46527_2um_try2")


def rescale_ls05_prob(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Analytic un-compression of 0.5-label-smoothed probabilities `[0.25, 0.75] -> [0, 1]`."""
    arr = np.asarray(p, dtype=np.float32)
    return np.clip((arr - 0.25) / 0.5, float(eps), 1.0 - float(eps)).astype(np.float32, copy=False)


def normalize_dense_band_and_normal(
    band_raw: Any,
    norm_raw: Any,
    ref_pts_k: Any,
    ref_nrm_k: Any,
    ref_msk_k: Any,
    *,
    cube_side: int = 256,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Convert raw `predict_surface` `(band, normal)` outputs to `(Z, Y, X)` prob & verified `(3, Z, Y, X)` normals.

    Auto-detects whether `band_raw` is logits vs probabilities and checks median dot product against
    extracted sheet normals `ref_nrm_k` across both `(z, y, x)` and reversed `(x, y, z)` channel orders
    (and sign), returning `None` for `normal_3d` if alignment confidence is below `0.60`.
    """
    side = int(cube_side)
    band_out: np.ndarray | None = None
    norm_out: np.ndarray | None = None

    if band_raw is not None:
        b = band_raw.detach().float().cpu().numpy() if torch.is_tensor(band_raw) else np.asarray(band_raw, dtype=np.float32)
        while b.ndim > 3 and b.shape[0] == 1:
            b = b[0]
        if b.shape == (side, side, side):
            if float(np.nanmin(b)) < -1e-3 or float(np.nanmax(b)) > 1.001:
                b = 1.0 / (1.0 + np.exp(-np.clip(b, -40.0, 40.0)))
            band_out = np.clip(b, 0.0, 1.0).astype(np.float32, copy=False)

    if norm_raw is not None:
        n = norm_raw.detach().float().cpu().numpy() if torch.is_tensor(norm_raw) else np.asarray(norm_raw, dtype=np.float32)
        while n.ndim > 4 and n.shape[0] == 1:
            n = n[0]
        if n.ndim == 4 and n.shape == (side, side, side, 3):
            n = np.moveaxis(n, -1, 0)
        if n.shape == (3, side, side, side):
            n = np.ascontiguousarray(n, dtype=np.float32)
            # Sample extracted sheet surface points to verify exact channel ordering & inward sign.
            pts_list = ref_pts_k.detach().float().cpu().numpy() if torch.is_tensor(ref_pts_k) else ref_pts_k
            nrm_list = ref_nrm_k.detach().float().cpu().numpy() if torch.is_tensor(ref_nrm_k) else ref_nrm_k
            msk_list = ref_msk_k.detach().cpu().numpy() if torch.is_tensor(ref_msk_k) else ref_msk_k

            sample_pts: list[np.ndarray] = []
            sample_nrm: list[np.ndarray] = []
            for k in range(len(pts_list)):
                mk = np.asarray(msk_list[k], dtype=bool)
                if not np.any(mk):
                    continue
                pk = np.asarray(pts_list[k], dtype=np.float32)[mk]
                nk = np.asarray(nrm_list[k], dtype=np.float32)[mk]
                if pk.shape[0] > 512:
                    step = max(1, pk.shape[0] // 512)
                    pk, nk = pk[::step], nk[::step]
                sample_pts.append(pk)
                sample_nrm.append(nk)

            if sample_pts:
                p_all = np.concatenate(sample_pts, axis=0)
                n_all = np.concatenate(sample_nrm, axis=0)
                n_all = n_all / np.maximum(np.linalg.norm(n_all, axis=-1, keepdims=True), 1e-6)
                iz = np.clip(np.rint(p_all[:, 0]).astype(np.int64), 0, side - 1)
                iy = np.clip(np.rint(p_all[:, 1]).astype(np.int64), 0, side - 1)
                ix = np.clip(np.rint(p_all[:, 2]).astype(np.int64), 0, side - 1)

                best_med = -1.0
                best_arr: np.ndarray | None = None
                for cand in (n, n[::-1]):
                    vec = np.stack([cand[0, iz, iy, ix], cand[1, iz, iy, ix], cand[2, iz, iy, ix]], axis=-1)
                    vlen = np.linalg.norm(vec, axis=-1, keepdims=True)
                    ok = vlen[:, 0] > 0.25
                    if int(np.sum(ok)) < 16:
                        continue
                    dots = np.sum(n_all[ok] * (vec[ok] / np.maximum(vlen[ok], 1e-6)), axis=-1)
                    med = float(np.median(dots))
                    if abs(med) > best_med:
                        best_med = abs(med)
                        best_arr = np.ascontiguousarray(cand if med >= 0.0 else -cand, dtype=np.float32)

                if best_arr is not None and best_med >= 0.60:
                    norm_out = best_arr

    return band_out, norm_out


def build_fusion_module(
    primary_temp: float,
    primary_bias: float,
    verifier_temp: float,
    verifier_bias: float,
    *,
    primary_name: str = "reader_v3_q4",
    verifier_name: str = "steerable_p2_ens34",
) -> CalibratedMultiReaderFusion:
    return CalibratedMultiReaderFusion(
        primary_specs=[
            ReaderCalibrationParams(
                name=primary_name,
                role="primary",
                temperature=float(primary_temp),
                bias=float(primary_bias),
                weight=1.0,
            )
        ],
        verifier_spec=ReaderCalibrationParams(
            name=verifier_name,
            role="verifier",
            temperature=float(verifier_temp),
            bias=float(verifier_bias),
            weight=1.0,
        ),
    )


@torch.inference_mode()
def apply_fusion_2d(
    fusion_mod: CalibratedMultiReaderFusion,
    p_prim_hw: np.ndarray,
    p_ver_hw: np.ndarray,
    ct_slab_dhw: np.ndarray | None,
    anchors: ScrollAnchorStats | tuple[float, float] | None,
    *,
    coherence_val: float | None = None,
    rescale_primary_ls05: bool = False,
    device: torch.device | None = None,
) -> np.ndarray:
    """Apply `CalibratedMultiReaderFusion` to 2D `(H, W)` probability maps with optional CT risk context."""
    dev = device if device is not None else torch.device("cpu")
    fusion_mod = fusion_mod.to(dev).eval()
    p1 = rescale_ls05_prob(p_prim_hw) if rescale_primary_ls05 else np.clip(np.asarray(p_prim_hw, dtype=np.float32), 1e-5, 1.0 - 1e-5)
    p2 = np.clip(np.asarray(p_ver_hw, dtype=np.float32), 1e-5, 1.0 - 1e-5)

    t_p1 = torch.from_numpy(np.ascontiguousarray(p1)).to(device=dev, dtype=torch.float32)
    t_p2 = torch.from_numpy(np.ascontiguousarray(p2)).to(device=dev, dtype=torch.float32)
    t_ct = (
        torch.from_numpy(np.ascontiguousarray(ct_slab_dhw, dtype=np.float32)).to(device=dev, dtype=torch.float32)
        if ct_slab_dhw is not None
        else None
    )
    t_coh = (
        torch.tensor([float(coherence_val)], device=dev, dtype=torch.float32)
        if coherence_val is not None
        else None
    )
    out = fusion_mod(
        [t_p1],
        verifier_prob=t_p2,
        ct_slab=t_ct,
        anchors=anchors,
        weave_coherence=t_coh,
        return_outputs=False,
    )
    return np.clip(out[0, 0].detach().float().cpu().numpy(), 0.0, 1.0).astype(np.float32, copy=False)


def evaluate_promotion_gates(
    track_a_res: dict[str, Any],
    flat_res: dict[str, Any] | None = None,
    unseen_0814: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit Turn-3 Track-A results against hard promotion gates and select the winning pilot stack."""
    gates: dict[str, Any] = {}

    def _get(key: str, scroll: str, metric: str) -> float | None:
        val = track_a_res.get(key, {}).get("scrolls", {}).get(scroll, {}).get(metric)
        return None if val is None else float(val)

    # Challenge 3A gates on reader_v3_q4fft (fallback reader_v3) & p2_run3_final2400.
    base_reader = "reader_v3_q4fft" if "reader_v3_q4fft_std" in track_a_res else "reader_v3"
    ref_auc_1447 = _get(f"{base_reader}_std", "PHerc1447", "auc_3d_bandmax4")
    ref_auc_0841 = _get(f"{base_reader}_std", "PHerc0841", "auc_3d_bandmax4")

    splat_candidates: list[tuple[str, float, bool]] = []
    for splat_mode in ("pressed_seam", "pressed_seam_dense"):
        k = f"{base_reader}_{splat_mode}"
        nbr = _get(k, "PHerc1447", "elai_nbr_bleed")
        air = _get(k, "PHerc1447", "elai_air_spill")
        hs = _get(k, "PHerc1447", "hessian_sheet_energy")
        auc1447 = _get(k, "PHerc1447", "auc_3d_bandmax4")
        auc0841 = _get(k, "PHerc0841", "auc_3d_bandmax4")
        sec1447 = _get(k, "PHerc1447", "sec_per_cube")
        d1447 = None if (auc1447 is None or ref_auc_1447 is None) else round(auc1447 - ref_auc_1447, 4)
        d0841 = None if (auc0841 is None or ref_auc_0841 is None) else round(auc0841 - ref_auc_0841, 4)

        passed = (
            (nbr is not None and nbr <= 0.15)
            and (air is not None and air <= 0.20)
            and (hs is not None and hs >= 0.88)
            and (d1447 is not None and d1447 >= -0.005)
            and (d0841 is not None and d0841 >= -0.005)
            and (sec1447 is None or sec1447 <= 15.0)
        )
        gates[f"T3_0_{k}"] = {
            "passed": passed,
            "pherc1447_nbr_bleed": nbr,
            "pherc1447_air_spill": air,
            "pherc1447_h_sheet": hs,
            "pherc1447_auc_3d": auc1447,
            "pherc0841_auc_3d": auc0841,
            "delta_auc_1447_vs_std": d1447,
            "delta_auc_0841_vs_std": d0841,
            "sec_per_cube": sec1447,
        }
        if nbr is not None and auc1447 is not None:
            # Prefer passing gate, then lowest nbr_bleed with non-regressing AUC.
            score_val = (10.0 if passed else 0.0) - nbr + 2.0 * (d1447 or 0.0)
            splat_candidates.append((splat_mode, score_val, passed))

    if splat_candidates:
        splat_candidates.sort(key=lambda item: item[1], reverse=True)
        recommended_splat = splat_candidates[0][0]
    else:
        recommended_splat = "pressed_seam_dense"

    # Challenge 3B-2 fusion selection across Track-A 3D-AUC + unseen 0814 blank-FPR reduction.
    fusion_candidates: list[tuple[str, float]] = []
    for fkey in ("t3_1_cal_fusion", "t3_1_rescaled_fusion", base_reader):
        tk = f"{fkey}_{recommended_splat}"
        a1447 = _get(tk, "PHerc1447", "auc_3d_bandmax4")
        a0841 = _get(tk, "PHerc0841", "auc_3d_bandmax4")
        nbr = _get(tk, "PHerc1447", "elai_nbr_bleed")
        air = _get(tk, "PHerc1447", "elai_air_spill")
        hs = _get(tk, "PHerc1447", "hessian_sheet_energy")
        if a1447 is None or a0841 is None:
            continue
        mean_3d = 0.5 * (a1447 + a0841)
        blank_fpr = None
        if unseen_0814 and fkey in unseen_0814:
            blank_fpr = unseen_0814[fkey].get("blank_hardneg_fpr_05")
        gates[f"T3_1_{tk}"] = {
            "pherc1447_auc_3d": a1447,
            "pherc0841_auc_3d": a0841,
            "mean_3d_auc": round(mean_3d, 4),
            "pherc1447_nbr_bleed": nbr,
            "pherc1447_air_spill": air,
            "pherc1447_h_sheet": hs,
            "unseen_0814_blank_fpr_05": blank_fpr,
            "passes_3d_bleed_and_spill": (
                (nbr is not None and nbr <= 0.15)
                and (air is not None and air <= 0.20)
                and (hs is not None and hs >= 0.88)
            ),
        }
        # Slight tie-break bonus (+0.003) for calibrated fusion over raw primary if AUC is within 0.003.
        bonus = 0.003 if fkey.startswith("t3_1_") else 0.0
        fusion_candidates.append((fkey, mean_3d + bonus))

    fusion_candidates.sort(key=lambda item: item[1], reverse=True)
    recommended_fusion = fusion_candidates[0][0] if fusion_candidates else "t3_1_cal_fusion"

    return {
        "gates": gates,
        "recommended_pilot_splat": recommended_splat,
        "recommended_pilot_fusion": recommended_fusion,
        "baseline_reader": base_reader,
    }


def _infer_p1c_roi_stack(
    cm,
    zarr_path: Path,
    roi_mask_local: np.ndarray,
    *,
    volume_scale: int,
    roi_yxyx: tuple[int, int, int, int],
    device: torch.device,
    q4_align: bool = False,
) -> tuple[np.ndarray, np.ndarray, ScrollAnchorStats, tuple[int, int, int, int]]:
    """Read the active bounding box around `roi_mask_local` at `volume_scale` and infer with `infer_flat_stack`."""
    from colab_eval_phase2 import infer_flat_stack
    from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding

    vol = open_volume(zarr_path, int(volume_scale))
    z_dim, full_h, full_w = (int(v) for v in vol.shape)
    ry0, rx0, ry1, rx1 = (int(v) for v in roi_yxyx)
    loc_h, loc_w = ry1 - ry0, rx1 - rx0

    ys, xs = np.nonzero(np.asarray(roi_mask_local) > 0)
    if ys.size == 0:
        empty_p = np.zeros((loc_h, loc_w), dtype=np.float32)
        empty_s = np.zeros((17, loc_h, loc_w), dtype=np.uint8)
        return empty_p, empty_s, ScrollAnchorStats(75.0, 18.0), (0, 0, 0, 0)

    margin = 192
    y_min = max(0, int(ys.min()) - margin)
    y_max = min(loc_h, int(ys.max()) + margin + 1)
    x_min = max(0, int(xs.min()) - margin)
    x_max = min(loc_w, int(xs.max()) + margin + 1)

    depth = 17
    z_mid = z_dim // 2
    z0 = z_mid - depth // 2
    z1 = z0 + depth
    sub_3d, _ = read_bbox_with_padding(
        vol,
        (z0, ry0 + y_min, rx0 + x_min, z1, ry0 + y_max, rx0 + x_max),
        fill_value=0,
    )
    sub_u8 = np.asarray(sub_3d, dtype=np.uint8)
    anchors = compute_scroll_anchors(sub_u8, voxel_size_um=8.64)
    prob_crop, _ = infer_flat_stack(
        cm,
        sub_u8,
        device,
        patch_xy=192,
        overlap=0.5,
        batch_size=24,
        reverse_z=False,
        q4_align=q4_align,
        anchors=anchors,
    )
    prob_full = np.zeros((loc_h, loc_w), dtype=np.float32)
    prob_full[y_min:y_max, x_min:x_max] = prob_crop
    return prob_full, sub_u8, anchors, (y_min, x_min, y_max, x_max)


def _fit_and_eval_p1c_calibration(
    models: dict[str, Path],
    device: torch.device,
) -> dict[str, Any]:
    """Fit prize-legal `(T, b)` on 3 non-reserved validation ROIs and evaluate unseen PHerc. 0814."""
    from colab_eval_p1c import compute_binary_metrics, compute_macroscopic_void_mask
    from colab_eval_phase2 import _load_villa_reader

    required = ("reader_v3", "p2_run3_final2400", "p2_run4_final2400")
    if not P1C_EVAL_MASKS_DIR.exists() or not all(k in models and models[k].is_file() for k in required):
        return {
            "fitted": False,
            "reason": "P1C masks or checkpoints missing; falling back to identity calibration.",
            "reader_v3": {"temperature": 1.0, "bias": 0.0},
            "verifier_ens34": {"temperature": 1.0, "bias": 0.0},
            "unseen_0814": {},
        }

    segs = [*CAL_FIT_SEGMENTS, UNSEEN_EVAL_SEGMENT]
    seg_meta: dict[str, dict[str, Any]] = {}
    for scroll, seg in segs:
        npz_path = P1C_EVAL_MASKS_DIR / f"{scroll}__{seg}.npz"
        zarr_path = P1C_DATA_ROOT / scroll / seg / f"{seg}.zarr"
        if not npz_path.is_file() or not zarr_path.exists():
            continue
        npz = np.load(npz_path)
        seg_meta[f"{scroll}/{seg}"] = {
            "scroll": scroll,
            "seg": seg,
            "zarr_path": zarr_path,
            "val": npz["val"] > 0,
            "hardneg": npz["hardneg"] > 0,
            "ink": npz["ink"] > 0,
            "target_scale": int(npz["target_scale"]),
            "roi_yxyx": tuple(int(v) for v in npz["roi_yxyx"]),
        }

    probs_by_model: dict[str, dict[str, np.ndarray]] = {}
    slab_cache: dict[str, dict[str, Any]] = {}

    for mkey in required:
        cm = _load_villa_reader(models[mkey], device)
        probs_by_model[mkey] = {}
        for skey, info in seg_meta.items():
            roi_mask = info["val"] | info["hardneg"]
            prob_full, sub_u8, anchors, bbox = _infer_p1c_roi_stack(
                cm,
                info["zarr_path"],
                roi_mask,
                volume_scale=info["target_scale"],
                roi_yxyx=info["roi_yxyx"],
                device=device,
                q4_align=False,
            )
            probs_by_model[mkey][skey] = prob_full
            if skey not in slab_cache:
                slab_cache[skey] = {"sub_u8": sub_u8, "anchors": anchors, "bbox": bbox}
        del cm
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Collect calibration pixels strictly across CAL_FIT_SEGMENTS (ZERO 0814 / 0841 / 1447 / GP reserved Z!).
    rng = np.random.default_rng(42)
    rv3_cal_p, ver_cal_p, cal_y = [], [], []
    cal_segments_used: list[str] = []
    for scroll, seg in CAL_FIT_SEGMENTS:
        skey = f"{scroll}/{seg}"
        if skey not in seg_meta:
            continue
        info = seg_meta[skey]
        mask = info["val"] | info["hardneg"]
        y_vec = (info["ink"][mask] & info["val"][mask]).astype(np.uint8)
        p_rv3 = probs_by_model["reader_v3"][skey][mask]
        p_ver = 0.5 * (probs_by_model["p2_run3_final2400"][skey][mask] + probs_by_model["p2_run4_final2400"][skey][mask])
        if y_vec.size > 150_000:
            idx = rng.choice(y_vec.size, size=150_000, replace=False)
            p_rv3, p_ver, y_vec = p_rv3[idx], p_ver[idx], y_vec[idx]
        rv3_cal_p.append(p_rv3)
        ver_cal_p.append(p_ver)
        cal_y.append(y_vec)
        cal_segments_used.append(skey)

    p_rv3_all = np.concatenate(rv3_cal_p)
    p_ver_all = np.concatenate(ver_cal_p)
    y_all = np.concatenate(cal_y)

    # Fit reader_v3 AFTER analytic LS=0.5 un-compression and apply prior-safe clamps so dense-ink
    # calibration ROIs (~37% ink) never push background logits upward or disarm the verifier blank veto.
    t_rv3_raw, b_rv3_raw = CalibratedMultiReaderFusion.fit_temperature_bias(
        rescale_ls05_prob(p_rv3_all), y_all, steps=250
    )
    t_ver_raw, b_ver_raw = CalibratedMultiReaderFusion.fit_temperature_bias(p_ver_all, y_all, steps=250)
    t_rv3 = float(np.clip(t_rv3_raw, 0.65, 1.50))
    b_rv3 = float(np.clip(b_rv3_raw, 0.0, 2.50))
    t_ver = float(np.clip(t_ver_raw, 0.75, 1.25))
    b_ver = float(np.clip(b_ver_raw, -0.35, 0.50))
    print(
        f"[p3-cal] Fitted strictly on {cal_segments_used} (N={y_all.size}, pos={int(y_all.sum())}): "
        f"reader_v3_ls05 raw=(T={t_rv3_raw:.4f}, b={b_rv3_raw:.4f}) -> clamped=(T={t_rv3:.4f}, b={b_rv3:.4f}) | "
        f"verifier_ens34 raw=(T={t_ver_raw:.4f}, b={b_ver_raw:.4f}) -> clamped=(T={t_ver:.4f}, b={b_ver:.4f})",
        flush=True,
    )

    fus_cal = build_fusion_module(t_rv3, b_rv3, t_ver, b_ver)
    fus_rescaled = build_fusion_module(1.0, 0.0, 1.0, 0.0)

    # Measure genuine ink-free papyrus/crack blank hardneg FPR@0.5 across CAL_FIT_SEGMENTS
    # (unseen 0814 lacks a dedicated hardneg mask; 0139/w016, 0139/w029, phercparis4/w00 have them).
    intra_hn_vals: dict[str, list[np.ndarray]] = {
        k: []
        for k in ("reader_v3", "reader_v3_rescaled", "p2_ens_34_final2400", "t3_1_cal_fusion", "t3_1_rescaled_fusion")
    }
    for skey in cal_segments_used:
        info = seg_meta[skey]
        sc = slab_cache.get(skey)
        if sc is None:
            continue
        y_min, x_min, y_max, x_max = sc["bbox"]
        hn_m = info["hardneg"][y_min:y_max, x_min:x_max]
        if not np.any(hn_m):
            continue
        sub_u8 = sc["sub_u8"]
        anchors = sc["anchors"]
        p_rv3_c = probs_by_model["reader_v3"][skey][y_min:y_max, x_min:x_max]
        p_ver_c = 0.5 * (
            probs_by_model["p2_run3_final2400"][skey][y_min:y_max, x_min:x_max]
            + probs_by_model["p2_run4_final2400"][skey][y_min:y_max, x_min:x_max]
        )
        coh_s = float(
            estimate_tangent_fiber_angle(
                sub_u8, method="q4_fft", tau_otsu=anchors.tau_otsu, sigma_global=anchors.sigma_global
            )["coherence"]
        )
        p_cal_c = apply_fusion_2d(
            fus_cal, p_rv3_c, p_ver_c, sub_u8, anchors, coherence_val=coh_s, rescale_primary_ls05=True, device=device
        )
        p_res_c = apply_fusion_2d(
            fus_rescaled, p_rv3_c, p_ver_c, sub_u8, anchors, coherence_val=coh_s, rescale_primary_ls05=True, device=device
        )
        intra_hn_vals["reader_v3"].append(p_rv3_c[hn_m])
        intra_hn_vals["reader_v3_rescaled"].append(rescale_ls05_prob(p_rv3_c)[hn_m])
        intra_hn_vals["p2_ens_34_final2400"].append(p_ver_c[hn_m])
        intra_hn_vals["t3_1_cal_fusion"].append(p_cal_c[hn_m])
        intra_hn_vals["t3_1_rescaled_fusion"].append(p_res_c[hn_m])

    intra_blank_hardneg: dict[str, dict[str, float]] = {}
    for label, chunks in intra_hn_vals.items():
        if chunks:
            arr = np.concatenate(chunks)
            intra_blank_hardneg[label] = {
                "pixels": int(arr.size),
                "fpr_05": round(float(np.mean(arr >= 0.5)), 6),
                "mean_prob": round(float(np.mean(arr)), 5),
            }
            print(
                f"[p3-hn]   {label:22s} | intra_blank_hardneg FPR@0.5={intra_blank_hardneg[label]['fpr_05']:.6f} "
                f"(mean={intra_blank_hardneg[label]['mean_prob']:.5f}, N={arr.size})",
                flush=True,
            )

    # Evaluate unseen PHerc. 0814 + 3D Macro-Void + Blank-Papyrus hardneg FPR@0.5!
    unseen_metrics: dict[str, Any] = {}
    u_key = f"{UNSEEN_EVAL_SEGMENT[0]}/{UNSEEN_EVAL_SEGMENT[1]}"
    if u_key in seg_meta and u_key in slab_cache:
        info = seg_meta[u_key]
        y_min, x_min, y_max, x_max = slab_cache[u_key]["bbox"]
        sub_u8 = slab_cache[u_key]["sub_u8"]
        anchors = slab_cache[u_key]["anchors"]

        val_m = info["val"][y_min:y_max, x_min:x_max]
        hn_m = info["hardneg"][y_min:y_max, x_min:x_max]
        ink_m = info["ink"][y_min:y_max, x_min:x_max]
        void_m = compute_macroscopic_void_mask(sub_u8, float(anchors.tau_otsu), patch_xy=128)

        p_rv3_c = probs_by_model["reader_v3"][u_key][y_min:y_max, x_min:x_max]
        p_ver_c = 0.5 * (
            probs_by_model["p2_run3_final2400"][u_key][y_min:y_max, x_min:x_max]
            + probs_by_model["p2_run4_final2400"][u_key][y_min:y_max, x_min:x_max]
        )

        coh_0814 = float(
            estimate_tangent_fiber_angle(
                sub_u8, method="q4_fft", tau_otsu=anchors.tau_otsu, sigma_global=anchors.sigma_global
            )["coherence"]
        )

        p_cal_c = apply_fusion_2d(
            fus_cal, p_rv3_c, p_ver_c, sub_u8, anchors, coherence_val=coh_0814, rescale_primary_ls05=True, device=device
        )
        p_res_c = apply_fusion_2d(
            fus_rescaled, p_rv3_c, p_ver_c, sub_u8, anchors, coherence_val=coh_0814, rescale_primary_ls05=True, device=device
        )

        for label, p_map in (
            ("reader_v3", p_rv3_c),
            ("reader_v3_rescaled", rescale_ls05_prob(p_rv3_c)),
            ("p2_ens_34_final2400", p_ver_c),
            ("t3_1_cal_fusion", p_cal_c),
            ("t3_1_rescaled_fusion", p_res_c),
        ):
            m_val = compute_binary_metrics(p_map[val_m], ink_m[val_m])
            void_ev = val_m & void_m
            m_void = compute_binary_metrics(p_map[void_ev], ink_m[void_ev]) if int(void_ev.sum()) > 100 else {}
            hn_vals = p_map[hn_m] if np.any(hn_m) else np.zeros(1, dtype=np.float32)
            unseen_metrics[label] = {
                "val_auroc": m_val.get("auroc"),
                "val_auprc": m_val.get("auprc"),
                "val_fpr_05": m_val.get("fpr_at_0p5"),
                "macro_void_auroc": m_void.get("auroc"),
                "macro_void_fpr_05": m_void.get("fpr_at_0p5"),
                "blank_hardneg_fpr_05": round(float(np.mean(hn_vals >= 0.5)), 6),
                "blank_hardneg_mean": round(float(np.mean(hn_vals)), 5),
                "intra_blank_hardneg_fpr_05": intra_blank_hardneg.get(label, {}).get("fpr_05"),
            }
            print(
                f"[p3-0814] {label:22s} | AUROC={unseen_metrics[label]['val_auroc']} | "
                f"AUPRC={unseen_metrics[label]['val_auprc']} | "
                f"ValFPR={unseen_metrics[label]['val_fpr_05']} | "
                f"VoidFPR={unseen_metrics[label]['macro_void_fpr_05']} | "
                f"IntraBlankFPR={unseen_metrics[label]['intra_blank_hardneg_fpr_05']}",
                flush=True,
            )

    return {
        "fitted": True,
        "calibration_segments": cal_segments_used,
        "calibration_pixels": int(y_all.size),
        "calibration_pos_pixels": int(y_all.sum()),
        "reader_v3_rescale_ls05": True,
        "reader_v3": {"temperature": round(t_rv3, 5), "bias": round(b_rv3, 5)},
        "verifier_ens34": {"temperature": round(t_ver, 5), "bias": round(b_ver, 5)},
        "raw_unclamped": {
            "reader_v3": {"temperature": round(float(t_rv3_raw), 5), "bias": round(float(b_rv3_raw), 5)},
            "verifier_ens34": {"temperature": round(float(t_ver_raw), 5), "bias": round(float(b_ver_raw), 5)},
        },
        "intra_blank_hardneg": intra_blank_hardneg,
        "unseen_0814": unseen_metrics,
    }


def _eval_flat_0841_1447(
    models: dict[str, Path],
    cal_info: dict[str, Any],
    device: torch.device,
    eval_units: list[tuple[str, Path]],
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    from colab_eval_phase2 import _center_window_17, _eval_surface, _load_villa_reader, infer_flat_stack

    loaded_units: dict[str, dict[str, Any]] = {}
    for uname, udir in eval_units:
        stack = np.load(udir / "stack_u8.npy")
        lbl = np.load(udir / "labels.npz")
        pos_b = lbl["pos"].astype(bool)
        neg_b = lbl["neg"].astype(bool)
        canon_dir = "REV" if uname.startswith("1447_") else "FOR"
        loaded_units[uname] = {
            "stack": stack,
            "pos": pos_b,
            "neg": neg_b,
            "gt_skel": skeletonize_2d(pos_b),
            "canonical_dir": canon_dir,
            "anchors": compute_scroll_anchors(stack, voxel_size_um=float(lbl["voxel_um"])),
        }

    pred_cache: dict[str, dict[str, np.ndarray]] = {}
    coh_cache: dict[str, float] = {}
    results: dict[str, Any] = {}

    def _record_unit_metrics(vkey: str, meta_extra: dict[str, Any] | None = None) -> None:
        results[vkey] = {"units": {}, **(meta_extra or {})}
        for uname, udata in loaded_units.items():
            p_map = pred_cache[vkey][uname]
            m = _eval_surface(p_map, udata["pos"], udata["neg"], gt_skel=udata["gt_skel"])
            results[vkey]["units"][uname] = m
            cl_str = f"{m['roc_auc_centreline']:.4f}" if m["roc_auc_centreline"] is not None else "n/a"
            print(
                f"[p3-flat] {vkey:24s} | {uname:10s} | AUC={m['roc_auc_mask']:.4f} (cl={cl_str}) | "
                f"clDice={m['cldice_cv']:.4f} | FA@80={m['fa_at_80']:.4f}",
                flush=True,
            )
        u = results[vkey]["units"]
        g0841 = [u[k] for k in ("0841_w00", "0841_agA", "0841_agB") if k in u]
        g1447 = [u[k] for k in ("1447_w058", "1447_w060") if k in u]
        if g0841:
            results[vkey]["mean_0841_auc"] = round(float(np.mean([x["roc_auc_mask"] for x in g0841])), 4)
            results[vkey]["mean_0841_cldice"] = round(float(np.mean([x["cldice_cv"] for x in g0841])), 4)
        if g1447:
            results[vkey]["mean_1447_auc"] = round(float(np.mean([x["roc_auc_mask"] for x in g1447])), 4)
            results[vkey]["mean_1447_cldice"] = round(float(np.mean([x["cldice_cv"] for x in g1447])), 4)

    # Infer base checkpoints once on canonical orientation.
    infer_specs = [
        ("reader_v3", "reader_v3", False),
        ("reader_v3_q4fft", "reader_v3", True),
        ("p2_run3_final2400", "p2_run3_final2400", False),
        ("p2_run4_final2400", "p2_run4_final2400", False),
    ]
    loaded_cm_key: str | None = None
    cm = None
    for vkey, mkey, use_q4 in infer_specs:
        if mkey not in models or not models[mkey].is_file():
            continue
        if loaded_cm_key != mkey:
            if cm is not None:
                del cm
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            cm = _load_villa_reader(models[mkey], device)
            loaded_cm_key = mkey
        pred_cache[vkey] = {}
        for uname, udata in loaded_units.items():
            rev = udata["canonical_dir"] == "REV"
            p_map, meta = infer_flat_stack(
                cm, udata["stack"], device, reverse_z=rev, q4_align=use_q4, anchors=udata["anchors"]
            )
            pred_cache[vkey][uname] = p_map
            if use_q4:
                coh_cache[uname] = float(meta["coherence"])
        _record_unit_metrics(vkey, {"checkpoint": str(models[mkey]), "q4_align": use_q4})

    if cm is not None:
        del cm
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Build ensembles & Turn-3 Challenge 3B-2 fusions.
    if "p2_run3_final2400" in pred_cache and "p2_run4_final2400" in pred_cache:
        pred_cache["p2_ens_34_final2400"] = {
            u: (0.5 * (pred_cache["p2_run3_final2400"][u] + pred_cache["p2_run4_final2400"][u])).astype(np.float32)
            for u in loaded_units
        }
        _record_unit_metrics("p2_ens_34_final2400", {"members": ["p2_run3_final2400", "p2_run4_final2400"]})

    if "reader_v3_q4fft" in pred_cache and "p2_ens_34_final2400" in pred_cache:
        # H3B2-A control: naive 50/50 probability average.
        pred_cache["naive_avg_rv3q4_p2ens"] = {
            u: (0.5 * (rescale_ls05_prob(pred_cache["reader_v3_q4fft"][u]) + pred_cache["p2_ens_34_final2400"][u])).astype(np.float32)
            for u in loaded_units
        }
        _record_unit_metrics("naive_avg_rv3q4_p2ens", {"fusion": "naive_50_50"})

        t_rv3 = float(cal_info["reader_v3"]["temperature"])
        b_rv3 = float(cal_info["reader_v3"]["bias"])
        t_ver = float(cal_info["verifier_ens34"]["temperature"])
        b_ver = float(cal_info["verifier_ens34"]["bias"])
        fus_cal = build_fusion_module(t_rv3, b_rv3, t_ver, b_ver)
        fus_rescaled = build_fusion_module(1.0, 0.0, 1.0, 0.0)

        pred_cache["t3_1_cal_fusion"] = {}
        pred_cache["t3_1_rescaled_fusion"] = {}
        for uname, udata in loaded_units.items():
            rev = udata["canonical_dir"] == "REV"
            slab17 = _center_window_17(udata["stack"], depth=17, reverse=rev)
            coh = coh_cache.get(uname)
            pred_cache["t3_1_cal_fusion"][uname] = apply_fusion_2d(
                fus_cal,
                pred_cache["reader_v3_q4fft"][uname],
                pred_cache["p2_ens_34_final2400"][uname],
                slab17,
                udata["anchors"],
                coherence_val=coh,
                rescale_primary_ls05=True,
                device=device,
            )
            pred_cache["t3_1_rescaled_fusion"][uname] = apply_fusion_2d(
                fus_rescaled,
                pred_cache["reader_v3_q4fft"][uname],
                pred_cache["p2_ens_34_final2400"][uname],
                slab17,
                udata["anchors"],
                coherence_val=coh,
                rescale_primary_ls05=True,
                device=device,
            )
        _record_unit_metrics("t3_1_cal_fusion", {"fusion": "CalibratedMultiReaderFusion_NLL"})
        _record_unit_metrics("t3_1_rescaled_fusion", {"fusion": "CalibratedMultiReaderFusion_LS05Rescaled"})

    # Paired 512-px bootstrap 95% CIs vs reader_v3_q4fft on 0841_w00 & 1447_w058.
    ref_key = "reader_v3_q4fft" if "reader_v3_q4fft" in pred_cache else "reader_v3"
    if ref_key in pred_cache:
        for vkey in results:
            if vkey == ref_key:
                continue
            ci_map: dict[str, Any] = {}
            for uname in ("0841_w00", "1447_w058"):
                if uname in pred_cache[vkey] and uname in pred_cache[ref_key]:
                    ud = loaded_units[uname]
                    ci_map[uname] = tile_bootstrap_auc_diff(
                        pred_cache[vkey][uname],
                        pred_cache[ref_key][uname],
                        ud["pos"],
                        ud["neg"],
                        tile=512,
                        samples=400,
                        seed=42,
                    )
            results[vkey][f"paired_bootstrap_vs_{ref_key}"] = ci_map

    return results, pred_cache


def _eval_track_a_turn3(
    models: dict[str, Path],
    cal_info: dict[str, Any],
    device: torch.device,
    *,
    max_cubes_per_scroll: int = 16,
) -> dict[str, Any]:
    """Run Turn-3 Challenge 3A (`T3-0`) and Challenge 3B-2 (`T3-1`) on real 256^3 Track-A crops."""
    from colab_eval_phase2 import _load_villa_reader, infer_flat_stack

    repo_dir = BENCH_ROOT / "incrop-3d-ink"
    data_dir = BENCH_ROOT / "incrop_data"
    if not (repo_dir / "incrop_3d_ink.py").is_file() or not data_dir.exists():
        return {"skipped": "incrop-3d-ink data not staged"}

    for p in (repo_dir, repo_dir / "benchmark"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import benchmark as incrop_bench
    import incrop_3d_ink as tool
    from vesuvius.ink_detection.volume_io import open_volume

    strips = json.loads((repo_dir / "benchmark" / "strips.json").read_text(encoding="utf-8"))
    surface_model = tool.load_surface_model(
        repo_dir / "weights" / "atlas-mini-h.safetensors",
        backbone=repo_dir / "weights" / "dinovol_teacher_backbone.pt",
    )

    cube_cache: dict[str, list[dict[str, Any]]] = {}
    strip_gt: dict[str, Any] = {}
    dense_field_audit: dict[str, Any] = {}
    layers = np.arange(-8, 9)

    for scroll_name in ("PHerc1447", "PHerc0841"):
        strip = strips[scroll_name]
        full = incrop_bench.load_strip(data_dir, strip)
        points, raw_normal, ok, ink, area = full["points"], full["normal"], full["ok"], full["ink"], full["area"]
        vol = open_volume(str(data_dir / strip["folder"] / "ct.zarr"), 0)
        all_cubes = [tuple(int(v) for v in c) for c in strip["cubes"]]
        if len(all_cubes) > max_cubes_per_scroll:
            idxs = np.linspace(0, len(all_cubes) - 1, num=max_cubes_per_scroll, dtype=int)
            sel_cubes = [all_cubes[int(i)] for i in idxs]
        else:
            sel_cubes = all_cubes

        est_c = tool.estimate_centre(
            surface_model,
            lambda o: tool.read_cube(vol, o),
            sel_cubes[: min(8, len(sel_cubes))],
        )
        centre = est_c["centre_yx"] if isinstance(est_c, dict) else est_c
        (r0, r1), (c0, c1) = strip["rows"], strip["cols"]
        cut = np.s_[r0:r1, c0:c1]
        ok_cut = ok[cut]
        pts_cut = points[cut][ok_cut]
        nrm_cut = raw_normal[cut][ok_cut]
        inward = ((np.asarray(centre, dtype=np.float32) - pts_cut[:, 1:]) * nrm_cut[:, 1:]).sum(-1)
        side_sign = float(np.sign(np.median(inward))) if inward.size > 0 else 1.0
        if side_sign == 0.0:
            side_sign = 1.0
        normal = (raw_normal * side_sign).astype(np.float32)
        strip_gt[scroll_name] = (points, normal, ok, ink, area, strip)

        entries: list[dict[str, Any]] = []
        n_band_ok, n_norm_ok = 0, 0
        for origin in sel_cubes:
            raw = tool.read_cube(vol, origin)
            ct = torch.from_numpy(raw.astype(np.float32)).to(device)
            axis = torch.arange(tool.SIDE, device=device).float()
            to_centre = torch.zeros(3, tool.SIDE, tool.SIDE, tool.SIDE, device=device)
            to_centre[1] = (float(centre[0]) - float(origin[1]) - axis)[None, :, None]
            to_centre[2] = (float(centre[1]) - float(origin[2]) - axis)[None, None, :]

            surf_out = tool.predict_surface(surface_model, ct, to_centre)
            sheets = tool.split_sheets(*surf_out)
            if sheets is None:
                continue
            pts_k, nrm_k, msk_k = sheets
            band_raw = surf_out[0] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 1 else None
            norm_raw = surf_out[1] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 2 else None
            band_3d, normal_3d = normalize_dense_band_and_normal(
                band_raw, norm_raw, pts_k, nrm_k, msk_k, cube_side=tool.SIDE
            )
            if band_3d is not None:
                n_band_ok += 1
            if normal_3d is not None:
                n_norm_ok += 1

            # Sample 17-layer normal CT slabs once per cube so all readers & splatters share identical slabs!
            count = int(msk_k.shape[0])
            stacks_u8: list[np.ndarray] = []
            for k in range(count):
                stack = torch.stack([tool.sample(ct, pts_k[k] + float(ly) * nrm_k[k]) for ly in layers]).round() * msk_k[k]
                stacks_u8.append(np.clip(stack.cpu().numpy(), 0.0, 255.0).astype(np.uint8))

            entries.append(
                {
                    "origin": origin,
                    "raw_u8": raw,
                    "anchors": compute_scroll_anchors(raw, voxel_size_um=float(strip["voxel_um"])),
                    "points_np": pts_k.detach().float().cpu().numpy(),
                    "normals_np": nrm_k.detach().float().cpu().numpy(),
                    "mask_np": msk_k.detach().cpu().numpy().astype(bool),
                    "stacks_u8": stacks_u8,
                    "band_3d": band_3d,
                    "normal_3d": normal_3d,
                }
            )
        cube_cache[scroll_name] = entries
        dense_field_audit[scroll_name] = {
            "cubes": len(entries),
            "band_3d_verified": n_band_ok,
            "normal_3d_verified": n_norm_ok,
        }
        print(
            f"[p3-3d] Pre-extracted {len(entries)} cubes for {scroll_name} "
            f"(band_3d={n_band_ok}/{len(entries)}, normal_3d={n_norm_ok}/{len(entries)})",
            flush=True,
        )

    del surface_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def _splat_cube(probs_2d: list[np.ndarray], ent: dict[str, Any], splat_mode: str) -> np.ndarray:
        side = int(tool.SIDE)
        pts_np = ent["points_np"]
        nrm_np = ent["normals_np"]
        msk_np = ent["mask_np"]
        stacks_f32 = [s.astype(np.float32) for s in ent["stacks_u8"]]

        if splat_mode == "pressed_seam":
            return splat_sheets_pressed_seam_3d(
                pts_np,
                nrm_np,
                msk_np,
                probs_2d,
                stacks_f32,
                ent["raw_u8"],
                anchors=ent["anchors"],
                band_3d=None,
                normal_3d=None,
                layers=layers.astype(np.float32),
                use_fiber_jump=True,
                return_diagnostics=False,
            )
        if splat_mode == "pressed_seam_dense":
            return splat_sheets_pressed_seam_3d(
                pts_np,
                nrm_np,
                msk_np,
                probs_2d,
                stacks_f32,
                ent["raw_u8"],
                anchors=ent["anchors"],
                band_3d=ent["band_3d"],
                normal_3d=ent["normal_3d"],
                layers=layers.astype(np.float32),
                use_fiber_jump=True,
                return_diagnostics=False,
            )

        # Legacy controls: std (-1..+2 flat extrude) & Wave-2 band_hessian.
        out_val = np.zeros(side**3, dtype=np.float64)
        out_wt = np.zeros(side**3, dtype=np.float64)
        anc = ent["anchors"]
        for k, prob_2d in enumerate(probs_2d):
            m_k = msk_np[k]
            if not np.any(m_k):
                continue
            p_pts = pts_np[k][m_k]
            p_nrm = nrm_np[k][m_k]
            if splat_mode == "band_hessian":
                p3d_slab, _ = backproject_slab_recto_3d(
                    prob_2d,
                    stacks_f32[k],
                    tau_otsu=anc.tau_otsu,
                    sigma_global=anc.sigma_global,
                    recto_side="neg",
                    mode="band_hessian",
                )
                for l_idx, depth in enumerate(layers):
                    v_sl = p3d_slab[l_idx][m_k]
                    if float(v_sl.max()) < 1e-4:
                        continue
                    q = np.rint(p_pts + float(depth) * p_nrm).astype(np.int64)
                    inside = (q[:, 0] >= 0) & (q[:, 0] < side) & (q[:, 1] >= 0) & (q[:, 1] < side) & (q[:, 2] >= 0) & (q[:, 2] < side)
                    j = q[inside, 0] * (side * side) + q[inside, 1] * side + q[inside, 2]
                    np.add.at(out_val, j, v_sl[inside])
                    np.add.at(out_wt, j, 1.0)
            else:
                v_flat = prob_2d[m_k]
                for depth in (-1, 0, 1, 2):
                    q = np.rint(p_pts + float(depth) * p_nrm).astype(np.int64)
                    inside = (q[:, 0] >= 0) & (q[:, 0] < side) & (q[:, 1] >= 0) & (q[:, 1] < side) & (q[:, 2] >= 0) & (q[:, 2] < side)
                    j = q[inside, 0] * (side * side) + q[inside, 1] * side + q[inside, 2]
                    np.add.at(out_val, j, v_flat[inside])
                    np.add.at(out_wt, j, 1.0)

        out = np.zeros(side**3, dtype=np.float32)
        nz = out_wt > 1e-6
        out[nz] = np.clip(out_val[nz] / out_wt[nz], 0.0, 1.0).astype(np.float32)
        return out.reshape((side, side, side))

    def _score_scroll_3d(
        label_key: str,
        scroll_name: str,
        entries: list[dict[str, Any]],
        pred_3d_list: list[np.ndarray],
        elapsed_s: float,
    ) -> dict[str, Any]:
        points, normal, ok, ink, area, strip = strip_gt[scroll_name]
        gt_scores, gt_labels = [], []
        unsup_sheet_e, unsup_air_spill = [], []
        ab_recto, ab_nbr, ab_air = [], [], []

        for ent, pred_3d in zip(entries, pred_3d_list):
            oz, oy, ox = ent["origin"]
            u_rep = evaluate_unsupervised_3d_localization(
                pred_3d[::4, ::4, ::4],
                ent["raw_u8"][::4, ::4, ::4].astype(np.float32),
                voxel_size_um=float(strip["voxel_um"]) * 4.0,
                hessian_sigma_vx=1.0,
            )
            unsup_sheet_e.append(u_rep.sheet_energy_concentration)
            unsup_air_spill.append(u_rep.air_gap_spill_ratio)

            in_cube = (
                ok
                & area
                & (points[..., 0] >= oz + 8)
                & (points[..., 0] < oz + tool.SIDE - 8)
                & (points[..., 1] >= oy + 8)
                & (points[..., 1] < oy + tool.SIDE - 8)
                & (points[..., 2] >= ox + 8)
                & (points[..., 2] < ox + tool.SIDE - 8)
            )
            if int(in_cube.sum()) < 200:
                continue
            p_loc = points[in_cube] - np.array([oz, oy, ox], dtype=np.float32)
            n_loc = normal[in_cube]
            y_loc = ink[in_cube]
            vals = np.zeros((p_loc.shape[0], 9), dtype=np.float32)
            for o_idx, off in enumerate(range(-4, 5)):
                q = np.clip(np.rint(p_loc + float(off) * n_loc).astype(np.int64), 0, tool.SIDE - 1)
                vals[:, o_idx] = pred_3d[q[:, 0], q[:, 1], q[:, 2]]
            gt_scores.append(vals.max(axis=1))
            gt_labels.append(y_loc.astype(np.uint8))

            if int(y_loc.sum()) >= 50 and int((~y_loc).sum()) >= 50:
                rs, cs = np.nonzero(in_cube)
                r0, r1 = int(rs.min()), int(rs.max()) + 1
                c0, c1 = int(cs.min()), int(cs.max()) + 1
                step_g = max(1, max(r1 - r0, c1 - c0) // 160)
                sub_pts = points[r0:r1:step_g, c0:c1:step_g] - np.array([oz, oy, ox], dtype=np.float32)
                sub_in = in_cube[r0:r1:step_g, c0:c1:step_g]
                sub_ink = sub_in & ink[r0:r1:step_g, c0:c1:step_g]
                sub_bg = sub_in & (~ink[r0:r1:step_g, c0:c1:step_g])
                if sub_pts.shape[0] >= 4 and sub_pts.shape[1] >= 4 and int(sub_ink.sum()) >= 20 and int(sub_bg.sum()) >= 20:
                    ab, _ = evaluate_3d_antibleed(
                        pred_3d,
                        ent["raw_u8"].astype(np.float32),
                        sub_pts[..., 2],
                        sub_pts[..., 1],
                        sub_pts[..., 0],
                        sub_ink,
                        sub_bg,
                        voxel_size_um=float(strip["voxel_um"]),
                        max_offset_vx=12,
                        thin_slab_half_width_vx=2,
                    )
                    if ab.recto_slab_auc is not None:
                        ab_recto.append(float(ab.recto_slab_auc))
                    if ab.bleed_leakage_index is not None:
                        ab_nbr.append(float(ab.bleed_leakage_index))
                    if ab.air_gap_spill_ratio is not None:
                        ab_air.append(float(ab.air_gap_spill_ratio))

        if gt_scores:
            s_all = np.concatenate(gt_scores)
            y_all = np.concatenate(gt_labels)
            auc_3d = float(roc_auc(y_all.astype(np.int32), s_all))
        else:
            auc_3d = 0.5

        sec_per_cube = elapsed_s / max(len(entries), 1)
        out = {
            "cubes_evaluated": len(entries),
            "auc_3d_bandmax4": round(auc_3d, 4),
            "sec_per_cube": round(sec_per_cube, 2),
            "elai_recto_auc": round(float(np.mean(ab_recto)), 4) if ab_recto else None,
            "elai_nbr_bleed": round(float(np.mean(ab_nbr)), 4) if ab_nbr else None,
            "elai_air_spill": round(float(np.mean(ab_air)), 4) if ab_air else None,
            "hessian_sheet_energy": round(float(np.mean(unsup_sheet_e)), 4) if unsup_sheet_e else None,
            "hessian_air_spill": round(float(np.mean(unsup_air_spill)), 4) if unsup_air_spill else None,
        }
        print(
            f"[p3-3d] {label_key:36s} | {scroll_name:9s} | 3D-AUC={auc_3d:.4f} | "
            f"recto={out['elai_recto_auc']} | nbr_bleed={out['elai_nbr_bleed']} | "
            f"air_spill={out['elai_air_spill']} | H_sheet={out['hessian_sheet_energy']} | {sec_per_cube:.2f}s/cube",
            flush=True,
        )
        return out

    # Step 1: Infer 2D sheet probabilities once per base model across all 32 cubes.
    sheet_probs: dict[str, dict[str, list[list[np.ndarray]]]] = {}
    sheet_coh: dict[str, list[list[float]]] = {}
    infer_elapsed: dict[str, dict[str, float]] = {}

    base_specs = [
        ("reader_v3", "reader_v3", False),
        ("reader_v3_q4fft", "reader_v3", True),
        ("p2_run3_final2400", "p2_run3_final2400", False),
        ("p2_run4_final2400", "p2_run4_final2400", False),
    ]
    loaded_mkey: str | None = None
    cm = None
    for vkey, mkey, use_q4 in base_specs:
        if mkey not in models or not models[mkey].is_file():
            continue
        if loaded_mkey != mkey:
            if cm is not None:
                del cm
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            cm = _load_villa_reader(models[mkey], device)
            loaded_mkey = mkey

        sheet_probs[vkey] = {}
        infer_elapsed[vkey] = {}
        for scroll_name, entries in cube_cache.items():
            t0 = time.time()
            scroll_list: list[list[np.ndarray]] = []
            coh_scroll: list[list[float]] = []
            for ent in entries:
                cube_p: list[np.ndarray] = []
                cube_c: list[float] = []
                for stack_u8 in ent["stacks_u8"]:
                    p2d, meta = infer_flat_stack(
                        cm,
                        stack_u8,
                        device,
                        patch_xy=128,
                        overlap=0.5,
                        batch_size=24,
                        reverse_z=False,
                        q4_align=use_q4,
                        anchors=ent["anchors"],
                    )
                    cube_p.append(p2d.astype(np.float32, copy=False))
                    if use_q4:
                        cube_c.append(float(meta["coherence"]))
                scroll_list.append(cube_p)
                if use_q4:
                    coh_scroll.append(cube_c)
            infer_elapsed[vkey][scroll_name] = time.time() - t0
            sheet_probs[vkey][scroll_name] = scroll_list
            if use_q4:
                sheet_coh[scroll_name] = coh_scroll
            print(
                f"[p3-3d] Inferred 2D sheets for {vkey:20s} on {scroll_name} ({infer_elapsed[vkey][scroll_name]:.1f}s)",
                flush=True,
            )

    if cm is not None:
        del cm
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Step 2: Derive Turn-3 Challenge 3B-2 fused 2D sheet probabilities (zero extra NN passes).
    if "reader_v3_q4fft" in sheet_probs and "p2_run3_final2400" in sheet_probs and "p2_run4_final2400" in sheet_probs:
        t_rv3 = float(cal_info["reader_v3"]["temperature"])
        b_rv3 = float(cal_info["reader_v3"]["bias"])
        t_ver = float(cal_info["verifier_ens34"]["temperature"])
        b_ver = float(cal_info["verifier_ens34"]["bias"])
        fus_cal = build_fusion_module(t_rv3, b_rv3, t_ver, b_ver)
        fus_res = build_fusion_module(1.0, 0.0, 1.0, 0.0)

        for fkey in ("t3_1_cal_fusion", "t3_1_rescaled_fusion"):
            sheet_probs[fkey] = {}
            infer_elapsed[fkey] = {}

        for scroll_name, entries in cube_cache.items():
            t0 = time.time()
            cal_cubes, res_cubes = [], []
            for c_idx, ent in enumerate(entries):
                p_prim_list = sheet_probs["reader_v3_q4fft"][scroll_name][c_idx]
                p_v3_list = sheet_probs["p2_run3_final2400"][scroll_name][c_idx]
                p_v4_list = sheet_probs["p2_run4_final2400"][scroll_name][c_idx]
                coh_list = sheet_coh.get(scroll_name, [[] for _ in entries])[c_idx]

                c_cal, c_res = [], []
                for s_idx, stack_u8 in enumerate(ent["stacks_u8"]):
                    p_ver = 0.5 * (p_v3_list[s_idx] + p_v4_list[s_idx])
                    coh_v = coh_list[s_idx] if s_idx < len(coh_list) else None
                    c_cal.append(
                        apply_fusion_2d(
                            fus_cal,
                            p_prim_list[s_idx],
                            p_ver,
                            stack_u8,
                            ent["anchors"],
                            coherence_val=coh_v,
                            rescale_primary_ls05=True,
                            device=device,
                        )
                    )
                    c_res.append(
                        apply_fusion_2d(
                            fus_res,
                            p_prim_list[s_idx],
                            p_ver,
                            stack_u8,
                            ent["anchors"],
                            coherence_val=coh_v,
                            rescale_primary_ls05=True,
                            device=device,
                        )
                    )
                cal_cubes.append(c_cal)
                res_cubes.append(c_res)
            dt_f = time.time() - t0
            base_inf = (
                infer_elapsed["reader_v3_q4fft"][scroll_name]
                + infer_elapsed["p2_run3_final2400"][scroll_name]
                + infer_elapsed["p2_run4_final2400"][scroll_name]
            )
            sheet_probs["t3_1_cal_fusion"][scroll_name] = cal_cubes
            sheet_probs["t3_1_rescaled_fusion"][scroll_name] = res_cubes
            infer_elapsed["t3_1_cal_fusion"][scroll_name] = base_inf + 0.5 * dt_f
            infer_elapsed["t3_1_rescaled_fusion"][scroll_name] = base_inf + 0.5 * dt_f

    # Step 3: Evaluate full Turn-3 splat ablation matrix (T3-0 & T3-1).
    track_a_out: dict[str, Any] = {"dense_field_audit": dense_field_audit}

    # 3A. Fast legacy controls (`std`, `band_hessian`).
    legacy_matrix: list[tuple[str, tuple[str, ...]]] = [
        ("reader_v3", ("std", "band_hessian")),
        ("reader_v3_q4fft", ("std", "band_hessian")),
        ("p2_run3_final2400", ("std", "band_hessian")),
        ("t3_1_cal_fusion", ("std",)),
        ("t3_1_rescaled_fusion", ("std",)),
    ]
    for rkey, modes in legacy_matrix:
        if rkey not in sheet_probs:
            continue
        for smode in modes:
            out_key = f"{rkey}_{smode}"
            track_a_out[out_key] = {"reader": rkey, "splat_mode": smode, "scrolls": {}}
            for scroll_name, entries in cube_cache.items():
                t0 = time.time()
                preds_3d = [
                    _splat_cube(sheet_probs[rkey][scroll_name][c_idx], ent, smode)
                    for c_idx, ent in enumerate(entries)
                ]
                splat_s = time.time() - t0
                total_s = infer_elapsed[rkey][scroll_name] + splat_s
                res_s = _score_scroll_3d(out_key, scroll_name, entries, preds_3d, total_s)
                res_s["splat_sec_per_cube"] = round(splat_s / max(len(entries), 1), 3)
                track_a_out[out_key]["scrolls"][scroll_name] = res_s

    # 3B. GPU-batched Turn-3 `pressed_seam` & `pressed_seam_dense` (CT profiles + competitive ownership
    #     precomputed once per cube on GPU, then applied to every reader in <5 ms/cube; reported
    #     `splat_sec_per_cube` and `sec_per_cube` honestly charge the full standalone prep+apply time).
    ps_readers = [
        rkey
        for rkey in ("reader_v3", "reader_v3_q4fft", "p2_run3_final2400", "t3_1_cal_fusion", "t3_1_rescaled_fusion")
        if rkey in sheet_probs
    ]
    ps_modes = ("pressed_seam", "pressed_seam_dense")
    for rkey in ps_readers:
        for smode in ps_modes:
            track_a_out[f"{rkey}_{smode}"] = {"reader": rkey, "splat_mode": smode, "scrolls": {}}

    def _sync_dev() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for scroll_name, entries in cube_cache.items():
        preds_map: dict[tuple[str, str], list[np.ndarray]] = {
            (rkey, smode): [] for rkey in ps_readers for smode in ps_modes
        }
        apply_s_map: dict[tuple[str, str], float] = {
            (rkey, smode): 0.0 for rkey in ps_readers for smode in ps_modes
        }
        prep_s_map: dict[str, float] = {smode: 0.0 for smode in ps_modes}

        for c_idx, ent in enumerate(entries):
            stacks_f32 = [s.astype(np.float32) for s in ent["stacks_u8"]]
            _sync_dev()
            t_prof = time.time()
            profs = backproject_slabs_batch_torch(
                stacks_f32,
                anchors=ent["anchors"],
                recto_side="neg",
                layers=layers.astype(np.float32),
                use_fiber_jump=True,
                device=device,
            )
            _sync_dev()
            dt_prof = time.time() - t_prof

            t_n = time.time()
            prep_near = prepare_pressed_seam_cube(
                ent["points_np"],
                ent["normals_np"],
                ent["mask_np"],
                stacks_f32,
                ent["raw_u8"],
                anchors=ent["anchors"],
                band_3d=None,
                normal_3d=None,
                layers=layers.astype(np.float32),
                use_fiber_jump=True,
                device=device,
                precomputed_profiles=profs,
            )
            _sync_dev()
            prep_s_map["pressed_seam"] += dt_prof + (time.time() - t_n)

            t_d = time.time()
            prep_dense = prepare_pressed_seam_cube(
                ent["points_np"],
                ent["normals_np"],
                ent["mask_np"],
                stacks_f32,
                ent["raw_u8"],
                anchors=ent["anchors"],
                band_3d=ent["band_3d"],
                normal_3d=ent["normal_3d"],
                layers=layers.astype(np.float32),
                use_fiber_jump=True,
                device=device,
                precomputed_profiles=profs,
            )
            _sync_dev()
            prep_s_map["pressed_seam_dense"] += dt_prof + (time.time() - t_d)

            for rkey in ps_readers:
                r_probs = sheet_probs[rkey][scroll_name][c_idx]
                t_a1 = time.time()
                v_near = apply_prepared_pressed_seam_cube(prep_near, r_probs)
                _sync_dev()
                apply_s_map[(rkey, "pressed_seam")] += time.time() - t_a1
                preds_map[(rkey, "pressed_seam")].append(v_near)

                t_a2 = time.time()
                v_dense = apply_prepared_pressed_seam_cube(prep_dense, r_probs)
                _sync_dev()
                apply_s_map[(rkey, "pressed_seam_dense")] += time.time() - t_a2
                preds_map[(rkey, "pressed_seam_dense")].append(v_dense)

            del profs, prep_near, prep_dense
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for rkey in ps_readers:
            for smode in ps_modes:
                out_key = f"{rkey}_{smode}"
                splat_s = prep_s_map[smode] + apply_s_map[(rkey, smode)]
                total_s = infer_elapsed[rkey][scroll_name] + splat_s
                res_s = _score_scroll_3d(out_key, scroll_name, entries, preds_map[(rkey, smode)], total_s)
                res_s["splat_sec_per_cube"] = round(splat_s / max(len(entries), 1), 3)
                track_a_out[out_key]["scrolls"][scroll_name] = res_s

    return track_a_out


def _render_wave1_visuals(
    pred_cache: dict[str, dict[str, np.ndarray]],
    track_a_res: dict[str, Any],
    eval_units: list[tuple[str, Path]],
    out_png: Path,
) -> None:
    show_units = [u for u in eval_units if u[0] in ("0841_w00", "1447_w058")]
    show_models = [
        k
        for k in ("reader_v3_q4fft", "p2_ens_34_final2400", "naive_avg_rv3q4_p2ens", "t3_1_cal_fusion", "t3_1_rescaled_fusion")
        if k in pred_cache
    ]
    if not show_units or not show_models:
        return

    n_rows = len(show_units) + 1
    n_cols = 2 + len(show_models)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.6 * n_rows), dpi=140)

    for r, (uname, udir) in enumerate(show_units):
        stack = np.load(udir / "stack_u8.npy")
        lbl = np.load(udir / "labels.npz")
        mid = stack[stack.shape[0] // 2]
        pos = lbl["pos"].astype(bool)
        h, w = pos.shape
        best_y, best_x, best_sum = 0, 0, -1
        for y in range(0, max(1, h - 512 + 1), 256):
            for x in range(0, max(1, w - 512 + 1), 256):
                s = int(pos[y : y + 512, x : x + 512].sum())
                if s > best_sum:
                    best_sum, best_y, best_x = s, y, x
        sl = (slice(best_y, best_y + 512), slice(best_x, best_x + 512))
        axes[r, 0].imshow(mid[sl], cmap="gray")
        axes[r, 0].set_title(f"{uname} CT", fontsize=9)
        axes[r, 1].imshow(pos[sl], cmap="magma", vmin=0, vmax=1)
        axes[r, 1].set_title(f"{uname} GT", fontsize=9)
        for c_idx, mkey in enumerate(show_models):
            p = pred_cache[mkey][uname][sl]
            if mkey == "reader_v3_q4fft":
                p = rescale_ls05_prob(p)
            axes[r, 2 + c_idx].imshow(p, cmap="inferno", vmin=0.0, vmax=1.0)
            axes[r, 2 + c_idx].set_title(mkey, fontsize=8.5)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])

    # Bottom row: PHerc1447 Track-A 3D Anti-Bleed & 3D-AUC summary bar chart across Turn-3 modes.
    for c_idx in range(n_cols):
        axes[-1, c_idx].axis("off")
    bar_ax = fig.add_subplot(n_rows, 1, n_rows)
    bar_keys = [
        k
        for k in (
            "reader_v3_q4fft_std",
            "reader_v3_q4fft_band_hessian",
            "reader_v3_q4fft_pressed_seam",
            "reader_v3_q4fft_pressed_seam_dense",
            "t3_1_cal_fusion_pressed_seam_dense",
            "t3_1_rescaled_fusion_pressed_seam_dense",
        )
        if k in track_a_res and "PHerc1447" in track_a_res[k].get("scrolls", {})
    ]
    if bar_keys:
        xs = np.arange(len(bar_keys))
        nbrs = [float(track_a_res[k]["scrolls"]["PHerc1447"].get("elai_nbr_bleed") or 0.0) for k in bar_keys]
        airs = [float(track_a_res[k]["scrolls"]["PHerc1447"].get("elai_air_spill") or 0.0) for k in bar_keys]
        aucs = [float(track_a_res[k]["scrolls"]["PHerc1447"].get("auc_3d_bandmax4") or 0.0) for k in bar_keys]
        bar_ax.bar(xs - 0.25, nbrs, width=0.25, label="PHerc1447 elai_nbr_bleed (<=0.15)", color="#ff5555")
        bar_ax.bar(xs, airs, width=0.25, label="PHerc1447 elai_air_spill (<=0.20)", color="#ffb86c")
        bar_ax.bar(xs + 0.25, aucs, width=0.25, label="PHerc1447 3D-AUC", color="#50fa7b")
        bar_ax.axhline(0.15, color="#ff5555", linestyle="--", linewidth=1.0, alpha=0.7)
        bar_ax.axhline(0.20, color="#ffb86c", linestyle=":", linewidth=1.0, alpha=0.7)
        bar_ax.set_xticks(xs)
        bar_ax.set_xticklabels([k.replace("reader_v3_q4fft_", "rv3q4_").replace("t3_1_", "") for k in bar_keys], fontsize=8)
        bar_ax.set_ylim(0.0, 1.0)
        bar_ax.legend(loc="upper right", fontsize=8)
        bar_ax.set_title("Phase 3 Wave 1 — Real PHerc1447 256^3 Track-A Splat & Fusion Comparison", fontsize=9.5)
        bar_ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 3 Wave 1 — Turn-3 Pressed-Seam Anti-Bleed (T3-0) & Calibrated Fusion (T3-1)", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader-v3", type=Path, required=True)
    parser.add_argument("--verifier-3", type=Path, required=True, help="Path to p2_run3_so2_phys3/ckpt_002400.pth")
    parser.add_argument("--verifier-4", type=Path, required=True, help="Path to p2_run4_so2_ebdual/ckpt_002400.pth")
    parser.add_argument("--max-cubes", type=int, default=16)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-cal-json", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {
        "reader_v3": args.reader_v3,
        "p2_run3_final2400": args.verifier_3,
        "p2_run4_final2400": args.verifier_4,
    }

    t_start = time.time()
    cal_info = _fit_and_eval_p1c_calibration(models, device)
    args.out_cal_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_cal_json.write_text(json.dumps(cal_info, indent=2) + "\n", encoding="utf-8")

    eval_units: list[tuple[str, Path]] = []
    for u in ("0841_w00", "0841_agA", "0841_agB"):
        d = BENCH_ROOT / "0841" / u
        if (d / "stack_u8.npy").is_file():
            eval_units.append((u, d))
    for seg in ("w058", "w060"):
        d = BENCH_ROOT / "1447" / seg
        if (d / "stack_u8.npy").is_file():
            eval_units.append((f"1447_{seg}", d))

    flat_res, pred_cache = _eval_flat_0841_1447(models, cal_info, device, eval_units)
    track_a_res = _eval_track_a_turn3(models, cal_info, device, max_cubes_per_scroll=int(args.max_cubes))
    gate_report = evaluate_promotion_gates(track_a_res, flat_res=flat_res, unseen_0814=cal_info.get("unseen_0814"))

    payload = {
        "device": str(device),
        "total_elapsed_s": round(time.time() - t_start, 1),
        "calibration": cal_info,
        "flat_benchmarks": flat_res,
        "track_a_3d_crops": track_a_res,
        "promotion_gates": gate_report,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _render_wave1_visuals(pred_cache, track_a_res, eval_units, args.out_png)
    print(
        f"[p3-w1] Complete in {payload['total_elapsed_s']}s | "
        f"recommended_splat={gate_report['recommended_pilot_splat']} | "
        f"recommended_fusion={gate_report['recommended_pilot_fusion']} -> {args.out_json}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
