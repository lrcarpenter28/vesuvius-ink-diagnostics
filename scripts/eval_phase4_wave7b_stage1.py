"""Phase 4 Wave 7B Stage 1 — Zero-CU Real-Scroll Gate on Turn-7 `H7C-3` & `H7B-4` + `32`-Cube Sheet Cache.

Runs the exact `32`-cube Stage-I gate (`16 PHerc1447 + 16 unseen PHerc0841`, `t4_soft50_air88`) comparing:
  1. `fusion_v2_b20_2reader` (Wave-5/6 2-reader baseline)
  2. `fusion_v2_b20_3reader` (Wave-6/7A 3-reader baseline)
  3. `h7c3_epistemic_3reader` (Turn-7 `H7C-3` zero-pedestal linear anchor + upper-tail rogue damper + D4 spine)

Also caches per-cube Stage-0 geometry, raw CT stacks, `band_3d`/`normal_3d`, and raw reader sheets
`(p_rv3, p_t32, p_t32b)` into gitignored `data/phase3_3d_scout/wave7b_stage0_cache/` so subsequent
Wave-7B neural evaluations (`H7D-1 T3-3`, `H7D-2 1D-Ray`, `H7D-3 DirectVoxel3D`) finish in `< 4 min`
without re-running `AtlasMiniH`, `T3-2`, or `reader-v3`.

Finally evaluates `H7B-4` (`score_multilamina_normal_stack_ink(..., method="H7B-4")`) on all `8` saved
Wave-7A real Herculaneum GT/margin windows plus `H7C-3` on all `6` archived Wave-6 unread controls.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def apply_h7c3_cube_sheets(
    p_rv3_list: list[np.ndarray],
    p_t32_list: list[np.ndarray],
    p_t32b_list: list[np.ndarray],
    stacks_u8: list[np.ndarray],
    mask_np: np.ndarray,
    points_np: np.ndarray,
    anchors: Any,
    *,
    ls_floors: tuple[tuple[float, float], ...] = ((0.25, 0.50), (0.125, 0.75), (0.125, 0.75)),
    vol_shape_zyx: tuple[int, int, int] = (256, 256, 256),
    voxel_um: float = 9.362,
    use_tear_rim: bool = True,
    method: str = "H7C-3",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Run Turn-7 `fuse_rank_preserving_epistemic_3reader` across all K sheets in a cube."""
    from vesuvius_lab.turn4_operators import compute_tear_rim_suppression
    from vesuvius_lab.turn7_operators import fuse_rank_preserving_epistemic_3reader

    dev = torch.device(device)
    t0 = time.perf_counter()
    cons_list: list[np.ndarray] = []
    dis_list: list[np.ndarray] = []
    for k in range(len(p_rv3_list)):
        vm = np.asarray(mask_np[k], dtype=bool)
        tear_risk = None
        if use_tear_rim:
            st_t = torch.from_numpy(stacks_u8[k].astype(np.float32)).to(dev)
            pts_t = torch.from_numpy(points_np[k].astype(np.float32)).to(dev)
            vm_t = torch.from_numpy(vm).to(dev)
            tear_risk = compute_tear_rim_suppression(
                st_t, vm_t, anchors=anchors, pts_hw3=pts_t, vol_shape_zyx=vol_shape_zyx
            )
        r_t = torch.from_numpy(np.asarray(p_rv3_list[k], dtype=np.float32)).to(dev)
        a_t = torch.from_numpy(np.asarray(p_t32_list[k], dtype=np.float32)).to(dev)
        b_t = torch.from_numpy(np.asarray(p_t32b_list[k], dtype=np.float32)).to(dev)
        res = fuse_rank_preserving_epistemic_3reader(
            [r_t, a_t, b_t],
            valid_mask=torch.from_numpy(vm).to(dev),
            ls_floors=ls_floors,
            tear_rim_risk=tear_risk,
            voxel_um=voxel_um,
            method=method,
        )
        cons_list.append(res.consensus_prob.detach().float().cpu().numpy().astype(np.float32))
        dis_list.append(res.epistemic_disagreement.detach().float().cpu().numpy().astype(np.float32))
    return {
        "consensus_2d": cons_list,
        "disagreement_2d": dis_list,
        "runtime_sec": time.perf_counter() - t0,
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    bench_root = (repo_root / "data" / "benchmarks_p2").resolve()
    ckpt_root = (repo_root / "data" / "phase4_wave7_ckpts").resolve()
    cache_default = (repo_root / "data" / "phase3_3d_scout" / "wave7b_stage0_cache").resolve()
    out_default = (repo_root / "reports" / "phase4_wave7b" / "p4_wave7b_stage1_zero_cu_gate.json").resolve()

    os.environ["MPLBACKEND"] = "Agg"
    os.environ["P2_BENCH_ROOT"] = str(bench_root)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cubes", type=int, default=16)
    parser.add_argument("--bench-root", type=Path, default=Path(os.environ.get("P2_BENCH_ROOT", str(bench_root))))
    parser.add_argument("--ckpt-root", type=Path, default=ckpt_root)
    parser.add_argument("--cache-dir", type=Path, default=cache_default)
    parser.add_argument("--out-json", type=Path, default=out_default)
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args(argv)

    bench_root = args.bench_root.resolve()
    ckpt_root = args.ckpt_root.resolve()
    os.environ["P2_BENCH_ROOT"] = str(bench_root)

    sys.path.insert(0, str(repo_root / "scripts"))
    from train_phase4_wave7b_neural import install_full_local_zarr_shims

    install_full_local_zarr_shims(repo_root)

    from colab_eval_phase2 import _load_villa_reader
    from colab_eval_phase3_wave1 import normalize_dense_band_and_normal
    from colab_eval_phase3_wave2 import (
        precompute_antibleed_ct_cache,
        precompute_unsup_ct_cache,
        score_antibleed_extended_from_cache,
        score_unsup_from_cache,
    )
    from colab_eval_phase4_wave4_gate import _build_cube_gt_masks
    from colab_eval_phase4_wave6_gate import splat_prepared_soft50_air88
    from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
    from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, ScrollAnchorStats, compute_scroll_anchors
    from vesuvius_lab.phase2_metrics import average_precision, roc_auc
    from vesuvius_lab.turn4_operators import SingleKernelCubePyramidSampler, prepare_rank_preserving_cube
    from vesuvius_lab.turn5_operators import score_greek_column_hotspot
    from vesuvius_lab.turn7_operators import (
        fuse_rank_preserving_epistemic_3reader,
        score_multilamina_normal_stack_ink,
    )
    from vesuvius_lab.wave3_pipeline import (
        WAVE3B_SPLAT_PRESETS,
        apply_fusion_v2_cube_sheets,
        build_wave3_fusion_v2,
        compute_voxel_papyrus_gate_3d,
        infer_adapter_v2_cube_sheets_batched,
        infer_reader_v3_cube_sheets_batched,
        load_any_dinovol_adapter,
    )

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_gib = (
        float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3)
        if device.type == "cuda"
        else 0.0
    )
    adp_tile_batch = 4 if (0.0 < total_gib < 12.0) else 8
    rv3_batch = 6 if (0.0 < total_gib < 12.0) else 8

    repo_dir = bench_root / "incrop-3d-ink"
    data_dir = bench_root / "incrop_data"
    for p in (repo_dir, repo_dir / "benchmark"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import benchmark as incrop_bench
    import incrop_3d_ink as tool
    from vesuvius.ink_detection.volume_io import open_volume

    weights_dir = repo_dir / "weights"
    reader_v3_ckpt = weights_dir / "reader-v3.pth"
    backbone_ckpt = weights_dir / "dinovol_teacher_backbone.pt"
    t3_2_ckpt = ckpt_root / "t3_2_flat_physical256" / "swa_final.pth"
    t3_2b_ckpt = ckpt_root / "t3_2b_fast_conv3d" / "best_ema.pth"

    strips = json.loads((repo_dir / "benchmark" / "strips.json").read_text(encoding="utf-8"))
    layers = np.arange(-8, 9)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Check if Stage-0 cache already exists or build it cleanly
    # -------------------------------------------------------------------------
    manifest_cache = args.cache_dir / "stage0_cache_manifest.json"
    have_cache = bool(args.reuse_cache and manifest_cache.is_file())

    strip_gt: dict[str, Any] = {}
    cache_entries: dict[str, list[dict[str, Any]]] = {}
    atlas_sec_per_cube: dict[str, float] = {}
    adp_sec_per_cube: dict[str, float] = {}
    rv3_sec_per_cube: dict[str, float] = {}

    for scroll_name in ("PHerc1447", "PHerc0841"):
        strip = strips[scroll_name]
        full = incrop_bench.load_strip(data_dir, strip)
        strip_gt[scroll_name] = (full["points"], full["normal"], full["ok"], full["ink"], full["area"], strip)

    if have_cache:
        m_doc = json.loads(manifest_cache.read_text(encoding="utf-8"))
        atlas_sec_per_cube = m_doc["atlas_sec_per_cube"]
        adp_sec_per_cube = m_doc["adp_sec_per_cube"]
        rv3_sec_per_cube = m_doc["rv3_sec_per_cube"]
        for scroll_name in ("PHerc1447", "PHerc0841"):
            points, raw_normal, ok, ink, area, strip = strip_gt[scroll_name]
            side_sign = float(m_doc["side_sign"][scroll_name])
            strip_gt[scroll_name] = (points, (raw_normal * side_sign).astype(np.float32), ok, ink, area, strip)
            cache_entries[scroll_name] = m_doc["entries"][scroll_name]
        print(f"[w7b-s1] Reusing cached 32-cube Stage-0 predictions from {args.cache_dir}", flush=True)
    else:
        surface_model = tool.load_surface_model(weights_dir / "atlas-mini-h.safetensors", backbone=backbone_ckpt)
        side_signs: dict[str, float] = {}
        for scroll_name in ("PHerc1447", "PHerc0841"):
            points, raw_normal, ok, ink, area, strip = strip_gt[scroll_name]
            vox_um = float(strip["voxel_um"])
            vol = open_volume(str(data_dir / strip["folder"] / "ct.zarr"), 0)
            all_cubes = [tuple(int(v) for v in c) for c in strip["cubes"]]
            idxs = np.linspace(0, len(all_cubes) - 1, num=min(int(args.max_cubes), len(all_cubes)), dtype=int)
            sel_cubes = [all_cubes[int(i)] for i in idxs]

            est_c = tool.estimate_centre(surface_model, lambda o: tool.read_cube(vol, o), sel_cubes[: min(8, len(sel_cubes))])
            centre = est_c["centre_yx"] if isinstance(est_c, dict) else est_c
            (r0, r1), (c0, c1) = strip["rows"], strip["cols"]
            cut = np.s_[r0:r1, c0:c1]
            inward = ((np.asarray(centre, dtype=np.float32) - points[cut][ok[cut]][:, 1:]) * raw_normal[cut][ok[cut]][:, 1:]).sum(-1)
            side_sign = float(np.sign(np.median(inward))) if inward.size > 0 else 1.0
            if side_sign == 0.0:
                side_sign = 1.0
            side_signs[scroll_name] = side_sign
            strip_gt[scroll_name] = (points, (raw_normal * side_sign).astype(np.float32), ok, ink, area, strip)

            s_dir = args.cache_dir / scroll_name
            s_dir.mkdir(parents=True, exist_ok=True)
            ents: list[dict[str, Any]] = []
            t0 = time.perf_counter()
            for ci, origin in enumerate(sel_cubes):
                raw = tool.read_cube(vol, origin)
                ct = torch.from_numpy(raw.astype(np.float32)).to(device)
                axis = torch.arange(tool.SIDE, device=device).float()
                to_centre = torch.zeros(3, tool.SIDE, tool.SIDE, tool.SIDE, device=device)
                to_centre[1] = (float(centre[0]) - float(origin[1]) - axis)[None, :, None]
                to_centre[2] = (float(centre[1]) - float(origin[2]) - axis)[None, None, :]

                surf_out = tool.predict_surface(surface_model, ct, to_centre)
                sheets = tool.split_sheets(*surf_out)
                if sheets is None:
                    del ct, axis, to_centre, surf_out
                    continue
                pts_k, nrm_k, msk_k = sheets
                band_raw = surf_out[0] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 1 else None
                norm_raw = surf_out[1] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 2 else None
                band_3d, normal_3d = normalize_dense_band_and_normal(band_raw, norm_raw, pts_k, nrm_k, msk_k, cube_side=tool.SIDE)
                stacks_u8 = np.stack(
                    [
                        np.clip(
                            (torch.stack([tool.sample(ct, pts_k[k] + float(ly) * nrm_k[k]) for ly in layers]).round() * msk_k[k]).cpu().numpy(),
                            0.0,
                            255.0,
                        ).astype(np.uint8)
                        for k in range(int(msk_k.shape[0]))
                    ],
                    axis=0,
                )
                anc = compute_scroll_anchors(raw, voxel_size_um=vox_um)
                e_idx = len(ents)
                geom_p = s_dir / f"cube_{e_idx:02d}_geom.npz"
                surf_p = s_dir / f"cube_{e_idx:02d}_surf.npz"
                np.savez(
                    geom_p,
                    raw_u8=raw.astype(np.uint8),
                    points_np=pts_k.detach().float().cpu().numpy(),
                    normals_np=nrm_k.detach().float().cpu().numpy(),
                    mask_np=msk_k.detach().float().cpu().numpy().astype(bool),
                    stacks_u8=stacks_u8,
                )
                kw_s: dict[str, np.ndarray] = {}
                if band_3d is not None:
                    kw_s["band_3d"] = band_3d.astype(np.float16, copy=False)
                if normal_3d is not None:
                    kw_s["normal_3d"] = normal_3d.astype(np.float16, copy=False)
                np.savez(surf_p, **kw_s)
                ents.append(
                    {
                        "idx": e_idx,
                        "origin": [int(v) for v in origin],
                        "voxel_um": vox_um,
                        "anchors": {
                            "tau_otsu": float(anc.tau_otsu),
                            "mu_global": float(anc.mu_global),
                            "sigma_global": float(anc.sigma_global),
                            "voxel_size_um": float(anc.voxel_size_um),
                            "sat_hi": float(anc.sat_hi),
                            "sat_lo": float(anc.sat_lo),
                        },
                        "geom_npz": str(geom_p),
                        "surf_npz": str(surf_p),
                        "preds_npz": str(s_dir / f"cube_{e_idx:02d}_preds.npz"),
                    }
                )
                del ct, axis, to_centre, surf_out, sheets, pts_k, nrm_k, msk_k, band_3d, normal_3d
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            atlas_sec_per_cube[scroll_name] = round((time.perf_counter() - t0) / max(len(ents), 1), 3)
            cache_entries[scroll_name] = ents
            print(f"[w7b-s1] AtlasMiniH {scroll_name}: {len(ents)} cubes ({atlas_sec_per_cube[scroll_name]:.2f} s/c)", flush=True)

        surface_model.cpu()
        del surface_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Pass 2: Frozen DinoVol + T3-2 + T3-2b
        teacher_encoder, _ = load_frozen_dinovol_teacher(backbone_ckpt, device, rope_mode="physical_256")
        use_bf16_teacher = bool(device.type == "cuda" and 0.0 < total_gib < 14.0 and torch.cuda.is_bf16_supported())
        if use_bf16_teacher:
            teacher_encoder.to(dtype=torch.bfloat16)
            for m_sub in teacher_encoder.modules():
                if hasattr(m_sub, "periods") and isinstance(m_sub.periods, torch.Tensor):
                    m_sub.periods.data = m_sub.periods.data.float()
            torch.cuda.empty_cache()
        adp_t32, _ = load_any_dinovol_adapter(t3_2_ckpt, device)
        adp_t32b, _ = load_any_dinovol_adapter(t3_2b_ckpt, device)
        sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
        normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()

        def _extract_safe(enc: torch.nn.Module, vol_b1dhw: torch.Tensor, amp_dt: torch.dtype) -> dict[str, torch.Tensor]:
            if use_bf16_teacher:
                return extract_teacher_pyramid(enc, vol_b1dhw.to(dtype=torch.bfloat16), torch.bfloat16)
            return extract_teacher_pyramid(enc, vol_b1dhw, amp_dt)

        t32_cache: dict[str, list[np.ndarray]] = {}
        t32b_cache: dict[str, list[np.ndarray]] = {}
        for scroll_name in ("PHerc1447", "PHerc0841"):
            t0 = time.perf_counter()
            ents = cache_entries[scroll_name]
            t32_cache[scroll_name] = []
            t32b_cache[scroll_name] = []
            for ci, ent in enumerate(ents):
                with np.load(ent["geom_npz"]) as gz:
                    raw_u8 = gz["raw_u8"]
                    pts_np = gz["points_np"]
                    nrm_np = gz["normals_np"]
                    msk_np = gz["mask_np"]
                    stacks_u8 = [gz["stacks_u8"][k] for k in range(gz["stacks_u8"].shape[0])]
                anc = ScrollAnchorStats(**ent["anchors"])
                rd = infer_adapter_v2_cube_sheets_batched(
                    {"t3_2_so2": adp_t32, "t3_2b_fast": adp_t32b},
                    teacher_encoder,
                    normalizer,
                    raw_u8,
                    pts_np,
                    nrm_np,
                    msk_np,
                    stacks_u8,
                    anc,
                    device,
                    sampler=sk_sampler,
                    extract_teacher_fn=_extract_safe,
                    patch_xy=128,
                    overlap=0.5,
                    tile_batch=adp_tile_batch,
                    min_valid_frac=0.0,
                    return_timings=False,
                )
                t32_cache[scroll_name].append(np.stack(rd["t3_2_so2"], axis=0).astype(np.float16))
                t32b_cache[scroll_name].append(np.stack(rd["t3_2b_fast"], axis=0).astype(np.float16))
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if (ci + 1) % 4 == 0 or (ci + 1) == len(ents):
                    print(f"  [w7b-s1-adp] {scroll_name}: {ci+1}/{len(ents)} ({(time.perf_counter()-t0)/(ci+1):.2f} s/c)", flush=True)
            adp_sec_per_cube[scroll_name] = round((time.perf_counter() - t0) / max(len(ents), 1), 3)

        adp_t32.cpu(); adp_t32b.cpu(); teacher_encoder.cpu()
        del adp_t32, adp_t32b, teacher_encoder, sk_sampler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Pass 3: reader-v3
        cm_rv3 = _load_villa_reader(reader_v3_ckpt, device)
        for scroll_name in ("PHerc1447", "PHerc0841"):
            t0 = time.perf_counter()
            ents = cache_entries[scroll_name]
            for ci, ent in enumerate(ents):
                with np.load(ent["geom_npz"]) as gz:
                    msk_np = gz["mask_np"]
                    stacks_u8 = [gz["stacks_u8"][k] for k in range(gz["stacks_u8"].shape[0])]
                p_l, _ = infer_reader_v3_cube_sheets_batched(
                    cm_rv3,
                    stacks_u8,
                    msk_np,
                    device,
                    canvas_size=384,
                    batch_size=rv3_batch,
                    q4_align=True,
                    stats_over_valid_box=False,
                    valid_box_mode="dynamic",
                    canvas_pad_mode="none",
                    min_valid_frac=0.0,
                )
                np.savez(
                    ent["preds_npz"],
                    p_rv3=np.stack(p_l, axis=0).astype(np.float16),
                    p_t32=t32_cache[scroll_name][ci],
                    p_t32b=t32b_cache[scroll_name][ci],
                )
                if (ci + 1) % 4 == 0 or (ci + 1) == len(ents):
                    print(f"  [w7b-s1-rv3] {scroll_name}: {ci+1}/{len(ents)} ({(time.perf_counter()-t0)/(ci+1):.2f} s/c)", flush=True)
            rv3_sec_per_cube[scroll_name] = round((time.perf_counter() - t0) / max(len(ents), 1), 3)

        cm_rv3.model.cpu()
        del cm_rv3, t32_cache, t32b_cache
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        manifest_cache.write_text(
            json.dumps(
                {
                    "generated_utc": datetime.now(timezone.utc).isoformat(),
                    "side_sign": side_signs,
                    "atlas_sec_per_cube": atlas_sec_per_cube,
                    "adp_sec_per_cube": adp_sec_per_cube,
                    "rv3_sec_per_cube": rv3_sec_per_cube,
                    "entries": cache_entries,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"[w7b-s1] Saved 32-cube Stage-0 cache manifest -> {manifest_cache}", flush=True)

    if args.cache_only:
        print("[w7b-s1] --cache-only complete; skipping scoring passes.", flush=True)
        return 0

    # -------------------------------------------------------------------------
    # Pass 4: Exact 32-Cube Stage-I Gate (`FusionV2-2R`, `FusionV2-3R`, `H7C-3`)
    # -------------------------------------------------------------------------
    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
    variants = ("fusion_v2_b20_2reader", "fusion_v2_b20_3reader", "h7c3_epistemic_3reader")
    metrics_32: dict[str, dict[str, Any]] = {v: {} for v in variants}
    h5b2_by_variant: dict[str, dict[str, Any]] = {v: {"all_scores": [], "all_labels": [], "per_scroll": {}} for v in variants}

    for scroll_name in ("PHerc1447", "PHerc0841"):
        points, normal, ok, ink, area, strip = strip_gt[scroll_name]
        vox_um = float(strip["voxel_um"])
        ents = cache_entries[scroll_name]
        acc_y: dict[str, list[np.ndarray]] = {v: [] for v in variants}
        acc_p: dict[str, list[np.ndarray]] = {v: [] for v in variants}
        ab_recto: dict[str, list[float]] = {v: [] for v in variants}
        ab_nbr: dict[str, list[float]] = {v: [] for v in variants}
        ab_air: dict[str, list[float]] = {v: [] for v in variants}
        ab_adap_air: dict[str, list[float]] = {v: [] for v in variants}
        un_se: dict[str, list[float]] = {v: [] for v in variants}
        un_air: dict[str, list[float]] = {v: [] for v in variants}
        sh_pos: dict[str, list[float]] = {v: [] for v in variants}
        sh_neg: dict[str, list[float]] = {v: [] for v in variants}
        sh_neg_p99: dict[str, list[float]] = {v: [] for v in variants}
        h7c3_oh: list[float] = []

        for ci, ent in enumerate(ents):
            oz, oy, ox = (int(v) for v in ent["origin"])
            anc = ScrollAnchorStats(**ent["anchors"])
            with np.load(ent["geom_npz"]) as gz:
                raw_u8 = gz["raw_u8"]
                pts_np = gz["points_np"]
                nrm_np = gz["normals_np"]
                msk_np = gz["mask_np"]
                stacks_u8 = [gz["stacks_u8"][k] for k in range(gz["stacks_u8"].shape[0])]
            with np.load(ent["surf_npz"]) as sz:
                b3d = sz["band_3d"] if "band_3d" in sz.files else None
                n3d = sz["normal_3d"] if "normal_3d" in sz.files else None
            with np.load(ent["preds_npz"]) as pz:
                p_rv3 = [pz["p_rv3"][k].astype(np.float32) for k in range(pz["p_rv3"].shape[0])]
                p_t32 = [pz["p_t32"][k].astype(np.float32) for k in range(pz["p_t32"].shape[0])]
                p_t32b = [pz["p_t32b"][k].astype(np.float32) for k in range(pz["p_t32b"].shape[0])]

            # Precompute GT rays, anti-bleed CT cache, unsup CT cache, and GT sheet masks
            unsup_c = precompute_unsup_ct_cache(raw_u8[::4, ::4, ::4])
            gt_ink_3d, gt_area_3d = _build_cube_gt_masks(points, normal, ok, ink, area, (oz, oy, ox), tool.SIDE)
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
            q_band9, y_loc_u8, ab_c = None, None, None
            if int(in_cube.sum()) >= 200:
                p_loc = points[in_cube] - np.array([oz, oy, ox], dtype=np.float32)
                n_loc = normal[in_cube]
                y_loc = ink[in_cube]
                y_loc_u8 = y_loc.astype(np.uint8)
                q_band9 = np.stack(
                    [np.clip(np.rint(p_loc + float(off) * n_loc).astype(np.int64), 0, tool.SIDE - 1) for off in range(-4, 5)],
                    axis=1,
                )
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
                        ab_c = precompute_antibleed_ct_cache(
                            raw_u8.astype(np.float32),
                            sub_pts[..., 2],
                            sub_pts[..., 1],
                            sub_pts[..., 0],
                            sub_ink,
                            sub_bg,
                            max_offset_vx=12,
                            thin_slab_half_width_vx=2,
                        )

            p_adp_mean = [0.5 * (a + b) for a, b in zip(p_t32, p_t32b)]
            f2, _ = apply_fusion_v2_cube_sheets(
                fusion_mod, p_rv3, p_t32, stacks_u8, msk_np, pts_np, anc,
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE), use_tear_rim=True, device=device,
            )
            f3, _ = apply_fusion_v2_cube_sheets(
                fusion_mod, p_rv3, p_adp_mean, stacks_u8, msk_np, pts_np, anc,
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE), use_tear_rim=True, device=device,
            )
            h7c3_out = apply_h7c3_cube_sheets(
                p_rv3, p_t32, p_t32b, stacks_u8, msk_np, pts_np, anc,
                ls_floors=((0.25, 0.50), (0.125, 0.75), (0.125, 0.75)),
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE),
                voxel_um=vox_um, use_tear_rim=True, method="H7C-3", device=device,
            )
            h7c3_oh.append(float(h7c3_out["runtime_sec"]))

            prep = prepare_rank_preserving_cube(
                pts_np, nrm_np, msk_np, stacks_u8, raw_u8,
                anchors=anc, band_3d=b3d, normal_3d=n3d,
                splat_offsets=soft50["splat_offsets"], normal_step=float(soft50["normal_step"]),
                chunk_size=int(soft50["chunk_size"]), device=device,
            )
            gate_3d = compute_voxel_papyrus_gate_3d(
                raw_u8, anc,
                air_suppress=float(soft50["air_suppress"]),
                tau_shift_sigma=float(soft50["tau_shift_sigma"]),
                device=device,
            )

            for var_name, p_list in (
                ("fusion_v2_b20_2reader", f2),
                ("fusion_v2_b20_3reader", f3),
                ("h7c3_epistemic_3reader", h7c3_out["consensus_2d"]),
            ):
                vol_3d = splat_prepared_soft50_air88(
                    prep, gate_3d, p_list, pts_np, nrm_np, msk_np,
                    tool.SIDE, alpha_t4=float(soft50["alpha_t4"]), device=device,
                )
                se, u_air = score_unsup_from_cache(vol_3d[::4, ::4, ::4], unsup_c)
                un_se[var_name].append(float(se))
                un_air[var_name].append(float(u_air))
                if q_band9 is not None and y_loc_u8 is not None:
                    p_band = vol_3d[q_band9[:, :, 0], q_band9[:, :, 1], q_band9[:, :, 2]].max(axis=1)
                    acc_y[var_name].append(y_loc_u8)
                    acc_p[var_name].append(p_band.astype(np.float32))
                if ab_c is not None:
                    r_auc, nbr_b, air_s, adap_a, _cov, _dstd = score_antibleed_extended_from_cache(vol_3d, ab_c)
                    if r_auc is not None:
                        ab_recto[var_name].append(float(r_auc))
                    if nbr_b is not None:
                        ab_nbr[var_name].append(float(nbr_b))
                    if air_s is not None:
                        ab_air[var_name].append(float(air_s))
                    if adap_a is not None:
                        ab_adap_air[var_name].append(float(adap_a))
                for k in range(len(p_list)):
                    msk = msk_np[k]
                    if float(msk.mean()) < 0.20:
                        continue
                    q_pts = np.clip(np.rint(pts_np[k][msk]).astype(np.int64), 0, tool.SIDE - 1)
                    n_gt_ink = int(gt_ink_3d[q_pts[:, 0], q_pts[:, 1], q_pts[:, 2]].sum())
                    n_gt_area = int(gt_area_3d[q_pts[:, 0], q_pts[:, 1], q_pts[:, 2]].sum())
                    if n_gt_ink >= 250:
                        lbl = 1
                    elif n_gt_ink == 0 and (n_gt_area >= 400 or int(msk.sum()) >= 4000):
                        lbl = 0
                    else:
                        continue
                    mid_ct = stacks_u8[k][stacks_u8[k].shape[0] // 2].astype(np.float32)
                    sc_val = float(
                        score_greek_column_hotspot(p_list[k], mid_ct, msk, voxel_um=vox_um, mode="probe", method="H5B-2").hotspot_score
                    )
                    h5b2_by_variant[var_name]["all_scores"].append(sc_val)
                    h5b2_by_variant[var_name]["all_labels"].append(lbl)
                    if lbl == 1:
                        sh_pos[var_name].append(sc_val)
                    else:
                        sh_neg[var_name].append(sc_val)
                        sh_neg_p99[var_name].append(float(np.percentile(p_list[k][msk], 99.0)))
                del vol_3d
            del prep, gate_3d, b3d, n3d
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for var_name in variants:
            y_all = np.concatenate(acc_y[var_name])
            p_all = np.concatenate(acc_p[var_name])
            auc_v = float(roc_auc(y_all, p_all))
            ap_v = float(average_precision(y_all, p_all))
            metrics_32[var_name][scroll_name] = {
                "cubes_evaluated": len(ents),
                "auc_3d_bandmax4": round(auc_v, 4),
                "ap_3d_bandmax4": round(ap_v, 4),
                "elai_recto_auc": round(float(np.mean(ab_recto[var_name])), 4) if ab_recto[var_name] else None,
                "elai_nbr_bleed": round(float(np.mean(ab_nbr[var_name])), 4) if ab_nbr[var_name] else None,
                "elai_air_spill": round(float(np.mean(ab_air[var_name])), 4) if ab_air[var_name] else None,
                "elai_adaptive_air_spill": round(float(np.mean(ab_adap_air[var_name])), 4) if ab_adap_air[var_name] else None,
                "hessian_sheet_energy": round(float(np.mean(un_se[var_name])), 4) if un_se[var_name] else None,
                "hessian_air_spill": round(float(np.mean(un_air[var_name])), 4) if un_air[var_name] else None,
                "h7c3_overhead_sec": round(float(np.mean(h7c3_oh)), 4) if var_name == "h7c3_epistemic_3reader" else 0.0,
            }
            sc_auc = (
                float(
                    roc_auc(
                        np.array([1] * len(sh_pos[var_name]) + [0] * len(sh_neg[var_name]), dtype=np.int32),
                        np.array(sh_pos[var_name] + sh_neg[var_name], dtype=np.float32),
                    )
                )
                if sh_pos[var_name] and sh_neg[var_name]
                else None
            )
            h5b2_by_variant[var_name]["per_scroll"][scroll_name] = {
                "n_pos_sheets": len(sh_pos[var_name]),
                "n_neg_sheets": len(sh_neg[var_name]),
                "auroc": round(sc_auc, 4) if sc_auc is not None else None,
                "pos_mean": round(float(np.mean(sh_pos[var_name])), 5) if sh_pos[var_name] else None,
                "neg_mean": round(float(np.mean(sh_neg[var_name])), 5) if sh_neg[var_name] else None,
                "mean_ratio": round(float(np.mean(sh_pos[var_name])) / max(float(np.mean(sh_neg[var_name])), 1e-6), 2)
                if (sh_pos[var_name] and sh_neg[var_name])
                else None,
                "neg_sheet_p99_mean": round(float(np.mean(sh_neg_p99[var_name])), 4) if sh_neg_p99[var_name] else None,
            }
            print(
                f"[w7b-s1] {var_name:24s} | {scroll_name} | 3D-AUC={auc_v:.4f} | AP={ap_v:.4f} | "
                f"nbr={metrics_32[var_name][scroll_name]['elai_nbr_bleed']} | "
                f"adapAir={metrics_32[var_name][scroll_name]['elai_adaptive_air_spill']}",
                flush=True,
            )

    h5b2_sheet_summary: dict[str, Any] = {}
    for v in variants:
        all_lbl = h5b2_by_variant[v]["all_labels"]
        all_sc = h5b2_by_variant[v]["all_scores"]
        ov = (
            round(float(roc_auc(np.array(all_lbl, dtype=np.int32), np.array(all_sc, dtype=np.float32))), 4)
            if (any(l == 1 for l in all_lbl) and any(l == 0 for l in all_lbl))
            else None
        )
        h5b2_sheet_summary[v] = {
            "overall_auroc": ov,
            "n_total_sheets": len(all_lbl),
            "per_scroll": h5b2_by_variant[v]["per_scroll"],
        }
        print(
            f"[w7b-s1] Sheet H5B-2 {v:24s}: overall={ov} | "
            f"0841={h5b2_sheet_summary[v]['per_scroll']['PHerc0841']['auroc']} | "
            f"0841_p99={h5b2_sheet_summary[v]['per_scroll']['PHerc0841']['neg_sheet_p99_mean']}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # Pass 5: Real-Scroll 8-Window H7B-4 + 6-Window Wave-6 Control H7C-3 Cross-Audit
    # -------------------------------------------------------------------------
    w7_summary = json.loads((repo_root / "reports" / "phase4_wave7" / "p4_wave7_calibration_summary.json").read_text(encoding="utf-8"))
    w7_dir = repo_root / "data" / "phase3_3d_scout" / "wave7_calibration"
    partb_h7b4_rows: list[dict[str, Any]] = []
    for w in w7_summary["part_b_12window_gt_calibration"]["windows"]:
        wid = str(w["window_id"])
        z = np.load(w7_dir / f"wave7_gt_{wid}_arrays.npz")
        ct_mid = z["ct_mid_2d"].astype(np.float32)
        valid = ct_mid > 2.0
        d_in_rel = z["delta_nu_inner"].astype(np.float32) - z["delta_nu_mid"].astype(np.float32)
        d_out_rel = z["delta_nu_outer"].astype(np.float32) - z["delta_nu_mid"].astype(np.float32)
        vox = float(z["voxel_um"][0])
        rf = score_multilamina_normal_stack_ink(
            z["fus3_aligned_17"].astype(np.float32),
            z["ct_aligned_17"].astype(np.float32),
            nu_offsets_vx=z["rel_17"].astype(np.float32),
            delta_nu_inner_vx=d_in_rel,
            delta_nu_outer_vx=d_out_rel,
            sheet_curvature_inv_mm=z["kappa_inv_mm"].astype(np.float32),
            valid_mask=valid,
            voxel_um=vox,
            splat_fwhm_um=68.0,
            method="H7B-4",
        )
        rs = score_multilamina_normal_stack_ink(
            z["soft_aligned_17"].astype(np.float32),
            z["ct_aligned_17"].astype(np.float32),
            nu_offsets_vx=z["rel_17"].astype(np.float32),
            delta_nu_inner_vx=d_in_rel,
            delta_nu_outer_vx=d_out_rel,
            sheet_curvature_inv_mm=z["kappa_inv_mm"].astype(np.float32),
            valid_mask=valid,
            voxel_um=vox,
            splat_fwhm_um=68.0,
            method="H7B-4",
        )
        partb_h7b4_rows.append(
            {
                "window_id": wid,
                "scroll": w["scroll"],
                "gt_class": int(w["gt_class"]),
                "h7b4_fus3": round(float(rf.h5b4_score), 5),
                "h7b4_fus3_base": round(float(rf.base_h5b2_score), 5),
                "h7b4_fus3_blis": round(float(rf.blister_dome_penalty), 4),
                "h7b4_fus3_fold": round(float(rf.fold_halo_penalty), 4),
                "h7b4_fus3_uni": round(float(rf.normal_unimodality_score), 4),
                "h7b4_soft": round(float(rs.h5b4_score), 5),
                "h7b4_soft_base": round(float(rs.base_h5b2_score), 5),
            }
        )

    y8 = np.array([r["gt_class"] for r in partb_h7b4_rows], dtype=np.int32)
    f8 = np.array([r["h7b4_fus3"] for r in partb_h7b4_rows], dtype=np.float32)
    s8 = np.array([r["h7b4_soft"] for r in partb_h7b4_rows], dtype=np.float32)

    # Evaluate H7C-3 on the 6 archived Wave-6 unread controls (arrays are already LS-calibrated [0, 1])
    w6_pub = json.loads((repo_root / "reports" / "phase4_wave6" / "p4_wave6_public_aggregate.json").read_text(encoding="utf-8"))
    w6_dir = repo_root / "data" / "phase3_3d_scout" / "wave6_zooms"
    w6_h7c3_rows: list[dict[str, Any]] = []
    for tid, wm in w6_pub["windows"].items():
        z = np.load(w6_dir / f"private_wave6_zoom_{tid}_arrays.npz")
        ct_mid = z["ct_mid_2d"].astype(np.float32)
        valid = ct_mid > 2.0
        vox = float(z["voxel_um"][0]) if np.ndim(z["voxel_um"]) > 0 else float(z["voxel_um"])
        rv3 = z["rv3_thin"].astype(np.float32)
        adp = z["adapters_thin"].astype(np.float32)
        r_c3 = fuse_rank_preserving_epistemic_3reader(
            [rv3, adp, adp],
            valid_mask=valid,
            ls_floors=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
            voxel_um=vox,
            method="H7C-3",
        )
        p_c3 = np.asarray(r_c3.consensus_prob, dtype=np.float32)
        h5b2_c3 = float(score_greek_column_hotspot(p_c3, ct_mid, valid, voxel_um=vox, mode="probe", method="H5B-2").hotspot_score)
        vals = p_c3[valid]
        w6_h7c3_rows.append(
            {
                "window_id": tid,
                "scroll": wm["scroll"],
                "role": wm["role"],
                "h5b2_fus3_thin": float(wm["h5b2_fusion3_thin"]),
                "h5b2_h7c3_thin": round(h5b2_c3, 5),
                "h7c3_p99": round(float(np.percentile(vals, 99.0)), 4),
                "h7c3_frac_ge_05": round(float(np.mean(vals >= 0.5)), 6),
                "mean_rogue_damper": round(float(r_c3.diagnostics["mean_rogue_damper"]), 4),
            }
        )

    out_doc = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "stage0_32cube_gate": {
            "variants_t4_soft50_air88": metrics_32,
            "h5b2_real_scroll_validation": h5b2_sheet_summary,
        },
        "part_b_8window_h7b4": {
            "fus3_roc_auc": round(float(roc_auc(y8, f8)), 4),
            "fus3_pos_mean": round(float(f8[y8 == 1].mean()), 5),
            "fus3_neg_mean": round(float(f8[y8 == 0].mean()), 5),
            "fus3_ratio": round(float(f8[y8 == 1].mean()) / max(float(f8[y8 == 0].mean()), 1e-6), 2),
            "soft_roc_auc": round(float(roc_auc(y8, s8)), 4),
            "soft_pos_mean": round(float(s8[y8 == 1].mean()), 5),
            "soft_pos_min": round(float(s8[y8 == 1].min()), 5),
            "soft_neg_max": round(float(s8[y8 == 0].max()), 5),
            "soft_ratio": round(float(s8[y8 == 1].mean()) / max(float(s8[y8 == 0].mean()), 1e-6), 2),
            "windows": partb_h7b4_rows,
        },
        "wave6_6window_controls_h7c3": w6_h7c3_rows,
    }
    args.out_json.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    print(f"[w7b-s1] COMPLETE in {out_doc['elapsed_sec']}s -> {args.out_json}", flush=True)
    print(f"[w7b-s1] H7B-4 8-win: Fus3 AUC={out_doc['part_b_8window_h7b4']['fus3_roc_auc']} ({out_doc['part_b_8window_h7b4']['fus3_ratio']}x) | Soft AUC={out_doc['part_b_8window_h7b4']['soft_roc_auc']} ({out_doc['part_b_8window_h7b4']['soft_ratio']}x)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
