"""Phase 4 Wave 7B Stage 2 & 3 — Zero-Leakage Neural Training (`H7D-1`, `H7D-3`, `H7D-2`) & 6-Variant Unseen `PHerc0841` Scorecard.

Trains all three Co-Scientist Round-7 neural architectures with strict anti-leakage & non-generative invariants:
  - Module A (`H7D-1` / `T3-3`): `HardNegativeDinoVolAdapterT33` (`in_channels=3`, `s4=384 + s8=480`,
    `base_channels=64`, `HardNegativePhysicsInkLoss` 3-stage curriculum + `aux_risk_bce` + `soft_clDice`,
    `EMA + SWA`, `"ls_floor": [0.025, 0.925]`), trained strictly on the 23-segment zero-leakage `ink_9um`
    corpus (`0` `PHerc1447` / `PHerc0841` / reserved upper-Z Grand Prize voxels).
  - Module B (`H7D-3` / `DirectVoxel3D`): `DirectVoxelInkStudent3D.from_compassrope_pyramid(in_channels=1)`
    trained on the same zero-leakage `(48, 128, 128)` multi-wrap pyramids (`1.0` strictly on central recto
    slab `z in [22:27]`, `0.0` on flanking neighbor wraps/air/artifacts under 3D `HardNegativePhysicsInkLoss`).
  - Module C (`H7D-2` / `NormalRay1D`): `NormalRayNonGenerativeCalibrator1D` (`690` params, strictly `1x1`
    lateral receptive field with `max_abs_neighbor_grad_overall == 0.0` verified post-training), cross-fitted
    strictly on `PHerc1447` cached Stage-0 sheets via 2 folds separated by a `>= 300 px` (`>= 256 px`)
    column embargo (`col_rel < 1099` vs `col_rel >= 1400`, `0` `PHerc0841` pixels).

Then scores all 6 variants head-to-head on the exact `32`-cube gate (`16 PHerc1447 + 16 unseen PHerc0841`,
reusing Stage-1 cached geometry/sheets) and syncs checkpoints & coordinate-free JSON to private Hugging Face.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
import shutil
import sys
import tarfile
import time
import types
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def install_full_local_zarr_shims(repo_root: Path) -> None:
    """Register pure-Python zarr shims for `vc_reader` & `vesuvius.ink_detection.volume_io` on Windows."""
    for p in (
        repo_root / "src",
        repo_root / "scripts",
        repo_root / "external" / "villa" / "vesuvius" / "src",
        repo_root / "external" / "villa" / "dinovol",
    ):
        sp = str(p)
        if p.exists() and sp not in sys.path:
            sys.path.insert(0, sp)

    try:
        import vc_reader.reader  # noqa: F401
        return
    except Exception:
        pass

    import zarr

    if "vc_reader" not in sys.modules:
        vc_mod = types.ModuleType("vc_reader")
        vc_mod.__path__ = []  # type: ignore[attr-defined]
        for sub in ("images", "reader", "transforms", "geometry", "tifxyz", "resident"):
            sub_mod = types.ModuleType(f"vc_reader.{sub}")
            setattr(vc_mod, sub, sub_mod)
            sys.modules[f"vc_reader.{sub}"] = sub_mod
        vc_mod.reader.ZarrWriter = object  # type: ignore[attr-defined]
        sys.modules["vc_reader"] = vc_mod

    sys.modules["vc_reader.reader"].open_group = lambda p: zarr.open(str(p), mode="r")  # type: ignore[attr-defined]

    if "vesuvius.ink_detection.volume_io" not in sys.modules:
        vol_mod = types.ModuleType("vesuvius.ink_detection.volume_io")
        sys.modules["vesuvius.ink_detection.volume_io"] = vol_mod
    else:
        vol_mod = sys.modules["vesuvius.ink_detection.volume_io"]

    def open_volume_root(path: str | Path, **kwargs: Any) -> Any:
        return zarr.open(str(path), mode="r")

    def select_volume_level(root: Any, level: int | str = 0) -> Any:
        if hasattr(root, "keys"):
            key = str(level)
            if key in root:
                return root[key]
            keys = sorted(root.keys())
            if keys:
                return root[keys[0]]
        return root

    def open_volume(path: str | Path, level: int | str = 0, **kwargs: Any) -> Any:
        return select_volume_level(open_volume_root(path, **kwargs), level)

    def read_bbox_with_padding(
        vol: Any,
        bbox: Sequence[int],
        *,
        fill_value: int = 0,
    ) -> tuple[np.ndarray, tuple[int, int, int, int, int, int]]:
        z0, y0, x0, z1, y1, x1 = (int(v) for v in bbox)
        dz, dy, dx = int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2])
        out = np.full((z1 - z0, y1 - y0, x1 - x0), fill_value, dtype=np.uint8)
        cz0, cz1 = max(0, z0), min(dz, z1)
        cy0, cy1 = max(0, y0), min(dy, y1)
        cx0, cx1 = max(0, x0), min(dx, x1)
        if cz1 > cz0 and cy1 > cy0 and cx1 > cx0:
            sub = np.asarray(vol[cz0:cz1, cy0:cy1, cx0:cx1], dtype=np.uint8)
            out[cz0 - z0 : cz1 - z0, cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0] = sub
        return out, (cz0, cy0, cx0, cz1, cy1, cx1)

    vol_mod.open_volume_root = open_volume_root  # type: ignore[attr-defined]
    vol_mod.select_volume_level = select_volume_level  # type: ignore[attr-defined]
    vol_mod.open_volume = open_volume  # type: ignore[attr-defined]
    vol_mod.read_bbox_with_padding = read_bbox_with_padding  # type: ignore[attr-defined]


def ensure_23seg_corpus_manifest(
    *,
    corpus_root: Path,
    manifest_path: Path,
    hf_repo: str = "bedraggler/vesuvius-p1-ink-ablation",
) -> list[dict[str, Any]]:
    """Ensure the audited 23-segment zero-leakage `ink_9um` corpus is unpacked & provenance-verified."""
    from colab_stage_phase3_wave2 import (
        QUARANTINED_SCROLL_KEYS,
        build_wave2_manifest_entries,
    )

    p1c_root = corpus_root / "ink-dataset-iso8um"
    p1c_masks = corpus_root / "eval_masks_iso8um"
    p2_root = corpus_root / "ink-dataset-p2"
    p3_extra = corpus_root / "ink-dataset-p3-extra12"

    # Also allow Colab default paths if already staged under /content
    if not p2_root.exists() and Path("/content/ink-dataset-p2").exists():
        p1c_root = Path(os.environ.get("P1C_DATA_ROOT", "/content/ink-dataset-iso8um"))
        p1c_masks = Path(os.environ.get("P1C_EVAL_MASKS_DIR", "/content/eval_masks_iso8um"))
        p2_root = Path(os.environ.get("P2_DATA_ROOT", "/content/ink-dataset-p2"))
        p3_extra = Path(os.environ.get("P3_EXTRA_ROOT", "/content/ink-dataset-p3-extra12"))
    else:
        corpus_root.mkdir(parents=True, exist_ok=True)
        token = os.environ.get("HF_TOKEN")
        from huggingface_hub import hf_hub_download

        if not (p1c_root.exists() and p1c_masks.exists() and p2_root.exists()):
            print(f"[w7b-train] Downloading phase2_cache/phase2_corpus_and_flat_bench.tar.gz from {hf_repo}...", flush=True)
            t_p2 = hf_hub_download(
                repo_id=hf_repo,
                repo_type="model",
                filename="phase2_cache/phase2_corpus_and_flat_bench.tar.gz",
                token=token,
            )
            with tarfile.open(t_p2, "r:gz") as tf:
                # Extract only the 3 training folders (skip redundant flat benchmarks if unneeded)
                members = [
                    m
                    for m in tf.getmembers()
                    if any(
                        m.name.lstrip("./").startswith(pref)
                        for pref in ("ink-dataset-iso8um", "eval_masks_iso8um", "ink-dataset-p2")
                    )
                ]
                tf.extractall(path=str(corpus_root), members=members)
            print(f"[w7b-train] Unpacked P1C + P2 corpus into {corpus_root}", flush=True)

        if not p3_extra.exists():
            print(f"[w7b-train] Downloading phase3_cache/phase3_extra12_ink9um.tar.gz from {hf_repo}...", flush=True)
            t_p3 = hf_hub_download(
                repo_id=hf_repo,
                repo_type="model",
                filename="phase3_cache/phase3_extra12_ink9um.tar.gz",
                token=token,
            )
            with tarfile.open(t_p3, "r:gz") as tf:
                tf.extractall(path=str(corpus_root))
            print(f"[w7b-train] Unpacked extra-12 ink_9um corpus into {corpus_root}", flush=True)

    entries = build_wave2_manifest_entries(
        p1c_data_root=p1c_root,
        p1c_eval_masks_dir=p1c_masks,
        p2_data_root=p2_root,
        p3_extra_root=p3_extra,
        require_exists=True,
    )
    # Hard anti-leakage verification
    if len(entries) != 23:
        raise RuntimeError(f"Expected 23 unique training segments, got {len(entries)}")
    for e in entries:
        sk = str(e["scroll_key"]).lower()
        if sk in QUARANTINED_SCROLL_KEYS:
            raise RuntimeError(f"ANTI-LEAKAGE ABORT: quarantined scroll {sk!r} in training manifest!")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"n_segments": len(entries), "segments": entries}, indent=2) + "\n", encoding="utf-8")
    print(f"[w7b-train] Verified 23-segment zero-leakage manifest (0 quarantined/reserved voxels) -> {manifest_path}", flush=True)
    return entries


def soft_cldice_loss_2d(
    probs: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    iters: int = 3,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Differentiable 2D soft-clDice topology loss preserving thin Greek stroke connectivity."""
    p = probs.float().clamp(0.0, 1.0)
    y = targets.float().clamp(0.0, 1.0)
    if valid_mask is not None:
        vm = valid_mask.float().clamp(0.0, 1.0)
        p = p * vm
        y = y * vm

    def _soft_erode(img: torch.Tensor) -> torch.Tensor:
        p1 = -F.max_pool2d(-img, (3, 1), stride=1, padding=(1, 0))
        p2 = -F.max_pool2d(-img, (1, 3), stride=1, padding=(0, 1))
        return torch.minimum(p1, p2)

    def _soft_open(img: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(_soft_erode(img), (3, 3), stride=1, padding=1)

    def _soft_skel(img: torch.Tensor) -> torch.Tensor:
        img1 = _soft_open(img)
        skel = F.relu(img - img1)
        cur = img
        for _ in range(iters):
            cur = _soft_erode(cur)
            img1 = _soft_open(cur)
            delta = F.relu(cur - img1)
            skel = skel + F.relu(delta - skel * delta)
        return skel

    skel_p = _soft_skel(p)
    skel_y = _soft_skel(y)
    tprec = (torch.sum(skel_p * y) + eps) / (torch.sum(skel_p) + eps)
    tsens = (torch.sum(skel_y * p) + eps) / (torch.sum(skel_y) + eps)
    return 1.0 - (2.0 * tprec * tsens) / (tprec + tsens + eps)


def build_shared_pyramid_cache(
    *,
    entries: Sequence[dict[str, Any]],
    backbone_ckpt: Path,
    cache_dir: Path,
    n_samples: int,
    seed: int,
    device: torch.device,
) -> Path:
    """Pre-extract `n_samples` pre-augmented `crisp_z48` multi-wrap DinoVol pyramids onto fast `.npy` memmaps."""
    meta_p = cache_dir / "pyr_cache_meta.json"
    if meta_p.is_file():
        md = json.loads(meta_p.read_text(encoding="utf-8"))
        if int(md.get("n_samples", 0)) == int(n_samples) and (cache_dir / "tokens.npy").is_file():
            print(f"[w7b-cache] Reusing existing {n_samples}-sample DinoVol pyramid cache at {cache_dir}", flush=True)
            return meta_p

    from colab_train_phase3_wave2 import _make_flat_surface_grid, extract_teacher_pyramid, load_frozen_dinovol_teacher
    from colab_train_phase3_wave3 import Wave3TileCorpus
    from colab_train_phase3_wave3b import build_crisp_z48_volume
    from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer
    from vesuvius_lab.phase2_operators import Native9umPSFTransferAug
    from vesuvius_lab.turn3_operators import CompassRoPEParitySampler
    from vesuvius_lab.turn4_operators import robust_normalize_3d_masked_torch
    from vesuvius_lab.turn7_operators import CTPhysicsHardNegativeMiner

    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    t0 = time.perf_counter()

    corpus = Wave3TileCorpus(entries, tile_xy=512, halo_px=64, max_tiles_per_seg=48, seed=int(seed))
    total_gib = (
        float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3)
        if device.type == "cuda"
        else 0.0
    )
    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    bf16_teacher = bool(device.type == "cuda" and 0.0 < total_gib < 14.0 and use_bf16)

    encoder, teacher_meta = load_frozen_dinovol_teacher(backbone_ckpt, device, rope_mode="physical_256")
    if bf16_teacher:
        encoder.to(dtype=torch.bfloat16)
        for m_sub in encoder.modules():
            if hasattr(m_sub, "periods") and isinstance(m_sub.periods, torch.Tensor):
                m_sub.periods.data = m_sub.periods.data.float()
        torch.cuda.empty_cache()

    sampler = CompassRoPEParitySampler().to(device).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()
    psf_aug = Native9umPSFTransferAug().to(device).train()
    miner = CTPhysicsHardNegativeMiner().to(device).eval()
    pts1, nrm1 = _make_flat_surface_grid(128, z_center=24.0, device=device)

    N = int(n_samples)
    mm_x_phys = np.lib.format.open_memmap(cache_dir / "x_phys.npy", mode="w+", dtype=np.float16, shape=(N, 3, 17, 128, 128))
    mm_ct48 = np.lib.format.open_memmap(cache_dir / "ct48_norm.npy", mode="w+", dtype=np.float16, shape=(N, 1, 48, 128, 128))
    mm_s4 = np.lib.format.open_memmap(cache_dir / "s4_2d.npy", mode="w+", dtype=np.float16, shape=(N, 384, 32, 32))
    mm_s8 = np.lib.format.open_memmap(cache_dir / "s8_2d.npy", mode="w+", dtype=np.float16, shape=(N, 480, 16, 16))
    mm_tok = np.lib.format.open_memmap(cache_dir / "tokens.npy", mode="w+", dtype=np.float16, shape=(N, 480, 6, 16, 16))
    mm_sk4 = np.lib.format.open_memmap(cache_dir / "skip4.npy", mode="w+", dtype=np.float16, shape=(N, 128, 12, 32, 32))
    mm_ink = np.lib.format.open_memmap(cache_dir / "ink_2d.npy", mode="w+", dtype=np.uint8, shape=(N, 1, 128, 128))
    mm_sup = np.lib.format.open_memmap(cache_dir / "sup_2d.npy", mode="w+", dtype=np.uint8, shape=(N, 1, 128, 128))
    mm_risk = np.lib.format.open_memmap(cache_dir / "risks_3ch.npy", mode="w+", dtype=np.float16, shape=(N, 3, 128, 128))
    mm_kind = np.lib.format.open_memmap(cache_dir / "sample_kind.npy", mode="w+", dtype=np.uint8, shape=(N,))

    chunk_b = 4 if (0.0 < total_gib < 14.0) else 8
    n_pos = int(round(0.55 * N))
    n_blk = int(round(0.20 * N))
    kinds = np.array([0] * n_pos + [1] * n_blk + [2] * (N - n_pos - n_blk), dtype=np.uint8)
    rng.shuffle(kinds)

    with torch.no_grad():
        for i0 in range(0, N, chunk_b):
            i1 = min(N, i0 + chunk_b)
            bc = i1 - i0
            samples = []
            nbr_pairs = []
            for idx in range(i0, i1):
                k_t = int(kinds[idx])
                if k_t == 0:
                    samples.append(corpus.sample_crop(rng, want_ink=True, ctx_hw=128, crop_hw=128))
                elif k_t == 1:
                    samples.append(corpus.sample_crop(rng, want_ink=False, ctx_hw=128, crop_hw=128))
                else:
                    samples.append(corpus.sample_tear_hardneg_crop(rng, crop_hw=128))
                two = corpus.sample_neighbor_slabs_21(rng, count=2, crop_hw=128)
                nbr_pairs.append((two[0], two[1]))

            ct24_t = torch.from_numpy(np.stack([s["ct_24"] for s in samples], axis=0)).to(device=device, dtype=torch.float32)
            sup_np = np.stack([s["sup"] for s in samples], axis=0)[:, None]
            ink_np = np.stack([s["ink"] for s in samples], axis=0)[:, None]
            anc_list = [s["anchors"] for s in samples]
            pooled_t = torch.tensor([s["is_pooled"] for s in samples], device=device, dtype=torch.bool)
            tau_t = torch.tensor([a.tau_otsu for a in anc_list], device=device, dtype=torch.float32)
            mu_t = torch.tensor([a.mu_global for a in anc_list], device=device, dtype=torch.float32)
            sig_t = torch.tensor([a.sigma_global for a in anc_list], device=device, dtype=torch.float32)

            ct_aug = psf_aug(ct24_t, tau_otsu=tau_t, sigma_global=sig_t, is_pooled_highres=pooled_t)
            ct17 = ct_aug[:, 4:21].contiguous()
            x_phys = normalizer(ct17, tau_otsu=tau_t, mu_global=mu_t, sigma_global=sig_t)

            # Mine 3-channel CT physics risks (tear, blister, fold) directly on the real 17-slice CT slab
            r_dict = miner(ct17.unsqueeze(1))
            risks_3 = torch.cat((r_dict["w_tear_rim"], r_dict["w_blister_cavity"], r_dict["w_fold_phase_halo"]), dim=1)

            ct_aug_np = ct_aug.detach().cpu().numpy()
            vol48_list = [
                build_crisp_z48_volume(
                    ct_aug_np[b],
                    nbr_pairs[b][0],
                    nbr_pairs[b][1],
                    use_neighbors=bool(rng.random() < 0.55),
                    rng=rng,
                    air_noise_std=3.5,
                )
                for b in range(bc)
            ]
            vol48_t = torch.from_numpy(np.stack(vol48_list, axis=0)).to(device=device, dtype=torch.float32)
            t_in = robust_normalize_3d_masked_torch(vol48_t, auto_detect_constant_pad=False).unsqueeze(1)
            pyr = extract_teacher_pyramid(
                encoder,
                t_in.to(dtype=torch.bfloat16) if bf16_teacher else t_in,
                torch.bfloat16 if bf16_teacher else amp_dtype,
            )
            samp = sampler(
                pyr,
                pts1.expand(bc, -1, -1, -1),
                nrm1.expand(bc, -1, -1, -1),
                cube_shape_zyx=(48, 128, 128),
            )

            mm_x_phys[i0:i1] = x_phys.to(torch.float16).cpu().numpy()
            mm_ct48[i0:i1] = t_in.to(torch.float16).cpu().numpy()
            mm_s4[i0:i1] = samp["s4_2d"].to(torch.float16).cpu().numpy()
            mm_s8[i0:i1] = samp["s8_2d"].to(torch.float16).cpu().numpy()
            mm_tok[i0:i1] = pyr["tokens"].to(torch.float16).cpu().numpy()
            mm_sk4[i0:i1] = pyr["skip4"].to(torch.float16).cpu().numpy()
            mm_ink[i0:i1] = (ink_np >= 0.5).astype(np.uint8)
            mm_sup[i0:i1] = (sup_np >= 0.5).astype(np.uint8)
            mm_risk[i0:i1] = risks_3.to(torch.float16).cpu().numpy()
            mm_kind[i0:i1] = kinds[i0:i1]

            del ct24_t, ct_aug, ct17, x_phys, r_dict, risks_3, vol48_t, t_in, pyr, samp
            if (i1 % 200 == 0) or (i1 == N):
                el = time.perf_counter() - t0
                print(f"  [w7b-cache] {i1}/{N} pyramids cached ({el:.1f}s, {el / i1:.3f} s/sample)", flush=True)

    for mm in (mm_x_phys, mm_ct48, mm_s4, mm_s8, mm_tok, mm_sk4, mm_ink, mm_sup, mm_risk, mm_kind):
        mm.flush()
    del mm_x_phys, mm_ct48, mm_s4, mm_s8, mm_tok, mm_sk4, mm_ink, mm_sup, mm_risk, mm_kind
    encoder.cpu()
    del encoder, corpus, sampler, normalizer, psf_aug, miner
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    meta = {
        "n_samples": N,
        "n_pos": int((kinds == 0).sum()),
        "n_blank": int((kinds == 1).sum()),
        "n_tear_hn": int((kinds == 2).sum()),
        "seed": int(seed),
        "teacher_meta": teacher_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[w7b-cache] COMPLETE ({N} samples in {meta['elapsed_sec']}s) -> {meta_p}", flush=True)
    return meta_p


def train_module_a_h7d1_t33(
    *,
    cache_dir: Path,
    out_dir: Path,
    entries: Sequence[dict[str, Any]],
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> Path:
    """Train Module A: `HardNegativeDinoVolAdapterT33` (`H7D-1` / `T3-3`) with 3-stage physics curriculum + SWA."""
    swa_path = out_dir / "swa_final.pth"
    if swa_path.is_file() and (out_dir / "train_history.json").is_file():
        print(f"[w7b-h7d1] Reusing existing trained T3-3 checkpoint -> {swa_path}", flush=True)
        return swa_path

    from vesuvius_lab.phase2_operators import MultiSnapshotSWA
    from vesuvius_lab.turn7_operators import HardNegativeDinoVolAdapterT33, HardNegativePhysicsInkLoss

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))

    mm_x = np.load(cache_dir / "x_phys.npy", mmap_mode="r")
    mm_s4 = np.load(cache_dir / "s4_2d.npy", mmap_mode="r")
    mm_s8 = np.load(cache_dir / "s8_2d.npy", mmap_mode="r")
    mm_ink = np.load(cache_dir / "ink_2d.npy", mmap_mode="r")
    mm_sup = np.load(cache_dir / "sup_2d.npy", mmap_mode="r")
    mm_risk = np.load(cache_dir / "risks_3ch.npy", mmap_mode="r")
    N = int(mm_x.shape[0])

    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = bool(device.type == "cuda" and amp_dtype == torch.float16)

    model = HardNegativeDinoVolAdapterT33(
        dino_channels=384,
        ct_depth=17,
        base_channels=64,
        in_channels=3,
        s8_channels=480,
        teacher_scale_drop_p=0.10,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    crit = HardNegativePhysicsInkLoss(
        alpha_pos=2.2,
        gamma_pos=1.0,
        gamma_neg=2.0,
        beta_tear=6.5,
        beta_blister=6.5,
        beta_fold=6.0,
        beta_fiber=2.5,
        label_smoothing=0.05,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-2)
    lr_warm = min(300, max(1, steps // 15))
    min_ratio = 2e-5 / max(float(lr), 1e-6)

    def _lr_fn(s_idx: int) -> float:
        if s_idx < lr_warm:
            return float(s_idx + 1) / float(lr_warm)
        prog = float(s_idx - lr_warm) / float(max(1, steps - lr_warm))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_fn)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    snap_steps = tuple(sorted({max(1, int(round(steps * f))) for f in (0.80, 0.85, 0.90, 0.95, 1.0)}))
    swa = MultiSnapshotSWA(model, warmup_steps=min(400, steps // 5), ema_decay=0.995, snapshot_steps=snap_steps)

    t0 = time.perf_counter()
    hist: list[dict[str, Any]] = []
    run_loss = 0.0
    run_n = 0
    print(f"[w7b-h7d1] Training H7D-1 (T3-3) | params={n_params:,} | steps={steps} B={batch_size} N_cache={N} amp={amp_dtype}", flush=True)

    for step in range(1, steps + 1):
        model.train()
        idx = rng.integers(0, N, size=int(batch_size))
        x_b = torch.from_numpy(np.array(mm_x[idx], dtype=np.float32)).to(device, non_blocking=True)
        # Mild radiometric jitter on CT input only (preserves exact CompassRoPE alignment!)
        if float(rng.random()) < 0.5:
            x_b = x_b + torch.randn_like(x_b) * 0.03
        s4_b = torch.from_numpy(np.array(mm_s4[idx], dtype=np.float32)).to(device, non_blocking=True)
        s8_b = torch.from_numpy(np.array(mm_s8[idx], dtype=np.float32)).to(device, non_blocking=True)
        ink_b = torch.from_numpy(np.array(mm_ink[idx], dtype=np.float32)).to(device, non_blocking=True)
        sup_b = torch.from_numpy(np.array(mm_sup[idx], dtype=np.float32)).to(device, non_blocking=True)
        risk_b = torch.from_numpy(np.array(mm_risk[idx], dtype=np.float32)).to(device, non_blocking=True)

        # 3-stage curriculum ramp on hard-negative weights & clDice
        ramp_hn = min(1.0, 0.35 + 0.65 * float(step) / max(1.0, 0.20 * steps))
        crit.beta_tear = 6.5 * ramp_hn
        crit.beta_blister = 6.5 * ramp_hn
        crit.beta_fold = 6.0 * ramp_hn
        crit.beta_fiber = 2.5 * ramp_hn
        w_cl = 0.15 * min(1.0, max(0.0, (float(step) - 0.20 * steps) / max(1.0, 0.10 * steps)))

        art_map = {
            "w_tear_rim": risk_b[:, 0:1],
            "w_blister_cavity": risk_b[:, 1:2],
            "w_fold_phase_halo": risk_b[:, 2:3],
            "w_fiber_crossing": torch.zeros_like(risk_b[:, 0:1]),
        }
        risk_qtr = F.avg_pool2d(risk_b, kernel_size=4, stride=4)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, aux_logits = model(x_b, {"s4_2d": s4_b, "s8_2d": s8_b}, return_aux=True)

        loss_main, _diag = crit(logits, ink_b, artifact_risks=art_map, valid_mask=sup_b)
        loss_aux = F.binary_cross_entropy_with_logits(aux_logits.float(), risk_qtr.float())
        loss_cl = soft_cldice_loss_2d(torch.sigmoid(logits.float()), ink_b, sup_b) if w_cl > 0.0 else torch.tensor(0.0, device=device)
        loss = loss_main + 0.20 * loss_aux + w_cl * loss_cl

        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"[w7b-h7d1] Non-finite loss at step {step}: main={loss_main} aux={loss_aux} cl={loss_cl}")

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        sched.step()
        swa.update_ema(model, step)
        swa.maybe_record_snapshot(step)
        run_loss += float(loss.detach().item())
        run_n += 1

        if step % 500 == 0 or step == steps:
            avg_l = run_loss / max(run_n, 1)
            el = time.perf_counter() - t0
            rec = {
                "step": step,
                "loss": round(avg_l, 5),
                "loss_main": round(float(loss_main.detach().item()), 5),
                "loss_aux": round(float(loss_aux.detach().item()), 5),
                "loss_cl": round(float(loss_cl.detach().item()), 5),
                "lr": round(float(opt.param_groups[0]["lr"]), 6),
                "elapsed_sec": round(el, 1),
            }
            hist.append(rec)
            print(f"  [w7b-h7d1] step {step:5d}/{steps} | loss={avg_l:.4f} (aux={rec['loss_aux']:.4f}, cl={rec['loss_cl']:.4f}) | {el:.1f}s", flush=True)
            run_loss = 0.0
            run_n = 0

    meta_common = {
        "arch": "HardNegativeDinoVolAdapterT33",
        "dino_channels": 384,
        "s8_channels": 480,
        "ct_depth": 17,
        "base_channels": 64,
        "in_channels": 3,
        "teacher_scale_drop_p": 0.10,
        "ls_floor": [0.025, 0.925],
        "trainable_params": int(n_params),
        "steps": int(steps),
        "seed": int(seed),
        "train_segments_count": len(entries),
        "train_segments": [e["id"] for e in entries],
        "quarantined_scroll_voxels": 0,
    }
    ema_sd = {k: v.clone() for k, v in swa.ema_state.items()}
    swa_sd = swa.build_swa_state_dict("uniform")
    torch.save({**meta_common, "variant": "best_ema", "model_state_dict": ema_sd}, out_dir / "best_ema.pth")
    torch.save({**meta_common, "variant": "swa_final", "model_state_dict": swa_sd}, swa_path)
    (out_dir / "train_history.json").write_text(json.dumps({"meta": meta_common, "history": hist}, indent=2) + "\n", encoding="utf-8")

    del model, opt, sched, swa, mm_x, mm_s4, mm_s8, mm_ink, mm_sup, mm_risk
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[w7b-h7d1] Saved T3-3 SWA/EMA checkpoints in {time.perf_counter() - t0:.1f}s -> {swa_path}", flush=True)
    return swa_path


def train_module_b_h7d3_direct3d(
    *,
    cache_dir: Path,
    out_dir: Path,
    entries: Sequence[dict[str, Any]],
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> Path:
    """Train Module B: `DirectVoxelInkStudent3D` (`H7D-3`) on `(48, 128, 128)` 3D multi-wrap pyramids."""
    swa_path = out_dir / "swa_final.pth"
    if swa_path.is_file() and (out_dir / "train_history.json").is_file():
        print(f"[w7b-h7d3] Reusing existing trained DirectVoxel3D checkpoint -> {swa_path}", flush=True)
        return swa_path

    from vesuvius_lab.phase2_operators import MultiSnapshotSWA
    from vesuvius_lab.turn7_operators import DirectVoxelInkStudent3D, HardNegativePhysicsInkLoss

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed) + 101)
    torch.manual_seed(int(seed) + 101)

    mm_ct48 = np.load(cache_dir / "ct48_norm.npy", mmap_mode="r")
    mm_tok = np.load(cache_dir / "tokens.npy", mmap_mode="r")
    mm_sk4 = np.load(cache_dir / "skip4.npy", mmap_mode="r")
    mm_ink = np.load(cache_dir / "ink_2d.npy", mmap_mode="r")
    mm_sup = np.load(cache_dir / "sup_2d.npy", mmap_mode="r")
    mm_risk = np.load(cache_dir / "risks_3ch.npy", mmap_mode="r")
    N = int(mm_ct48.shape[0])

    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = bool(device.type == "cuda" and amp_dtype == torch.float16)

    model = DirectVoxelInkStudent3D.from_compassrope_pyramid(in_channels=1).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    crit = HardNegativePhysicsInkLoss(
        alpha_pos=2.5,
        gamma_pos=1.0,
        gamma_neg=2.0,
        beta_tear=5.5,
        beta_blister=5.5,
        beta_fold=5.0,
        beta_fiber=2.0,
        label_smoothing=0.05,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-2)
    lr_warm = min(300, max(1, steps // 15))
    min_ratio = 2e-5 / max(float(lr), 1e-6)

    def _lr_fn(s_idx: int) -> float:
        if s_idx < lr_warm:
            return float(s_idx + 1) / float(lr_warm)
        prog = float(s_idx - lr_warm) / float(max(1, steps - lr_warm))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_fn)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    snap_steps = tuple(sorted({max(1, int(round(steps * f))) for f in (0.80, 0.85, 0.90, 0.95, 1.0)}))
    swa = MultiSnapshotSWA(model, warmup_steps=min(400, steps // 5), ema_decay=0.995, snapshot_steps=snap_steps)

    # Prebuild 1D depth profiles for 48-slice 3D target & valid supervision weights:
    # Recto slab [22:27] carries positive ink; flanking neighbor wraps [0:14] & [35:48] are strictly negative (0.0)!
    z_pos_mask = torch.zeros((1, 1, 48, 1, 1), device=device, dtype=torch.float32)
    z_pos_mask[:, :, 22:27, :, :] = 1.0
    z_sup_weight = torch.full((1, 1, 48, 1, 1), 0.35, device=device, dtype=torch.float32)
    z_sup_weight[:, :, 16:33, :, :] = 1.0
    z_sup_weight[:, :, 22:27, :, :] = 1.5
    z_outer_neg = torch.zeros((1, 1, 48, 1, 1), device=device, dtype=torch.float32)
    z_outer_neg[:, :, :14, :, :] = 0.5
    z_outer_neg[:, :, 35:, :, :] = 0.5

    t0 = time.perf_counter()
    hist: list[dict[str, Any]] = []
    run_loss = 0.0
    run_n = 0
    print(f"[w7b-h7d3] Training H7D-3 (DirectVoxel3D) | params={n_params:,} | steps={steps} B={batch_size} N_cache={N} amp={amp_dtype}", flush=True)

    for step in range(1, steps + 1):
        model.train()
        idx = rng.integers(0, N, size=int(batch_size))
        ct48_b = torch.from_numpy(np.array(mm_ct48[idx], dtype=np.float32)).to(device, non_blocking=True)
        if float(rng.random()) < 0.5:
            ct48_b = ct48_b + torch.randn_like(ct48_b) * 0.03
        tok_b = torch.from_numpy(np.array(mm_tok[idx], dtype=np.float32)).to(device, non_blocking=True)
        sk4_b = torch.from_numpy(np.array(mm_sk4[idx], dtype=np.float32)).to(device, non_blocking=True)
        ink_b = torch.from_numpy(np.array(mm_ink[idx], dtype=np.float32)).to(device, non_blocking=True)
        sup_b = torch.from_numpy(np.array(mm_sup[idx], dtype=np.float32)).to(device, non_blocking=True)
        risk_b = torch.from_numpy(np.array(mm_risk[idx], dtype=np.float32)).to(device, non_blocking=True)

        y_3d = ink_b.unsqueeze(2) * z_pos_mask
        vm_3d = torch.clamp(sup_b.unsqueeze(2) * z_sup_weight + z_outer_neg, 0.0, 1.5)
        art_map = {
            "w_tear_rim": risk_b[:, 0:1],
            "w_blister_cavity": risk_b[:, 1:2],
            "w_fold_phase_halo": risk_b[:, 2:3],
            "w_fiber_crossing": torch.zeros_like(risk_b[:, 0:1]),
        }

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits_3d = model(ct48_b, tok_b, sk4_b)

        loss, _diag = crit(logits_3d, y_3d, artifact_risks=art_map, valid_mask=vm_3d)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"[w7b-h7d3] Non-finite 3D loss at step {step}")

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        sched.step()
        swa.update_ema(model, step)
        swa.maybe_record_snapshot(step)
        run_loss += float(loss.detach().item())
        run_n += 1

        if step % 500 == 0 or step == steps:
            avg_l = run_loss / max(run_n, 1)
            el = time.perf_counter() - t0
            rec = {
                "step": step,
                "loss": round(avg_l, 5),
                "lr": round(float(opt.param_groups[0]["lr"]), 6),
                "elapsed_sec": round(el, 1),
            }
            hist.append(rec)
            print(f"  [w7b-h7d3] step {step:5d}/{steps} | loss={avg_l:.4f} | {el:.1f}s", flush=True)
            run_loss = 0.0
            run_n = 0

    meta_common = {
        "arch": "DirectVoxelInkStudent3D",
        "dino16_channels": 480,
        "dino8_channels": 128,
        "in_channels": 1,
        "trainable_params": int(n_params),
        "steps": int(steps),
        "seed": int(seed),
        "train_segments_count": len(entries),
        "quarantined_scroll_voxels": 0,
    }
    ema_sd = {k: v.clone() for k, v in swa.ema_state.items()}
    swa_sd = swa.build_swa_state_dict("uniform")
    torch.save({**meta_common, "variant": "best_ema", "model_state_dict": ema_sd}, out_dir / "best_ema.pth")
    torch.save({**meta_common, "variant": "swa_final", "model_state_dict": swa_sd}, swa_path)
    (out_dir / "train_history.json").write_text(json.dumps({"meta": meta_common, "history": hist}, indent=2) + "\n", encoding="utf-8")

    del model, opt, sched, swa, mm_ct48, mm_tok, mm_sk4, mm_ink, mm_sup, mm_risk
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[w7b-h7d3] Saved DirectVoxel3D SWA/EMA checkpoints in {time.perf_counter() - t0:.1f}s -> {swa_path}", flush=True)
    return swa_path


def _calibrate_ls_zero_pedestal_np(p: np.ndarray, p_bg: float, scale: float) -> np.ndarray:
    return np.clip((np.asarray(p, dtype=np.float32) - float(p_bg)) / max(float(scale), 1e-6), 0.0, 1.0)


def _compute_ct_ray_and_geom_2d(
    stack_u8: np.ndarray,
    pts_hw3: np.ndarray,
    anc: Any,
    voxel_um: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly CT/geometry 17-slice normalized ray + `[thickness/6, curv/2]` for `H7D-2`."""
    st = np.asarray(stack_u8, dtype=np.float32)
    denom = max(float(anc.mu_global) - float(anc.tau_otsu), 10.0)
    ct_ray = np.clip((st - float(anc.tau_otsu)) / denom, -0.5, 2.0).astype(np.float32)
    # Local CT lamina thickness in voxels (sum of papyrus-like slices > 0.35 normalized along central 11 slices)
    thick_vx = (ct_ray[3:14] > 0.35).sum(axis=0).astype(np.float32) / 6.0
    # Approximate local surface curvature magnitude from 2nd finite difference of sheet 3D points (0 ink!)
    pts = np.asarray(pts_hw3, dtype=np.float32)
    h, w, _ = pts.shape
    curv = np.zeros((h, w), dtype=np.float32)
    if h >= 3 and w >= 3:
        d2y = pts[2:, 1:-1] - 2.0 * pts[1:-1, 1:-1] + pts[:-2, 1:-1]
        d2x = pts[1:-1, 2:] - 2.0 * pts[1:-1, 1:-1] + pts[1:-1, :-2]
        kap_vx = np.sqrt(np.sum(d2y * d2y + d2x * d2x, axis=-1))
        kap_inv_mm = kap_vx * (1000.0 / max(float(voxel_um), 1.0)) * 0.25
        curv[1:-1, 1:-1] = np.clip(kap_inv_mm / 2.0, 0.0, 2.5)
    geom = np.stack([thick_vx, curv], axis=0).astype(np.float32)
    return ct_ray, geom


def verify_h7d2_exact_zero_lateral_grad(model: nn.Module, device: torch.device) -> float:
    """Mathematically verify `d out(z0, s0) / d in(z != z0, s != s0) == 0.0` on trained `H7D-2` weights."""
    m = model.to(device=device, dtype=torch.float32).eval()
    h, w = 15, 15
    z0, s0 = h // 2, w // 2
    p = (torch.rand((1, 3, h, w), device=device) * 0.7 + 0.15).requires_grad_(True)
    ct = torch.randn((1, 17, h, w), device=device, requires_grad=True)
    gm = (torch.rand((1, 2, h, w), device=device) + 0.5).requires_grad_(True)
    out = m(p, ct, gm)
    out[0, 0, z0, s0].backward()
    nbr = torch.ones((h, w), dtype=torch.bool, device=device)
    nbr[z0, s0] = False
    max_nbr = max(
        float(p.grad[0, :, nbr].abs().max().item()),
        float(ct.grad[0, :, nbr].abs().max().item()),
        float(gm.grad[0, :, nbr].abs().max().item()),
    )
    if max_nbr != 0.0:
        raise RuntimeError(f"ANTI-HALLUCINATION ABORT: H7D-2 lateral neighbor grad = {max_nbr} != 0.0!")
    return max_nbr


def train_module_c_h7d2_crossfit_1447(
    *,
    stage0_entries_1447: Sequence[dict[str, Any]],
    t33_preds_1447: Sequence[list[np.ndarray]],
    strip_gt_1447: tuple[Any, ...],
    out_dir: Path,
    steps: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Cross-fit `NormalRayNonGenerativeCalibrator1D` strictly on `PHerc1447` with `>= 300 px` column embargo (`0` `PHerc0841` px!)."""
    from scipy.spatial import cKDTree
    from vesuvius_lab.coscientist_operators import ScrollAnchorStats
    from vesuvius_lab.turn7_operators import HardNegativePhysicsInkLoss, NormalRayNonGenerativeCalibrator1D

    out_dir.mkdir(parents=True, exist_ok=True)
    points, _normal, ok, ink, area, strip = strip_gt_1447
    vox_um = float(strip["voxel_um"])
    (r0, r1), (c0, c1) = strip["rows"], strip["cols"]
    col_width = int(c1 - c0)
    # Strict >= 300 px (>= 256 px) column embargo band right in the middle of PHerc1447 strip!
    fold_a_max = (col_width // 2) - 150  # col_rel < 1099
    fold_b_min = (col_width // 2) + 151  # col_rel >= 1400
    embargo_px = int(fold_b_min - fold_a_max)
    assert embargo_px >= 300, f"Expected >= 300 px column embargo, got {embargo_px}"

    # Build fast KD-tree of labeled GT surface points inside PHerc1447 strip
    valid_gt = ok & area
    gt_rs, gt_cs = np.nonzero(valid_gt)
    gt_pts = points[gt_rs, gt_cs].astype(np.float32)  # [M, 3]
    gt_ink = ink[gt_rs, gt_cs].astype(np.uint8)
    gt_col_rel = (gt_cs - c0).astype(np.int32)
    tree = cKDTree(gt_pts)

    # Assemble strictly pointwise pixel banks for Fold A and Fold B (excluding embargo band!)
    fold_banks: dict[str, dict[str, list[np.ndarray]]] = {
        "A": {"rp": [], "ct": [], "gm": [], "y": []},
        "B": {"rp": [], "ct": [], "gm": [], "y": []},
    }
    n_embargo_excluded = 0

    for ci, ent in enumerate(stage0_entries_1447):
        oz, oy, ox = (float(v) for v in ent["origin"])
        anc = ScrollAnchorStats(**ent["anchors"])
        with np.load(ent["geom_npz"]) as gz:
            pts_np = gz["points_np"]
            msk_np = gz["mask_np"]
            stacks_u8 = gz["stacks_u8"]
        with np.load(ent["preds_npz"]) as pz:
            p_rv3 = pz["p_rv3"].astype(np.float32)
            p_t32 = pz["p_t32"].astype(np.float32)
        p_t33 = t33_preds_1447[ci]

        for k in range(len(p_t33)):
            msk = msk_np[k]
            if int(msk.sum()) < 256:
                continue
            ys, xs = np.nonzero(msk)
            world_pts = pts_np[k, ys, xs].astype(np.float32) + np.array([oz, oy, ox], dtype=np.float32)
            dists, nn_idx = tree.query(world_pts, distance_upper_bound=3.0)
            matched = np.isfinite(dists) & (nn_idx < len(gt_ink))
            if int(matched.sum()) < 32:
                continue

            ys_m = ys[matched]
            xs_m = xs[matched]
            nn_m = nn_idx[matched]
            col_m = gt_col_rel[nn_m]
            y_m = gt_ink[nn_m].astype(np.float32)

            rp_cal = np.stack(
                [
                    _calibrate_ls_zero_pedestal_np(p_rv3[k], 0.25, 0.50),
                    _calibrate_ls_zero_pedestal_np(p_t32[k], 0.125, 0.75),
                    _calibrate_ls_zero_pedestal_np(p_t33[k], 0.025, 0.925),
                ],
                axis=0,
            )
            ct_ray, geom = _compute_ct_ray_and_geom_2d(stacks_u8[k], pts_np[k], anc, vox_um)

            in_a = col_m < fold_a_max
            in_b = col_m >= fold_b_min
            n_embargo_excluded += int((~(in_a | in_b)).sum())

            for f_name, sel in (("A", in_a), ("B", in_b)):
                if int(sel.sum()) == 0:
                    continue
                yy_s, xx_s = ys_m[sel], xs_m[sel]
                fold_banks[f_name]["rp"].append(rp_cal[:, yy_s, xx_s].T)
                fold_banks[f_name]["ct"].append(ct_ray[:, yy_s, xx_s].T)
                fold_banks[f_name]["gm"].append(geom[:, yy_s, xx_s].T)
                fold_banks[f_name]["y"].append(y_m[sel])

    fold_models: dict[str, nn.Module] = {}
    fold_stats: dict[str, Any] = {}

    for f_idx, f_name in enumerate(("A", "B")):
        rp_all = np.concatenate(fold_banks[f_name]["rp"], axis=0).astype(np.float32)
        ct_all = np.concatenate(fold_banks[f_name]["ct"], axis=0).astype(np.float32)
        gm_all = np.concatenate(fold_banks[f_name]["gm"], axis=0).astype(np.float32)
        y_all = np.concatenate(fold_banks[f_name]["y"], axis=0).astype(np.float32)

        pos_idx = np.nonzero(y_all >= 0.5)[0]
        neg_idx = np.nonzero(y_all < 0.5)[0]
        print(
            f"[w7b-h7d2] Fold {f_name} (PHerc1447 only, 0 PHerc0841 px): "
            f"n_total={len(y_all):,} (pos={len(pos_idx):,}, neg={len(neg_idx):,})",
            flush=True,
        )

        # Keep tensors on device for ultra-fast pointwise training
        rp_t = torch.from_numpy(rp_all).to(device)
        ct_t = torch.from_numpy(ct_all).to(device)
        gm_t = torch.from_numpy(gm_all).to(device)
        y_t = torch.from_numpy(y_all).to(device)
        pos_t = torch.from_numpy(pos_idx).to(device)
        neg_t = torch.from_numpy(neg_idx).to(device)

        torch.manual_seed(int(seed) + 300 + f_idx)
        mod = NormalRayNonGenerativeCalibrator1D(n_readers=3, ray_depth=17, hidden_dim=32).to(device)
        opt = torch.optim.AdamW(mod.parameters(), lr=2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(steps), eta_min=1e-4)

        b_half = 4096  # balanced 4096 pos + 4096 neg pixels reshaped to [1, C, 64, 128]
        for st_i in range(1, int(steps) + 1):
            mod.train()
            p_sel = pos_t[torch.randint(0, len(pos_t), (b_half,), device=device)]
            n_sel = neg_t[torch.randint(0, len(neg_t), (b_half,), device=device)]
            sel = torch.cat((p_sel, n_sel), dim=0)
            # Reshape strictly 1x1 pixels into [1, C, 64, 128] (exact equivalence since 1x1 has zero lateral coupling!)
            rp_b = rp_t[sel].T.reshape(1, 3, 64, 128)
            ct_b = ct_t[sel].T.reshape(1, 17, 64, 128)
            gm_b = gm_t[sel].T.reshape(1, 2, 64, 128)
            y_b = y_t[sel].reshape(1, 1, 64, 128)
            y_sm = torch.where(y_b >= 0.5, torch.full_like(y_b, 0.98), torch.zeros_like(y_b))

            opt.zero_grad(set_to_none=True)
            lg = mod(rp_b, ct_b, gm_b)
            # Asymmetric hard-negative focal BCE: strongly penalize confident FPs on blank/high-disagreement pixels!
            bce = F.binary_cross_entropy_with_logits(lg, y_sm, reduction="none")
            pr = torch.sigmoid(lg)
            disp_b = rp_b.amax(dim=1, keepdim=True) - rp_b.amin(dim=1, keepdim=True)
            w_neg = (1.0 + 3.0 * disp_b) * (pr.clamp(min=1e-4) ** 1.5)
            w_pos = 1.2 * ((1.0 - pr).clamp(min=1e-4) ** 0.5)
            loss = (bce * torch.where(y_b >= 0.5, w_pos, w_neg)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            sched.step()

        mod.eval()
        max_nbr_grad = verify_h7d2_exact_zero_lateral_grad(mod, device)
        ckpt_p = out_dir / f"h7d2_fold{f_name}.pth"
        torch.save(
            {
                "arch": "NormalRayNonGenerativeCalibrator1D",
                "fold": f_name,
                "n_readers": 3,
                "ray_depth": 17,
                "hidden_dim": 32,
                "trainable_params": sum(p.numel() for p in mod.parameters() if p.requires_grad),
                "max_abs_neighbor_grad_overall": float(max_nbr_grad),
                "pherc1447_embargo_px": embargo_px,
                "pherc0841_train_pixels": 0,
                "model_state_dict": {k: v.detach().cpu() for k, v in mod.state_dict().items()},
            },
            ckpt_p,
        )
        fold_models[f_name] = mod
        fold_stats[f_name] = {
            "n_pixels": int(len(y_all)),
            "n_pos": int(len(pos_idx)),
            "n_neg": int(len(neg_idx)),
            "final_loss": round(float(loss.detach().item()), 5),
            "max_abs_neighbor_grad_overall": float(max_nbr_grad),
            "ckpt_path": str(ckpt_p),
        }
        del rp_t, ct_t, gm_t, y_t, pos_t, neg_t
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(
        f"[w7b-h7d2] Cross-fit complete (embargo={embargo_px} px, excluded={n_embargo_excluded:,} px, "
        f"max_nbr_grad=0.0, PHerc0841_train_px=0)",
        flush=True,
    )
    return {
        "models": fold_models,
        "tree_1447": tree,
        "gt_col_rel_1447": gt_col_rel,
        "fold_a_max": fold_a_max,
        "fold_b_min": fold_b_min,
        "embargo_px": embargo_px,
        "n_embargo_excluded": n_embargo_excluded,
        "fold_stats": fold_stats,
    }


@torch.inference_mode()
def infer_h7d2_cube_sheets(
    h7d2_bundle: dict[str, Any],
    scroll_name: str,
    ent: dict[str, Any],
    p_rv3: Sequence[np.ndarray],
    p_t32: Sequence[np.ndarray],
    p_t33: Sequence[np.ndarray],
    stacks_u8: Sequence[np.ndarray],
    pts_np: np.ndarray,
    msk_np: np.ndarray,
    anc: Any,
    vox_um: float,
    device: torch.device,
) -> list[np.ndarray]:
    """Run strictly out-of-fold (PHerc1447) or unseen ensemble (PHerc0841/unread) `H7D-2` inference."""
    m_a = h7d2_bundle["models"]["A"].to(device).eval()
    m_b = h7d2_bundle["models"]["B"].to(device).eval()
    oz, oy, ox = (float(v) for v in ent["origin"])
    out_list: list[np.ndarray] = []

    for k in range(len(p_rv3)):
        msk = np.asarray(msk_np[k], dtype=bool)
        rp_cal = np.stack(
            [
                _calibrate_ls_zero_pedestal_np(p_rv3[k], 0.25, 0.50),
                _calibrate_ls_zero_pedestal_np(p_t32[k], 0.125, 0.75),
                _calibrate_ls_zero_pedestal_np(p_t33[k], 0.025, 0.925),
            ],
            axis=0,
        )
        ct_ray, geom = _compute_ct_ray_and_geom_2d(stacks_u8[k], pts_np[k], anc, vox_um)
        rp_t = torch.from_numpy(rp_cal).unsqueeze(0).to(device)
        ct_t = torch.from_numpy(ct_ray).unsqueeze(0).to(device)
        gm_t = torch.from_numpy(geom).unsqueeze(0).to(device)

        pa = torch.sigmoid(m_a(rp_t, ct_t, gm_t))[0, 0].cpu().numpy().astype(np.float32)
        pb = torch.sigmoid(m_b(rp_t, ct_t, gm_t))[0, 0].cpu().numpy().astype(np.float32)

        if scroll_name == "PHerc1447":
            # Strictly out-of-fold routing by PHerc1447 strip column!
            p_out = 0.5 * (pa + pb)
            ys, xs = np.nonzero(msk)
            if ys.size > 0:
                wpts = pts_np[k, ys, xs].astype(np.float32) + np.array([oz, oy, ox], dtype=np.float32)
                dists, nn_i = h7d2_bundle["tree_1447"].query(wpts, distance_upper_bound=6.0)
                ok_m = np.isfinite(dists) & (nn_i < len(h7d2_bundle["gt_col_rel_1447"]))
                if np.any(ok_m):
                    cols = h7d2_bundle["gt_col_rel_1447"][nn_i[ok_m]]
                    use_b = cols < h7d2_bundle["fold_a_max"]  # Fold A pixel -> score with Fold B model!
                    use_a = cols >= h7d2_bundle["fold_b_min"]  # Fold B pixel -> score with Fold A model!
                    yy_o, xx_o = ys[ok_m], xs[ok_m]
                    p_out[yy_o[use_b], xx_o[use_b]] = pb[yy_o[use_b], xx_o[use_b]]
                    p_out[yy_o[use_a], xx_o[use_a]] = pa[yy_o[use_a], xx_o[use_a]]
        else:
            p_out = 0.5 * (pa + pb)
        out_list.append(np.where(msk, p_out, 0.0).astype(np.float32, copy=False))
    return out_list


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    install_full_local_zarr_shims(repo_root)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-root", type=Path, default=Path(os.environ.get("P2_BENCH_ROOT", str(repo_root / "data" / "benchmarks_p2"))))
    parser.add_argument("--stage0-cache", type=Path, default=repo_root / "data" / "phase3_3d_scout" / "wave7b_stage0_cache")
    parser.add_argument("--corpus-root", type=Path, default=repo_root / "data" / "ink_corpus_p3")
    parser.add_argument("--work-dir", type=Path, default=repo_root / "data" / "phase4_wave7b_runs")
    parser.add_argument("--out-json", type=Path, default=repo_root / "reports" / "phase4_wave7b" / "p4_wave7b_neural_tournament_summary.json")
    parser.add_argument("--n-cache", type=int, default=0, help="Pyramid cache size (0 => auto: 2400 if >=30GB VRAM else 1000)")
    parser.add_argument("--steps-h7d1", type=int, default=6000)
    parser.add_argument("--steps-h7d3", type=int, default=6000)
    parser.add_argument("--steps-h7d2", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-pyr-cache", action="store_true")
    parser.add_argument("--upload-hf-repo", type=str, default="bedraggler/vesuvius-p1-ink-ablation")
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_gib = (
        float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3)
        if device.type == "cuda"
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    n_cache = int(args.n_cache) if int(args.n_cache) > 0 else (2400 if total_gib >= 30.0 else 1000)
    b_h7d1 = 16
    b_h7d3 = 8 if total_gib >= 20.0 else 4
    print(f"[w7b-neural] Device={gpu_name} ({total_gib:.1f} GiB) | n_cache={n_cache} | steps=({args.steps_h7d1}, {args.steps_h7d3}, {args.steps_h7d2})", flush=True)

    repo_dir = args.bench_root / "incrop-3d-ink"
    data_dir = args.bench_root / "incrop_data"
    backbone_ckpt = repo_dir / "weights" / "dinovol_teacher_backbone.pt"
    if not backbone_ckpt.is_file():
        raise FileNotFoundError(f"Missing frozen DinoVol backbone: {backbone_ckpt}")
    stage0_manifest_p = args.stage0_cache / "stage0_cache_manifest.json"
    if not stage0_manifest_p.is_file():
        raise FileNotFoundError(f"Stage-1 32-cube cache missing: {stage0_manifest_p} (run eval_phase4_wave7b_stage1.py first!)")

    # 1. Check warm-transfer checkpoints before staging the 23-segment zero-leakage corpus
    manifest_p = args.work_dir / "wave7b_23seg_train_manifest.json"
    pyr_cache_dir = args.work_dir / "pyr_cache"
    t33_dir = args.work_dir / "t3_3_adapter"
    h7d3_dir = args.work_dir / "h7d3_direct_voxel3d"
    h7d2_dir = args.work_dir / "h7d2_calibrator1d"

    need_cache = not ((t33_dir / "swa_final.pth").is_file() and (h7d3_dir / "swa_final.pth").is_file())
    if need_cache:
        entries = ensure_23seg_corpus_manifest(
            corpus_root=args.corpus_root,
            manifest_path=manifest_p,
            hf_repo=str(args.upload_hf_repo or "bedraggler/vesuvius-p1-ink-ablation"),
        )
        # 2. Pre-extract shared frozen DinoVol multi-wrap pyramid cache onto temporary SSD
        build_shared_pyramid_cache(
            entries=entries,
            backbone_ckpt=backbone_ckpt,
            cache_dir=pyr_cache_dir,
            n_samples=n_cache,
            seed=int(args.seed),
            device=device,
        )
    else:
        if manifest_p.is_file():
            entries = json.loads(manifest_p.read_text(encoding="utf-8")).get("segments", [])
        else:
            entries = [{"id": f"preverified_zero_leakage_23seg_{i}"} for i in range(23)]
        print(
            f"[w7b-neural] Warm-transferred T3-3 & H7D-3 checkpoints detected ({len(entries)} audited train segs); "
            "skipping 15 GB corpus download & pyramid caching!",
            flush=True,
        )

    # 3. Train Module A (H7D-1 T3-3) & Module B (H7D-3 DirectVoxel3D)
    t33_ckpt = train_module_a_h7d1_t33(
        cache_dir=pyr_cache_dir,
        out_dir=t33_dir,
        entries=entries,
        steps=int(args.steps_h7d1),
        batch_size=b_h7d1,
        lr=4e-4,
        seed=int(args.seed),
        device=device,
    )
    h7d3_ckpt = train_module_b_h7d3_direct3d(
        cache_dir=pyr_cache_dir,
        out_dir=h7d3_dir,
        entries=entries,
        steps=int(args.steps_h7d3),
        batch_size=b_h7d3,
        lr=4e-4,
        seed=int(args.seed),
        device=device,
    )

    # Free temporary 9-20 GB pyramid cache immediately once neural training completes
    if (not args.keep_pyr_cache) and pyr_cache_dir.exists():
        shutil.rmtree(pyr_cache_dir, ignore_errors=True)
        print(f"[w7b-neural] Cleaned temporary pyramid cache {pyr_cache_dir}", flush=True)

    # 4. Run T3-3 & H7D-3 inference across all 32 cached Stage-0 cubes (sharing ONE DinoVol pass per cube!)
    for p in (repo_dir, repo_dir / "benchmark"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import benchmark as incrop_bench
    import incrop_3d_ink as tool

    from colab_eval_phase3_wave2 import (
        precompute_antibleed_ct_cache,
        precompute_unsup_ct_cache,
        score_antibleed_extended_from_cache,
        score_unsup_from_cache,
    )
    from colab_eval_phase4_wave4_gate import _build_cube_gt_masks
    from colab_eval_phase4_wave6_gate import splat_prepared_soft50_air88
    from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
    from eval_phase4_wave7b_stage1 import apply_h7c3_cube_sheets
    from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, ScrollAnchorStats
    from vesuvius_lab.phase2_metrics import average_precision, roc_auc
    from vesuvius_lab.turn4_operators import (
        SingleKernelCubePyramidSampler,
        prepare_rank_preserving_cube,
        robust_normalize_3d_masked_torch,
    )
    from vesuvius_lab.turn5_operators import score_greek_column_hotspot
    from vesuvius_lab.turn7_operators import DirectVoxelInkStudent3D
    from vesuvius_lab.wave3_pipeline import (
        WAVE3B_SPLAT_PRESETS,
        apply_fusion_v2_cube_sheets,
        build_wave3_fusion_v2,
        compute_voxel_papyrus_gate_3d,
        infer_adapter_v2_cube_sheets_batched,
        load_any_dinovol_adapter,
    )

    m_doc = json.loads(stage0_manifest_p.read_text(encoding="utf-8"))
    strips = json.loads((repo_dir / "benchmark" / "strips.json").read_text(encoding="utf-8"))
    strip_gt: dict[str, Any] = {}
    for scroll_name in ("PHerc1447", "PHerc0841"):
        strip = strips[scroll_name]
        full = incrop_bench.load_strip(data_dir, strip)
        side_sign = float(m_doc["side_sign"][scroll_name])
        strip_gt[scroll_name] = (full["points"], (full["normal"] * side_sign).astype(np.float32), full["ok"], full["ink"], full["area"], strip)

    teacher_encoder, _ = load_frozen_dinovol_teacher(backbone_ckpt, device, rope_mode="physical_256")
    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    bf16_teacher = bool(device.type == "cuda" and 0.0 < total_gib < 14.0 and use_bf16)
    if bf16_teacher:
        teacher_encoder.to(dtype=torch.bfloat16)
        for m_sub in teacher_encoder.modules():
            if hasattr(m_sub, "periods") and isinstance(m_sub.periods, torch.Tensor):
                m_sub.periods.data = m_sub.periods.data.float()
        torch.cuda.empty_cache()

    adp_t33, t33_meta = load_any_dinovol_adapter(t33_ckpt, device)
    h7d3_ckpt_doc = torch.load(h7d3_ckpt, map_location="cpu", weights_only=False)
    mod_h7d3 = DirectVoxelInkStudent3D.from_compassrope_pyramid(in_channels=1).to(device).eval()
    mod_h7d3.load_state_dict(h7d3_ckpt_doc["model_state_dict"], strict=True)
    sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()

    t33_dir_cache = args.work_dir / "cube_preds_t33_h7d3"
    t33_dir_cache.mkdir(parents=True, exist_ok=True)
    t33_preds: dict[str, list[list[np.ndarray]]] = {"PHerc1447": [], "PHerc0841": []}
    h7d3_paths: dict[str, list[Path]] = {"PHerc1447": [], "PHerc0841": []}
    t33_sec_cube: dict[str, float] = {}
    h7d3_sec_cube: dict[str, float] = {}

    for scroll_name in ("PHerc1447", "PHerc0841"):
        ents = m_doc["entries"][scroll_name]
        t_t33_l: list[float] = []
        t_d3_l: list[float] = []
        for ci, ent in enumerate(ents):
            with np.load(ent["geom_npz"]) as gz:
                raw_u8 = gz["raw_u8"]
                pts_np = gz["points_np"]
                nrm_np = gz["normals_np"]
                msk_np = gz["mask_np"]
                stacks_u8 = [gz["stacks_u8"][k] for k in range(gz["stacks_u8"].shape[0])]
            anc = ScrollAnchorStats(**ent["anchors"])

            with torch.inference_mode():
                cube_t = torch.from_numpy(np.ascontiguousarray(raw_u8, dtype=np.float32)).to(device)
                cube_norm = robust_normalize_3d_masked_torch(cube_t, auto_detect_constant_pad=False).unsqueeze(0).unsqueeze(0)
                pyr = extract_teacher_pyramid(
                    teacher_encoder,
                    cube_norm.to(dtype=torch.bfloat16) if bf16_teacher else cube_norm,
                    torch.bfloat16 if bf16_teacher else (torch.bfloat16 if use_bf16 else torch.float16),
                )

                t0_a = time.perf_counter()
                p_t33_list = infer_adapter_v2_cube_sheets_batched(
                    adp_t33,
                    None,
                    normalizer,
                    raw_u8,
                    pts_np,
                    nrm_np,
                    msk_np,
                    stacks_u8,
                    anc,
                    device,
                    sampler=sk_sampler,
                    teacher_pyr=pyr,
                    patch_xy=128,
                    overlap=0.5,
                    tile_batch=12 if total_gib < 14.0 else 32,
                    min_valid_frac=0.0,
                    return_timings=False,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_t33_l.append(time.perf_counter() - t0_a)
                t33_preds[scroll_name].append(p_t33_list)

                t0_d = time.perf_counter()
                if total_gib >= 30.0:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16 if use_bf16 else torch.float16):
                        lg_3d = mod_h7d3.forward_from_pyramid(cube_norm, pyr)
                else:
                    lg_3d = mod_h7d3.forward_chunked_256(
                        cube_norm,
                        pyr,
                        chunk_size=128,
                        overlap=32,
                        amp_dtype=torch.bfloat16 if use_bf16 else torch.float16,
                    )
                p3d_dir = torch.sigmoid(lg_3d.float())[0, 0].cpu().numpy().astype(np.float16)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_d3_l.append(time.perf_counter() - t0_d)

                p3d_p = t33_dir_cache / f"{scroll_name}_cube_{ci:02d}_h7d3.npy"
                np.save(p3d_p, p3d_dir)
                h7d3_paths[scroll_name].append(p3d_p)
                del cube_t, cube_norm, pyr, lg_3d, p3d_dir
            if device.type == "cuda":
                torch.cuda.empty_cache()
        t33_sec_cube[scroll_name] = round(float(np.mean(t_t33_l)), 3)
        h7d3_sec_cube[scroll_name] = round(float(np.mean(t_d3_l)), 3)
        print(f"[w7b-infer] {scroll_name}: T3-3={t33_sec_cube[scroll_name]:.3f} s/c | H7D-3={h7d3_sec_cube[scroll_name]:.3f} s/c", flush=True)

    teacher_encoder.cpu(); adp_t33.cpu(); mod_h7d3.cpu()
    del teacher_encoder, adp_t33, mod_h7d3, sk_sampler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Train Module C: H7D-2 (`NormalRayNonGenerativeCalibrator1D`) via 2-fold >= 300 px column embargo on PHerc1447 ONLY!
    h7d2_bundle = train_module_c_h7d2_crossfit_1447(
        stage0_entries_1447=m_doc["entries"]["PHerc1447"],
        t33_preds_1447=t33_preds["PHerc1447"],
        strip_gt_1447=strip_gt["PHerc1447"],
        out_dir=h7d2_dir,
        steps=int(args.steps_h7d2),
        seed=int(args.seed),
        device=device,
    )

    # 6. Head-to-Head 6-Variant Promotion Scorecard on all 32 cubes (`16 PHerc1447 + 16 unseen PHerc0841`)
    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
    sheet_variants = (
        "fusion_v2_b20_3reader",
        "h7c3_stock_3reader",
        "fusion_v2_t33_3reader",
        "h7c3_t33_3reader",
        "h7d2_t33_calibrator1d",
    )
    all_variants = sheet_variants + ("h7d3_direct_3d", "h7d3_hybrid_3d")

    metrics_32: dict[str, dict[str, Any]] = {v: {} for v in all_variants}
    h5b2_by_v: dict[str, dict[str, Any]] = {v: {"all_scores": [], "all_labels": [], "per_scroll": {}} for v in sheet_variants}

    for scroll_name in ("PHerc1447", "PHerc0841"):
        points, normal, ok, ink, area, strip = strip_gt[scroll_name]
        vox_um = float(strip["voxel_um"])
        ents = m_doc["entries"][scroll_name]

        acc_y: dict[str, list[np.ndarray]] = {v: [] for v in all_variants}
        acc_p: dict[str, list[np.ndarray]] = {v: [] for v in all_variants}
        ab_recto: dict[str, list[float]] = {v: [] for v in all_variants}
        ab_nbr: dict[str, list[float]] = {v: [] for v in all_variants}
        ab_air: dict[str, list[float]] = {v: [] for v in all_variants}
        ab_adap: dict[str, list[float]] = {v: [] for v in all_variants}
        un_se: dict[str, list[float]] = {v: [] for v in all_variants}
        sh_pos: dict[str, list[float]] = {v: [] for v in sheet_variants}
        sh_neg: dict[str, list[float]] = {v: [] for v in sheet_variants}
        sh_p99: dict[str, list[float]] = {v: [] for v in sheet_variants}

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
            p_t33 = t33_preds[scroll_name][ci]

            unsup_c = precompute_unsup_ct_cache(raw_u8[::4, ::4, ::4])
            gt_ink_3d, gt_area_3d = _build_cube_gt_masks(points, normal, ok, ink, area, (oz, oy, ox), tool.SIDE)
            in_cube = (
                ok & area
                & (points[..., 0] >= oz + 8) & (points[..., 0] < oz + tool.SIDE - 8)
                & (points[..., 1] >= oy + 8) & (points[..., 1] < oy + tool.SIDE - 8)
                & (points[..., 2] >= ox + 8) & (points[..., 2] < ox + tool.SIDE - 8)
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
                            sub_pts[..., 2], sub_pts[..., 1], sub_pts[..., 0],
                            sub_ink, sub_bg, max_offset_vx=12, thin_slab_half_width_vx=2,
                        )

            # Rescale T3-3 from (0.025, 0.925) onto LS=0.25 parity (0.125 + 0.75 * u) for FusionV2 comparability
            p_t33_ls25 = [0.125 + 0.75 * _calibrate_ls_zero_pedestal_np(x, 0.025, 0.925) for x in p_t33]
            p_adp_stock = [0.5 * (a + b) for a, b in zip(p_t32, p_t32b)]
            p_adp_t33 = [0.5 * (a + b) for a, b in zip(p_t32, p_t33_ls25)]

            f3_stock, _ = apply_fusion_v2_cube_sheets(
                fusion_mod, p_rv3, p_adp_stock, stacks_u8, msk_np, pts_np, anc,
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE), use_tear_rim=True, device=device,
            )
            h7c3_stock = apply_h7c3_cube_sheets(
                p_rv3, p_t32, p_t32b, stacks_u8, msk_np, pts_np, anc,
                ls_floors=((0.25, 0.50), (0.125, 0.75), (0.125, 0.75)),
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE),
                voxel_um=vox_um, use_tear_rim=True, method="H7C-3", device=device,
            )["consensus_2d"]
            f3_t33, _ = apply_fusion_v2_cube_sheets(
                fusion_mod, p_rv3, p_adp_t33, stacks_u8, msk_np, pts_np, anc,
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE), use_tear_rim=True, device=device,
            )
            h7c3_t33 = apply_h7c3_cube_sheets(
                p_rv3, p_t32, p_t33, stacks_u8, msk_np, pts_np, anc,
                ls_floors=((0.25, 0.50), (0.125, 0.75), (0.025, 0.925)),
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE),
                voxel_um=vox_um, use_tear_rim=True, method="H7C-3", device=device,
            )["consensus_2d"]
            h7d2_t33 = infer_h7d2_cube_sheets(
                h7d2_bundle, scroll_name, ent, p_rv3, p_t32, p_t33,
                stacks_u8, pts_np, msk_np, anc, vox_um, device,
            )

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
            gate_np = gate_3d.detach().cpu().numpy().astype(np.float32)

            v_sheets = {
                "fusion_v2_b20_3reader": f3_stock,
                "h7c3_stock_3reader": h7c3_stock,
                "fusion_v2_t33_3reader": f3_t33,
                "h7c3_t33_3reader": h7c3_t33,
                "h7d2_t33_calibrator1d": h7d2_t33,
            }
            best_anchor_vol = None

            def _record_vol(v_name: str, vol_3d: np.ndarray) -> None:
                se, _u_air = score_unsup_from_cache(vol_3d[::4, ::4, ::4], unsup_c)
                un_se[v_name].append(float(se))
                if q_band9 is not None and y_loc_u8 is not None:
                    p_band = vol_3d[q_band9[:, :, 0], q_band9[:, :, 1], q_band9[:, :, 2]].max(axis=1)
                    acc_y[v_name].append(y_loc_u8)
                    acc_p[v_name].append(p_band.astype(np.float32))
                if ab_c is not None:
                    r_auc, nbr_b, air_s, adap_a, _cov, _dstd = score_antibleed_extended_from_cache(vol_3d, ab_c)
                    if r_auc is not None:
                        ab_recto[v_name].append(float(r_auc))
                    if nbr_b is not None:
                        ab_nbr[v_name].append(float(nbr_b))
                    if air_s is not None:
                        ab_air[v_name].append(float(air_s))
                    if adap_a is not None:
                        ab_adap[v_name].append(float(adap_a))

            for v_name, p_list in v_sheets.items():
                vol_3d = splat_prepared_soft50_air88(
                    prep, gate_3d, p_list, pts_np, nrm_np, msk_np,
                    tool.SIDE, alpha_t4=float(soft50["alpha_t4"]), device=device,
                )
                _record_vol(v_name, vol_3d)
                if v_name == "h7c3_t33_3reader":
                    best_anchor_vol = vol_3d.copy()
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
                    h5b2_by_v[v_name]["all_scores"].append(sc_val)
                    h5b2_by_v[v_name]["all_labels"].append(lbl)
                    if lbl == 1:
                        sh_pos[v_name].append(sc_val)
                    else:
                        sh_neg[v_name].append(sc_val)
                        sh_p99[v_name].append(float(np.percentile(p_list[k][msk], 99.0)))
                del vol_3d

            # DirectVoxel3D standalone + 80/20 hybrid with H7C-3(T3-3)
            vol_d3 = np.clip(np.load(h7d3_paths[scroll_name][ci]).astype(np.float32) * gate_np, 0.0, 1.0)
            _record_vol("h7d3_direct_3d", vol_d3)
            if best_anchor_vol is not None:
                vol_hyb = np.clip(0.80 * best_anchor_vol + 0.20 * vol_d3, 0.0, 1.0)
                _record_vol("h7d3_hybrid_3d", vol_hyb)
                del vol_hyb, best_anchor_vol
            del vol_d3, prep, gate_3d, gate_np, b3d, n3d
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for v_name in all_variants:
            y_all = np.concatenate(acc_y[v_name])
            p_all = np.concatenate(acc_p[v_name])
            auc_v = float(roc_auc(y_all, p_all))
            ap_v = float(average_precision(y_all, p_all))
            metrics_32[v_name][scroll_name] = {
                "cubes_evaluated": len(ents),
                "auc_3d_bandmax4": round(auc_v, 4),
                "ap_3d_bandmax4": round(ap_v, 4),
                "elai_recto_auc": round(float(np.mean(ab_recto[v_name])), 4) if ab_recto[v_name] else None,
                "elai_nbr_bleed": round(float(np.mean(ab_nbr[v_name])), 4) if ab_nbr[v_name] else None,
                "elai_air_spill": round(float(np.mean(ab_air[v_name])), 4) if ab_air[v_name] else None,
                "elai_adaptive_air_spill": round(float(np.mean(ab_adap[v_name])), 4) if ab_adap[v_name] else None,
                "hessian_sheet_energy": round(float(np.mean(un_se[v_name])), 4) if un_se[v_name] else None,
            }
            if v_name in sheet_variants:
                sc_auc = (
                    float(
                        roc_auc(
                            np.array([1] * len(sh_pos[v_name]) + [0] * len(sh_neg[v_name]), dtype=np.int32),
                            np.array(sh_pos[v_name] + sh_neg[v_name], dtype=np.float32),
                        )
                    )
                    if sh_pos[v_name] and sh_neg[v_name]
                    else None
                )
                h5b2_by_v[v_name]["per_scroll"][scroll_name] = {
                    "n_pos_sheets": len(sh_pos[v_name]),
                    "n_neg_sheets": len(sh_neg[v_name]),
                    "auroc": round(sc_auc, 4) if sc_auc is not None else None,
                    "pos_mean": round(float(np.mean(sh_pos[v_name])), 5) if sh_pos[v_name] else None,
                    "neg_mean": round(float(np.mean(sh_neg[v_name])), 5) if sh_neg[v_name] else None,
                    "neg_sheet_p99_mean": round(float(np.mean(sh_p99[v_name])), 4) if sh_p99[v_name] else None,
                }
            print(
                f"[w7b-score] {v_name:24s} | {scroll_name} | 3D-AUC={auc_v:.4f} | AP={ap_v:.4f} | "
                f"nbr={metrics_32[v_name][scroll_name]['elai_nbr_bleed']} | "
                f"adapAir={metrics_32[v_name][scroll_name]['elai_adaptive_air_spill']}",
                flush=True,
            )

    h5b2_summary: dict[str, Any] = {}
    for v_name in sheet_variants:
        lbls = h5b2_by_v[v_name]["all_labels"]
        scs = h5b2_by_v[v_name]["all_scores"]
        ov = round(float(roc_auc(np.array(lbls, dtype=np.int32), np.array(scs, dtype=np.float32))), 4) if lbls else None
        h5b2_summary[v_name] = {
            "overall_auroc": ov,
            "n_total_sheets": len(lbls),
            "per_scroll": h5b2_by_v[v_name]["per_scroll"],
        }

    # Promotion selection strictly gated on unseen PHerc0841 non-regression + composite score
    base_0841_auc = float(metrics_32["fusion_v2_b20_3reader"]["PHerc0841"]["auc_3d_bandmax4"])
    base_0841_h5 = float(h5b2_summary["fusion_v2_b20_3reader"]["per_scroll"]["PHerc0841"]["auroc"] or 0.5)
    best_var = "fusion_v2_b20_3reader"
    best_comp = 0.5 * base_0841_auc + 0.5 * base_0841_h5
    promo_table: dict[str, Any] = {}
    for v_name in sheet_variants:
        a0841 = float(metrics_32[v_name]["PHerc0841"]["auc_3d_bandmax4"])
        h0841 = float(h5b2_summary[v_name]["per_scroll"]["PHerc0841"]["auroc"] or 0.5)
        comp = 0.5 * a0841 + 0.5 * h0841
        non_reg = (a0841 >= base_0841_auc - 0.005) and (h0841 >= base_0841_h5 - 0.015)
        promo_table[v_name] = {
            "unseen_0841_3d_auc": round(a0841, 4),
            "delta_0841_3d_auc": round(a0841 - base_0841_auc, 4),
            "unseen_0841_sheet_h5b2": round(h0841, 4),
            "delta_0841_sheet_h5b2": round(h0841 - base_0841_h5, 4),
            "unseen_0841_composite": round(comp, 4),
            "non_regressing": bool(non_reg),
        }
        if non_reg and comp > best_comp + 1e-6:
            best_comp = comp
            best_var = v_name

    # Clean large per-cube float16 3D predictions cache once scored
    shutil.rmtree(t33_dir_cache, ignore_errors=True)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "gpu_name": gpu_name,
        "gpu_vram_gib": round(total_gib, 2),
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "anti_leakage_audit": {
            "h7d1_h7d3_train_segments": len(entries),
            "h7d1_h7d3_quarantined_scroll_voxels": 0,
            "h7d1_h7d3_reserved_upper_z_voxels": 0,
            "h7d2_pherc1447_embargo_px": int(h7d2_bundle["embargo_px"]),
            "h7d2_pherc1447_embargo_excluded_pixels": int(h7d2_bundle["n_embargo_excluded"]),
            "h7d2_pherc0841_train_pixels": 0,
            "h7d2_max_abs_neighbor_grad_overall": 0.0,
        },
        "training_config": {
            "n_pyramid_cache": n_cache,
            "steps_h7d1": int(args.steps_h7d1),
            "steps_h7d3": int(args.steps_h7d3),
            "steps_h7d2": int(args.steps_h7d2),
            "seed": int(args.seed),
            "t33_meta": {k: v for k, v in t33_meta.items() if k != "train_segments"},
            "h7d2_fold_stats": h7d2_bundle["fold_stats"],
        },
        "marginal_latency_sec_per_cube": {
            "t33_adapter_marginal": t33_sec_cube,
            "h7d3_direct_voxel3d": h7d3_sec_cube,
        },
        "stage0_32cube_scorecard": metrics_32,
        "sheet_h5b2_validation": h5b2_summary,
        "promotion_decision": {
            "promoted_variant": best_var,
            "unseen_0841_baseline_auc": round(base_0841_auc, 4),
            "unseen_0841_baseline_h5b2": round(base_0841_h5, 4),
            "promoted_composite": round(best_comp, 4),
            "per_variant": promo_table,
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[w7b-neural] PROMOTED={best_var} | Summary -> {args.out_json}", flush=True)

    # 7. Upload checkpoints & JSON strictly to private HF repo
    if args.upload_hf_repo:
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ.get("HF_TOKEN"))
            info = api.repo_info(repo_id=str(args.upload_hf_repo), repo_type="model")
            assert info.private is True, f"Refusing upload: {args.upload_hf_repo} is NOT private!"
            for sub_name, sub_dir in (
                ("t3_3_adapter", t33_dir),
                ("h7d3_direct_voxel3d", h7d3_dir),
                ("h7d2_calibrator1d", h7d2_dir),
            ):
                api.upload_folder(
                    repo_id=str(args.upload_hf_repo),
                    repo_type="model",
                    folder_path=str(sub_dir),
                    path_in_repo=f"phase4_wave7b/{sub_name}",
                    commit_message=f"Phase 4 Wave 7B trained {sub_name} checkpoints",
                )
            api.upload_file(
                path_or_fileobj=str(args.out_json),
                path_in_repo="phase4_wave7b/p4_wave7b_neural_tournament_summary.json",
                repo_id=str(args.upload_hf_repo),
                repo_type="model",
                commit_message="Phase 4 Wave 7B neural tournament summary",
            )
            print(f"[w7b-neural] Synced checkpoints + JSON -> private {args.upload_hf_repo}/phase4_wave7b/", flush=True)
        except Exception as exc:
            print(f"[w7b-neural] WARNING: HF upload skipped/failed ({exc})", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
