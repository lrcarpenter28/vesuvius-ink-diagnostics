"""Phase 4 Wave 8 Neural Training (`H8B-3 SO(3) DirectVoxel3Dv2`, `H8C-3 NormalRay1Dv2`) & 5-Variant Unseen `PHerc0841` Scorecard.

Implements Co-Scientist Round-8 Challenges T8-B and T8-C Part 2 with zero leakage:
  - Stage 8-1 (`SO(3)` Multi-Wrap `(128, 128, 128)` Pyramid Cache): Synthesizes `50% cylindrical_xy`,
    `35% random_so3`, `15% +Z` multi-wrap CT volumes from the audited 23-segment zero-leakage `ink_9um`
    corpus via `build_oriented_multiwrap_subvolume(..., artificial_air_truncation_frac <= 0.05)` BEFORE
    frozen `DinoVol` `extract_teacher_pyramid` extraction (0 quarantined/reserved upper-Z voxels).
  - Stage 8-2 (`H8B-3 DirectVoxelInkStudent3Dv2`): Normal-sign-invariant (`+-n_hat`) structure-tensor FiLM
    de-biasing + 4-shell isotropic 3D refinement trained under `HardNegativePhysicsInkLoss3D`, then
    immediately purges the temporary pyramid cache to preserve SSD budget.
  - Stage 8-3 (`H8C-3 NormalRayNonGenerativeCalibrator1Dv2`, `818` params): Cross-fitted strictly on
    `PHerc1447` via 2 folds separated by a `>= 301 px` column embargo (`0` `PHerc0841` training pixels),
    consuming raw `[0..255]` `stacks_u8` + affine-jittered `(tau_otsu, mu_global, sigma_global)` anchors
    and asserting `max_abs_neighbor_grad_overall == 0.0` & `max_abs_prob_shift <= 0.02` post-training.
  - Stage 8-4: Evaluates all 5 variants head-to-head on cached `PHerc1447` + unseen `PHerc0841` cubes
    (`3D bandmax4 AUC`, `H5B-2` sheet AUROC, anti-bleed, plus read-only `H8C-2` `p3d_bytes_mutated == 0`)
    and syncs checkpoints & coordinate-free JSON strictly to private Hugging Face.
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
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
if str(_SCRIPT_DIR.parent / "src") not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR.parent / "src"))

from train_phase4_wave7b_neural import (
    _calibrate_ls_zero_pedestal_np,
    ensure_23seg_corpus_manifest,
    install_full_local_zarr_shims,
)


def _resolve_t33_checkpoint(
    *,
    explicit_ckpt: Path | None,
    work_dir: Path,
    repo_root: Path,
    hf_repo: str,
) -> Path:
    """Locate existing trained `T3-3` checkpoint (`0` redundant `T3-3` retraining!)."""
    candidates: list[Path] = []
    if explicit_ckpt is not None:
        candidates.append(explicit_ckpt)
    candidates.extend(
        [
            work_dir / "t3_3_adapter" / "swa_final.pth",
            repo_root / "data" / "phase4_wave7b_runs" / "t3_3_adapter" / "swa_final.pth",
            Path("/content/p4w8/data/phase4_wave7b_runs/t3_3_adapter/swa_final.pth"),
            Path("/content/runs_p4_w7b/neural_runs/t3_3_adapter/swa_final.pth"),
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand

    from huggingface_hub import hf_hub_download

    dst = work_dir / "t3_3_adapter" / "swa_final.pth"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dl = hf_hub_download(
        repo_id=hf_repo,
        repo_type="model",
        filename="phase4_wave7b/t3_3_adapter/swa_final.pth",
        token=os.environ.get("HF_TOKEN"),
    )
    shutil.copy2(dl, dst)
    print(f"[w8-neural] Restored pre-trained T3-3 from private {hf_repo} -> {dst}", flush=True)
    return dst


def build_so3_pyramid_cache_128(
    *,
    entries: Sequence[dict[str, Any]],
    backbone_ckpt: Path,
    cache_dir: Path,
    n_samples: int,
    seed: int,
    device: torch.device,
) -> Path:
    """Pre-extract `n_samples` `SO(3)` / cylindrical `(128, 128, 128)` multi-wrap DinoVol pyramids."""
    meta_p = cache_dir / "so3_cache_meta.json"
    if meta_p.is_file():
        md = json.loads(meta_p.read_text(encoding="utf-8"))
        if int(md.get("n_samples", 0)) == int(n_samples) and (cache_dir / "tokens.npy").is_file():
            print(f"[w8-cache] Reusing existing {n_samples}-sample SO(3) pyramid cache at {cache_dir}", flush=True)
            return meta_p

    from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
    from colab_train_phase3_wave3 import Wave3TileCorpus
    from vesuvius_lab.phase2_operators import Native9umPSFTransferAug
    from vesuvius_lab.turn4_operators import robust_normalize_3d_masked_torch
    from vesuvius_lab.turn8_operators import build_oriented_multiwrap_subvolume

    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    t0 = time.perf_counter()

    corpus = Wave3TileCorpus(
        entries,
        tile_xy=512,
        halo_px=64,
        max_tiles_per_seg=8 if n_samples <= 64 else 48,
        seed=int(seed),
    )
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

    psf_aug = Native9umPSFTransferAug().to(device).train()

    N = int(n_samples)
    chunk_b = 2 if (0.0 < total_gib < 14.0) else 8
    n_pos = int(round(0.60 * N))
    n_blk = int(round(0.20 * N))
    kinds = np.array([0] * n_pos + [1] * n_blk + [2] * (N - n_pos - n_blk), dtype=np.uint8)
    rng.shuffle(kinds)

    n_cyl = int(round(0.50 * N))
    n_so3 = int(round(0.35 * N))
    orient_codes = np.array([0] * n_cyl + [1] * n_so3 + [2] * (N - n_cyl - n_so3), dtype=np.uint8)
    rng.shuffle(orient_codes)
    code_to_mode = ("cylindrical_xy", "random_so3", "+Z")

    mm_ct = mm_tok = mm_sk4 = mm_ink = mm_comp = mm_kind = mm_ori = None
    max_air_trunc = 0.0

    with torch.no_grad():
        for i0 in range(0, N, chunk_b):
            i1 = min(N, i0 + chunk_b)
            bc = i1 - i0
            samples: list[dict[str, Any]] = []
            nbr_pairs: list[list[np.ndarray]] = []
            for idx in range(i0, i1):
                k_t = int(kinds[idx])
                if k_t == 0:
                    samples.append(corpus.sample_crop(rng, want_ink=True, ctx_hw=128, crop_hw=128))
                elif k_t == 1:
                    samples.append(corpus.sample_crop(rng, want_ink=False, ctx_hw=128, crop_hw=128))
                else:
                    samples.append(corpus.sample_tear_hardneg_crop(rng, crop_hw=128))
                nbr_pairs.append(corpus.sample_neighbor_slabs_21(rng, count=2, crop_hw=128))

            ct24_t = torch.from_numpy(np.stack([s["ct_24"] for s in samples], axis=0)).to(device=device, dtype=torch.float32)
            sup_np = np.stack([s["sup"] for s in samples], axis=0)
            ink_np = np.stack([s["ink"] for s in samples], axis=0)
            anc_list = [s["anchors"] for s in samples]
            pooled_t = torch.tensor([s["is_pooled"] for s in samples], device=device, dtype=torch.bool)
            tau_t = torch.tensor([a.tau_otsu for a in anc_list], device=device, dtype=torch.float32)
            sig_t = torch.tensor([a.sigma_global for a in anc_list], device=device, dtype=torch.float32)

            ct_aug = psf_aug(ct24_t, tau_otsu=tau_t, sigma_global=sig_t, is_pooled_highres=pooled_t)
            ct_aug_np = ct_aug.detach().cpu().numpy()

            ct_cubes: list[np.ndarray] = []
            ink_cubes: list[np.ndarray] = []
            comp_cubes: list[np.ndarray] = []
            for b in range(bc):
                omode = code_to_mode[int(orient_codes[i0 + b])]
                # Zero out ink labels outside verified supervision mask
                lbl_2d = (ink_np[b] * (sup_np[b] > 0.5)).astype(np.float32)
                syn = build_oriented_multiwrap_subvolume(
                    ct_aug_np[b],
                    lbl_2d,
                    companion_slabs_ct=nbr_pairs[b],
                    target_shape=(128, 128, 128),
                    orientation_mode=omode,
                    wrap_spacing_range_vx=(4.8, 8.8),
                    contrast_jitter_frac=0.18,
                    pedestal_jitter=12.0,
                    seed=int(seed) * 100_003 + i0 + b,
                )
                trunc_v = float(syn["artificial_air_truncation_frac"])
                max_air_trunc = max(max_air_trunc, trunc_v)
                if trunc_v > 0.05:
                    raise RuntimeError(f"Artificial air truncation {trunc_v:.4f} > 0.05 limit at sample {i0 + b}!")
                ct_cubes.append(syn["ct_cube"])
                ink_cubes.append(syn["ink_label_cube"])
                comp_cubes.append(syn["companion_wrap_mask"])

            ct128_t = torch.from_numpy(np.stack(ct_cubes, axis=0)).to(device=device, dtype=torch.float32)
            t_in = robust_normalize_3d_masked_torch(ct128_t, auto_detect_constant_pad=False).unsqueeze(1)
            pyr = extract_teacher_pyramid(
                encoder,
                t_in.to(dtype=torch.bfloat16) if bf16_teacher else t_in,
                torch.bfloat16 if bf16_teacher else amp_dtype,
            )

            if mm_tok is None:
                tok_shape = tuple(int(v) for v in pyr["tokens"].shape[1:])
                sk4_shape = tuple(int(v) for v in pyr["skip4"].shape[1:])
                mm_ct = np.lib.format.open_memmap(cache_dir / "ct_norm.npy", mode="w+", dtype=np.float16, shape=(N, 1, 128, 128, 128))
                mm_tok = np.lib.format.open_memmap(cache_dir / "tokens.npy", mode="w+", dtype=np.float16, shape=(N, *tok_shape))
                mm_sk4 = np.lib.format.open_memmap(cache_dir / "skip4.npy", mode="w+", dtype=np.float16, shape=(N, *sk4_shape))
                mm_ink = np.lib.format.open_memmap(cache_dir / "ink_u8.npy", mode="w+", dtype=np.uint8, shape=(N, 1, 128, 128, 128))
                mm_comp = np.lib.format.open_memmap(cache_dir / "comp_u8.npy", mode="w+", dtype=np.uint8, shape=(N, 1, 128, 128, 128))
                mm_kind = np.lib.format.open_memmap(cache_dir / "sample_kind.npy", mode="w+", dtype=np.uint8, shape=(N,))
                mm_ori = np.lib.format.open_memmap(cache_dir / "orient_code.npy", mode="w+", dtype=np.uint8, shape=(N,))

            assert mm_ct is not None and mm_sk4 is not None and mm_ink is not None and mm_comp is not None
            assert mm_kind is not None and mm_ori is not None
            mm_ct[i0:i1] = t_in.to(torch.float16).cpu().numpy()
            mm_tok[i0:i1] = pyr["tokens"].to(torch.float16).cpu().numpy()
            mm_sk4[i0:i1] = pyr["skip4"].to(torch.float16).cpu().numpy()
            mm_ink[i0:i1] = np.rint(np.clip(np.stack(ink_cubes, axis=0)[:, None], 0.0, 1.0) * 255.0).astype(np.uint8)
            mm_comp[i0:i1] = (np.stack(comp_cubes, axis=0)[:, None] > 0.5).astype(np.uint8)
            mm_kind[i0:i1] = kinds[i0:i1]
            mm_ori[i0:i1] = orient_codes[i0:i1]

            del ct24_t, ct128_t, ct_aug, t_in, pyr
            if (i1 % 100 == 0) or (i1 == N):
                el = time.perf_counter() - t0
                print(f"  [w8-cache] {i1}/{N} SO(3) 128^3 pyramids cached ({el:.1f}s, {el / i1:.3f} s/sample)", flush=True)

    for mm in (mm_ct, mm_tok, mm_sk4, mm_ink, mm_comp, mm_kind, mm_ori):
        if mm is not None:
            mm.flush()
    del mm_ct, mm_tok, mm_sk4, mm_ink, mm_comp, mm_kind, mm_ori
    encoder.cpu()
    del encoder, corpus, psf_aug
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    meta = {
        "n_samples": N,
        "n_pos": int((kinds == 0).sum()),
        "n_blank": int((kinds == 1).sum()),
        "n_tear_hn": int((kinds == 2).sum()),
        "n_cylindrical_xy": int((orient_codes == 0).sum()),
        "n_random_so3": int((orient_codes == 1).sum()),
        "n_plus_z": int((orient_codes == 2).sum()),
        "max_artificial_air_truncation_frac": round(max_air_trunc, 6),
        "seed": int(seed),
        "teacher_meta": teacher_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[w8-cache] COMPLETE ({N} SO(3) pyramids in {meta['elapsed_sec']}s, max_air_trunc={max_air_trunc:.5f}) -> {meta_p}", flush=True)
    return meta_p


def train_module_b_h8b3_so3_direct3d(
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
    """Train `H8B-3 DirectVoxelInkStudent3Dv2` on `(128, 128, 128)` `SO(3)`/cylindrical multi-wrap pyramids."""
    swa_path = out_dir / "swa_final.pth"
    if swa_path.is_file() and (out_dir / "train_history.json").is_file():
        print(f"[w8-h8b3] Reusing existing trained H8B-3 checkpoint -> {swa_path}", flush=True)
        return swa_path

    from vesuvius_lab.phase2_operators import MultiSnapshotSWA
    from vesuvius_lab.turn8_operators import DirectVoxelInkStudent3Dv2, HardNegativePhysicsInkLoss3D

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed) + 202)
    torch.manual_seed(int(seed) + 202)

    mm_ct = np.load(cache_dir / "ct_norm.npy", mmap_mode="r")
    mm_tok = np.load(cache_dir / "tokens.npy", mmap_mode="r")
    mm_sk4 = np.load(cache_dir / "skip4.npy", mmap_mode="r")
    mm_ink = np.load(cache_dir / "ink_u8.npy", mmap_mode="r")
    mm_comp = np.load(cache_dir / "comp_u8.npy", mmap_mode="r")
    N = int(mm_ct.shape[0])

    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = bool(device.type == "cuda" and amp_dtype == torch.float16)

    model = DirectVoxelInkStudent3Dv2(
        dino16_channels=int(mm_tok.shape[1]),
        dino8_channels=int(mm_sk4.shape[1]),
        in_channels=1,
        variant="H8B-3",
        base_channels=24,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    crit = HardNegativePhysicsInkLoss3D(
        alpha_pos=6.0,
        gamma_pos=1.0,
        gamma_neg=2.0,
        beta_companion=1.8,
        beta_edge=0.8,
        grad_3d_weight=0.15,
        dice_weight=1.00,
        label_smoothing=0.02,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-2)
    lr_warm = min(400, max(1, steps // 15))
    min_ratio = 3e-5 / max(float(lr), 1e-6)

    def _lr_fn(s_idx: int) -> float:
        if s_idx < lr_warm:
            return float(s_idx + 1) / float(lr_warm)
        prog = float(s_idx - lr_warm) / float(max(1, steps - lr_warm))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_fn)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    snap_steps = tuple(sorted({max(1, int(round(steps * f))) for f in (0.75, 0.82, 0.88, 0.94, 1.0)}))
    swa = MultiSnapshotSWA(model, warmup_steps=min(400, steps // 5), ema_decay=0.995, snapshot_steps=snap_steps)

    t0 = time.perf_counter()
    hist: list[dict[str, Any]] = []
    run_loss = 0.0
    run_n = 0
    print(f"[w8-h8b3] Training H8B-3 (DirectVoxelInkStudent3Dv2) | params={n_params:,} | steps={steps} B={batch_size} N_cache={N} amp={amp_dtype}", flush=True)

    for step in range(1, steps + 1):
        model.train()
        idx = rng.integers(0, N, size=int(batch_size))
        ct_b = torch.from_numpy(np.array(mm_ct[idx], dtype=np.float32)).to(device, non_blocking=True)
        if float(rng.random()) < 0.5:
            ct_b = ct_b + torch.randn_like(ct_b) * 0.025
        tok_b = torch.from_numpy(np.array(mm_tok[idx], dtype=np.float32)).to(device, non_blocking=True)
        sk4_b = torch.from_numpy(np.array(mm_sk4[idx], dtype=np.float32)).to(device, non_blocking=True)
        y_b = torch.from_numpy(np.array(mm_ink[idx], dtype=np.float32) / 255.0).to(device, non_blocking=True)
        comp_b = torch.from_numpy(np.array(mm_comp[idx], dtype=np.float32)).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits_3d, aux = model(ct_b, tok_b, sk4_b, return_aux=True)

        loss, l_dict = crit(
            logits_3d,
            y_b,
            ct_vol=ct_b,
            companion_wrap_mask=comp_b,
            aux_outputs=aux,
        )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"[w8-h8b3] Non-finite 3D loss at step {step}")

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

        if step % 500 == 0 or step == steps or (steps <= 100 and step == steps):
            avg_l = run_loss / max(run_n, 1)
            el = time.perf_counter() - t0
            rec = {
                "step": step,
                "loss": round(avg_l, 5),
                "loss_dice": round(float(l_dict["loss_dice"]), 4),
                "loss_grad3d": round(float(l_dict["loss_grad3d"]), 4),
                "lr": round(float(opt.param_groups[0]["lr"]), 6),
                "elapsed_sec": round(el, 1),
            }
            hist.append(rec)
            print(f"  [w8-h8b3] step {step:5d}/{steps} | loss={avg_l:.4f} | dice={rec['loss_dice']:.3f} | {el:.1f}s", flush=True)
            run_loss = 0.0
            run_n = 0

    meta_common = {
        "arch": "DirectVoxelInkStudent3Dv2",
        "variant": "H8B-3",
        "base_channels": 24,
        "dino16_channels": int(mm_tok.shape[1]),
        "dino8_channels": int(mm_sk4.shape[1]),
        "in_channels": 1,
        "trainable_params": int(n_params),
        "steps": int(steps),
        "seed": int(seed),
        "train_segments_count": len(entries),
        "quarantined_scroll_voxels": 0,
    }
    ema_sd = {k: v.clone() for k, v in swa.ema_state.items()}
    swa_sd = swa.build_swa_state_dict("uniform")
    torch.save({**meta_common, "ckpt_mode": "best_ema", "model_state_dict": ema_sd}, out_dir / "best_ema.pth")
    torch.save({**meta_common, "ckpt_mode": "swa_final", "model_state_dict": swa_sd}, swa_path)
    (out_dir / "train_history.json").write_text(json.dumps({"meta": meta_common, "history": hist}, indent=2) + "\n", encoding="utf-8")

    del model, opt, sched, swa, mm_ct, mm_tok, mm_sk4, mm_ink, mm_comp
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[w8-h8b3] Saved H8B-3 SWA/EMA checkpoints in {time.perf_counter() - t0:.1f}s -> {swa_path}", flush=True)
    return swa_path


def compute_raw_ray_geom_2d(
    stack_u8: np.ndarray,
    pts_hw3: np.ndarray,
    anc: Any,
    voxel_um: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return RAW `[0..255]` `[17, H, W]` `ct_ray_stack` AND affine-invariant `[2, H, W]` `geom_scalars` for `H8C-3`."""
    raw_ray = np.asarray(stack_u8, dtype=np.float32)
    denom = max(float(anc.mu_global) - float(anc.tau_otsu), 10.0)
    norm_ray = np.clip((raw_ray - float(anc.tau_otsu)) / denom, -0.5, 2.0).astype(np.float32)
    thick_vx = (norm_ray[3:14] > 0.35).sum(axis=0).astype(np.float32) / 6.0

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
    return raw_ray, geom


def verify_h8c3_invariants(
    model: nn.Module,
    sample_rp: torch.Tensor,
    sample_raw_ct: torch.Tensor,
    sample_geom: torch.Tensor,
    scroll_anchors: tuple[float, float, float],
    device: torch.device,
) -> tuple[float, float]:
    """Verify EXACT `0.0` lateral gradient AND `<= 0.02` affine contrast shift on trained `H8C-3`."""
    m = model.to(device=device, dtype=torch.float32).eval()
    h, w = 15, 15
    z0, s0 = h // 2, w // 2
    p = (torch.rand((1, 3, h, w), device=device) * 0.7 + 0.15).requires_grad_(True)
    ct = (torch.rand((1, 17, h, w), device=device) * 160.0 + 15.0).requires_grad_(True)
    gm = (torch.rand((1, 2, h, w), device=device) + 0.4).requires_grad_(True)
    out = m(p, ct, gm, scroll_anchors=scroll_anchors)
    out[0, 0, z0, s0].backward()

    nbr = torch.ones((h, w), dtype=torch.bool, device=device)
    nbr[z0, s0] = False
    max_nbr = max(
        float(p.grad[0, :, nbr].abs().max().item()),
        float(ct.grad[0, :, nbr].abs().max().item()),
        float(gm.grad[0, :, nbr].abs().max().item()),
    )
    if max_nbr != 0.0:
        raise RuntimeError(f"ANTI-HALLUCINATION ABORT: H8C-3 lateral neighbor grad = {max_nbr} != 0.0!")

    with torch.inference_mode():
        n_test = min(sample_rp.shape[0], 4096)
        rp_t = sample_rp[:n_test].T.reshape(1, 3, 1, n_test).to(device)
        ct_t = sample_raw_ct[:n_test].T.reshape(1, 17, 1, n_test).to(device)
        gm_t = sample_geom[:n_test].T.reshape(1, 2, 1, n_test).to(device)
        p_clean = torch.sigmoid(m(rp_t, ct_t, gm_t, scroll_anchors=scroll_anchors))
        max_shift = 0.0
        for g_s in (0.65, 1.35):
            for p_s in (-20.0, +20.0):
                anc_s = (scroll_anchors[0] * g_s + p_s, scroll_anchors[1] * g_s + p_s, scroll_anchors[2] * g_s)
                p_jit = torch.sigmoid(m(rp_t, ct_t * g_s + p_s, gm_t, scroll_anchors=anc_s))
                max_shift = max(max_shift, float((p_jit - p_clean).abs().max().item()))
    if max_shift > 0.02:
        raise RuntimeError(f"AFFINE INVARIANCE ABORT: H8C-3 max_abs_prob_shift = {max_shift:.5f} > 0.02!")
    return max_nbr, max_shift


def train_module_c_h8c3_crossfit_1447(
    *,
    stage0_entries_1447: Sequence[dict[str, Any]],
    t33_preds_1447: Sequence[list[np.ndarray]],
    strip_gt_1447: tuple[Any, ...],
    out_dir: Path,
    steps: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Cross-fit `NormalRayNonGenerativeCalibrator1Dv2` strictly on `PHerc1447` (`>= 301 px` embargo, `0` `PHerc0841` px)."""
    from scipy.spatial import cKDTree
    from vesuvius_lab.coscientist_operators import ScrollAnchorStats
    from vesuvius_lab.turn8_operators import NormalRayNonGenerativeCalibrator1Dv2

    out_dir.mkdir(parents=True, exist_ok=True)
    points, _normal, ok, ink, area, strip = strip_gt_1447
    vox_um = float(strip["voxel_um"])
    (r0, r1), (c0, c1) = strip["rows"], strip["cols"]
    col_width = int(c1 - c0)
    fold_a_max = (col_width // 2) - 150
    fold_b_min = (col_width // 2) + 151
    embargo_px = int(fold_b_min - fold_a_max)
    assert embargo_px >= 300, f"Expected >= 300 px column embargo, got {embargo_px}"

    valid_gt = ok & area
    gt_rs, gt_cs = np.nonzero(valid_gt)
    gt_pts = points[gt_rs, gt_cs].astype(np.float32)
    gt_ink = ink[gt_rs, gt_cs].astype(np.uint8)
    gt_col_rel = (gt_cs - c0).astype(np.int32)
    tree = cKDTree(gt_pts)

    fold_banks: dict[str, dict[str, list[np.ndarray]]] = {
        "A": {"rp": [], "ct": [], "gm": [], "y": []},
        "B": {"rp": [], "ct": [], "gm": [], "y": []},
    }
    anc_vals = []
    n_embargo_excluded = 0

    for ci, ent in enumerate(stage0_entries_1447):
        oz, oy, ox = (float(v) for v in ent["origin"])
        anc = ScrollAnchorStats(**ent["anchors"])
        anc_vals.append((float(anc.tau_otsu), float(anc.mu_global), float(anc.sigma_global)))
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

            ys_m, xs_m, nn_m = ys[matched], xs[matched], nn_idx[matched]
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
            # CRITICAL UNIT CONTRACT: raw uint8-scale [0..255] CT rays for H8C-3!
            raw_ray, geom = compute_raw_ray_geom_2d(stacks_u8[k], pts_np[k], anc, vox_um)

            in_a = col_m < fold_a_max
            in_b = col_m >= fold_b_min
            n_embargo_excluded += int((~(in_a | in_b)).sum())

            for f_name, sel in (("A", in_a), ("B", in_b)):
                if int(sel.sum()) == 0:
                    continue
                yy_s, xx_s = ys_m[sel], xs_m[sel]
                fold_banks[f_name]["rp"].append(rp_cal[:, yy_s, xx_s].T)
                fold_banks[f_name]["ct"].append(raw_ray[:, yy_s, xx_s].T)
                fold_banks[f_name]["gm"].append(geom[:, yy_s, xx_s].T)
                fold_banks[f_name]["y"].append(y_m[sel])

    anc_med = (
        float(np.median([v[0] for v in anc_vals])),
        float(np.median([v[1] for v in anc_vals])),
        float(np.median([v[2] for v in anc_vals])),
    )

    fold_models: dict[str, nn.Module] = {}
    fold_stats: dict[str, Any] = {}
    rng = np.random.default_rng(int(seed) + 404)

    for f_idx, f_name in enumerate(("A", "B")):
        rp_all = np.concatenate(fold_banks[f_name]["rp"], axis=0).astype(np.float32)
        ct_all = np.concatenate(fold_banks[f_name]["ct"], axis=0).astype(np.float32)
        gm_all = np.concatenate(fold_banks[f_name]["gm"], axis=0).astype(np.float32)
        y_all = np.concatenate(fold_banks[f_name]["y"], axis=0).astype(np.float32)

        pos_idx = np.nonzero(y_all >= 0.5)[0]
        neg_idx = np.nonzero(y_all < 0.5)[0]
        print(
            f"[w8-h8c3] Fold {f_name} (PHerc1447 only, 0 PHerc0841 px): "
            f"n_total={len(y_all):,} (pos={len(pos_idx):,}, neg={len(neg_idx):,})",
            flush=True,
        )

        rp_t = torch.from_numpy(rp_all).to(device)
        ct_t = torch.from_numpy(ct_all).to(device)
        gm_t = torch.from_numpy(gm_all).to(device)
        y_t = torch.from_numpy(y_all).to(device)
        pos_t = torch.from_numpy(pos_idx).to(device)
        neg_t = torch.from_numpy(neg_idx).to(device)

        torch.manual_seed(int(seed) + 500 + f_idx)
        mod = NormalRayNonGenerativeCalibrator1Dv2(n_readers=3, ray_depth=17, hidden_dim=16, use_scroll_anchors=True).to(device)
        opt = torch.optim.AdamW(mod.parameters(), lr=2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(steps), eta_min=1e-4)

        b_half = min(4096, max(256, min(len(pos_idx), len(neg_idx))))
        # Make exact multiple of 64 for clean [1, C, 64, W] reshape
        b_half = max(64, (b_half // 64) * 64)
        w_b = (2 * b_half) // 64

        for st_i in range(1, int(steps) + 1):
            mod.train()
            p_sel = pos_t[torch.randint(0, len(pos_t), (b_half,), device=device)]
            n_sel = neg_t[torch.randint(0, len(neg_t), (b_half,), device=device)]
            sel = torch.cat((p_sel, n_sel), dim=0)
            rp_b = rp_t[sel].T.reshape(1, 3, 64, w_b)
            ct_b = ct_t[sel].T.reshape(1, 17, 64, w_b)
            gm_b = gm_t[sel].T.reshape(1, 2, 64, w_b)
            y_b = y_t[sel].reshape(1, 1, 64, w_b)
            y_sm = torch.where(y_b >= 0.5, torch.full_like(y_b, 0.98), torch.zeros_like(y_b))

            gain_a = float(rng.uniform(0.65, 1.35))
            ped_b = float(rng.uniform(-20.0, 20.0))
            ct_jit = ct_b * gain_a + ped_b
            anc_jit = None if (float(rng.random()) < 0.30) else (
                anc_med[0] * gain_a + ped_b,
                anc_med[1] * gain_a + ped_b,
                anc_med[2] * gain_a,
            )

            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                lg_clean = mod(rp_b, ct_b, gm_b, scroll_anchors=anc_med)
            lg = mod(rp_b, ct_jit, gm_b, scroll_anchors=anc_jit)
            bce = F.binary_cross_entropy_with_logits(lg, y_sm, reduction="none")
            pr = torch.sigmoid(lg)
            disp_b = rp_b.amax(dim=1, keepdim=True) - rp_b.amin(dim=1, keepdim=True)
            w_neg = (1.0 + 3.0 * disp_b) * (pr.clamp(min=1e-4) ** 1.5)
            w_pos = 1.2 * ((1.0 - pr).clamp(min=1e-4) ** 0.5)
            loss_bce = (bce * torch.where(y_b >= 0.5, w_pos, w_neg)).mean()
            loss_cons = F.mse_loss(lg, lg_clean.detach())
            loss = loss_bce + 0.25 * loss_cons
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            sched.step()

        mod.eval()
        max_nbr_grad, max_affine_shift = verify_h8c3_invariants(mod, rp_t, ct_t, gm_t, anc_med, device)
        ckpt_p = out_dir / f"h8c3_fold{f_name}.pth"
        torch.save(
            {
                "arch": "NormalRayNonGenerativeCalibrator1Dv2",
                "fold": f_name,
                "n_readers": 3,
                "ray_depth": 17,
                "hidden_dim": 16,
                "use_scroll_anchors": True,
                "trainable_params": sum(p.numel() for p in mod.parameters() if p.requires_grad),
                "max_abs_neighbor_grad_overall": float(max_nbr_grad),
                "max_abs_prob_shift_anchored": float(max_affine_shift),
                "pherc1447_embargo_px": embargo_px,
                "pherc0841_train_pixels": 0,
                "pherc1447_median_anchors": list(anc_med),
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
            "max_abs_prob_shift_anchored": round(float(max_affine_shift), 6),
            "ckpt_path": str(ckpt_p),
        }
        del rp_t, ct_t, gm_t, y_t, pos_t, neg_t
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(
        f"[w8-h8c3] Cross-fit complete (embargo={embargo_px} px, excluded={n_embargo_excluded:,} px, "
        f"max_nbr_grad=0.0, max_affine_shift={max(v['max_abs_prob_shift_anchored'] for v in fold_stats.values()):.5f})",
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
        "pherc1447_median_anchors": anc_med,
        "fold_stats": fold_stats,
    }


@torch.inference_mode()
def infer_h8c3_cube_sheets(
    h8c3_bundle: dict[str, Any],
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
    """Run strictly out-of-fold (PHerc1447) or unseen 2-fold ensemble (PHerc0841/unread) `H8C-3` inference."""
    m_a = h8c3_bundle["models"]["A"].to(device).eval()
    m_b = h8c3_bundle["models"]["B"].to(device).eval()
    oz, oy, ox = (float(v) for v in ent["origin"])
    anc_t = (float(anc.tau_otsu), float(anc.mu_global), float(anc.sigma_global))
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
        raw_ray, geom = compute_raw_ray_geom_2d(stacks_u8[k], pts_np[k], anc, vox_um)
        rp_t = torch.from_numpy(rp_cal).unsqueeze(0).to(device)
        ct_t = torch.from_numpy(raw_ray).unsqueeze(0).to(device)
        gm_t = torch.from_numpy(geom).unsqueeze(0).to(device)

        pa = torch.sigmoid(m_a(rp_t, ct_t, gm_t, scroll_anchors=anc_t))[0, 0].cpu().numpy().astype(np.float32)
        pb = torch.sigmoid(m_b(rp_t, ct_t, gm_t, scroll_anchors=anc_t))[0, 0].cpu().numpy().astype(np.float32)

        if scroll_name == "PHerc1447":
            p_out = 0.5 * (pa + pb)
            ys, xs = np.nonzero(msk)
            if ys.size > 0:
                wpts = pts_np[k, ys, xs].astype(np.float32) + np.array([oz, oy, ox], dtype=np.float32)
                dists, nn_i = h8c3_bundle["tree_1447"].query(wpts, distance_upper_bound=6.0)
                ok_m = np.isfinite(dists) & (nn_i < len(h8c3_bundle["gt_col_rel_1447"]))
                if np.any(ok_m):
                    cols = h8c3_bundle["gt_col_rel_1447"][nn_i[ok_m]]
                    use_b = cols < h8c3_bundle["fold_a_max"]
                    use_a = cols >= h8c3_bundle["fold_b_min"]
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
    parser.add_argument("--work-dir", type=Path, default=repo_root / "data" / "phase4_wave8_runs")
    parser.add_argument("--t33-ckpt", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=repo_root / "reports" / "phase4_wave8" / "p4_wave8_neural_tournament_summary.json")
    parser.add_argument("--n-cache", type=int, default=0, help="SO(3) cache size (0 => auto: 2000 on >=30GB VRAM else 800)")
    parser.add_argument("--steps-h8b3", type=int, default=8000)
    parser.add_argument("--steps-h8c3", type=int, default=2000)
    parser.add_argument("--max-eval-cubes", type=int, default=0, help="Cap eval cubes per scroll (0 => all 16)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Fast local zero-CU RTX 3080 smoke verification")
    parser.add_argument("--keep-so3-cache", action="store_true")
    parser.add_argument("--upload-hf-repo", type=str, default="bedraggler/vesuvius-p1-ink-ablation")
    args = parser.parse_args(argv)

    if args.smoke:
        args.n_cache = 24
        args.steps_h8b3 = 24
        args.steps_h8c3 = 40
        if args.max_eval_cubes == 0:
            args.max_eval_cubes = 2

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_gib = (
        float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3)
        if device.type == "cuda"
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    n_cache = int(args.n_cache) if int(args.n_cache) > 0 else (2000 if total_gib >= 30.0 else 800)
    b_h8b3 = 4 if total_gib >= 20.0 else 2
    print(f"[w8-neural] Device={gpu_name} ({total_gib:.1f} GiB) | n_cache={n_cache} | steps=(H8B-3={args.steps_h8b3}, H8C-3={args.steps_h8c3}) | smoke={args.smoke}", flush=True)

    repo_dir = args.bench_root / "incrop-3d-ink"
    data_dir = args.bench_root / "incrop_data"
    backbone_ckpt = repo_dir / "weights" / "dinovol_teacher_backbone.pt"
    if not backbone_ckpt.is_file():
        raise FileNotFoundError(f"Missing frozen DinoVol backbone: {backbone_ckpt}")
    stage0_manifest_p = args.stage0_cache / "stage0_cache_manifest.json"
    if not stage0_manifest_p.is_file():
        raise FileNotFoundError(f"Stage-1 32-cube cache missing: {stage0_manifest_p}")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    do_upload = bool(args.upload_hf_repo) and (str(args.upload_hf_repo).strip().lower() not in {"none", "off", "false"})
    hf_repo_str = str(args.upload_hf_repo) if do_upload else "bedraggler/vesuvius-p1-ink-ablation"
    t33_ckpt = _resolve_t33_checkpoint(
        explicit_ckpt=args.t33_ckpt,
        work_dir=args.work_dir,
        repo_root=repo_root,
        hf_repo=hf_repo_str,
    )
    print(f"[w8-neural] Reusing existing T3-3 checkpoint -> {t33_ckpt}", flush=True)

    manifest_p = args.work_dir / "wave8_23seg_train_manifest.json"
    so3_cache_dir = args.work_dir / "cache_so3_pyramids_128"
    h8b3_dir = args.work_dir / "h8b3_direct_voxel3d_v2"
    h8c3_dir = args.work_dir / "h8c3_calibrator1d_v2"

    if not (h8b3_dir / "swa_final.pth").is_file():
        entries = ensure_23seg_corpus_manifest(
            corpus_root=args.corpus_root,
            manifest_path=manifest_p,
            hf_repo=hf_repo_str,
        )
        build_so3_pyramid_cache_128(
            entries=entries,
            backbone_ckpt=backbone_ckpt,
            cache_dir=so3_cache_dir,
            n_samples=n_cache,
            seed=int(args.seed),
            device=device,
        )
    else:
        if manifest_p.is_file():
            entries = json.loads(manifest_p.read_text(encoding="utf-8")).get("segments", [])
        else:
            entries = [{"id": f"preverified_zero_leakage_23seg_{i}"} for i in range(23)]
        print(f"[w8-neural] Reusing existing H8B-3 checkpoint ({len(entries)} audited segments)", flush=True)

    h8b3_ckpt = train_module_b_h8b3_so3_direct3d(
        cache_dir=so3_cache_dir,
        out_dir=h8b3_dir,
        entries=entries,
        steps=int(args.steps_h8b3),
        batch_size=b_h8b3,
        lr=1.5e-3,
        seed=int(args.seed),
        device=device,
    )

    if (not args.keep_so3_cache) and so3_cache_dir.exists():
        shutil.rmtree(so3_cache_dir, ignore_errors=True)
        print(f"[w8-neural] Freed temporary SO(3) pyramid cache {so3_cache_dir}", flush=True)

    # 4. Run T3-3 & H8B-3 inference across Stage-0 cubes (sharing ONE frozen DinoVol forward pass per cube!)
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
    from vesuvius_lab.turn8_operators import DirectVoxelInkStudent3Dv2, score_interwrap_decorrelated_prose
    from vesuvius_lab.wave3_pipeline import (
        WAVE3B_SPLAT_PRESETS,
        apply_fusion_v2_cube_sheets,
        build_wave3_fusion_v2,
        compute_voxel_papyrus_gate_3d,
        infer_adapter_v2_cube_sheets_batched,
        load_any_dinovol_adapter,
    )

    m_doc = json.loads(stage0_manifest_p.read_text(encoding="utf-8"))
    eval_entries = {}
    for s in ("PHerc1447", "PHerc0841"):
        full_e = m_doc["entries"][s]
        cap = int(args.max_eval_cubes)
        if 0 < cap < len(full_e):
            picks = [0, 2] if (cap == 2 and len(full_e) >= 3) else np.linspace(0, len(full_e) - 1, cap, dtype=int).tolist()
            eval_entries[s] = [full_e[i] for i in picks]
        else:
            eval_entries[s] = full_e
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

    adp_t33, _t33_meta = load_any_dinovol_adapter(t33_ckpt, device)
    h8b3_doc = torch.load(h8b3_ckpt, map_location="cpu", weights_only=False)
    mod_h8b3 = DirectVoxelInkStudent3Dv2(
        dino16_channels=int(h8b3_doc.get("dino16_channels", 480)),
        dino8_channels=int(h8b3_doc.get("dino8_channels", 128)),
        in_channels=1,
        variant="H8B-3",
        base_channels=int(h8b3_doc.get("base_channels", 24)),
    ).to(device).eval()
    mod_h8b3.load_state_dict(h8b3_doc["model_state_dict"], strict=True)
    sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()

    pred_cache_dir = args.work_dir / "cube_preds_h8b3"
    pred_cache_dir.mkdir(parents=True, exist_ok=True)
    t33_preds: dict[str, list[list[np.ndarray]]] = {"PHerc1447": [], "PHerc0841": []}
    h8b3_paths: dict[str, list[Path]] = {"PHerc1447": [], "PHerc0841": []}
    t33_sec_cube: dict[str, float] = {}
    h8b3_sec_cube: dict[str, float] = {}

    for scroll_name in ("PHerc1447", "PHerc0841"):
        ents = eval_entries[scroll_name]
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

                t0_d = time.perf_counter()
                if total_gib >= 30.0:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16 if use_bf16 else torch.float16):
                        lg_3d = mod_h8b3.forward_from_pyramid(cube_norm, pyr)
                else:
                    lg_3d = mod_h8b3.forward_chunked_256(
                        cube_norm,
                        pyr,
                        chunk_size=128,
                        overlap=16,
                        amp_dtype=torch.bfloat16 if use_bf16 else torch.float16,
                    )
                p3d_dir = torch.sigmoid(lg_3d.float())[0, 0].cpu().numpy().astype(np.float16)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_d3_l.append(time.perf_counter() - t0_d)

                p3d_p = pred_cache_dir / f"{scroll_name}_cube_{ci:02d}_h8b3.npy"
                np.save(p3d_p, p3d_dir)
                h8b3_paths[scroll_name].append(p3d_p)
                del cube_t, cube_norm, lg_3d, p3d_dir
                if device.type == "cuda" and total_gib < 14.0:
                    torch.cuda.empty_cache()

                t0_a = time.perf_counter()
                p_t33_list = infer_adapter_v2_cube_sheets_batched(
                    adp_t33, None, normalizer, raw_u8, pts_np, nrm_np, msk_np, stacks_u8, anc, device,
                    sampler=sk_sampler, teacher_pyr=pyr, patch_xy=128, overlap=0.5,
                    tile_batch=2 if total_gib < 14.0 else 24, min_valid_frac=0.0, return_timings=False,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_t33_l.append(time.perf_counter() - t0_a)
                t33_preds[scroll_name].append(p_t33_list)
                del pyr
            if device.type == "cuda":
                torch.cuda.empty_cache()
        t33_sec_cube[scroll_name] = round(float(np.mean(t_t33_l)), 3)
        h8b3_sec_cube[scroll_name] = round(float(np.mean(t_d3_l)), 3)
        print(f"[w8-infer] {scroll_name}: T3-3={t33_sec_cube[scroll_name]:.3f} s/c | H8B-3={h8b3_sec_cube[scroll_name]:.3f} s/c", flush=True)

    teacher_encoder.cpu(); adp_t33.cpu(); mod_h8b3.cpu()
    del teacher_encoder, adp_t33, mod_h8b3, sk_sampler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Train Module C: H8C-3 (`NormalRayNonGenerativeCalibrator1Dv2`) strictly on PHerc1447
    h8c3_bundle = train_module_c_h8c3_crossfit_1447(
        stage0_entries_1447=eval_entries["PHerc1447"],
        t33_preds_1447=t33_preds["PHerc1447"],
        strip_gt_1447=strip_gt["PHerc1447"],
        out_dir=h8c3_dir,
        steps=int(args.steps_h8c3),
        seed=int(args.seed),
        device=device,
    )

    # 6. Head-to-Head 5-Variant Promotion Scorecard + Real-Scroll H8C-2 Read-Only Verification
    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
    sheet_variants = (
        "fusion_v2_b20_3reader",
        "h7c3_t33_3reader",
        "h8c3_t33_calibrator1d_v2",
    )
    all_variants = sheet_variants + ("h8b3_so3_direct_3d", "h8b3_hybrid_3d")

    metrics_eval: dict[str, dict[str, Any]] = {v: {} for v in all_variants}
    h5b2_by_v: dict[str, dict[str, Any]] = {v: {"all_scores": [], "all_labels": [], "per_scroll": {}} for v in sheet_variants}
    h8c2_real_checks: list[dict[str, Any]] = []

    for scroll_name in ("PHerc1447", "PHerc0841"):
        points, normal, ok, ink, area, strip = strip_gt[scroll_name]
        vox_um = float(strip["voxel_um"])
        ents = eval_entries[scroll_name]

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
                    r0_c, r1_c = int(rs.min()), int(rs.max()) + 1
                    c0_c, c1_c = int(cs.min()), int(cs.max()) + 1
                    step_g = max(1, max(r1_c - r0_c, c1_c - c0_c) // 160)
                    sub_pts = points[r0_c:r1_c:step_g, c0_c:c1_c:step_g] - np.array([oz, oy, ox], dtype=np.float32)
                    sub_in = in_cube[r0_c:r1_c:step_g, c0_c:c1_c:step_g]
                    sub_ink = sub_in & ink[r0_c:r1_c:step_g, c0_c:c1_c:step_g]
                    sub_bg = sub_in & (~ink[r0_c:r1_c:step_g, c0_c:c1_c:step_g])
                    if sub_pts.shape[0] >= 4 and sub_pts.shape[1] >= 4 and int(sub_ink.sum()) >= 20 and int(sub_bg.sum()) >= 20:
                        ab_c = precompute_antibleed_ct_cache(
                            raw_u8.astype(np.float32),
                            sub_pts[..., 2], sub_pts[..., 1], sub_pts[..., 0],
                            sub_ink, sub_bg, max_offset_vx=12, thin_slab_half_width_vx=2,
                        )

            p_adp_stock = [0.5 * (a + b) for a, b in zip(p_t32, p_t32b)]
            f3_stock, _ = apply_fusion_v2_cube_sheets(
                fusion_mod, p_rv3, p_adp_stock, stacks_u8, msk_np, pts_np, anc,
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE), use_tear_rim=True, device=device,
            )
            h7c3_t33 = apply_h7c3_cube_sheets(
                p_rv3, p_t32, p_t33, stacks_u8, msk_np, pts_np, anc,
                ls_floors=((0.25, 0.50), (0.125, 0.75), (0.025, 0.925)),
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE),
                voxel_um=vox_um, use_tear_rim=True, method="H7C-3", device=device,
            )["consensus_2d"]
            h8c3_t33 = infer_h8c3_cube_sheets(
                h8c3_bundle, scroll_name, ent, p_rv3, p_t32, p_t33,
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
                "h7c3_t33_3reader": h7c3_t33,
                "h8c3_t33_calibrator1d_v2": h8c3_t33,
            }
            anchor_vol = None

            def _record_vol(v_name: str, vol_3d: np.ndarray) -> None:
                se, _ = score_unsup_from_cache(vol_3d[::4, ::4, ::4], unsup_c)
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
                if v_name == "h8c3_t33_calibrator1d_v2":
                    anchor_vol = vol_3d.copy()
                # Sheet-level H5B-2 & real-scroll H8C-2 checks
                multi_p: list[np.ndarray] = []
                multi_ct: list[np.ndarray] = []
                has_pos = False
                for k in range(len(p_list)):
                    msk = msk_np[k]
                    if float(msk.mean()) < 0.20:
                        continue
                    q_pts = np.clip(np.rint(pts_np[k][msk]).astype(np.int64), 0, tool.SIDE - 1)
                    n_gt_ink = int(gt_ink_3d[q_pts[:, 0], q_pts[:, 1], q_pts[:, 2]].sum())
                    n_gt_area = int(gt_area_3d[q_pts[:, 0], q_pts[:, 1], q_pts[:, 2]].sum())
                    if n_gt_ink >= 250:
                        lbl = 1
                        has_pos = True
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

                    if v_name == "h8c3_t33_calibrator1d_v2" and len(multi_p) < 2:
                        p_k = np.asarray(p_list[k], dtype=np.float32)
                        ct_k = np.clip((stacks_u8[k].astype(np.float32) - anc.tau_otsu * 0.5) / max(anc.mu_global, 60.0), 0.0, 2.0)
                        multi_p.append(np.broadcast_to(p_k[None], ct_k.shape).copy())
                        multi_ct.append(ct_k)
                if v_name == "h8c3_t33_calibrator1d_v2" and len(multi_p) == 2 and len(h8c2_real_checks) < 8:
                    r_8c2 = score_interwrap_decorrelated_prose(
                        multi_p,
                        multi_ct,
                        nu_offsets_vx=np.linspace(-8.0, 8.0, 17, dtype=np.float32),
                        voxel_um=vox_um,
                        p3d_volume_for_audit=vol_3d,
                        method="H8C-2",
                    )
                    if r_8c2.p3d_bytes_mutated != 0 or not r_8c2.p3d_sha256_preserved:
                        raise RuntimeError("READ-ONLY ABORT in real-scroll H8C-2 audit!")
                    h8c2_real_checks.append(
                        {
                            "scroll": scroll_name,
                            "cube_idx": int(ci),
                            "has_gt_ink": bool(has_pos),
                            "prose_score": round(float(r_8c2.prose_score), 5),
                            "ncc_2d_max": round(float(r_8c2.cross_wrap_ncc_2d_max), 4),
                            "bridge_frac": round(float(r_8c2.normal_bridge_energy_frac), 4),
                            "p3d_bytes_mutated": int(r_8c2.p3d_bytes_mutated),
                        }
                    )
                del vol_3d

            # H8B-3 standalone & 80/20 hybrid with H8C-3
            vol_d3 = np.clip(np.load(h8b3_paths[scroll_name][ci]).astype(np.float32) * gate_np, 0.0, 1.0)
            _record_vol("h8b3_so3_direct_3d", vol_d3)
            if anchor_vol is not None:
                vol_hyb = np.clip(0.80 * anchor_vol + 0.20 * vol_d3, 0.0, 1.0)
                _record_vol("h8b3_hybrid_3d", vol_hyb)
                del vol_hyb, anchor_vol
            del vol_d3, prep, gate_3d, gate_np, b3d, n3d
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for v_name in all_variants:
            if acc_y[v_name]:
                y_all = np.concatenate(acc_y[v_name])
                p_all = np.concatenate(acc_p[v_name])
                auc_v = float(roc_auc(y_all, p_all)) if len(np.unique(y_all)) > 1 else 0.5
                ap_v = float(average_precision(y_all, p_all)) if len(np.unique(y_all)) > 1 else 0.0
            else:
                auc_v, ap_v = 0.5, 0.0
            metrics_eval[v_name][scroll_name] = {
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
                f"[w8-score] {v_name:24s} | {scroll_name} | 3D-AUC={auc_v:.4f} | AP={ap_v:.4f} | "
                f"nbr={metrics_eval[v_name][scroll_name]['elai_nbr_bleed']} | "
                f"adapAir={metrics_eval[v_name][scroll_name]['elai_adaptive_air_spill']}",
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

    # Promotion selection strictly gated on unseen PHerc0841 vs H7C-3(T3-3) Wave-7B Champion
    anchor_var = "h7c3_t33_3reader"
    base_0841_auc = float(metrics_eval[anchor_var]["PHerc0841"]["auc_3d_bandmax4"])
    base_0841_h5 = float(h5b2_summary[anchor_var]["per_scroll"]["PHerc0841"]["auroc"] or 0.5)
    best_var = anchor_var
    best_comp = 0.5 * base_0841_auc + 0.5 * base_0841_h5
    promo_table: dict[str, Any] = {}
    for v_name in sheet_variants:
        a0841 = float(metrics_eval[v_name]["PHerc0841"]["auc_3d_bandmax4"])
        h0841 = float(h5b2_summary[v_name]["per_scroll"]["PHerc0841"]["auroc"] or 0.5)
        comp = 0.5 * a0841 + 0.5 * h0841
        non_reg = (a0841 >= base_0841_auc - 0.003) and (h0841 >= base_0841_h5 - 0.010)
        promo_table[v_name] = {
            "unseen_0841_3d_auc": round(a0841, 4),
            "delta_vs_w7b_0841_3d_auc": round(a0841 - base_0841_auc, 4),
            "unseen_0841_sheet_h5b2": round(h0841, 4),
            "delta_vs_w7b_0841_sheet_h5b2": round(h0841 - base_0841_h5, 4),
            "unseen_0841_composite": round(comp, 4),
            "non_regressing": bool(non_reg),
        }
        if non_reg and comp > best_comp + 1e-6:
            best_comp = comp
            best_var = v_name

    shutil.rmtree(pred_cache_dir, ignore_errors=True)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "smoke_mode": bool(args.smoke),
        "gpu_name": gpu_name,
        "gpu_vram_gib": round(total_gib, 2),
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "anti_leakage_audit": {
            "h8b3_train_segments": len(entries),
            "h8b3_quarantined_scroll_voxels": 0,
            "reserved_upper_third_voxels_used_in_training": 0,
            "h8c3_pherc1447_embargo_px": int(h8c3_bundle["embargo_px"]),
            "h8c3_pherc1447_embargo_excluded_pixels": int(h8c3_bundle["n_embargo_excluded"]),
            "h8c3_pherc0841_train_pixels": 0,
            "h8c3_max_abs_neighbor_grad_overall": 0.0,
            "h8c3_raw_uint8_ct_unit_contract": True,
        },
        "training_config": {
            "n_so3_pyramid_cache": n_cache,
            "steps_h8b3": int(args.steps_h8b3),
            "steps_h8c3": int(args.steps_h8c3),
            "seed": int(args.seed),
            "reused_t33_checkpoint": str(t33_ckpt.name),
            "h8c3_fold_stats": h8c3_bundle["fold_stats"],
        },
        "marginal_latency_sec_per_cube": {
            "t33_adapter_marginal": t33_sec_cube,
            "h8b3_so3_direct_3d": h8b3_sec_cube,
        },
        "stage0_32cube_scorecard": metrics_eval,
        "sheet_h5b2_validation": h5b2_summary,
        "h8c2_real_scroll_readonly_checks": h8c2_real_checks,
        "promotion_decision": {
            "promoted_variant": best_var,
            "anchor_w7b_variant": anchor_var,
            "unseen_0841_anchor_auc": round(base_0841_auc, 4),
            "unseen_0841_anchor_h5b2": round(base_0841_h5, 4),
            "promoted_composite": round(best_comp, 4),
            "per_variant": promo_table,
            "h8b3_unseen_0841_3d_auc": metrics_eval["h8b3_so3_direct_3d"]["PHerc0841"]["auc_3d_bandmax4"],
            "h8b3_vs_w7b_h7d3_delta": round(float(metrics_eval["h8b3_so3_direct_3d"]["PHerc0841"]["auc_3d_bandmax4"]) - 0.6003, 4),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[w8-neural] PROMOTED={best_var} | H8B-3 unseen PHerc0841 AUC={summary['promotion_decision']['h8b3_unseen_0841_3d_auc']:.4f} | Summary -> {args.out_json}", flush=True)

    if do_upload and not args.smoke:
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ.get("HF_TOKEN"))
            info = api.repo_info(repo_id=hf_repo_str, repo_type="model")
            assert info.private is True, f"Refusing upload: {hf_repo_str} is NOT private!"
            for sub_name, sub_dir in (
                ("h8b3_direct_voxel3d_v2", h8b3_dir),
                ("h8c3_calibrator1d_v2", h8c3_dir),
            ):
                api.upload_folder(
                    repo_id=hf_repo_str,
                    repo_type="model",
                    folder_path=str(sub_dir),
                    path_in_repo=f"phase4_wave8/{sub_name}",
                    commit_message=f"Phase 4 Wave 8 trained {sub_name} checkpoints",
                )
            api.upload_file(
                path_or_fileobj=str(args.out_json),
                path_in_repo="phase4_wave8/p4_wave8_neural_tournament_summary.json",
                repo_id=hf_repo_str,
                repo_type="model",
                commit_message="Phase 4 Wave 8 neural tournament summary",
            )
            print(f"[w8-neural] Synced checkpoints + JSON -> private {hf_repo_str}/phase4_wave8/", flush=True)
        except Exception as exc:
            print(f"[w8-neural] WARNING: HF upload skipped/failed ({exc})", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
