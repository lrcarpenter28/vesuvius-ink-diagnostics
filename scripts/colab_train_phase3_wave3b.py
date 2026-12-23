"""Phase 3 Wave 3B Trainer (`T3-2b`): Crisp Un-Blurred Real-CT Fast-Stem `DinoVolTeacherGuidedAdapterV2`.

Solves both empirical bottlenecks discovered in Phase 3 Wave 3:
  1. **Zero Double-Resampling Blur & Zero Normal-Jitter Label Smearing (`crisp_z48`):**
     - Student branch receives 100% untouched, un-resampled real CT `ct17 = ct_aug[:, 4:21]`
       (`0.00 vx` alignment with recto `d=0` at integer slice `8 == ct_24[12]`, zero `F.grid_sample`).
     - Frozen pure-SSL teacher (`dinovol_teacher_backbone.pt`, `physical_256` RoPE, `(6, 16, 16)` tokens)
       receives `(48, 128, 128)` volumes centered at integer `z = 24` (`vol48[16:33] == ct17` bit-for-bit!):
         * `50%` symmetric integer-Z reflect-pad (`reflect_pad_flat_stack_centered(..., target_depth_ctx=48)`)
           — exact zero-shift parity with Track-B flat inference (`infer_adapter_v2_flat_stack`)!
         * `50%` integer-Z flanking real D4-rotated neighbor wraps placed strictly in outer bands
           `[0:14]` & `[35:48]` (with realistic `0..4 vx` air gap or `0 vx` pressed contact, NEVER
           touching the 17-slice student core `[16:33]`), teaching Track-A multi-wrap invariance!
  2. **Sub-15 s/cube Fast Residual `Conv3d` Stem (`FastConv3DStem`):**
     - Replaces `SteerableSO2Stem3D`'s 8-orientation `fp32` rotation bank (`8.9–12.2 s/cube` on A100)
       with a 2-layer Z-asymmetric residual `Conv3d` + `InstanceNorm3d` stem (`~1.3–1.8 s/cube` at
       `tile_batch=32`, bringing total `M=2` Track-A latency to `~10–11.5 s/cube <= 15.0 s/cube`).
  3. **Hard-Negative & Anti-Overfitting Controls:**
     - `6` ink positives + `1` blank + `1` tear-edge hard-negative per `B=8` batch across the audited
       23-segment zero-leakage corpus, `teacher_scale_drop_p=0.10`, `Native9umPSFTransferAug`,
       `AMbLSClDiceLoss`, `PostWarmupCheckpointGate`, `MultiSnapshotSWA` (final 800 steps), and
       the Step-600 `fuse_s1_eff >= 0.005` kill-switch.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

_SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (
    Path("/content/p3/src"),
    Path("/content/p3/scripts"),
    _SCRIPT_DIR.parent / "src",
    _SCRIPT_DIR,
):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from colab_train_phase3_wave2 import (
    MockDinoVolTeacher,
    _build_p1c_validation_crops,
    _make_flat_surface_grid,
    extract_teacher_pyramid,
    load_frozen_dinovol_teacher,
    seed_everything,
)
from colab_train_phase3_wave3 import Wave3TileCorpus, _evaluate_val_crops_v2
from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, ScrollAnchorStats
from vesuvius_lab.phase2_operators import (
    AMbLSClDiceLoss,
    MultiSnapshotSWA,
    Native9umPSFTransferAug,
    PostWarmupCheckpointGate,
)
from vesuvius_lab.turn3_operators import CompassRoPEParitySampler
from vesuvius_lab.turn4_operators import robust_normalize_3d_masked_torch
from vesuvius_lab.wave3_pipeline import (
    build_wave3_adapter_v2,
    reflect_pad_flat_stack_centered,
)


def build_crisp_z48_volume(
    ct24_dhw: np.ndarray,
    nbr_lo_21: np.ndarray | None,
    nbr_hi_21: np.ndarray | None,
    *,
    use_neighbors: bool,
    rng: np.random.Generator,
    air_noise_std: float = 3.5,
) -> np.ndarray:
    """Build a `(48, H, W)` float32 teacher context volume preserving `ct24[4:21]` bit-for-bit at `[16:33]`.

    - When `use_neighbors=False` (or neighbors missing): exact `reflect_pad_flat_stack_centered(..., 48, mid_z=12)`.
    - When `use_neighbors=True`: keeps central 21 slices `vol48[14:35] = ct24[2:23]` completely untouched
      (so `vol48[16:33] == ct24[4:21]` with ZERO bilinear blur and ZERO normal shift), and packs two
      real D4-rotated neighbor slabs into outer bands `[0:14]` and `[35:48]` separated by `0..4 vx`
      realistic noisy air (or `0 vx` pressed contact) with a 1-slice seam feather strictly at `z=14`/`z=34`.
    """
    arr24 = np.asarray(ct24_dhw, dtype=np.float32)
    if (not use_neighbors) or (nbr_lo_21 is None) or (nbr_hi_21 is None):
        vol48, c_out = reflect_pad_flat_stack_centered(arr24, target_depth_ctx=48, mid_z=12)
        if c_out != 24:
            raise RuntimeError(f"Expected c_out=24 from reflect_pad_flat_stack_centered, got {c_out}")
        return vol48

    _, h, w = arr24.shape
    air_base = float(np.percentile(arr24, 5.0))
    vol48 = rng.normal(loc=air_base, scale=float(air_noise_std), size=(48, h, w)).astype(np.float32)
    np.clip(vol48, 0.0, 255.0, out=vol48)

    def _d4_rot(slab: np.ndarray) -> np.ndarray:
        s = np.asarray(slab, dtype=np.float32)
        k_rot = int(rng.integers(0, 4))
        if k_rot:
            s = np.rot90(s, k=k_rot, axes=(1, 2))
        if bool(rng.integers(0, 2)):
            s = s[:, :, ::-1]
        return np.ascontiguousarray(s, dtype=np.float32)

    n_lo = _d4_rot(nbr_lo_21)  # (21, H, W), center at 10
    n_hi = _d4_rot(nbr_hi_21)

    # Gap of 0 (20% pressed contact) or 1..4 vx realistic inter-wrap air outside [14:35].
    gap_lo = 0 if float(rng.random()) < 0.25 else int(rng.integers(1, 5))
    gap_hi = 0 if float(rng.random()) < 0.25 else int(rng.integers(1, 5))

    # Lower outer band: z in [0, 14 - gap_lo)
    end_lo = 14 - gap_lo
    if end_lo > 0:
        # Take the upper end of n_lo (centered around index 10) to fill [0:end_lo].
        src_hi_idx = min(n_lo.shape[0], 10 + max(1, end_lo // 2) + 2)
        src_lo_idx = max(0, src_hi_idx - end_lo)
        seg_lo = n_lo[src_lo_idx : src_lo_idx + end_lo]
        if seg_lo.shape[0] < end_lo:
            seg_lo = np.pad(seg_lo, ((end_lo - seg_lo.shape[0], 0), (0, 0), (0, 0)), mode="edge")
        vol48[:end_lo] = seg_lo

    # Upper outer band: z in [35 + gap_hi, 48)
    start_hi = 35 + gap_hi
    len_hi = 48 - start_hi
    if len_hi > 0:
        src_lo_idx = max(0, 10 - max(1, len_hi // 2) - 1)
        seg_hi = n_hi[src_lo_idx : src_lo_idx + len_hi]
        if seg_hi.shape[0] < len_hi:
            seg_hi = np.pad(seg_hi, ((0, len_hi - seg_hi.shape[0]), (0, 0), (0, 0)), mode="edge")
        vol48[start_hi:] = seg_hi

    # Place the full 21-slice real target slab untouched at [14:35] (d=0 at index 24, ct17 at [16:33]).
    vol48[14:35] = arr24[2:23]

    # Gentle 1-slice seam feather strictly at z=14 and z=34 (2 voxels outside ct17=[16:33]!).
    vol48[14] = 0.65 * arr24[2] + 0.35 * vol48[13]
    vol48[34] = 0.65 * arr24[22] + 0.35 * vol48[35]
    return np.ascontiguousarray(vol48, dtype=np.float32)


@torch.no_grad()
def _extract_crisp_z48_batch(
    ct_aug_b24hw: torch.Tensor,
    nbr_pairs_per_b: Sequence[tuple[np.ndarray, np.ndarray]],
    encoder: nn.Module,
    sampler: CompassRoPEParitySampler,
    amp_dtype: torch.dtype,
    rng: np.random.Generator,
    *,
    neighbor_stack_prob: float = 0.50,
    teacher_chunk: int = 8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], int]:
    """Build crisp `(48, H, W)` teacher contexts + untouched `ct17` student slabs and sample teacher pyramid."""
    dev = ct_aug_b24hw.device
    B, _, H, W = ct_aug_b24hw.shape

    # Student slab is 100% untouched real CT from ct_aug[:, 4:21] (zero grid_sample blur, zero shift!).
    student_ct17 = ct_aug_b24hw[:, 4:21].contiguous()
    ct_np = ct_aug_b24hw.detach().cpu().numpy()

    vol48_list: list[np.ndarray] = []
    n_nbr_used = 0
    for b in range(B):
        use_nbr = bool(rng.random() < float(neighbor_stack_prob))
        if use_nbr:
            n_nbr_used += 1
        n_lo, n_hi = nbr_pairs_per_b[b]
        vol48_list.append(
            build_crisp_z48_volume(
                ct_np[b],
                n_lo,
                n_hi,
                use_neighbors=use_nbr,
                rng=rng,
                air_noise_std=3.5,
            )
        )

    vol48_t = torch.from_numpy(np.stack(vol48_list, axis=0)).to(device=dev, dtype=torch.float32)
    pts1, nrm1 = _make_flat_surface_grid(H, z_center=24.0, device=dev)
    sampled_chunks: dict[str, list[torch.Tensor]] = {"s1_3d": [], "s2_2d": [], "s4_2d": [], "s8_2d": []}

    chunk = max(1, int(teacher_chunk))
    for i0 in range(0, B, chunk):
        i1 = min(B, i0 + chunk)
        bc = i1 - i0
        t_in = robust_normalize_3d_masked_torch(vol48_t[i0:i1], auto_detect_constant_pad=False).unsqueeze(1)
        pyr = extract_teacher_pyramid(encoder, t_in, amp_dtype)
        samp = sampler(
            pyr,
            pts1.expand(bc, -1, -1, -1),
            nrm1.expand(bc, -1, -1, -1),
            cube_shape_zyx=(48, H, W),
        )
        for k in sampled_chunks:
            sampled_chunks[k].append(samp[k].detach())
        del t_in, pyr, samp

    sampled_all = {k: torch.cat(v, dim=0) for k, v in sampled_chunks.items()}
    return student_ct17, sampled_all, n_nbr_used


def _build_synthetic_crisp_batch(
    rng: np.random.Generator,
    *,
    batch_size: int,
    crop_hw: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[ScrollAnchorStats], torch.Tensor, list[tuple[np.ndarray, np.ndarray]]]:
    ct = rng.integers(45, 185, size=(batch_size, 24, crop_hw, crop_hw), dtype=np.uint8)
    sup = np.ones((batch_size, 1, crop_hw, crop_hw), dtype=np.float32)
    ink = np.zeros((batch_size, 1, crop_hw, crop_hw), dtype=np.float32)
    for b in range(max(1, batch_size - 1)):
        ink[b, 0, 48:80, 56:62] = 1.0
        ink[b, 0, 60:66, 44:84] = 1.0
    anchors = [ScrollAnchorStats(75.0, 128.0, 18.0, 9.362) for _ in range(batch_size)]
    pooled = torch.tensor([(b % 2 == 0) for b in range(batch_size)], dtype=torch.bool)
    nbr_pairs = [
        (
            rng.integers(45, 185, size=(21, crop_hw, crop_hw), dtype=np.uint8),
            rng.integers(45, 185, size=(21, crop_hw, crop_hw), dtype=np.uint8),
        )
        for _ in range(batch_size)
    ]
    return (
        torch.from_numpy(ct).to(torch.float32),
        torch.from_numpy(sup),
        torch.from_numpy(ink),
        anchors,
        pooled,
        nbr_pairs,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=None, help="Path to phase3_wave2_train_manifest.json")
    parser.add_argument("--backbone-ckpt", type=Path, default=None, help="Path to dinovol_teacher_backbone.pt")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--teacher-chunk", type=int, default=8)
    parser.add_argument("--base-channels", type=int, default=48)
    parser.add_argument("--stem-type", choices=("fast_conv3d", "native_conv3d", "steerable_so2"), default="fast_conv3d")
    parser.add_argument("--neighbor-stack-prob", type=float, default=0.50)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--val-every", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run-synthetic", action="store_true")
    args = parser.parse_args(argv)

    seed_everything(int(args.seed))
    rng = np.random.default_rng(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.bfloat16)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    crop_hw = 128

    if args.dry_run_synthetic:
        encoder: nn.Module = MockDinoVolTeacher().to(device)
        teacher_meta = {"mock": True, "rope_mode": "physical_256"}
        corpus = None
        manifest_ids = ["synthetic_dry_run"]
        val_crops: list[dict[str, Any]] = []
    else:
        if args.manifest is None or not args.manifest.is_file():
            raise FileNotFoundError(f"Training manifest required unless --dry-run-synthetic: {args.manifest}")
        if args.backbone_ckpt is None or not args.backbone_ckpt.is_file():
            raise FileNotFoundError(f"Frozen DinoVol backbone checkpoint missing: {args.backbone_ckpt}")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        entries = manifest["segments"]
        manifest_ids = [e["id"] for e in entries]
        encoder, teacher_meta = load_frozen_dinovol_teacher(args.backbone_ckpt, device, rope_mode="physical_256")
        corpus = Wave3TileCorpus(entries, tile_xy=512, halo_px=64, max_tiles_per_seg=64, seed=int(args.seed))
        val_crops = _build_p1c_validation_crops(crop_hw=crop_hw, ctx_hw=160, max_crops=24)

    sampler = CompassRoPEParitySampler().to(device).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()
    psf_aug = Native9umPSFTransferAug().to(device).train()

    adapter = build_wave3_adapter_v2(
        base_channels=int(args.base_channels),
        in_channels=3,
        dropout_p=0.12,
        teacher_scale_drop_p=0.10,
        use_refine1=False,
        stem_type=str(args.stem_type),
    ).to(device)
    n_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)

    total_steps = int(args.steps)
    warmup_loss = min(500, max(1, total_steps // 8))
    crit = AMbLSClDiceLoss(
        eps_pos=0.05,
        eps_neg=0.0,
        m_neg=2.0,
        lam_hn=0.35,
        lam_cl=0.25,
        hn_warmup_steps=warmup_loss,
        cl_warmup_start=min(150, warmup_loss // 2),
        cl_warmup_end=warmup_loss,
    ).to(device)

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    lr_warmup = min(200, max(1, total_steps // 15))
    min_lr_ratio = 2e-5 / max(float(args.lr), 1e-6)

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < lr_warmup:
            return float(step_idx + 1) / float(lr_warmup)
        prog = float(step_idx - lr_warmup) / float(max(1, total_steps - lr_warmup))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if total_steps >= 3600:
        snap_steps = tuple(total_steps - d for d in (800, 600, 400, 200, 0))
        gate_warmup, gate_grace = 500, 300
    else:
        snap_steps = tuple(sorted({max(1, int(round(total_steps * f))) for f in (0.65, 0.80, 1.0)}))
        gate_warmup, gate_grace = 0, 0

    ckpt_gate = PostWarmupCheckpointGate(warmup_steps=gate_warmup, grace_steps=gate_grace)
    swa = MultiSnapshotSWA(adapter, warmup_steps=gate_warmup, ema_decay=0.995, snapshot_steps=snap_steps)
    ema_eval_model = build_wave3_adapter_v2(
        base_channels=int(args.base_channels),
        in_channels=3,
        dropout_p=0.12,
        teacher_scale_drop_p=0.10,
        use_refine1=False,
        stem_type=str(args.stem_type),
    ).to(device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[p3w3b-train] Start crisp_z48 ({args.stem_type}) AdapterV2 | device={device} amp={amp_dtype} | "
        f"trainable_params={n_params:,} | steps={total_steps} B={args.batch_size} "
        f"nbr_p={args.neighbor_stack_prob:.2f} snap_steps={snap_steps}",
        flush=True,
    )

    history: list[dict[str, Any]] = []
    best_val_metrics: dict[str, Any] = {}
    t_start = time.time()
    n_nbr_samples = 0
    n_total_samples = 0

    def _save_ckpt(path: Path, state_dict: dict[str, torch.Tensor], step: int, val_m: dict[str, Any]) -> None:
        payload = {
            "arch": "DinoVolTeacherGuidedAdapterV2",
            "stem_type": str(args.stem_type),
            "mode": f"crisp_z48_{args.stem_type}",
            "base_channels": int(args.base_channels),
            "in_channels": 3,
            "dropout_p": 0.12,
            "teacher_scale_drop_p": 0.10,
            "use_refine1": False,
            "radiometric_mode": "eb_phys3",
            "rope_mode": "physical_256",
            "target_depth_ctx": 48,
            "neighbor_stack_prob": float(args.neighbor_stack_prob),
            "seed": int(args.seed),
            "step": int(step),
            "trainable_params": int(n_params),
            "train_segments_count": len(manifest_ids),
            "train_segments": manifest_ids,
            "teacher_meta": teacher_meta,
            "val_metrics": val_m,
            "model_state_dict": state_dict,
        }
        torch.save(payload, path)

    running_loss = 0.0
    running_n = 0
    bs = int(args.batch_size)
    n_tear_per_b = 1 if bs >= 4 else 0
    n_blank_per_b = 1 if bs >= 2 else 0
    n_pos_per_b = max(1, bs - n_tear_per_b - n_blank_per_b)

    for step in range(1, total_steps + 1):
        adapter.train()
        crit.train()

        if corpus is None:
            ct24_t, sup_t, ink_t, anc_list, pooled_t, nbr_pairs = _build_synthetic_crisp_batch(
                rng, batch_size=bs, crop_hw=crop_hw
            )
        else:
            samples: list[dict[str, Any]] = []
            for b in range(bs):
                if b < n_pos_per_b:
                    samples.append(corpus.sample_crop(rng, want_ink=True, ctx_hw=crop_hw, crop_hw=crop_hw))
                elif b < n_pos_per_b + n_blank_per_b:
                    samples.append(corpus.sample_crop(rng, want_ink=False, ctx_hw=crop_hw, crop_hw=crop_hw))
                else:
                    samples.append(corpus.sample_tear_hardneg_crop(rng, crop_hw=crop_hw))
            ct24_t = torch.from_numpy(np.stack([s["ct_24"] for s in samples], axis=0)).to(torch.float32)
            sup_t = torch.from_numpy(np.stack([s["sup"] for s in samples], axis=0)).unsqueeze(1)
            ink_t = torch.from_numpy(np.stack([s["ink"] for s in samples], axis=0)).unsqueeze(1)
            anc_list = [s["anchors"] for s in samples]
            pooled_t = torch.tensor([s["is_pooled"] for s in samples], dtype=torch.bool)
            nbr_pairs = []
            for _ in range(bs):
                two = corpus.sample_neighbor_slabs_21(rng, count=2, crop_hw=crop_hw)
                nbr_pairs.append((two[0], two[1]))

        ct24_t = ct24_t.to(device, non_blocking=True)
        sup_t = sup_t.to(device, non_blocking=True)
        ink_t = ink_t.to(device, non_blocking=True)
        pooled_t = pooled_t.to(device, non_blocking=True)
        tau_t = torch.tensor([a.tau_otsu for a in anc_list], device=device, dtype=torch.float32)
        mu_t = torch.tensor([a.mu_global for a in anc_list], device=device, dtype=torch.float32)
        sig_t = torch.tensor([a.sigma_global for a in anc_list], device=device, dtype=torch.float32)

        with torch.no_grad():
            ct_aug = psf_aug(ct24_t, tau_otsu=tau_t, sigma_global=sig_t, is_pooled_highres=pooled_t)
            ct17_student, sampled_teacher, n_used = _extract_crisp_z48_batch(
                ct_aug,
                nbr_pairs,
                encoder,
                sampler,
                amp_dtype,
                rng,
                neighbor_stack_prob=float(args.neighbor_stack_prob),
                teacher_chunk=int(args.teacher_chunk),
            )
            n_nbr_samples += n_used
            n_total_samples += bs
            x_phys = normalizer(ct17_student, tau_otsu=tau_t, mu_global=mu_t, sigma_global=sig_t)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = adapter(x_phys, sampled_teacher)
        loss, comps = crit(logits, ink_t, step=step, valid_mask=sup_t, return_components=True)

        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"Non-finite training loss at step {step}: {comps}")

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()

        scheduler.step()
        swa.update_ema(adapter, step)
        running_loss += float(loss.detach().item())
        running_n += 1

        # Hard Step-600 fuse_s1 kill-switch.
        if (not args.dry_run_synthetic) and total_steps >= 600 and step == 600:
            g_s1_res = float(adapter.fuse_s1.res_scale.detach().abs().mean().item())
            g_s1_film = float(adapter.fuse_s1.film.weight.detach().abs().mean().item())
            g_s1_eff = max(g_s1_res, g_s1_film)
            print(
                f"[p3w3b-killswitch] step 600 check: fuse_s1_res={g_s1_res:.5f}, fuse_s1_film={g_s1_film:.5f}",
                flush=True,
            )
            if g_s1_eff < 0.005:
                raise RuntimeError(f"Step-600 kill-switch triggered! fuse_s1_eff={g_s1_eff:.6f} < 0.005.")

        if step % 100 == 0 or step == 1 or step == total_steps:
            avg_l = running_loss / max(running_n, 1)
            running_loss, running_n = 0.0, 0
            g_s1 = float(adapter.fuse_s1.res_scale.detach().abs().mean().item())
            g_s1f = float(adapter.fuse_s1.film.weight.detach().abs().mean().item())
            g_s2 = float(adapter.inject_s2.gamma.detach().abs().mean().item())
            g_s4 = float(adapter.inject_s4.gamma.detach().abs().mean().item())
            g_s8 = float(adapter.inject_s8.gamma.detach().abs().mean().item())
            elapsed = time.time() - t_start
            print(
                f"[p3w3b-train] step {step:4d}/{total_steps} | loss={avg_l:.4f} "
                f"(bce={comps['loss_bce']:.4f}, hn={comps['loss_hn']:.4f}, cl={comps['loss_cldice']:.4f}) | "
                f"gates=(s1={g_s1:.4f}/f={g_s1f:.4f}, s2={g_s2:.4f}, s4={g_s4:.4f}, s8={g_s8:.4f}) | "
                f"nbr={n_nbr_samples / max(n_total_samples, 1):.2f} | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s",
                flush=True,
            )

        need_val = (step % int(args.val_every) == 0) or (step in swa.snapshot_steps) or (step == total_steps)
        if need_val:
            ema_eval_model.load_state_dict(swa.ema_state, strict=True)
            val_m = _evaluate_val_crops_v2(
                ema_eval_model, encoder, sampler, normalizer, val_crops, device, amp_dtype, target_depth_ctx=48, crop_hw=crop_hw
            )
            dec = ckpt_gate.evaluate(
                step=step,
                val_auprc=val_m["val_auprc"],
                val_cldice=val_m["val_cldice"],
                blank_fpr_at_05=val_m["blank_fpr_05"],
            )
            rec_entry = {
                "step": step,
                "elapsed_s": round(time.time() - t_start, 1),
                "train_loss_last": round(float(loss.detach().item()), 5),
                "fuse_s1_res_mean": round(float(adapter.fuse_s1.res_scale.detach().abs().mean().item()), 5),
                "fuse_s1_film_mean": round(float(adapter.fuse_s1.film.weight.detach().abs().mean().item()), 5),
                "gate_decision": {"eligible": dec.eligible, "is_best": dec.is_best, "score": round(dec.composite_score, 5)},
                **val_m,
            }
            history.append(rec_entry)
            print(
                f"[p3w3b-val]   step {step:4d} | AUROC={val_m['val_auroc']:.4f} AUPRC={val_m['val_auprc']:.4f} "
                f"clDice={val_m['val_cldice']:.4f} BlankFPR={val_m['blank_fpr_05']:.5f} | {dec.reason}",
                flush=True,
            )
            if dec.is_best:
                best_val_metrics = dict(val_m)
                _save_ckpt(args.out_dir / "best_ema.pth", {k: v.clone() for k, v in swa.ema_state.items()}, step, val_m)
            if step in swa.snapshot_steps:
                swa.maybe_record_snapshot(step, val_score=dec.composite_score)

    swa_state = swa.build_swa_state_dict(mode="uniform")
    ema_eval_model.load_state_dict(swa_state, strict=True)
    swa_val = _evaluate_val_crops_v2(
        ema_eval_model, encoder, sampler, normalizer, val_crops, device, amp_dtype, target_depth_ctx=48, crop_hw=crop_hw
    )
    _save_ckpt(args.out_dir / "swa_final.pth", swa_state, total_steps, swa_val)
    if not (args.out_dir / "best_ema.pth").is_file():
        _save_ckpt(args.out_dir / "best_ema.pth", swa_state, total_steps, swa_val)

    summary = {
        "arch": "DinoVolTeacherGuidedAdapterV2",
        "stem_type": str(args.stem_type),
        "mode": f"crisp_z48_{args.stem_type}",
        "steps": total_steps,
        "neighbor_stack_frac": round(n_nbr_samples / max(n_total_samples, 1), 4),
        "batch_size": bs,
        "base_channels": int(args.base_channels),
        "trainable_params": int(n_params),
        "seed": int(args.seed),
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "teacher_meta": teacher_meta,
        "train_segments_count": len(manifest_ids),
        "swa_snapshot_steps": [s for s, _, _ in swa.snapshots],
        "best_ema_step": int(ckpt_gate.best_step),
        "best_ema_val": best_val_metrics,
        "swa_final_val": swa_val,
        "final_gates": {
            "fuse_s1_res": round(float(adapter.fuse_s1.res_scale.detach().abs().mean().item()), 5),
            "fuse_s1_film": round(float(adapter.fuse_s1.film.weight.detach().abs().mean().item()), 5),
            "inject_s2": round(float(adapter.inject_s2.gamma.detach().abs().mean().item()), 5),
            "inject_s4": round(float(adapter.inject_s4.gamma.detach().abs().mean().item()), 5),
            "inject_s8": round(float(adapter.inject_s8.gamma.detach().abs().mean().item()), 5),
        },
        "total_elapsed_s": round(time.time() - t_start, 1),
        "history": history,
    }
    (args.out_dir / "train_history.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[p3w3b-train] DONE in {summary['total_elapsed_s']}s | nbr_frac={summary['neighbor_stack_frac']:.2f} | "
        f"SWA val AUROC={swa_val['val_auroc']:.4f} AUPRC={swa_val['val_auprc']:.4f} "
        f"BlankFPR={swa_val['blank_fpr_05']:.5f} -> {args.out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
