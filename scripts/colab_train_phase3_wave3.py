"""Phase 3 Wave 3 Trainer (`W3-1`): Multi-Wrap Pure-SSL `DinoVolTeacherGuidedAdapterV2`.

Implements Co-Scientist Turn-4 Challenge 4B-1 winner (`H4B1-C` — `hybrid_70_30`):
  - Pure SSL frozen teacher `dinovol_teacher_backbone.pt` (`g256_compassrope_qknorm_step_781000`,
    `physical_256` RoPE, `use_refine1=False`) for single-checkpoint Track-A + Track-B parity.
  - `70%` `(64, 128, 128)` multi-wrap packed slabs (`out_patch_hw=(128, 128)`, `2,048` ViT tokens)
    + `30%` `(96, 96, 96)` high-curvature curved multi-wrap cubes (`out_patch_hw=(80, 80)`,
    `1,728` ViT tokens) packed from real papyrus slabs via `MultiWrapCurvedPacker`
    (`p_pressed_contact=0.20`, `normal_jitter_range=(-1.5, 1.5)`, `robust_normalize_3d_masked_torch`).
  - Raw `[0, 255]` 17-slice student slab sampled from `packed.ct_vol_dhw` -> `PhysicsRadiometricNormalizer('eb_phys3')`
    -> `SteerableSO2Stem3D(norm_type='instance')` inside `DinoVolTeacherGuidedAdapterV2`.
  - Tear-edge hard-negative oversampling (`1` pure blank + `1` tear-edge hardneg + `6` ink positives per `B=8` batch),
    `Native9umPSFTransferAug`, `AMbLSClDiceLoss`, `PostWarmupCheckpointGate`, `MultiSnapshotSWA` (last 800 steps).
  - Hard Step-600 `fuse_s1 < 0.005` kill-switch protecting Colab CU against normalization collapse.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    Wave2TileCorpus,
    _build_p1c_validation_crops,
    _make_flat_surface_grid,
    extract_teacher_pyramid,
    load_frozen_dinovol_teacher,
    seed_everything,
)
from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, ScrollAnchorStats
from vesuvius_lab.phase2_metrics import average_precision, compute_cldice, roc_auc
from vesuvius_lab.phase2_operators import (
    AMbLSClDiceLoss,
    MultiSnapshotSWA,
    Native9umPSFTransferAug,
    PostWarmupCheckpointGate,
)
from vesuvius_lab.turn3_operators import CompassRoPEParitySampler
from vesuvius_lab.turn4_operators import (
    MultiWrapCurvedPacker,
    robust_normalize_3d_masked_torch,
)
from vesuvius_lab.wave3_pipeline import (
    build_wave3_adapter_v2,
    reflect_pad_flat_stack_centered,
    sample_raw_student_slab_17,
)


class Wave3TileCorpus(Wave2TileCorpus):
    """Extends zero-leakage 23-segment `Wave2TileCorpus` with interior tear-edge hard-negative indexing."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.by_scroll_tear_hn: dict[str, list[int]] = {}
        super().__init__(*args, **kwargs)
        self._index_tear_hardnegs()

    def _index_tear_hardnegs(self) -> None:
        total_tear = 0
        for sk in self.scroll_keys:
            self.by_scroll_tear_hn[sk] = []
        for idx, rec in enumerate(self.tiles):
            if not rec.has_blank_patch:
                continue
            mid = rec.ct_24[10:15].mean(axis=0)
            thr = float(rec.anchors.tau_otsu) - 0.15 * max(float(rec.anchors.sigma_global), 4.0)
            void_frac = float(np.mean(mid < thr))
            # Interior tear/delamination boundary: noticeable void pocket next to intact papyrus.
            if 0.02 <= void_frac <= 0.65:
                self.by_scroll_tear_hn[rec.scroll_key].append(idx)
                total_tear += 1
        print(f"[p3w3-train] Indexed {total_tear}/{len(self.tiles)} tear-edge hard-negative tiles.", flush=True)

    def sample_tear_hardneg_crop(
        self,
        rng: np.random.Generator,
        *,
        crop_hw: int = 128,
    ) -> dict[str, Any]:
        """Sample a `(24, crop_hw, crop_hw)` crop centered near an interior void/tear rim on blank papyrus."""
        sk = self.scroll_keys[int(rng.integers(0, len(self.scroll_keys)))]
        pool = self.by_scroll_tear_hn.get(sk) or self.by_scroll_blank.get(sk) or list(range(len(self.tiles)))
        for _ in range(10):
            rec = self.tiles[int(pool[int(rng.integers(0, len(pool)))])]
            ht, wt = rec.sup_2d.shape
            if ht < crop_hw or wt < crop_hw:
                continue
            mid = rec.ct_24[10:15].mean(axis=0)
            thr = float(rec.anchors.tau_otsu) - 0.15 * max(float(rec.anchors.sigma_global), 4.0)
            void_m = mid < thr
            # Find blank supervised pixels adjacent to void or simply any interior void boundary.
            ys, xs = np.nonzero(void_m)
            if ys.size > 0:
                pick = int(rng.integers(0, ys.size))
                cy, cx = int(ys[pick]), int(xs[pick])
                y0 = int(np.clip(cy - crop_hw // 2 + int(rng.integers(-24, 25)), 0, ht - crop_hw))
                x0 = int(np.clip(cx - crop_hw // 2 + int(rng.integers(-24, 25)), 0, wt - crop_hw))
            else:
                y0 = int(rng.integers(0, ht - crop_hw + 1))
                x0 = int(rng.integers(0, wt - crop_hw + 1))

            s_crop = rec.sup_2d[y0 : y0 + crop_hw, x0 : x0 + crop_hw]
            i_crop = rec.ink_2d[y0 : y0 + crop_hw, x0 : x0 + crop_hw]
            if int(s_crop.sum()) < 1024 or int(i_crop.sum()) > 16:
                continue
            ct_crop = rec.ct_24[:, y0 : y0 + crop_hw, x0 : x0 + crop_hw]
            if int(ct_crop.max()) <= 5:
                continue

            k_rot = int(rng.integers(0, 4))
            flip_h = bool(rng.integers(0, 2))
            if k_rot:
                ct_crop = np.rot90(ct_crop, k=k_rot, axes=(1, 2))
                s_crop = np.rot90(s_crop, k=k_rot, axes=(0, 1))
                i_crop = np.rot90(i_crop, k=k_rot, axes=(0, 1))
            if flip_h:
                ct_crop = ct_crop[:, :, ::-1]
                s_crop = s_crop[:, ::-1]
                i_crop = i_crop[:, ::-1]
            return {
                "ct_24": np.ascontiguousarray(ct_crop, dtype=np.uint8),
                "sup": np.ascontiguousarray(s_crop, dtype=np.float32),
                "ink": np.ascontiguousarray(i_crop, dtype=np.float32),
                "anchors": rec.anchors,
                "is_pooled": rec.is_pooled_highres,
            }
        return self.sample_crop(rng, want_ink=False, ctx_hw=crop_hw, crop_hw=crop_hw)

    def sample_neighbor_slabs_21(
        self,
        rng: np.random.Generator,
        *,
        count: int = 4,
        crop_hw: int = 128,
    ) -> list[np.ndarray]:
        """Draw `count` real 21-slice papyrus neighbor wraps for `MultiWrapCurvedPacker`."""
        out: list[np.ndarray] = []
        n_tiles = len(self.tiles)
        for _ in range(int(count)):
            rec = self.tiles[int(rng.integers(0, n_tiles))]
            ht, wt = rec.sup_2d.shape
            if ht >= crop_hw and wt >= crop_hw:
                y0 = int(rng.integers(0, ht - crop_hw + 1))
                x0 = int(rng.integers(0, wt - crop_hw + 1))
                slab = rec.ct_24[2:23, y0 : y0 + crop_hw, x0 : x0 + crop_hw]
            else:
                slab = np.zeros((21, crop_hw, crop_hw), dtype=np.uint8)
                ch, cw = min(crop_hw, ht), min(crop_hw, wt)
                slab[:, :ch, :cw] = rec.ct_24[2:23, :ch, :cw]
            out.append(np.ascontiguousarray(slab, dtype=np.uint8))
        return out


@torch.no_grad()
def _pack_and_extract_hybrid_batch(
    use_cube96: bool,
    ct_aug_b24hw: torch.Tensor,
    sup_b1hw: torch.Tensor,
    ink_b1hw: torch.Tensor,
    nbr_slabs_per_b: Sequence[Sequence[torch.Tensor]],
    packer_slab64: MultiWrapCurvedPacker,
    packer_cube96: MultiWrapCurvedPacker,
    encoder: nn.Module,
    sampler: CompassRoPEParitySampler,
    amp_dtype: torch.dtype,
    rng: np.random.Generator,
    *,
    teacher_chunk: int = 4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, float]]:
    """Pack a batch into either `(64, 128, 128)` multi-wrap slabs or `96^3` curved multi-wrap cubes."""
    dev = ct_aug_b24hw.device
    B = int(ct_aug_b24hw.shape[0])
    packer = packer_cube96 if use_cube96 else packer_slab64
    vol_shape = packer.vol_shape_dhw
    out_hw = (80, 80) if use_cube96 else (128, 128)

    if use_cube96:
        # Exact center 80x80 crop matching MultiWrapCurvedPacker's u_s, v_s in [-39.5, +39.5]
        h_in = int(sup_b1hw.shape[-2])
        m0 = (h_in - 80) // 2
        sup_out = sup_b1hw[:, :, m0 : m0 + 80, m0 : m0 + 80].contiguous()
        ink_out = ink_b1hw[:, :, m0 : m0 + 80, m0 : m0 + 80].contiguous()
    else:
        sup_out = sup_b1hw
        ink_out = ink_b1hw

    student_list: list[torch.Tensor] = []
    sampled_chunks: dict[str, list[torch.Tensor]] = {"s1_3d": [], "s2_2d": [], "s4_2d": [], "s8_2d": []}
    air_fracs: list[float] = []
    n_wraps_list: list[int] = []

    for i0 in range(0, B, max(1, int(teacher_chunk))):
        i1 = min(B, i0 + max(1, int(teacher_chunk)))
        ct_norms: list[torch.Tensor] = []
        pts_list: list[torch.Tensor] = []
        nrm_list: list[torch.Tensor] = []

        for b in range(i0, i1):
            # Exact 21-slice slab where index 10 == ct_24[12] == recto d=0!
            tgt_21 = ct_aug_b24hw[b, 2:23]
            nbrs_b = [n.to(device=dev, dtype=torch.float32) for n in nbr_slabs_per_b[b]]
            packed = packer.pack(
                tgt_21,
                nbrs_b,
                out_patch_hw=out_hw,
                rng=rng,
                air_noise_std=3.5,
            )
            # Sample RAW [0, 255] CT student slab from ct_vol_dhw (NOT ct_norm_dhw!).
            raw_17 = sample_raw_student_slab_17(packed.ct_vol_dhw, packed.pts_hw3, packed.nrm_hw3, depth=17)
            student_list.append(raw_17)
            ct_norms.append(packed.ct_norm_dhw)
            pts_list.append(packed.pts_hw3)
            nrm_list.append(packed.nrm_hw3)
            air_fracs.append(float(packed.air_pad_fraction))
            n_wraps_list.append(int(packed.n_wraps_packed))

        t_in = torch.stack(ct_norms, dim=0).unsqueeze(1)  # [Bc, 1, D_out, H_out, W_out]
        pts_b = torch.stack(pts_list, dim=0)
        nrm_b = torch.stack(nrm_list, dim=0)
        pyr = extract_teacher_pyramid(encoder, t_in, amp_dtype)
        samp = sampler(pyr, pts_b, nrm_b, cube_shape_zyx=vol_shape)
        for k in sampled_chunks:
            sampled_chunks[k].append(samp[k].detach())
        del ct_norms, pts_list, nrm_list, pts_b, nrm_b, t_in, pyr, samp

    student_b17hw = torch.stack(student_list, dim=0)
    sampled_all = {k: torch.cat(v, dim=0) for k, v in sampled_chunks.items()}
    pack_stats = {
        "mean_air_pad_frac": float(np.mean(air_fracs)) if air_fracs else 0.0,
        "mean_wraps": float(np.mean(n_wraps_list)) if n_wraps_list else 0.0,
    }
    return student_b17hw, sampled_all, sup_out, ink_out, pack_stats


@torch.no_grad()
def _evaluate_val_crops_v2(
    model: nn.Module,
    encoder: nn.Module,
    sampler: CompassRoPEParitySampler,
    normalizer: PhysicsRadiometricNormalizer,
    val_crops: Sequence[dict[str, Any]],
    device: torch.device,
    amp_dtype: torch.dtype,
    *,
    target_depth_ctx: int = 48,
    crop_hw: int = 128,
) -> dict[str, float]:
    """Evaluate EMA/SWA AdapterV2 on fixed P1C embargoed val/hardneg crops via zero-void flat parity."""
    if not val_crops:
        return {"val_auroc": 0.5, "val_auprc": 0.0, "val_cldice": 0.0, "blank_fpr_05": 0.0}

    was_training = model.training
    model.eval()
    val_probs, val_labels, hn_probs, cldice_list = [], [], [], []
    d_ctx = int(target_depth_ctx)
    c_out = d_ctx // 2
    pts1, nrm1 = _make_flat_surface_grid(crop_hw, z_center=float(c_out), device=device)

    for i0 in range(0, len(val_crops), 4):
        batch = val_crops[i0 : i0 + 4]
        bc = len(batch)
        ctx_list = []
        for c in batch:
            arr24 = np.asarray(c["ct_24"], dtype=np.float32)
            h_in = int(arr24.shape[1])
            m0 = max(0, (h_in - crop_hw) // 2)
            sub24 = arr24[:, m0 : m0 + crop_hw, m0 : m0 + crop_hw]
            ctx_d, _ = reflect_pad_flat_stack_centered(sub24, target_depth_ctx=d_ctx, mid_z=12)
            ctx_list.append(ctx_d)

        ctx_t = torch.from_numpy(np.stack(ctx_list, axis=0)).to(device=device, dtype=torch.float32)
        t_in = robust_normalize_3d_masked_torch(ctx_t, auto_detect_constant_pad=False).unsqueeze(1)
        pyr = extract_teacher_pyramid(encoder, t_in, amp_dtype)
        samp = sampler(
            pyr,
            pts1.expand(bc, -1, -1, -1),
            nrm1.expand(bc, -1, -1, -1),
            cube_shape_zyx=(d_ctx, crop_hw, crop_hw),
        )
        ct17 = ctx_t[:, c_out - 8 : c_out + 9]
        tau_t = torch.tensor([c["anchors"].tau_otsu for c in batch], device=device, dtype=torch.float32)
        mu_t = torch.tensor([c["anchors"].mu_global for c in batch], device=device, dtype=torch.float32)
        sig_t = torch.tensor([c["anchors"].sigma_global for c in batch], device=device, dtype=torch.float32)
        x_phys = normalizer(ct17, tau_otsu=tau_t, mu_global=mu_t, sigma_global=sig_t)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x_phys, samp)
        probs = torch.sigmoid(logits.float())[:, 0].cpu().numpy()

        for b_i, c in enumerate(batch):
            p = probs[b_i]
            if np.any(c["val_mask"]):
                vm = c["val_mask"]
                im = c["ink_mask"]
                val_probs.append(p[vm])
                val_labels.append(im[vm].astype(np.uint8))
                if int(im.sum()) >= 32:
                    cldice_list.append(float(compute_cldice((p >= 0.5) & vm, im)["cldice"]))
            if np.any(c["hn_mask"]):
                hn_probs.append(p[c["hn_mask"]])

    model.train(was_training)
    if val_probs:
        vp = np.concatenate(val_probs)
        vy = np.concatenate(val_labels)
        v_auc = float(roc_auc(vy.astype(np.int32), vp)) if int(vy.sum()) > 0 and int((1 - vy).sum()) > 0 else 0.5
        v_ap = float(average_precision(vy.astype(np.int32), vp)) if int(vy.sum()) > 0 else 0.0
    else:
        v_auc, v_ap = 0.5, 0.0
    blank_fpr = float(np.mean(np.concatenate(hn_probs) >= 0.5)) if hn_probs else 0.0
    mean_cl = float(np.mean(cldice_list)) if cldice_list else 0.0
    return {
        "val_auroc": round(v_auc, 5),
        "val_auprc": round(v_ap, 5),
        "val_cldice": round(mean_cl, 5),
        "blank_fpr_05": round(blank_fpr, 6),
    }


def _build_synthetic_hybrid_batch(
    rng: np.random.Generator,
    *,
    batch_size: int,
    crop_hw: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[ScrollAnchorStats], torch.Tensor, list[list[torch.Tensor]]]:
    ct = rng.integers(45, 185, size=(batch_size, 24, crop_hw, crop_hw), dtype=np.uint8)
    sup = np.ones((batch_size, 1, crop_hw, crop_hw), dtype=np.float32)
    ink = np.zeros((batch_size, 1, crop_hw, crop_hw), dtype=np.float32)
    for b in range(max(1, batch_size - 1)):
        ink[b, 0, 48:80, 56:62] = 1.0
        ink[b, 0, 60:66, 44:84] = 1.0
    anchors = [ScrollAnchorStats(75.0, 128.0, 18.0, 9.362) for _ in range(batch_size)]
    pooled = torch.tensor([(b % 2 == 0) for b in range(batch_size)], dtype=torch.bool)
    nbrs = [
        [torch.from_numpy(rng.integers(45, 185, size=(21, crop_hw, crop_hw), dtype=np.uint8).astype(np.float32)) for _ in range(4)]
        for _ in range(batch_size)
    ]
    return (
        torch.from_numpy(ct).to(torch.float32),
        torch.from_numpy(sup),
        torch.from_numpy(ink),
        anchors,
        pooled,
        nbrs,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=None, help="Path to phase3_wave2_train_manifest.json")
    parser.add_argument("--backbone-ckpt", type=Path, default=None, help="Path to dinovol_teacher_backbone.pt")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--teacher-chunk", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=48)
    parser.add_argument("--cube96-prob", type=float, default=0.30)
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

    packer_slab64 = MultiWrapCurvedPacker(
        vol_shape_dhw=(64, 128, 128),
        wrap_spacing_range=(6.0, 14.0),
        p_pressed_contact=0.20,
        pressed_spacing_range=(4.0, 5.5),
        curvature_range=(-0.006, 0.006),
        harmonic_amp_range=(0.0, 2.5),
        tilt_deg_range=(-18.0, 18.0),
        normal_jitter_range=(-1.5, 1.5),
    )
    packer_cube96 = MultiWrapCurvedPacker(
        vol_shape_dhw=(96, 96, 96),
        wrap_spacing_range=(6.0, 14.0),
        p_pressed_contact=0.20,
        pressed_spacing_range=(4.0, 5.5),
        curvature_range=(-0.010, 0.010),
        harmonic_amp_range=(0.0, 2.5),
        tilt_deg_range=(-35.0, 35.0),
        normal_jitter_range=(-1.5, 1.5),
    )

    sampler = CompassRoPEParitySampler().to(device).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()
    psf_aug = Native9umPSFTransferAug().to(device).train()

    adapter = build_wave3_adapter_v2(
        base_channels=int(args.base_channels),
        in_channels=3,
        dropout_p=0.12,
        teacher_scale_drop_p=0.10,
        use_refine1=False,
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

    if total_steps >= 4000:
        # SWA across the final 800 steps (Turn-4 H4B1-C runbook).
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
    ).to(device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[p3w3-train] Start hybrid_70_30 AdapterV2 | device={device} amp={amp_dtype} | "
        f"trainable_params={n_params:,} | steps={total_steps} B={args.batch_size} "
        f"cube96_p={args.cube96_prob:.2f} snap_steps={snap_steps}",
        flush=True,
    )

    history: list[dict[str, Any]] = []
    best_val_metrics: dict[str, Any] = {}
    t_start = time.time()
    n_cube96_steps = 0
    n_slab64_steps = 0
    air_pad_accum = 0.0

    def _save_ckpt(path: Path, state_dict: dict[str, torch.Tensor], step: int, val_m: dict[str, Any]) -> None:
        payload = {
            "arch": "DinoVolTeacherGuidedAdapterV2",
            "mode": "hybrid_70_30_multiwrap",
            "base_channels": int(args.base_channels),
            "in_channels": 3,
            "dropout_p": 0.12,
            "teacher_scale_drop_p": 0.10,
            "use_refine1": False,
            "radiometric_mode": "eb_phys3",
            "rope_mode": "physical_256",
            "target_depth_ctx": 48,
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

        # In dry-run mode, force at least one slab64 and one cube96 step explicitly so both regimes are verified.
        if args.dry_run_synthetic:
            use_cube96 = (step % 2 == 0)
        else:
            use_cube96 = bool(rng.random() < float(args.cube96_prob))
        if use_cube96:
            n_cube96_steps += 1
        else:
            n_slab64_steps += 1

        if corpus is None:
            ct24_t, sup_t, ink_t, anc_list, pooled_t, nbrs_b = _build_synthetic_hybrid_batch(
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
            nbrs_b = [
                [torch.from_numpy(arr.astype(np.float32)) for arr in corpus.sample_neighbor_slabs_21(rng, count=4, crop_hw=crop_hw)]
                for _ in range(bs)
            ]

        ct24_t = ct24_t.to(device, non_blocking=True)
        sup_t = sup_t.to(device, non_blocking=True)
        ink_t = ink_t.to(device, non_blocking=True)
        pooled_t = pooled_t.to(device, non_blocking=True)
        tau_t = torch.tensor([a.tau_otsu for a in anc_list], device=device, dtype=torch.float32)
        mu_t = torch.tensor([a.mu_global for a in anc_list], device=device, dtype=torch.float32)
        sig_t = torch.tensor([a.sigma_global for a in anc_list], device=device, dtype=torch.float32)

        with torch.no_grad():
            ct_aug = psf_aug(ct24_t, tau_otsu=tau_t, sigma_global=sig_t, is_pooled_highres=pooled_t)
            ct17_student, sampled_teacher, sup_use, ink_use, p_stats = _pack_and_extract_hybrid_batch(
                use_cube96,
                ct_aug,
                sup_t,
                ink_t,
                nbrs_b,
                packer_slab64,
                packer_cube96,
                encoder,
                sampler,
                amp_dtype,
                rng,
                teacher_chunk=int(args.teacher_chunk),
            )
            air_pad_accum += p_stats["mean_air_pad_frac"]
            x_phys = normalizer(ct17_student, tau_otsu=tau_t, mu_global=mu_t, sigma_global=sig_t)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = adapter(x_phys, sampled_teacher)
        loss, comps = crit(logits, ink_use, step=step, valid_mask=sup_use, return_components=True)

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

        # Hard Turn-4 Step-600 fuse_s1 kill-switch (prevents wasting CU if masked norm/support breaks).
        if (not args.dry_run_synthetic) and total_steps >= 600 and step == 600:
            g_s1_res = float(adapter.fuse_s1.res_scale.detach().abs().mean().item())
            g_s1_film = float(adapter.fuse_s1.film.weight.detach().abs().mean().item())
            g_s1_eff = max(g_s1_res, g_s1_film)
            print(
                f"[p3w3-killswitch] step 600 check: fuse_s1_res={g_s1_res:.5f}, "
                f"fuse_s1_film={g_s1_film:.5f}, mean_air_pad={air_pad_accum / step:.4f}",
                flush=True,
            )
            if g_s1_eff < 0.005:
                raise RuntimeError(
                    f"Turn-4 Step-600 kill-switch triggered! fuse_s1_eff={g_s1_eff:.6f} < 0.005 "
                    f"(mean_air_pad={air_pad_accum / step:.4f}). Inspect support_mask before continuing."
                )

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
                f"[p3w3-train] step {step:4d}/{total_steps} ({'c96' if use_cube96 else 's64'}) | "
                f"loss={avg_l:.4f} (bce={comps['loss_bce']:.4f}, hn={comps['loss_hn']:.4f}, cl={comps['loss_cldice']:.4f}) | "
                f"gates=(s1={g_s1:.4f}/f={g_s1f:.4f}, s2={g_s2:.4f}, s4={g_s4:.4f}, s8={g_s8:.4f}) | "
                f"air={air_pad_accum / step:.3f} | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s",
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
                f"[p3w3-val]   step {step:4d} | AUROC={val_m['val_auroc']:.4f} AUPRC={val_m['val_auprc']:.4f} "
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
        "mode": "hybrid_70_30_multiwrap",
        "steps": total_steps,
        "slab64_steps": n_slab64_steps,
        "cube96_steps": n_cube96_steps,
        "mean_air_pad_frac": round(air_pad_accum / max(1, total_steps), 5),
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
        f"[p3w3-train] DONE in {summary['total_elapsed_s']}s | s64={n_slab64_steps} c96={n_cube96_steps} | "
        f"SWA val AUROC={swa_val['val_auroc']:.4f} AUPRC={swa_val['val_auprc']:.4f} "
        f"BlankFPR={swa_val['blank_fpr_05']:.5f} -> {args.out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
