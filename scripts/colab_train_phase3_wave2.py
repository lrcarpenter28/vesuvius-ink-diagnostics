"""Phase 3 Wave 2 Trainer: Frozen `g256_compassrope` Teacher-Guided Adapter (`T3-2` & `T3-3`).

Trains `DinoVolTeacherGuidedAdapter(base_channels=48, stem_module=SteerableSO2Stem3D(norm_type="instance"))`
with `PhysicsRadiometricNormalizer("eb_phys3")`, `Native9umPSFTransferAug`, `AMbLSClDiceLoss`,
`PostWarmupCheckpointGate`, and `MultiSnapshotSWA` across all 23 audited non-reserved `ink_9um`
training segments (zero overlap with `0841`/`1447`/`0814`/`0009B`, zero reserved top-1/3 Z GP scrolls).

Two controlled Turn-3 Challenge 3B-1 teacher regimes:
  - `flat_physical256` (`T3-2` / `H3B1-B`): frozen teacher receives `(24, 128, 128)` flat slabs with
    exact `physical_256` `CompassRoPE` coordinates (`1.000x` per-voxel wavelength match to `256^3`).
  - `cyl144_physical256` (`T3-3` / `H3B1-C`): real `(21, 160, 160)` CT slabs are smoothly embedded
    into isotropic `144^3` scroll cylinders (`embed_flat_slab_into_isotropic_cube`) and sampled back
    onto `(128, 128)` surface frames via `CompassRoPEParitySampler` (`physical_256` RoPE).

Supports `--dry-run-synthetic` for fast zero-CU local RTX 3080 verification of both regimes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import types
from dataclasses import dataclass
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

from vesuvius_lab.coscientist_operators import (
    PhysicsRadiometricNormalizer,
    ScrollAnchorStats,
    compute_scroll_anchors,
)
from vesuvius_lab.phase2_metrics import average_precision, compute_cldice, roc_auc
from vesuvius_lab.phase2_operators import (
    AMbLSClDiceLoss,
    MultiSnapshotSWA,
    Native9umPSFTransferAug,
    PostWarmupCheckpointGate,
    SteerableSO2Stem3D,
)
from vesuvius_lab.turn3_operators import (
    CompassRoPEParitySampler,
    DinoVolTeacherGuidedAdapter,
    embed_flat_slab_into_isotropic_cube,
    make_isotropic_rope_coords_3d,
    robust_normalize_3d_torch,
)

P1C_DATA_ROOT = Path(os.environ.get("P1C_DATA_ROOT", "/content/ink-dataset-iso8um"))
P1C_EVAL_MASKS_DIR = Path(os.environ.get("P1C_EVAL_MASKS_DIR", "/content/eval_masks_iso8um"))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _patch_rope_physical_256(encoder: nn.Module, ref_grid: int = 32) -> int:
    """Override `get_coords` on every RoPE submodule to exact `physical_256` isotropic voxel pitch."""
    patched = 0

    def _make_fn(rgrid: int):
        def _get_coords(self, shape: Sequence[int]) -> torch.Tensor:
            grid = tuple(int(s) for s in shape)
            return make_isotropic_rope_coords_3d(
                grid,
                mode="physical_256",
                ref_grid=rgrid,
                device=self.periods.device,
                dtype=self.periods.dtype,
            )

        return _get_coords

    for mod in encoder.modules():
        if hasattr(mod, "get_embed_from_coords") and hasattr(mod, "periods"):
            mod.get_coords = types.MethodType(_make_fn(ref_grid), mod)
            patched += 1
    return patched


def load_frozen_dinovol_teacher(
    backbone_ckpt: Path,
    device: torch.device,
    *,
    rope_mode: str = "physical_256",
    ref_grid: int = 32,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load frozen `g256_compassrope_qknorm_step_781000` teacher (raw AtlasMiniH state_dict or full dinovol_2 ckpt)."""
    ckpt = torch.load(backbone_ckpt, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "config" in ckpt:
        from dinovol_2.model.backbone import build_backbone
        from dinovol_2.training.checkpoint import backbone_state
        from dinovol_2.training.config import as_legacy_config

        model_cfg = as_legacy_config(ckpt["config"], legacy_checkpoint=True)["model"]
        encoder = build_backbone(model_cfg)
        state, branch = backbone_state(ckpt, preferred_branch="teacher")
        if branch != "teacher":
            raise ValueError(f"Expected 'teacher' branch in {backbone_ckpt}, got {branch!r}")
        encoder.load_state_dict(state, strict=True)
        step_val = ckpt.get("step")
    else:
        from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import AtlasMiniH

        shell = AtlasMiniH(trainable_blocks=0, grad_checkpointing=False, load_base_backbone=False)
        encoder = shell.backbone
        state = (
            ckpt["state_dict"]
            if (isinstance(ckpt, dict) and "state_dict" in ckpt and "cls_token" not in ckpt)
            else ckpt
        )
        encoder.load_state_dict(state, strict=True)
        branch = "teacher_raw_state_dict"
        step_val = 781000

    encoder.return_embed_skips = True
    encoder.embed_skip_grid_start = 0
    encoder.grad_checkpointing = False
    encoder.requires_grad_(False).eval().to(device)

    patched_rope = 0
    if rope_mode == "physical_256":
        patched_rope = _patch_rope_physical_256(encoder, ref_grid=ref_grid)
        if patched_rope <= 0:
            raise RuntimeError("Failed to locate CompassRoPE submodules for physical_256 patching!")

    meta = {
        "step": step_val,
        "branch": branch,
        "patch_size": tuple(int(p) for p in encoder.patch_size),
        "embed_dim": int(encoder.embed_dim),
        "rope_mode": rope_mode,
        "patched_rope_modules": patched_rope,
    }
    return encoder, meta


@torch.no_grad()
def extract_teacher_pyramid(
    encoder: nn.Module,
    vol_b1dhw: torch.Tensor,
    amp_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Run frozen `dinovol_2` encoder on `[B, 1, D, H, W]` robust-normalized CT and return `/1,/2,/4,/8` pyramid."""
    spatial = tuple(int(s) for s in vol_b1dhw.shape[2:])
    patch = tuple(int(p) for p in getattr(encoder, "patch_size", (8, 8, 8)))
    if any(n % p != 0 for n, p in zip(spatial, patch)):
        raise ValueError(f"Input spatial shape {spatial} must be divisible by patch_size {patch}")
    grid = tuple(n // p for n, p in zip(spatial, patch))

    if hasattr(encoder, "global_crops_size"):
        encoder.global_crops_size = spatial
        encoder.local_crops_size = spatial
        encoder.global_ref_feat_shape = grid
        encoder.local_ref_feat_shape = grid

    dev = vol_b1dhw.device
    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
        feats = encoder.forward_features(vol_b1dhw)
        skips = feats["embed_skips"][:3]
        tokens = feats["x_norm_patchtokens"].transpose(1, 2).reshape(
            vol_b1dhw.shape[0], int(encoder.embed_dim), *grid
        )
    if (int(skips[0].shape[1]), int(skips[1].shape[1]), int(skips[2].shape[1])) != (32, 64, 128):
        raise RuntimeError(f"Unexpected teacher skip channels: {[tuple(s.shape) for s in skips]}")
    return {
        "skip1": skips[0],
        "skip2": skips[1],
        "skip4": skips[2],
        "tokens": tokens,
    }


class MockDinoVolTeacher(nn.Module):
    """Lightweight deterministic mock teacher matching exact `g256_compassrope` pyramid channels for offline tests."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_size = (8, 8, 8)
        self.embed_dim = 480
        self.return_embed_skips = True
        self.c1 = nn.Conv3d(1, 32, kernel_size=1)
        self.c2 = nn.Conv3d(32, 64, kernel_size=1)
        self.c4 = nn.Conv3d(64, 128, kernel_size=1)
        self.c8 = nn.Conv3d(128, 480, kernel_size=1)
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward_features(self, x: torch.Tensor) -> dict[str, Any]:
        s1 = F.silu(self.c1(x))
        s2 = F.silu(self.c2(F.avg_pool3d(s1, kernel_size=2, stride=2)))
        s4 = F.silu(self.c4(F.avg_pool3d(s2, kernel_size=2, stride=2)))
        t8 = F.silu(self.c8(F.avg_pool3d(s4, kernel_size=2, stride=2)))
        toks = t8.flatten(2).transpose(1, 2)
        return {"embed_skips": [s1, s2, s4], "x_norm_patchtokens": toks}


def build_wave2_adapter(
    *,
    base_channels: int = 48,
    in_channels: int = 3,
    dropout_p: float = 0.15,
) -> DinoVolTeacherGuidedAdapter:
    """Build `DinoVolTeacherGuidedAdapter` with `SteerableSO2Stem3D(norm_type='instance')`."""
    stem = SteerableSO2Stem3D(
        in_channels=int(in_channels),
        out_channels=int(base_channels),
        norm_type="instance",
        use_checkpoint=False,
    )
    return DinoVolTeacherGuidedAdapter(
        in_channels=int(in_channels),
        base_channels=int(base_channels),
        use_refine1=False,
        dropout_p=float(dropout_p),
        stem_module=stem,
    )


def _center_to_24(vol_dhw: np.ndarray, mid_z: int) -> np.ndarray:
    """Extract or edge-pad a 3D slab `(D, H, W)` to exact depth `24` with `mid_z` placed at index `12`."""
    arr = np.asarray(vol_dhw, dtype=np.uint8)
    d_len, h, w = arr.shape
    z_indices = np.clip(np.arange(24, dtype=np.int64) - 12 + int(mid_z), 0, d_len - 1)
    out = np.ascontiguousarray(arr[z_indices], dtype=np.uint8)
    # Guard against sparse-chunk outer Z slices returning all-zeros when only the central 17 slices exist.
    if int(out[4:21].max()) > 5 and (int(out[:4].max()) == 0 or int(out[21:].max()) == 0):
        c17 = out[4:21]
        z17 = np.clip(np.arange(24, dtype=np.int64) - 12 + 8, 0, 16)
        out = np.ascontiguousarray(c17[z17], dtype=np.uint8)
    return out


def _make_flat_surface_grid(
    patch_hw: int,
    z_center: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat surface coordinate grid `(1, H, W, 3)` and inward unit normals `(1, H, W, 3)` along `+z`."""
    yy, xx = torch.meshgrid(
        torch.arange(patch_hw, device=device, dtype=torch.float32),
        torch.arange(patch_hw, device=device, dtype=torch.float32),
        indexing="ij",
    )
    zz = torch.full_like(yy, float(z_center))
    pts = torch.stack([zz, yy, xx], dim=-1).unsqueeze(0)
    nrm = torch.zeros_like(pts)
    nrm[..., 0] = 1.0
    return pts, nrm


@dataclass
class TileRecord:
    seg_id: str
    scroll_key: str
    ct_24: np.ndarray        # (24, Ht, Wt) uint8 with recto d=0 at index 12
    sup_2d: np.ndarray       # (Ht, Wt) uint8 {0, 1}
    ink_2d: np.ndarray       # (Ht, Wt) uint8 {0, 1}
    anchors: ScrollAnchorStats
    is_pooled_highres: bool
    has_ink: bool
    has_blank_patch: bool


class Wave2TileCorpus:
    """In-RAM `uint8` 24-slice tile corpus across all 23 audited training segments (zero disk bottleneck)."""

    def __init__(
        self,
        manifest_entries: Sequence[dict[str, Any]],
        *,
        tile_xy: int = 512,
        halo_px: int = 64,
        max_tiles_per_seg: int = 64,
        seed: int = 42,
    ) -> None:
        self.tiles: list[TileRecord] = []
        self.by_scroll_pos: dict[str, list[int]] = {}
        self.by_scroll_blank: dict[str, list[int]] = {}
        self.scroll_keys: list[str] = []
        self._load_all(
            manifest_entries,
            tile_xy=int(tile_xy),
            halo_px=int(halo_px),
            max_tiles_per_seg=int(max_tiles_per_seg),
            seed=int(seed),
        )

    def _register_tile(self, rec: TileRecord) -> None:
        idx = len(self.tiles)
        self.tiles.append(rec)
        sk = rec.scroll_key
        if sk not in self.by_scroll_pos:
            self.by_scroll_pos[sk] = []
            self.by_scroll_blank[sk] = []
            self.scroll_keys.append(sk)
        if rec.has_ink:
            self.by_scroll_pos[sk].append(idx)
        if rec.has_blank_patch:
            self.by_scroll_blank[sk].append(idx)

    def _load_all(
        self,
        entries: Sequence[dict[str, Any]],
        *,
        tile_xy: int,
        halo_px: int,
        max_tiles_per_seg: int,
        seed: int,
    ) -> None:
        from vc_reader.reader import open_group
        from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding

        t0 = time.time()
        total_mb = 0.0
        for e in entries:
            sk = str(e["scroll_key"])
            seg_id = str(e["id"])
            kind = str(e["source_kind"])
            voxel_um = float(e["voxel_um"])
            is_pooled = bool(e["is_pooled_highres"])

            if kind == "p1c_embargoed":
                npz = np.load(e["eval_npz_path"])
                sup_2d = (npz["sup_train"] > 0).astype(np.uint8)
                val_2d = (npz["val"] > 0).astype(bool)
                hn_2d = (npz["hardneg"] > 0).astype(bool)
                # Strict anti-leakage assertion: zero overlap between training supervision and held-out val/hardneg!
                overlap = int(np.count_nonzero((sup_2d > 0) & (val_2d | hn_2d)))
                if overlap > 0:
                    raise RuntimeError(f"Leakage detected in {seg_id}: {overlap} px overlap val|hardneg!")
                ink_2d = ((npz["ink"] > 0) & (sup_2d > 0)).astype(np.uint8)
                ry0, rx0, ry1, rx1 = (int(v) for v in npz["roi_yxyx"])
                scale = int(npz["target_scale"])
                vol = open_volume(e["zarr_path"], scale)
                z_dim = int(vol.shape[0])
                mid_z = z_dim // 2

                # Compute scroll anchors from Level-4 overview when available.
                try:
                    ov = np.asarray(open_volume(e["zarr_path"], 4)[:], dtype=np.uint8)
                    anchors = compute_scroll_anchors(ov, voxel_size_um=voxel_um)
                except Exception:
                    anchors = ScrollAnchorStats(75.0, 128.0, 18.0, voxel_um)

                h_loc, w_loc = sup_2d.shape
                tile_coords = []
                for y0 in range(0, h_loc, tile_xy):
                    y1 = min(h_loc, y0 + tile_xy)
                    for x0 in range(0, w_loc, tile_xy):
                        x1 = min(w_loc, x0 + tile_xy)
                        s_sub = sup_2d[y0:y1, x0:x1]
                        s_cnt = int(s_sub.sum())
                        if s_cnt < 2048:
                            continue
                        # Never include any tile whose 64px context touches held-out val|hardneg!
                        hy0 = max(0, y0 - halo_px)
                        hx0 = max(0, x0 - halo_px)
                        hy1 = min(h_loc, y1 + halo_px)
                        hx1 = min(w_loc, x1 + halo_px)
                        if np.any(val_2d[hy0:hy1, hx0:hx1]) or np.any(hn_2d[hy0:hy1, hx0:hx1]):
                            continue
                        i_cnt = int(ink_2d[y0:y1, x0:x1].sum())
                        tile_coords.append((i_cnt * 4 + s_cnt, hy0, hy1, hx0, hx1))

                tile_coords.sort(key=lambda x: x[0], reverse=True)
                for _, hy0, hy1, hx0, hx1 in tile_coords[:max_tiles_per_seg]:
                    if (hy1 - hy0) < 168 or (hx1 - hx0) < 168:
                        continue
                    sub_3d, _ = read_bbox_with_padding(
                        vol,
                        (mid_z - 12, ry0 + hy0, rx0 + hx0, mid_z + 12, ry0 + hy1, rx0 + hx1),
                        fill_value=0,
                    )
                    ct_24 = _center_to_24(np.ascontiguousarray(sub_3d, dtype=np.uint8), min(12, sub_3d.shape[0] // 2))
                    s_t = sup_2d[hy0:hy1, hx0:hx1].copy()
                    i_t = ink_2d[hy0:hy1, hx0:hx1].copy()
                    has_ink = int(i_t.sum()) >= 64
                    has_blank = int((s_t > 0).sum() - i_t.sum()) >= 4096
                    total_mb += ct_24.nbytes / 1e6
                    self._register_tile(
                        TileRecord(seg_id, sk, ct_24, s_t, i_t, anchors, is_pooled, has_ink, has_blank)
                    )
            else:
                grp_surf = open_group(Path(e["zarr_path"]))
                arr_surf = grp_surf["0"]
                try:
                    ov = np.asarray(grp_surf["3"][:], dtype=np.uint8)
                    anchors = compute_scroll_anchors(ov, voxel_size_um=voxel_um)
                except Exception:
                    anchors = ScrollAnchorStats(75.0, 128.0, 18.0, voxel_um)

                mid_z = int(e["mid_z"])
                sup_arr = open_group(Path(e["sup_zarr_path"]))["0"]
                ink_arr = open_group(Path(e["ink_zarr_path"]))["0"]
                sup_2d = (np.asarray(sup_arr[mid_z, :, :], dtype=np.uint8) > 0).astype(np.uint8)
                ink_2d = ((np.asarray(ink_arr[mid_z, :, :], dtype=np.uint8) > 0) & (sup_2d > 0)).astype(np.uint8)

                h_full, w_full = sup_2d.shape
                tile_coords = []
                for y0 in range(0, h_full, tile_xy):
                    y1 = min(h_full, y0 + tile_xy)
                    for x0 in range(0, w_full, tile_xy):
                        x1 = min(w_full, x0 + tile_xy)
                        s_cnt = int(sup_2d[y0:y1, x0:x1].sum())
                        if s_cnt < 2048 or (y1 - y0) < 168 or (x1 - x0) < 168:
                            continue
                        i_cnt = int(ink_2d[y0:y1, x0:x1].sum())
                        tile_coords.append((i_cnt * 4 + s_cnt, y0, y1, x0, x1))

                tile_coords.sort(key=lambda x: x[0], reverse=True)
                for _, y0, y1, x0, x1 in tile_coords[:max_tiles_per_seg]:
                    raw_slab = np.asarray(arr_surf[:, y0:y1, x0:x1], dtype=np.uint8)
                    if int(raw_slab.max()) <= 2:
                        continue
                    ct_24 = _center_to_24(raw_slab, mid_z)
                    s_t = sup_2d[y0:y1, x0:x1].copy()
                    i_t = ink_2d[y0:y1, x0:x1].copy()
                    has_ink = int(i_t.sum()) >= 64
                    has_blank = int((s_t > 0).sum() - i_t.sum()) >= 4096
                    total_mb += ct_24.nbytes / 1e6
                    self._register_tile(
                        TileRecord(seg_id, sk, ct_24, s_t, i_t, anchors, is_pooled, has_ink, has_blank)
                    )

        if not self.tiles:
            raise RuntimeError("Wave2TileCorpus loaded 0 valid tiles!")
        print(
            f"[p3-train] Loaded {len(self.tiles)} in-RAM tiles ({total_mb:.1f} MB) across "
            f"{len(entries)} segments ({len(self.scroll_keys)} scrolls) in {time.time() - t0:.1f}s",
            flush=True,
        )

    def sample_crop(
        self,
        rng: np.random.Generator,
        *,
        want_ink: bool,
        ctx_hw: int,
        crop_hw: int = 128,
    ) -> dict[str, Any]:
        """Sample a single `(24, ctx_hw, ctx_hw)` real CT crop + center `(crop_hw, crop_hw)` masks with D4 XY aug."""
        margin = (ctx_hw - crop_hw) // 2
        sk = self.scroll_keys[int(rng.integers(0, len(self.scroll_keys)))]
        pool = self.by_scroll_pos[sk] if (want_ink and self.by_scroll_pos[sk]) else self.by_scroll_blank[sk]
        if not pool:
            pool = list(range(len(self.tiles)))

        best_sample = None
        for _ in range(12):
            rec = self.tiles[int(pool[int(rng.integers(0, len(pool)))])]
            ht, wt = rec.sup_2d.shape
            if ht < ctx_hw or wt < ctx_hw:
                continue

            if want_ink and rec.has_ink:
                ys, xs = np.nonzero(rec.ink_2d[margin : ht - margin, margin : wt - margin])
                if ys.size > 0:
                    pick = int(rng.integers(0, ys.size))
                    cy = int(ys[pick]) + margin
                    cx = int(xs[pick]) + margin
                    y0 = int(np.clip(cy - ctx_hw // 2 + int(rng.integers(-32, 33)), 0, ht - ctx_hw))
                    x0 = int(np.clip(cx - ctx_hw // 2 + int(rng.integers(-32, 33)), 0, wt - ctx_hw))
                else:
                    y0 = int(rng.integers(0, ht - ctx_hw + 1))
                    x0 = int(rng.integers(0, wt - ctx_hw + 1))
            else:
                y0 = int(rng.integers(0, ht - ctx_hw + 1))
                x0 = int(rng.integers(0, wt - ctx_hw + 1))

            s_crop = rec.sup_2d[y0 + margin : y0 + margin + crop_hw, x0 + margin : x0 + margin + crop_hw]
            i_crop = rec.ink_2d[y0 + margin : y0 + margin + crop_hw, x0 + margin : x0 + margin + crop_hw]
            s_sum = int(s_crop.sum())
            i_sum = int(i_crop.sum())
            if s_sum < 1024:
                continue

            ct_crop = rec.ct_24[:, y0 : y0 + ctx_hw, x0 : x0 + ctx_hw]
            if int(ct_crop.max()) <= 5:
                continue

            best_sample = (ct_crop, s_crop, i_crop, rec)
            if want_ink and i_sum >= 48:
                break
            if (not want_ink) and i_sum == 0 and s_sum >= (crop_hw * crop_hw) // 3:
                break

        if best_sample is None:
            rec = self.tiles[int(rng.integers(0, len(self.tiles)))]
            ht, wt = rec.sup_2d.shape
            y0 = max(0, (ht - ctx_hw) // 2)
            x0 = max(0, (wt - ctx_hw) // 2)
            ct_crop = np.zeros((24, ctx_hw, ctx_hw), dtype=np.uint8)
            ch, cw = min(ctx_hw, ht), min(ctx_hw, wt)
            ct_crop[:, :ch, :cw] = rec.ct_24[:, y0 : y0 + ch, x0 : x0 + cw]
            s_crop = np.zeros((crop_hw, crop_hw), dtype=np.uint8)
            i_crop = np.zeros((crop_hw, crop_hw), dtype=np.uint8)
            sh = min(crop_hw, max(0, ht - (y0 + margin)))
            sw = min(crop_hw, max(0, wt - (x0 + margin)))
            if sh > 0 and sw > 0:
                s_crop[:sh, :sw] = rec.sup_2d[y0 + margin : y0 + margin + sh, x0 + margin : x0 + margin + sw]
                i_crop[:sh, :sw] = rec.ink_2d[y0 + margin : y0 + margin + sh, x0 + margin : x0 + margin + sw]
            best_sample = (ct_crop, s_crop, i_crop, rec)

        ct_c, s_c, i_c, rec = best_sample
        # D4 in-plane dihedral augmentation (strictly XY only; NEVER Z-flip!).
        k_rot = int(rng.integers(0, 4))
        flip_h = bool(rng.integers(0, 2))
        if k_rot:
            ct_c = np.rot90(ct_c, k=k_rot, axes=(1, 2))
            s_c = np.rot90(s_c, k=k_rot, axes=(0, 1))
            i_c = np.rot90(i_c, k=k_rot, axes=(0, 1))
        if flip_h:
            ct_c = ct_c[:, :, ::-1]
            s_c = s_c[:, ::-1]
            i_c = i_c[:, ::-1]

        return {
            "ct_24": np.ascontiguousarray(ct_c, dtype=np.uint8),
            "sup": np.ascontiguousarray(s_c, dtype=np.float32),
            "ink": np.ascontiguousarray(i_c, dtype=np.float32),
            "anchors": rec.anchors,
            "is_pooled": rec.is_pooled_highres,
        }


def _select_balanced_val_candidates(
    val_m: np.ndarray,
    hn_m: np.ndarray,
    ink_m: np.ndarray,
    *,
    crop_hw: int = 128,
    min_val_px: int = 2048,
    min_ink_px: int = 128,
    min_bg_px: int = 512,
    min_hn_px: int = 4096,
) -> tuple[list[tuple[int, int, int, str]], list[tuple[int, int, int, str]]]:
    """Select balanced positive validation crops (rejecting 100%-ink blocks) and blank hard-negative crops."""
    h_loc, w_loc = val_m.shape
    pos_cands: list[tuple[int, int, int, str]] = []
    hn_cands: list[tuple[int, int, int, str]] = []
    for y0 in range(0, max(1, h_loc - crop_hw + 1), crop_hw):
        for x0 in range(0, max(1, w_loc - crop_hw + 1), crop_hw):
            vm = val_m[y0 : y0 + crop_hw, x0 : x0 + crop_hw]
            hm = hn_m[y0 : y0 + crop_hw, x0 : x0 + crop_hw]
            im = ink_m[y0 : y0 + crop_hw, x0 : x0 + crop_hw] & vm
            vm_sum = int(vm.sum())
            im_sum = int(im.sum())
            bg_sum = vm_sum - im_sum
            if vm_sum >= int(min_val_px) and im_sum >= int(min_ink_px) and bg_sum >= int(min_bg_px):
                pos_cands.append((min(im_sum, bg_sum), y0, x0, "val"))
            elif int(hm.sum()) >= int(min_hn_px):
                hn_cands.append((int(hm.sum()), y0, x0, "hardneg"))

    pos_cands.sort(key=lambda x: x[0], reverse=True)
    hn_cands.sort(key=lambda x: x[0], reverse=True)
    return pos_cands, hn_cands


def _build_p1c_validation_crops(
    *,
    crop_hw: int = 128,
    ctx_hw: int = 160,
    max_crops: int = 24,
) -> list[dict[str, Any]]:
    """Build deterministic fixed validation crops strictly from the 3 P1C embargoed val/hardneg blocks."""
    from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding

    margin = (int(ctx_hw) - int(crop_hw)) // 2
    val_specs = (
        ("phercparis4", "w00_20231016151002", 7.91),
        ("0139", "w016_2025010815", 9.60),
        ("0139", "w029_202601261946", 9.60),
    )
    crops: list[dict[str, Any]] = []
    for scroll, seg, vum in val_specs:
        npz_path = P1C_EVAL_MASKS_DIR / f"{scroll}__{seg}.npz"
        zarr_path = P1C_DATA_ROOT / scroll / seg / f"{seg}.zarr"
        if not npz_path.is_file() or not zarr_path.exists():
            continue
        npz = np.load(npz_path)
        val_m = npz["val"] > 0
        hn_m = npz["hardneg"] > 0
        ink_m = npz["ink"] > 0
        ry0, rx0, ry1, rx1 = (int(v) for v in npz["roi_yxyx"])
        scale = int(npz["target_scale"])
        vol = open_volume(zarr_path, scale)
        mid_z = int(vol.shape[0]) // 2
        try:
            ov = np.asarray(open_volume(zarr_path, 4)[:], dtype=np.uint8)
            anchors = compute_scroll_anchors(ov, voxel_size_um=vum)
        except Exception:
            anchors = ScrollAnchorStats(75.0, 128.0, 18.0, vum)

        pos_cands, hn_cands = _select_balanced_val_candidates(val_m, hn_m, ink_m, crop_hw=crop_hw)
        chosen = pos_cands[: max(2, max_crops // 6)] + hn_cands[: max(2, max_crops // 6)]
        for _, y0, x0, kind in chosen:
            sub_3d, _ = read_bbox_with_padding(
                vol,
                (
                    mid_z - 12,
                    ry0 + y0 - margin,
                    rx0 + x0 - margin,
                    mid_z + 12,
                    ry0 + y0 + crop_hw + margin,
                    rx0 + x0 + crop_hw + margin,
                ),
                fill_value=0,
            )
            ct_24 = _center_to_24(np.ascontiguousarray(sub_3d, dtype=np.uint8), min(12, sub_3d.shape[0] // 2))
            vm = val_m[y0 : y0 + crop_hw, x0 : x0 + crop_hw]
            hm = hn_m[y0 : y0 + crop_hw, x0 : x0 + crop_hw]
            im = ink_m[y0 : y0 + crop_hw, x0 : x0 + crop_hw] & vm
            crops.append(
                {
                    "ct_24": ct_24,
                    "val_mask": vm.astype(bool),
                    "hn_mask": hm.astype(bool),
                    "ink_mask": im.astype(bool),
                    "anchors": anchors,
                    "kind": kind,
                }
            )
    return crops[:max_crops]


@torch.no_grad()
def _extract_batch_teacher_features(
    mode: str,
    ct_aug_b24hw: torch.Tensor,
    anchors_list: Sequence[ScrollAnchorStats],
    encoder: nn.Module,
    sampler: CompassRoPEParitySampler,
    amp_dtype: torch.dtype,
    rng: np.random.Generator,
    *,
    teacher_chunk: int = 4,
    cube_size: int = 144,
    crop_hw: int = 128,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Extract student `17x128x128` raw slab + sampled multi-scale teacher dict in VRAM-bounded chunks."""
    dev = ct_aug_b24hw.device
    B, _, H_in, W_in = ct_aug_b24hw.shape
    margin = (H_in - crop_hw) // 2
    student_ct17 = ct_aug_b24hw[:, 4:21, margin : margin + crop_hw, margin : margin + crop_hw].contiguous()

    sampled_chunks: dict[str, list[torch.Tensor]] = {"s1_3d": [], "s2_2d": [], "s4_2d": [], "s8_2d": []}

    if mode == "flat_physical256":
        pts1, nrm1 = _make_flat_surface_grid(crop_hw, z_center=12.0, device=dev)
        for i0 in range(0, B, teacher_chunk):
            i1 = min(B, i0 + teacher_chunk)
            sub_24 = ct_aug_b24hw[i0:i1, :, margin : margin + crop_hw, margin : margin + crop_hw]
            t_in = robust_normalize_3d_torch(sub_24).unsqueeze(1)  # [Bc, 1, 24, 128, 128]
            pyr = extract_teacher_pyramid(encoder, t_in, amp_dtype)
            bc = i1 - i0
            samp = sampler(
                pyr,
                pts1.expand(bc, -1, -1, -1),
                nrm1.expand(bc, -1, -1, -1),
                cube_shape_zyx=(24, crop_hw, crop_hw),
            )
            for k in sampled_chunks:
                sampled_chunks[k].append(samp[k].detach())
            del t_in, pyr, samp
    elif mode == "cyl144_physical256":
        for i0 in range(0, B, teacher_chunk):
            i1 = min(B, i0 + teacher_chunk)
            cubes, pts_list, nrm_list = [], [], []
            for b in range(i0, i1):
                slab_21 = ct_aug_b24hw[b, 2:23]  # exact 21 slices centered at index 10 == ct_24[12] (d=0)!
                kappa = float(rng.uniform(-0.0055, 0.0055))
                tx = float(rng.uniform(-12.0, 12.0))
                ty = float(rng.uniform(-12.0, 12.0))
                air_fill = max(0.0, float(anchors_list[b].tau_otsu) * 0.5)
                cube, pts_hw3, nrm_hw3 = embed_flat_slab_into_isotropic_cube(
                    slab_21,
                    cube_size=int(cube_size),
                    curvature_inv_vox=kappa,
                    tilt_deg=(tx, ty),
                    fill_value=air_fill,
                )
                if pts_hw3.shape[:2] != (crop_hw, crop_hw):
                    raise RuntimeError(f"Expected warp surface {(crop_hw, crop_hw)}, got {tuple(pts_hw3.shape[:2])}")
                cubes.append(robust_normalize_3d_torch(cube))
                pts_list.append(pts_hw3)
                nrm_list.append(nrm_hw3)

            t_in = torch.stack(cubes, dim=0).unsqueeze(1)  # [Bc, 1, 144, 144, 144]
            pts_b = torch.stack(pts_list, dim=0)
            nrm_b = torch.stack(nrm_list, dim=0)
            pyr = extract_teacher_pyramid(encoder, t_in, amp_dtype)
            samp = sampler(pyr, pts_b, nrm_b, cube_shape_zyx=(cube_size, cube_size, cube_size))
            for k in sampled_chunks:
                sampled_chunks[k].append(samp[k].detach())
            del cubes, pts_list, nrm_list, pts_b, nrm_b, t_in, pyr, samp
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    sampled_all = {k: torch.cat(v, dim=0) for k, v in sampled_chunks.items()}
    return student_ct17, sampled_all


@torch.no_grad()
def _evaluate_val_crops(
    model: nn.Module,
    encoder: nn.Module,
    sampler: CompassRoPEParitySampler,
    normalizer: PhysicsRadiometricNormalizer,
    val_crops: Sequence[dict[str, Any]],
    device: torch.device,
    amp_dtype: torch.dtype,
    *,
    mode: str = "flat_physical256",
    crop_hw: int = 128,
) -> dict[str, float]:
    """Evaluate EMA adapter on fixed embargoed P1C val & blank hardneg crops matching its training regime."""
    if not val_crops:
        return {"val_auroc": 0.5, "val_auprc": 0.0, "val_cldice": 0.0, "blank_fpr_05": 0.0}

    was_training = model.training
    model.eval()
    pts1, nrm1 = _make_flat_surface_grid(crop_hw, z_center=12.0, device=device)

    val_probs, val_labels = [], []
    hn_probs = []
    cldice_list = []

    for i0 in range(0, len(val_crops), 4):
        batch = val_crops[i0 : i0 + 4]
        ct24 = torch.from_numpy(np.stack([c["ct_24"] for c in batch], axis=0)).to(device=device, dtype=torch.float32)
        bc = ct24.shape[0]
        h_in = int(ct24.shape[2])
        margin = max(0, (h_in - crop_hw) // 2)

        if mode == "cyl144_physical256" and h_in >= 160:
            cubes, pts_l, nrm_l = [], [], []
            for b_i, c in enumerate(batch):
                air_fill = max(0.0, float(c["anchors"].tau_otsu) * 0.5)
                cube, pts_hw3, nrm_hw3 = embed_flat_slab_into_isotropic_cube(
                    ct24[b_i, 2:23],
                    cube_size=144,
                    curvature_inv_vox=0.0,
                    tilt_deg=(0.0, 0.0),
                    fill_value=air_fill,
                )
                cubes.append(robust_normalize_3d_torch(cube))
                pts_l.append(pts_hw3)
                nrm_l.append(nrm_hw3)
            t_in = torch.stack(cubes, dim=0).unsqueeze(1)
            pyr = extract_teacher_pyramid(encoder, t_in, amp_dtype)
            samp = sampler(pyr, torch.stack(pts_l, dim=0), torch.stack(nrm_l, dim=0), cube_shape_zyx=(144, 144, 144))
        else:
            sub24 = ct24[:, :, margin : margin + crop_hw, margin : margin + crop_hw]
            t_in = robust_normalize_3d_torch(sub24).unsqueeze(1)
            pyr = extract_teacher_pyramid(encoder, t_in, amp_dtype)
            samp = sampler(pyr, pts1.expand(bc, -1, -1, -1), nrm1.expand(bc, -1, -1, -1), cube_shape_zyx=(24, crop_hw, crop_hw))

        ct17 = ct24[:, 4:21, margin : margin + crop_hw, margin : margin + crop_hw]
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


def _build_synthetic_batch(
    rng: np.random.Generator,
    *,
    batch_size: int,
    ctx_hw: int,
    crop_hw: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[ScrollAnchorStats], torch.Tensor]:
    ct = rng.integers(35, 190, size=(batch_size, 24, ctx_hw, ctx_hw), dtype=np.uint8)
    sup = np.ones((batch_size, 1, crop_hw, crop_hw), dtype=np.float32)
    ink = np.zeros((batch_size, 1, crop_hw, crop_hw), dtype=np.float32)
    for b in range(max(1, batch_size - 1)):
        ink[b, 0, 48:80, 56:62] = 1.0
        ink[b, 0, 60:66, 44:84] = 1.0
    anchors = [ScrollAnchorStats(75.0, 128.0, 18.0, 9.362) for _ in range(batch_size)]
    pooled = torch.tensor([(b % 2 == 0) for b in range(batch_size)], dtype=torch.bool)
    return (
        torch.from_numpy(ct).to(torch.float32),
        torch.from_numpy(sup),
        torch.from_numpy(ink),
        anchors,
        pooled,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("flat_physical256", "cyl144_physical256"), required=True)
    parser.add_argument("--manifest", type=Path, default=None, help="Path to phase3_wave2_train_manifest.json")
    parser.add_argument("--backbone-ckpt", type=Path, default=None, help="Path to dinovol_teacher_backbone.pt")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--teacher-chunk", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=48)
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
    ctx_hw = 160 if args.mode == "cyl144_physical256" else 128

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
        corpus = Wave2TileCorpus(entries, tile_xy=512, halo_px=64, max_tiles_per_seg=64, seed=int(args.seed))
        val_crops = _build_p1c_validation_crops(crop_hw=crop_hw, ctx_hw=160, max_crops=24)

    sampler = CompassRoPEParitySampler().to(device).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()
    psf_aug = Native9umPSFTransferAug().to(device).train()

    adapter = build_wave2_adapter(base_channels=int(args.base_channels), in_channels=3, dropout_p=0.15).to(device)
    n_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)

    total_steps = int(args.steps)
    warmup_loss = min(500, max(1, total_steps // 6))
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
    lr_warmup = min(200, max(1, total_steps // 10))
    min_lr_ratio = 2e-5 / max(float(args.lr), 1e-6)

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < lr_warmup:
            return float(step_idx + 1) / float(lr_warmup)
        prog = float(step_idx - lr_warmup) / float(max(1, total_steps - lr_warmup))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if total_steps >= 3200:
        snap_steps = (2000, 2300, 2600, 2900, 3200)
        gate_warmup, gate_grace = 500, 300
    else:
        snap_steps = tuple(sorted({max(1, int(round(total_steps * f))) for f in (0.65, 0.80, 1.0)}))
        gate_warmup, gate_grace = 0, 0

    ckpt_gate = PostWarmupCheckpointGate(warmup_steps=gate_warmup, grace_steps=gate_grace)
    swa = MultiSnapshotSWA(adapter, warmup_steps=gate_warmup, ema_decay=0.995, snapshot_steps=snap_steps)
    ema_eval_model = build_wave2_adapter(base_channels=int(args.base_channels), in_channels=3, dropout_p=0.15).to(device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[p3-train] Start {args.mode} | device={device} amp={amp_dtype} | trainable_params={n_params:,} | "
        f"steps={total_steps} B={args.batch_size} teacher_meta={teacher_meta} snap_steps={snap_steps}",
        flush=True,
    )

    history: list[dict[str, Any]] = []
    best_val_metrics: dict[str, Any] = {}
    t_start = time.time()
    n_pos_per_batch = max(1, (int(args.batch_size) * 3) // 4)

    def _save_ckpt(path: Path, state_dict: dict[str, torch.Tensor], step: int, val_m: dict[str, Any]) -> None:
        payload = {
            "arch": "DinoVolTeacherGuidedAdapter",
            "mode": str(args.mode),
            "base_channels": int(args.base_channels),
            "in_channels": 3,
            "radiometric_mode": "eb_phys3",
            "rope_mode": "physical_256",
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

    for step in range(1, total_steps + 1):
        adapter.train()
        crit.train()

        if corpus is None:
            ct24_t, sup_t, ink_t, anc_list, pooled_t = _build_synthetic_batch(
                rng, batch_size=int(args.batch_size), ctx_hw=ctx_hw, crop_hw=crop_hw
            )
        else:
            samples = [
                corpus.sample_crop(rng, want_ink=(b < n_pos_per_batch), ctx_hw=ctx_hw, crop_hw=crop_hw)
                for b in range(int(args.batch_size))
            ]
            ct24_t = torch.from_numpy(np.stack([s["ct_24"] for s in samples], axis=0)).to(torch.float32)
            sup_t = torch.from_numpy(np.stack([s["sup"] for s in samples], axis=0)).unsqueeze(1)
            ink_t = torch.from_numpy(np.stack([s["ink"] for s in samples], axis=0)).unsqueeze(1)
            anc_list = [s["anchors"] for s in samples]
            pooled_t = torch.tensor([s["is_pooled"] for s in samples], dtype=torch.bool)

        ct24_t = ct24_t.to(device, non_blocking=True)
        sup_t = sup_t.to(device, non_blocking=True)
        ink_t = ink_t.to(device, non_blocking=True)
        pooled_t = pooled_t.to(device, non_blocking=True)
        tau_t = torch.tensor([a.tau_otsu for a in anc_list], device=device, dtype=torch.float32)
        mu_t = torch.tensor([a.mu_global for a in anc_list], device=device, dtype=torch.float32)
        sig_t = torch.tensor([a.sigma_global for a in anc_list], device=device, dtype=torch.float32)

        with torch.no_grad():
            ct_aug = psf_aug(ct24_t, tau_otsu=tau_t, sigma_global=sig_t, is_pooled_highres=pooled_t)
            ct17_student, sampled_teacher = _extract_batch_teacher_features(
                args.mode,
                ct_aug,
                anc_list,
                encoder,
                sampler,
                amp_dtype,
                rng,
                teacher_chunk=int(args.teacher_chunk),
                cube_size=144,
                crop_hw=crop_hw,
            )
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

        if step % 100 == 0 or step == 1 or step == total_steps:
            avg_l = running_loss / max(running_n, 1)
            running_loss, running_n = 0.0, 0
            g_s1 = float(adapter.fuse_s1.res_scale.detach().abs().mean().item())
            g_s2 = float(adapter.inject_s2.gamma.detach().abs().mean().item())
            g_s4 = float(adapter.inject_s4.gamma.detach().abs().mean().item())
            g_s8 = float(adapter.inject_s8.gamma.detach().abs().mean().item())
            elapsed = time.time() - t_start
            print(
                f"[p3-train:{args.mode}] step {step:4d}/{total_steps} | loss={avg_l:.4f} "
                f"(bce={comps['loss_bce']:.4f}, hn={comps['loss_hn']:.4f}, cl={comps['loss_cldice']:.4f}) | "
                f"gates=({g_s1:.4f},{g_s2:.4f},{g_s4:.4f},{g_s8:.4f}) | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s",
                flush=True,
            )

        need_val = (step % int(args.val_every) == 0) or (step in swa.snapshot_steps) or (step == total_steps)
        if need_val:
            ema_eval_model.load_state_dict(swa.ema_state, strict=True)
            val_m = _evaluate_val_crops(
                ema_eval_model, encoder, sampler, normalizer, val_crops, device, amp_dtype, mode=args.mode, crop_hw=crop_hw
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
                "gate_decision": {"eligible": dec.eligible, "is_best": dec.is_best, "score": round(dec.composite_score, 5)},
                **val_m,
            }
            history.append(rec_entry)
            print(
                f"[p3-val:{args.mode}]   step {step:4d} | AUROC={val_m['val_auroc']:.4f} "
                f"AUPRC={val_m['val_auprc']:.4f} clDice={val_m['val_cldice']:.4f} "
                f"BlankFPR={val_m['blank_fpr_05']:.5f} | {dec.reason}",
                flush=True,
            )
            if dec.is_best:
                best_val_metrics = dict(val_m)
                _save_ckpt(args.out_dir / "best_ema.pth", {k: v.clone() for k, v in swa.ema_state.items()}, step, val_m)
            if step in swa.snapshot_steps:
                swa.maybe_record_snapshot(step, val_score=dec.composite_score)

    # Build final SWA checkpoint and evaluate once on P1C embargoed val crops.
    swa_state = swa.build_swa_state_dict(mode="uniform")
    ema_eval_model.load_state_dict(swa_state, strict=True)
    swa_val = _evaluate_val_crops(
        ema_eval_model, encoder, sampler, normalizer, val_crops, device, amp_dtype, mode=args.mode, crop_hw=crop_hw
    )
    _save_ckpt(args.out_dir / "swa_final.pth", swa_state, total_steps, swa_val)
    if not (args.out_dir / "best_ema.pth").is_file():
        _save_ckpt(args.out_dir / "best_ema.pth", swa_state, total_steps, swa_val)

    summary = {
        "mode": str(args.mode),
        "steps": total_steps,
        "batch_size": int(args.batch_size),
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
        "total_elapsed_s": round(time.time() - t_start, 1),
        "history": history,
    }
    (args.out_dir / "train_history.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[p3-train:{args.mode}] DONE in {summary['total_elapsed_s']}s | "
        f"SWA val AUROC={swa_val['val_auroc']:.4f} AUPRC={swa_val['val_auprc']:.4f} "
        f"BlankFPR={swa_val['blank_fpr_05']:.5f} -> {args.out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
