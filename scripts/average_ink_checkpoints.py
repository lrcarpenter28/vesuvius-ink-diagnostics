"""Deterministic weight-space checkpoint averager (SWA / multi-snapshot EMA soup) for ScrollPrize/villa.

Implements uniform or custom-weighted parameter averaging across compatible `vesuvius.ink_detection`
checkpoints (matching Gowtham Kumar Solleti's multi-checkpoint averaging gain on `ink_9um`:
held-out AUC 0.839 -> 0.923) while validating architecture/shape parity and preserving embedded
`config` metadata for drop-in use with `vesuvius.ink_detection.inference.infer`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch


def _extract_state_dict(payload: Mapping[str, Any], *, prefer_ema: bool = True) -> tuple[str, Mapping[str, torch.Tensor]]:
    keys = ("ema_model", "model", "state_dict", "model_state_dict") if prefer_ema else ("model", "ema_model", "state_dict", "model_state_dict")
    for k in keys:
        val = payload.get(k)
        if isinstance(val, Mapping) and val:
            return k, val
    if all(isinstance(v, torch.Tensor) for v in payload.values()):
        return "<root>", payload
    raise ValueError(f"Checkpoint contains no supported model state dict; tried {keys}")


def average_checkpoint_weights(
    ckpt_paths: Sequence[str | Path],
    out_path: str | Path,
    *,
    weights: Sequence[float] | None = None,
    prefer_ema: bool = True,
) -> dict[str, Any]:
    """Average `>= 2` compatible ink checkpoints in weight space and write an inference-ready `.pth`."""
    paths = [Path(p) for p in ckpt_paths]
    if len(paths) < 2:
        raise ValueError(f"At least 2 checkpoints are required for weight averaging, got {len(paths)}")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")

    if weights is None:
        norm_weights = [1.0 / len(paths)] * len(paths)
    else:
        if len(weights) != len(paths):
            raise ValueError(f"weights length ({len(weights)}) must match checkpoints length ({len(paths)})")
        w_sum = float(sum(float(w) for w in weights))
        if w_sum <= 0.0:
            raise ValueError("weights must sum to a positive value")
        norm_weights = [float(w) / w_sum for w in weights]

    accum: dict[str, torch.Tensor] = {}
    orig_dtypes: dict[str, torch.dtype] = {}
    ref_keys: list[str] | None = None
    ref_config: Any = None
    selected_containers: list[str] = []

    for idx, (path, weight) in enumerate(zip(paths, norm_weights)):
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Checkpoint {path} is not a mapping")
        container_name, state = _extract_state_dict(payload, prefer_ema=prefer_ema)
        selected_containers.append(container_name)
        keys = list(state.keys())
        if ref_keys is None:
            ref_keys = keys
            ref_config = payload.get("config")
            for k in ref_keys:
                t = state[k].detach().cpu()
                orig_dtypes[k] = t.dtype
                if t.is_floating_point():
                    accum[k] = t.to(torch.float64) * weight
                else:
                    accum[k] = t.clone()
        else:
            if keys != ref_keys:
                missing = sorted(set(ref_keys) - set(keys))
                extra = sorted(set(keys) - set(ref_keys))
                raise ValueError(
                    f"State dict key mismatch in {path}: missing={missing[:5]}, extra={extra[:5]}"
                )
            for k in ref_keys:
                t = state[k].detach().cpu()
                if t.shape != accum[k].shape:
                    raise ValueError(
                        f"Shape mismatch for parameter '{k}' in {path}: {tuple(t.shape)} != {tuple(accum[k].shape)}"
                    )
                if t.is_floating_point():
                    accum[k] = accum[k] + t.to(torch.float64) * weight
                else:
                    # Copy integer counters/buffers (e.g. BatchNorm num_batches_tracked) from the latest checkpoint.
                    accum[k] = t.clone()

    averaged_state = {
        k: (v.to(orig_dtypes[k]) if v.is_floating_point() else v)
        for k, v in accum.items()
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_payload: dict[str, Any] = {
        "ema_model": averaged_state,
        "model": averaged_state,
        "averaged_sources": [str(p) for p in paths],
        "averaged_weights": norm_weights,
        "selected_containers": selected_containers,
    }
    if ref_config is not None:
        out_payload["config"] = ref_config
    torch.save(out_payload, str(out))

    return {
        "out_path": str(out),
        "num_checkpoints": len(paths),
        "num_tensors": len(averaged_state),
        "selected_containers": selected_containers,
        "has_config": ref_config is not None,
    }


def recalibrate_averaged_checkpoint_bn(
    ckpt_path: str | Path,
    config_path: str | Path,
    *,
    max_batches: int = 64,
    device: str | None = None,
) -> dict[str, Any]:
    """Recompute exact BatchNorm running mean/var for an averaged checkpoint using training batches."""
    import sys

    for cand in (Path("/content/p2/src"), Path(__file__).resolve().parent.parent / "src"):
        if cand.exists() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))

    from torch.utils.data import DataLoader
    from vesuvius.ink_detection.data.dataset import InkDataset
    from vesuvius.ink_detection.models.model import make_model
    from vesuvius.ink_detection.training.samplers import build_sampling_policy
    from vesuvius.ink_detection.training.train import (
        prepare_model_input,
        stage_training_request,
        training_dataset_config,
    )
    from vesuvius_lab.phase2_operators import MultiSnapshotSWA

    ckpt = Path(ckpt_path)
    payload = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    request = stage_training_request(Path(config_path))
    cfg = request.config

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = make_model(cfg.ink).to(dev)
    _, state = _extract_state_dict(payload, prefer_ema=True)
    model.load_state_dict(state, strict=True)

    dataset_config = training_dataset_config(cfg)
    shared_ds = InkDataset(dataset_config, do_augmentations=False)
    train_ds = InkDataset(
        dataset_config,
        do_augmentations=False,
        patches=shared_ds.training_patches,
        segments=shared_ds.segments,
    )
    b_sz = max(1, min(int(cfg.batch_size), 16))
    policy = build_sampling_policy(
        shared_ds.training_patches,
        dataset_config,
        batch_size=b_sz,
    )
    if policy.batch_sampler is not None:
        loader = DataLoader(train_ds, batch_sampler=policy.batch_sampler, num_workers=0)
    else:
        loader = DataLoader(
            train_ds,
            batch_size=b_sz,
            shuffle=policy.shuffle,
            sampler=policy.sampler,
            generator=policy.generator,
            num_workers=0,
        )

    def _fwd(m: torch.nn.Module, batch: Mapping[str, Any]) -> None:
        inp = prepare_model_input(batch, cfg).to(dev, non_blocking=True)
        with torch.amp.autocast(device_type=dev.type, enabled=(dev.type == "cuda")):
            _ = m(inp)

    n_seen = MultiSnapshotSWA.recalibrate_bn_stats(
        model,
        loader,
        _fwd,
        max_batches=int(max_batches),
    )
    recal_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload["ema_model"] = recal_state
    payload["model"] = recal_state
    payload["bn_recalibrated_batches"] = int(n_seen)
    torch.save(payload, str(ckpt))
    return {
        "ckpt_path": str(ckpt),
        "bn_recalibrated_batches": int(n_seen),
        "device": str(dev),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Two or more compatible .pth checkpoints")
    parser.add_argument("--out", required=True, help="Destination averaged .pth checkpoint path")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="Optional per-checkpoint weights")
    parser.add_argument("--no-prefer-ema", action="store_true", help="Prefer raw `model` over `ema_model`")
    parser.add_argument(
        "--recalibrate-bn-config",
        type=Path,
        default=None,
        help="Optional training config JSON to run post-SWA BatchNorm recalibration",
    )
    parser.add_argument("--recalibrate-batches", type=int, default=64, help="Max batches for BN recalibration")
    args = parser.parse_args()

    result = average_checkpoint_weights(
        args.checkpoints,
        args.out,
        weights=args.weights,
        prefer_ema=not args.no_prefer_ema,
    )
    if args.recalibrate_bn_config is not None:
        result["bn_recalibration"] = recalibrate_averaged_checkpoint_bn(
            args.out,
            args.recalibrate_bn_config,
            max_batches=args.recalibrate_batches,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
