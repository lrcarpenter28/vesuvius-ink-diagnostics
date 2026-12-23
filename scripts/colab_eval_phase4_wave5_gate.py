"""Phase 4 Wave 5 Stage 0 — Real-Scroll Empirical Promotion Gate for Partial-Gated `H5C-3` & Pore-Filtered `H5B-2`.

Evaluates four `canvas_pad_mode` variants on `32` independent `256^3` Track-A cubes
(`16 PHerc1447 + 16 PHerc0841`) under `valid_box_mode="dynamic"`:
  - `none` (baseline zero-padded 384x384 canvas),
  - `h5c3_post_norm` (unconditional `H5C-3` post-norm continuation),
  - `h5c3_post_norm_partial75` (`H5C-3` strictly on partial shards with `valid_frac < 0.75`),
  - `h5c3_post_norm_partial60` (`H5C-3` strictly on partial shards with `valid_frac < 0.60`).

Promotes the winning mode ONLY if `delta_mean > 0.0` AND `min(delta_1447, delta_0841) >= -0.0015`
(preventing any `> 0.15 pp` regression on `PHerc0841`), and validates the Wave-5 pore-filtered
`H5B-2` discriminator across all `453` real-scroll sheets.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import colab_eval_phase4_wave4_gate as w4_gate

WAVE5_T5C_MODES: tuple[str, ...] = (
    "none",
    "h5c3_post_norm",
    "h5c3_post_norm_partial75",
    "h5c3_post_norm_partial60",
)


def select_promoted_canvas_pad_mode_wave5(
    fusion_soft50_by_mode: dict[str, dict[str, dict[str, Any]]],
    *,
    max_per_scroll_drop: float = 0.0015,
) -> dict[str, Any]:
    """Strict Wave-5 promotion rule: positive mean lift AND <= 0.15 pp per-scroll drop."""
    base = fusion_soft50_by_mode["none"]
    base_1447 = float(base["PHerc1447"]["auc_3d_bandmax4"])
    base_0841 = float(base["PHerc0841"]["auc_3d_bandmax4"])
    base_mean = 0.5 * (base_1447 + base_0841)

    best_mode = "none"
    best_mean = base_mean
    deltas: dict[str, dict[str, float]] = {}

    for mode, per_scroll in fusion_soft50_by_mode.items():
        a1447 = float(per_scroll["PHerc1447"]["auc_3d_bandmax4"])
        a0841 = float(per_scroll["PHerc0841"]["auc_3d_bandmax4"])
        m_auc = 0.5 * (a1447 + a0841)
        deltas[mode] = {
            "auc_1447": round(a1447, 4),
            "auc_0841": round(a0841, 4),
            "mean_auc": round(m_auc, 4),
            "delta_1447": round(a1447 - base_1447, 4),
            "delta_0841": round(a0841 - base_0841, 4),
            "delta_mean": round(m_auc - base_mean, 4),
        }
        if mode == "none":
            continue
        non_regressing = (
            (m_auc > base_mean + 1e-6)
            and (a1447 >= base_1447 - float(max_per_scroll_drop))
            and (a0841 >= base_0841 - float(max_per_scroll_drop))
        )
        if non_regressing and m_auc > best_mean + 1e-6:
            best_mean = m_auc
            best_mode = mode

    return {
        "promoted_canvas_pad_mode": best_mode,
        "max_per_scroll_drop_veto": float(max_per_scroll_drop),
        "baseline_mean_auc": round(base_mean, 4),
        "promoted_mean_auc": round(best_mean, 4),
        "promoted_delta_mean": round(best_mean - base_mean, 4),
        "per_mode_deltas": deltas,
    }


def run_wave5_stage0_gate(
    *,
    reader_v3_ckpt: Path,
    backbone_ckpt: Path,
    t3_2_ckpt: Path,
    max_cubes_per_scroll: int = 16,
    out_json: Path,
) -> dict[str, Any]:
    orig_modes = w4_gate.T5C_MODES
    orig_sel = w4_gate.select_promoted_canvas_pad_mode
    try:
        w4_gate.T5C_MODES = WAVE5_T5C_MODES
        w4_gate.select_promoted_canvas_pad_mode = select_promoted_canvas_pad_mode_wave5
        return w4_gate.run_stage0_gate(
            reader_v3_ckpt=reader_v3_ckpt,
            backbone_ckpt=backbone_ckpt,
            t3_2_ckpt=t3_2_ckpt,
            max_cubes_per_scroll=max_cubes_per_scroll,
            out_json=out_json,
        )
    finally:
        w4_gate.T5C_MODES = orig_modes
        w4_gate.select_promoted_canvas_pad_mode = orig_sel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader-v3", type=Path, required=True)
    parser.add_argument("--backbone-ckpt", type=Path, required=True)
    parser.add_argument("--t3-2-ckpt", type=Path, required=True)
    parser.add_argument("--max-cubes", type=int, default=16)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)
    run_wave5_stage0_gate(
        reader_v3_ckpt=args.reader_v3,
        backbone_ckpt=args.backbone_ckpt,
        t3_2_ckpt=args.t3_2_ckpt,
        max_cubes_per_scroll=int(args.max_cubes),
        out_json=args.out_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
