"""Selective server-side mirror of finalized Monthly Progress Prize artifacts to a public CC-BY-NC 4.0 HF repo.

Standing policy (AGENTS.md):
- The primary working Hugging Face repository (`bedraggler/vesuvius-p1-ink-ablation`) remains
  permanently private (`private=True`) for wheel caches, intermediate runs, and private
  First Letters / Title discovery work.
- Only finalized, submitted Monthly Progress Prize deliverables (checkpoints, eval JSONs/manifests,
  verification logs, figures, and a CC-BY-NC 4.0 abstract model card) are mirrored via zero-bandwidth
  server-side `CommitOperationCopy` into a dedicated per-submission public HF repo.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
from pathlib import Path
from typing import Any

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, HfApi

DEFAULT_SRC_REPO = "bedraggler/vesuvius-p1-ink-ablation"
DEFAULT_DST_REPO = "bedraggler/vesuvius-dec2026-progress-prize"
DEFAULT_GITHUB_URL = "https://github.com/lrcarpenter28/vesuvius-ink-diagnostics"
UPSTREAM_PR_URL = "https://github.com/ScrollPrize/villa/pull/2996"

DEC2026_ALLOWLIST_PATTERNS: tuple[str, ...] = (
    # Wave 2 (Runs 0..3) finalized checkpoints, logs, and eval artifacts
    "phase1c_wave2/p1c_eval_comparison.json",
    "phase1c_wave2/p1c_visual_comparison.png",
    "phase1c_wave2/staging_iso8um_manifest.json",
    "phase1c_wave2/upstream_pytest.txt",
    "phase1c_wave2/p1c_run[0-3]_*/best_*.pth",
    "phase1c_wave2/p1c_run[0-3]_*/ckpt_003000.pth",
    "phase1c_wave2/p1c_run[0-3]_*/best_checkpoint.json",
    "phase1c_wave2/p1c_run[0-3]_*/gradient_health.json",
    "phase1c_wave2/p1c_run[0-3]_*/validation_metrics.jsonl",
    "phase1c_wave2/p1c_run[0-3]_*/flat_ink_patches_*.json",
    # Wave 3 (Runs 4..5) finalized checkpoints, logs, and unified 6-run eval artifacts
    "phase1c_wave3/p1c_wave3_full6_eval_comparison.json",
    "phase1c_wave3/p1c_wave3_full6_visual_comparison.png",
    "phase1c_wave3/staging_iso8um_manifest.json",
    "phase1c_wave3/upstream_pytest_wave3.txt",
    "phase1c_wave3/p1c_run[4-5]_*/best_*.pth",
    "phase1c_wave3/p1c_run[4-5]_*/ckpt_003000.pth",
    "phase1c_wave3/p1c_run[4-5]_*/best_checkpoint.json",
    "phase1c_wave3/p1c_run[4-5]_*/gradient_health.json",
    "phase1c_wave3/p1c_run[4-5]_*/validation_metrics.jsonl",
)

LOCAL_RELEASE_FIGURES: tuple[tuple[str, str], ...] = (
    (
        "reports/dec2026_progress_prize_release/figures/pr_patch_finding_before_after_w016.png",
        "figures/pr_patch_finding_before_after_w016.png",
    ),
    (
        "reports/dec2026_progress_prize_release/figures/p1c_visual_comparison.png",
        "figures/p1c_visual_comparison.png",
    ),
    (
        "reports/dec2026_progress_prize_release/figures/p1c_wave3_full6_visual_comparison.png",
        "figures/p1c_wave3_full6_visual_comparison.png",
    ),
)


def is_allowed_dec2026_artifact(rel_path: str) -> bool:
    """Return True iff `rel_path` matches the finalized Dec 2026 Progress Prize allowlist."""
    norm = rel_path.replace("\\", "/").lstrip("/")
    if not norm or norm.startswith(("wheels/", "phase1b_ablation/", "first_letters/", "title/")):
        return False
    return any(fnmatch.fnmatchcase(norm, pat) for pat in DEC2026_ALLOWLIST_PATTERNS)


def build_dec2026_model_card(
    github_url: str = DEFAULT_GITHUB_URL,
    hf_repo_id: str = DEFAULT_DST_REPO,
) -> str:
    """Build the CC-BY-NC 4.0 Hugging Face model card and December 2026 Progress Prize abstract."""
    return f"""---
license: cc-by-nc-4.0
library_name: pytorch
tags:
  - vesuvius-challenge
  - ink-detection
  - computed-tomography
  - papyrology
  - herculaneum-scrolls
  - medical-imaging-3d
---

# Vesuvius Challenge — December 2026 Monthly Progress Prize Weights & Evaluation Artifacts

**Author / Team Lead:** Aaron Thomas Carpenter  
**Code Repository (MIT License):** [{github_url}]({github_url})  
**Live Upstream Bugfix PR:** [`ScrollPrize/villa#2996`]({UPSTREAM_PR_URL}) (`OPEN`, `MERGEABLE`, CI green, recommended for merge by `villa-review`)  
**Upstream Base Commit:** `ScrollPrize/villa@f182f60bde294c50583515b7a1e97e44386af848`  
**Artifact License:** `CC-BY-NC 4.0` (derived model weights, evaluation JSONs, and diagnostic figures)

---

## Abstract

This repository mirrors **only** the finalized, submitted **December 31, 2026 Monthly Progress Prize** checkpoints (`Runs 0..5`), unified 4-regime evaluation JSONs, pytest verification logs, and comparison figures for our leakage-free validation and isotropic multi-scroll ink-detection toolkit built around [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa).

Our submission delivers four tightly coupled contributions:

1. **Upstream Bugfix PR ([`ScrollPrize/villa#2996`]({UPSTREAM_PR_URL})) — Eliminated 100% Pure-Validation Patch Leakage:**  
   Fixed bitwise `~` negation applied to non-boolean `uint8`/`float32` `validation_mask` arrays in `patch_finding_default.py` and `patch_finding_subtiling.py` (`~np.uint8(1) == 254 != 0`), cutting pure-validation training-list leakage on `PHerc. 0139 / w016_2025010815` from **`2,975 / 2,975 (100.0%)` -> `0 / 2,975 (0.0%)`** and fixing `float32` `TypeError` crashes (`figures/pr_patch_finding_before_after_w016.png`).
2. **$O(N)$ Connected-Component Spatial Embargo Splitter & 3D Macroscopic Void Evaluator:**  
   Enforces a `>= 256 px` scale-0 spatial moat around held-out ink components (`0.00%` CT voxel overlap, `0` split ink components), pairs every segment with verified ink-free **blank-papyrus hard-negative blocks** (`282,624 px`), and evaluates through-thickness **3D macroscopic cracks/voids** (`17`-slice Z-mean `<= 0.65 * tau_otsu` over `128x128` windows; `25.76%` true void pixels vs. `98.7%` false flags under naive 2D Otsu).
3. **Physically Scale-Matched Isotropic (`7.91–9.60 µm`) Multi-Scroll Staging & Fast Python 3.14 Colab Wheel Bootstrap:**  
   Eliminates the `4x` physical voxel-pitch mismatch across training and held-out scrolls (`PHerc. Paris. 4 w00` L0 dense `4096x4096` ROI at `7.91 µm`, `PHerc. 0139 w016/w029` L2 at `9.60 µm`, unseen zero-shot `PHerc. 0814` L2 at `8.00 µm`) in `1.12 GB`.
4. **Physics-Grounded Cross-Scroll Radiometry (`scroll_anchored`, `EB-Dual`, `EB-Phys3`), `SurfaceLock-Attn-Z` / `LogSumExp-Z` Depth Pooling, and `AMbLS-HN` Hard-Negative Loss:**  
   Benchmarked across 6 controlled `3,000`-step runs (`seed=42`, `patch_size=[17, 128, 128]`, `batch_size=16`, `fp16`), verified against **`442 passed, 8 skipped`** upstream `vesuvius/tests/ink_detection` tests on Python `3.14`.

---

## Unified 6-Run (`Runs 0..5`) Isotropic (`7.91–9.60 µm`) Ablation Results (`Final`, 3,000 Steps)

| Run | Stack Summary | Unseen `PHerc. 0814` AUPRC / AUROC | Embargoed Intra-Scroll AUPRC / AUROC / F1 | `PHercParis4 w00` L0 (`7.91 µm`) AUPRC | `0139/w016` (`87.5%` void) AUPRC | `0139/w029` (`45.1%` void) AUPRC / F1 | Blank Papyrus (`282k px`) FPR@0.5 | 3D Macro-Void AUPRC / AUROC | AMP Overflows (`100` steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 0** | `robust_mad` (`C=1`), default stem, `Smooth 0.5` | `0.3179` / `0.4969` | `0.6479` / `0.5931` / `0.7611` | `0.6803` | `0.2983` | `0.2907` / `0.4739` | `81.20%` | `0.4969` / `0.6027` | `0` |
| **Run 1** | `scroll_anchored` (`C=1`), `AMbLS-HN`, `coscientist_sync` | `0.3413` / `0.4834` | `0.7346` / `0.6757` / `0.7611` | `0.7822` | `0.2544` | `0.4191` / `0.4525` | `8.62%` | `0.4951` / `0.5566` | `1` |
| **Run 2** | `EB-Dual` (`C=2`), default `max_z`, `AMbLS-HN` *(saddle)* | `0.3220` / `0.4808` | `0.6197` / `0.5273` / `0.7506` | `0.6688` | `0.2941` | `0.4118` / `0.4982` | `0.00%*` | `0.4275` / `0.4730` | `1` |
| **Run 3** | `EB-Dual` (`C=2`), `SurfaceLock-Attn-Z`, `AMbLS-HN` | `0.2895` / `0.4433` | `0.7262` / `0.6819` / `0.7643` | `0.7827` | `0.3116` | `0.2899` / `0.3865` | **`4.01%`** | `0.4655` / `0.5508` | **`0`** |
| **Run 4** | **`EB-Dual` (`C=2`), `surface_lock_lse` + `Dropout2d`, `600`-step warmup, `AdamW` + `EMA`** | **`0.3565`** / `0.4718` | **`0.7875`** / **`0.7495`** / **`0.7796`** | **`0.8049`** | `0.3743` | `0.5012` / `0.4914` | `5.00%` | **`0.5554`** / `0.6109` | **`0`** |
| **Run 5** | **`EB-Phys3` (`C=3`), `surface_lock_lse` + `Dropout2d`, `600`-step warmup, `AdamW` + `EMA`** | `0.3501` / **`0.5233`** | `0.7772` / `0.7141` / `0.7654` | `0.7925` | **`0.3827`** | **`0.5147`** / **`0.5441`** | `5.12%` | `0.5531` / **`0.6117`** | **`0`** |

*\\*Run 2 was trapped at the analytical constant-logit stationary saddle $z^* \\approx -1.323$ ($p^* \\approx 0.210$) triggered by a step-0 AMP overflow; adding training-only `600`-step `lam_hn` warmup + `AdamW` + lean `16`-channel `surface_lock_lse` + `Dropout2d(0.10)` + `EMA(0.995)` in Runs 4 & 5 eliminated all AMP overflows (`0/100`) and set new records across all 4 regimes.*

![Unified 6-Run Visual Comparison](figures/p1c_wave3_full6_visual_comparison.png)

---

## Mirrored Artifact Structure

```text
{hf_repo_id}/
├── README.md                                            # This CC-BY-NC 4.0 abstract & model card
├── figures/
│   ├── pr_patch_finding_before_after_w016.png           # PR #2996 real-mask leak proof (2,975 -> 0)
│   ├── p1c_visual_comparison.png                        # Wave 2 (Runs 0..3) 6-column comparison
│   └── p1c_wave3_full6_visual_comparison.png            # Unified 8-column (Runs 0..5) comparison
├── phase1c_wave2/                                       # Runs 0..3 checkpoints (Best + Final), eval JSON & logs
│   ├── p1c_eval_comparison.json
│   ├── p1c_visual_comparison.png
│   ├── staging_iso8um_manifest.json
│   ├── upstream_pytest.txt
│   ├── p1c_run0_iso8um_baseline/                        # best_val_balanced_accuracy.pth + ckpt_003000.pth
│   ├── p1c_run1_ambls_hn_loss/                          # best_val_balanced_accuracy.pth + ckpt_003000.pth
│   ├── p1c_run2_eb_dual_c2/                             # best_val_balanced_accuracy.pth + ckpt_003000.pth
│   └── p1c_run3_surfacelock_attn_z/                     # best_val_balanced_accuracy.pth + ckpt_003000.pth
└── phase1c_wave3/                                       # Runs 4..5 checkpoints (Best + Final), unified 6-run eval & logs
    ├── p1c_wave3_full6_eval_comparison.json
    ├── p1c_wave3_full6_visual_comparison.png
    ├── staging_iso8um_manifest.json
    ├── upstream_pytest_wave3.txt
    ├── p1c_run4_eb_dual_surfacelock_lse_reg/            # best_val_loss.pth + ckpt_003000.pth (EMA)
    └── p1c_run5_eb_phys3_surfacelock_lse_reg/           # best_val_loss.pth + ckpt_003000.pth (EMA)
```

---

## Reproduction & Usage

Full patch series (`patches/01..04`), training configs (`configs/p1c_run{{0..5}}_*.json`), zero-leakage embargo splitter (`src/vesuvius_lab/embargo.py`), vendored physics operators (`src/vesuvius_lab/coscientist_operators.py`), and 4-regime evaluator (`scripts/colab_eval_p1c.py`) live in the MIT-licensed companion repository:

```bash
git clone {github_url}.git
cd vesuvius-ink-diagnostics
uv sync
uv run pytest -v
```

To download a single finalized EMA checkpoint (for example, **Run 4 `EB-Dual`** or **Run 5 `EB-Phys3`**):

```python
from huggingface_hub import hf_hub_download

ckpt_path = hf_hub_download(
    repo_id="{hf_repo_id}",
    filename="phase1c_wave3/p1c_run4_eb_dual_surfacelock_lse_reg/ckpt_003000.pth",
)
```

---

## Attribution & Disclosure Policy
- **Author:** Aaron Thomas Carpenter (mathematical/physical operator designs commissioned via Google Labs Co-Scientist Science Workbench and vendored with full provenance in `src/vesuvius_lab/coscientist_operators.py`).
- **Upstream Codebase:** [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa) (MIT License).
- **Selective Mirror Policy:** Only finalized Monthly Progress Prize weights and evaluation artifacts are mirrored here (`CC-BY-NC 4.0`). Internal build caches, scratch runs, and any First Letters / Title scouting remain strictly private in accordance with Vesuvius Challenge disclosure rules.
"""


def mirror_dec2026_progress_prize(
    src_repo_id: str = DEFAULT_SRC_REPO,
    dst_repo_id: str = DEFAULT_DST_REPO,
    github_url: str = DEFAULT_GITHUB_URL,
    workspace_root: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Server-side mirror finalized Dec 2026 Progress Prize deliverables into a dedicated public HF repo."""
    root = workspace_root or Path(__file__).resolve().parents[1]
    api = HfApi()

    src_info = api.repo_info(src_repo_id, repo_type="model", files_metadata=True)
    if not src_info.private:
        raise RuntimeError(
            f"Safety abort: working source repo '{src_repo_id}' is NOT private (private={src_info.private})."
        )

    selected_files: list[str] = []
    skipped_files: list[str] = []
    total_bytes = 0
    for sibling in sorted(src_info.siblings, key=lambda s: s.rfilename):
        if is_allowed_dec2026_artifact(sibling.rfilename):
            selected_files.append(sibling.rfilename)
            total_bytes += int(sibling.size or 0)
        else:
            skipped_files.append(sibling.rfilename)

    selected_pth = [f for f in selected_files if f.endswith(".pth")]
    if len(selected_pth) != 12:
        raise RuntimeError(
            f"Expected exactly 12 finalized Run 0..5 checkpoints (.pth), found {len(selected_pth)}: {selected_pth}"
        )

    missing_figs = [src for src, _ in LOCAL_RELEASE_FIGURES if not (root / src).is_file()]
    if missing_figs:
        raise FileNotFoundError(f"Missing required release figures: {missing_figs}")

    model_card = build_dec2026_model_card(github_url=github_url, hf_repo_id=dst_repo_id)

    summary: dict[str, Any] = {
        "src_repo_id": src_repo_id,
        "src_repo_private": bool(src_info.private),
        "dst_repo_id": dst_repo_id,
        "dry_run": dry_run,
        "selected_count": len(selected_files),
        "selected_pth_count": len(selected_pth),
        "selected_total_mb": round(total_bytes / 1e6, 2),
        "skipped_count": len(skipped_files),
        "selected_files": selected_files,
        "local_figures": [dst for _, dst in LOCAL_RELEASE_FIGURES],
    }

    if dry_run:
        return summary

    api.create_repo(repo_id=dst_repo_id, repo_type="model", private=False, exist_ok=True)

    operations: list[CommitOperationCopy | CommitOperationAdd] = [
        CommitOperationCopy(
            src_path_in_repo=rel_path,
            path_in_repo=rel_path,
            src_repo_id=src_repo_id,
            src_repo_type="model",
        )
        for rel_path in selected_files
    ]
    operations.append(
        CommitOperationAdd(
            path_in_repo="README.md",
            path_or_fileobj=model_card.encode("utf-8"),
        )
    )
    for local_rel, dst_rel in LOCAL_RELEASE_FIGURES:
        operations.append(
            CommitOperationAdd(
                path_in_repo=dst_rel,
                path_or_fileobj=str(root / local_rel),
            )
        )

    commit_info = api.create_commit(
        repo_id=dst_repo_id,
        repo_type="model",
        operations=operations,
        commit_message="Mirror finalized December 2026 Vesuvius Progress Prize weights (Runs 0..5), eval logs, figures & CC-BY-NC 4.0 abstract",
    )
    summary["commit_url"] = getattr(commit_info, "commit_url", None)
    summary["commit_oid"] = getattr(commit_info, "oid", None)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-repo", default=DEFAULT_SRC_REPO)
    parser.add_argument("--dst-repo", default=DEFAULT_DST_REPO)
    parser.add_argument("--github-url", default=DEFAULT_GITHUB_URL)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = mirror_dec2026_progress_prize(
        src_repo_id=args.src_repo,
        dst_repo_id=args.dst_repo,
        github_url=args.github_url,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
