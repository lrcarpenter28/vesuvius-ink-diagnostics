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
JAN2027_DST_REPO = "bedraggler/vesuvius-jan2027-progress-prize"
DEFAULT_GITHUB_URL = "https://github.com/lrcarpenter28/vesuvius-ink-diagnostics"
UPSTREAM_PR_URL = "https://github.com/ScrollPrize/villa/pull/2996"

BLOCKED_PREFIXES: tuple[str, ...] = (
    "wheels/",
    "phase2_cache/",
    "phase1b_ablation/",
    "first_letters/",
    "title/",
    "phase3_private_scout/",
)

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

JAN2027_ALLOWLIST_PATTERNS: tuple[str, ...] = (
    # Phase 2 Wave 1 (Stage 2A + Stage 2B: P2-0, P2-1, P2-2 — 25 files, 9 checkpoints)
    "phase2_wave1/stage2a_zero_retrain_eval.json",
    "phase2_wave1/staging_phase2_manifest.json",
    "phase2_wave1/upstream_pytest_p2_wave1.txt",
    "phase2_wave1/p2_wave1_eval_summary.json",
    "phase2_wave1/p2_wave1_0841_1447_visuals.png",
    "phase2_wave1/p2_wave1_p1c_continuity.json",
    "phase2_wave1/p2_wave1_p1c_continuity.png",
    "phase2_wave1/p2_run[0-2]_*/best_ema_val_loss.pth",
    "phase2_wave1/p2_run[0-2]_*/swa_recal.pth",
    "phase2_wave1/p2_run[0-2]_*/ckpt_003000.pth",
    "phase2_wave1/p2_run[0-2]_*/best_checkpoint.json",
    "phase2_wave1/p2_run[0-2]_*/gradient_health.json",
    "phase2_wave1/p2_run[0-2]_*/validation_metrics.jsonl",
    # Phase 2 Wave 2 (Stage 2C: P2-3 SteerableSO2 EB-Phys3 + P2-4 EB-Dual — 18 files, 6 checkpoints)
    "phase2_wave2/stage2c_step1000_diagnostic.json",
    "phase2_wave2/upstream_pytest_p2_wave2.txt",
    "phase2_wave2/p2_wave2_eval_summary.json",
    "phase2_wave2/p2_wave2_0841_1447_visuals.png",
    "phase2_wave2/p2_wave2_p1c_continuity.json",
    "phase2_wave2/p2_wave2_p1c_continuity.png",
    "phase2_wave2/p2_run[3-4]_*/best_ema_val_loss.pth",
    "phase2_wave2/p2_run[3-4]_*/swa_peak.pth",
    "phase2_wave2/p2_run[3-4]_*/ckpt_002400.pth",
    "phase2_wave2/p2_run[3-4]_*/best_checkpoint.json",
    "phase2_wave2/p2_run[3-4]_*/gradient_health.json",
    "phase2_wave2/p2_run[3-4]_*/validation_metrics.jsonl",
)

JAN2027_LOCAL_RELEASE_FIGURES: tuple[tuple[str, str], ...] = (
    (
        "reports/jan2027_progress_prize_release/figures/phase2_operator_diagnostics.png",
        "figures/phase2_operator_diagnostics.png",
    ),
    (
        "reports/jan2027_progress_prize_release/figures/p2_wave1_0841_1447_visuals.png",
        "figures/p2_wave1_0841_1447_visuals.png",
    ),
    (
        "reports/jan2027_progress_prize_release/figures/p2_wave2_0841_1447_visuals.png",
        "figures/p2_wave2_0841_1447_visuals.png",
    ),
    (
        "reports/jan2027_progress_prize_release/figures/p2_wave2_p1c_continuity.png",
        "figures/p2_wave2_p1c_continuity.png",
    ),
)


def is_allowed_dec2026_artifact(rel_path: str) -> bool:
    """Return True iff `rel_path` matches the finalized Dec 2026 Progress Prize allowlist."""
    norm = rel_path.replace("\\", "/").lstrip("/")
    if not norm or norm.startswith(BLOCKED_PREFIXES):
        return False
    return any(fnmatch.fnmatchcase(norm, pat) for pat in DEC2026_ALLOWLIST_PATTERNS)


def is_allowed_jan2027_artifact(rel_path: str) -> bool:
    """Return True iff `rel_path` matches the finalized Jan 2027 Phase 2 Progress Prize allowlist."""
    norm = rel_path.replace("\\", "/").lstrip("/")
    if not norm or norm.startswith(BLOCKED_PREFIXES):
        return False
    return any(fnmatch.fnmatchcase(norm, pat) for pat in JAN2027_ALLOWLIST_PATTERNS)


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


def build_jan2027_model_card(
    github_url: str = DEFAULT_GITHUB_URL,
    hf_repo_id: str = JAN2027_DST_REPO,
) -> str:
    """Build the CC-BY-NC 4.0 Hugging Face model card and January 2027 Phase 2 Progress Prize abstract."""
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
  - steerable-cnn
---

# Vesuvius Challenge — January 2027 Monthly Progress Prize Weights & 5-Suite Evaluation Artifacts (Phase 2)

**Author / Team Lead:** Aaron Thomas Carpenter  
**Code Repository (MIT License):** [{github_url}]({github_url})  
**Upstream Companion Bugfix PR:** [`ScrollPrize/villa#2996`]({UPSTREAM_PR_URL})  
**Upstream Base Commit:** `ScrollPrize/villa@f182f60bde294c50583515b7a1e97e44386af848`  
**Artifact License:** `CC-BY-NC 4.0` (derived model weights, evaluation JSONs, and diagnostic figures)

---

## Abstract

This repository mirrors **only** the finalized, submitted **January 31, 2027 Monthly Progress Prize** Phase 2 checkpoints (`P2-0..P2-4`, 15 `.pth` weights across Wave 1 & Wave 2), 5-suite evaluation JSONs, Step-1,000 vs. SWA diagnostic logs, Python 3.14 upstream pytest verifications (`445 passed, 8 skipped`), and comparison figures for our Phase 2 cross-scroll & 3D-crop ink-detection toolkit built around [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa).

Key verified contributions:

1. **Zero-Retrain $Q_4^{{\\text{{FFT}}}}$ Fiber-Axis Alignment (`FiberAxisCanonicalizer`) & Native `ConfiguredModel.patch_size` Fix:**  
   Bandpass 4-fold Fourier weave alignment boosts pretrained `reader-v3` across all 3 held-out `PHerc. 0841` units with zero retraining (`mean ROC-AUC 0.8320 -> 0.8395 [+0.0075]`, **`mean clDice_cv 0.5334 -> 0.6225 [+8.91 pp]`**, `0841_agA +14.53 pp clDice`) and `0.0000` regression on aligned `PHerc. 1447`. Fixing scalar `int` `ConfiguredModel.patch_size` resolution restores `reader-v3`'s native `384x384` evaluation context (`0841` `0.8524`, `1447` `0.8161`, Track-A `256^3` `0.7700 / 0.8204`) and corrects `@OBCD` spread orientation on `1447_w058`.
2. **Native-9 µm Multi-Scroll Corpus Expansion (`P2-0`, 9 Segments `Z >= 21`, `7,389` Patches) & Cosine-Tail SWA Proof:**  
   Lifted trained `0841` mean AUC **`+0.1390` (`0.5230 -> 0.6620`, `0841_agA = 0.7407`)** and `1447` mean AUC **`+0.0730` (`0.5305 -> 0.6035`)** over Wave 3 while eliminating papyrus-fiber false-positive haze, and proved cosine-tail checkpoints beat early Step-1,000 `val_loss` minima by `+0.037..+0.073` cross-scroll AUC.
3. **$C_8$ `SteerableSO2Stem3D` (`InstanceNorm`, Polar-Origin Fix `6.5e-6` Error) + `EB-Phys3`/`EB-Dual` + `AMbLSClDiceLoss` (`P2-3`, `P2-4`):**  
   Eliminated cross-scroll BN validation drift (`ema_val_loss 1.0155 -> 0.9172`), achieved a **statistically significant `PHerc. 1447` win** (`p2_run3_final2400`: **`1447_w058 = 0.6334` [`+0.0329` vs `P2-0`, paired 512-px 95% CI `[+0.0063, +0.0553]`]**, `1447` mean **`0.6297`**, Track-A `PHerc1447` **`3D-AUC = 0.6287` [`+0.0436`]**), lifted complementary ensemble `p2_ens_34_final2400` to **`0841_w00 = 0.6424` (`clDice 0.3650`, `+8.61 pp`)**, vaulted unseen `PHerc. 0814` to **`0.6859` AUROC (`+11.49 pp`) / `0.5147` AUPRC (`+11.16 pp`)**, raised 3D Macro-Void AUROC to **`0.6394` (`+6.42 pp`)**, and cut Blank-Papyrus `FPR@0.5` **`-99.8%` (`0.02222 -> 0.000046`)**.
4. **Decoupled `band_hessian` 3D Anti-Bleed Backprojection & 13-Scroll 3D Ink Compliance Auditor:**  
   Side-by-side on identical `atlas-mini-h-allowed` 2D probabilities, `band_hessian` cuts `elai_air_spill` **43%–53%** (`0.3309 -> 0.1886`, half of `reader-v3`'s `0.3764`) and `hessian_air_spill` **-66%** (`H_sheet 0.754 -> 0.903`) while retaining **97.5%** of `3D-AUC`. `prize_3d_compliance.py` enforces S3-verified `floor(2*Z/3)` top-1/3 Z holdouts across all 13 Grand Prize 8–9 µm scrolls, `<= 2.5 mm` crop extents, and `#2946`/`jeff-sub8` contamination guards.

---

## Phase 2 (Stage 2A / 2B / 2C) Headline 5-Suite Results

| Model / Variant | `0841_w00` AUC / `clDice` | `0841` Mean AUC | `1447_w058` AUC (95% CI vs `P2-0`) | `1447` Mean AUC | Track-A `PHerc1447` 3D-AUC / `air_spill` / `H_sheet` | Unseen `PHerc. 0814` AUROC / AUPRC | Blank Papyrus `FPR@0.5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reader_v3` (`384^2` ref) | `0.8899` / `0.7192` | `0.8524` | `0.8585` (`[+0.2132, +0.3047]`) | `0.8161` | `0.7700` / `0.3764` / `0.7523` | n/a | n/a |
| `p2_run0_control` (`swa_recal`) | `0.6281` / `0.2789` | **`0.6620`** | `0.6005` (ref) | `0.6035` | `0.5851` / `0.4933` / `0.7560` | `0.5710` / `0.4031` | `2.22%` |
| `p2_run3_so2_phys3` (`swa_peak`, std / `band_hessian`) | `0.6282` / `0.3297` | `0.6397` | `0.6208` (`[-0.0014, +0.0392]`) | `0.6154` | `0.6174` / `0.3309` / `0.7537` (`0.6007` / **`0.1886`** / **`0.9029`**) | `0.6693` / `0.5134` | `0.139%` |
| **`p2_run3_final2400`** (`ckpt_002400`) | `0.6369` / `0.3332` | `0.6452` | **`0.6334`** (**`[+0.0063, +0.0553]`**) | **`0.6297`** | **`0.6287`** / `0.3658` / `0.7554` | n/a | n/a |
| **`p2_run4_so2_ebdual`** (`best_ema` / `swa_peak` / `final2400`) | `0.6254` / `0.3272` | `0.6428` | `0.6017` (`[-0.0151, +0.0209]`) | `0.6023` | `0.5648` / `0.3657` / `0.7540` | **`0.6859`** / **`0.5147`** | **`0.0046%`** |
| **`p2_ens_34_final2400`** (`P2-3 + P2-4`) | **`0.6424`** / **`0.3650`** | `0.6535` | `0.6268` (**`[+0.0063, +0.0475]`**) | `0.6275` | `0.6028` / `0.3656` / `0.7547` (`0.5871` / `0.1995` / `0.9024`) | n/a | n/a |

![Phase 2 Wave 2 Unseen 0814 Continuity](figures/p2_wave2_p1c_continuity.png)

---

## Mirrored Artifact Structure

```text
{hf_repo_id}/
├── README.md                                        # This CC-BY-NC 4.0 abstract & model card
├── figures/
│   ├── phase2_operator_diagnostics.png              # 4-panel mathematical operator verification
│   ├── p2_wave1_0841_1447_visuals.png               # Wave 1 papyrus-haze elimination crops
│   ├── p2_wave2_0841_1447_visuals.png               # Stage 2C 0841/1447 comparison crops
│   └── p2_wave2_p1c_continuity.png                  # Stage 2C 4-scroll continuity panel (+11 pp 0814)
├── phase2_wave1/                                    # Stage 2A + Stage 2B (P2-0..P2-2: 9 ckpts, JSONs, logs)
└── phase2_wave2/                                    # Stage 2C (P2-3, P2-4: 6 ckpts, Step-1k diag, 5-suite JSONs)
```

---

## Reproduction & Usage

Full patch series (`patches/01..07`), configs (`configs/p2_run{{0..4}}_*.json`), steerable/anti-bleed operators (`src/vesuvius_lab/phase2_operators.py`, `crop3d_adapter.py`), 13-scroll compliance auditor (`src/vesuvius_lab/prize_3d_compliance.py`), and 5-suite evaluator (`scripts/colab_eval_phase2.py`) live in the MIT-licensed companion repository:

```bash
git clone {github_url}.git
cd vesuvius-ink-diagnostics
uv sync
uv run pytest -v
```

To download the top-performing cosine-tail checkpoint (`p2_run3_so2_phys3/ckpt_002400.pth`):

```python
from huggingface_hub import hf_hub_download

ckpt_path = hf_hub_download(
    repo_id="{hf_repo_id}",
    filename="phase2_wave2/p2_run3_so2_phys3/ckpt_002400.pth",
)
```

---

## Attribution & Disclosure Policy
- **Author:** Aaron Thomas Carpenter (mathematical/physical operator hypotheses commissioned via Google Labs Co-Scientist Science Workbench and vendored/fixed with full provenance in `src/vesuvius_lab/phase2_operators.py`).
- **Upstream Codebase:** [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa) (MIT License).
- **Selective Mirror Policy:** Only finalized Monthly Progress Prize weights and evaluation artifacts are mirrored here (`CC-BY-NC 4.0`). Internal wheel caches, dataset tarballs (`phase2_cache/`), scratch runs, and any First Letters / Title scouting remain strictly private.
"""


def _mirror_release(
    *,
    release: str,
    src_repo_id: str,
    dst_repo_id: str,
    github_url: str,
    allow_fn,
    expected_pth_count: int,
    local_figures: tuple[tuple[str, str], ...],
    model_card: str,
    commit_message: str,
    workspace_root: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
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
        if allow_fn(sibling.rfilename):
            selected_files.append(sibling.rfilename)
            total_bytes += int(sibling.size or 0)
        else:
            skipped_files.append(sibling.rfilename)

    selected_pth = [f for f in selected_files if f.endswith(".pth")]
    if len(selected_pth) != expected_pth_count:
        raise RuntimeError(
            f"Expected exactly {expected_pth_count} finalized {release} checkpoints (.pth), "
            f"found {len(selected_pth)}: {selected_pth}"
        )

    missing_figs = [src for src, _ in local_figures if not (root / src).is_file()]
    if missing_figs:
        raise FileNotFoundError(f"Missing required release figures: {missing_figs}")

    summary: dict[str, Any] = {
        "release": release,
        "src_repo_id": src_repo_id,
        "src_repo_private": bool(src_info.private),
        "dst_repo_id": dst_repo_id,
        "dry_run": dry_run,
        "selected_count": len(selected_files),
        "selected_pth_count": len(selected_pth),
        "selected_total_mb": round(total_bytes / 1e6, 2),
        "skipped_count": len(skipped_files),
        "selected_files": selected_files,
        "local_figures": [dst for _, dst in local_figures],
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
    for local_rel, dst_rel in local_figures:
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
        commit_message=commit_message,
    )
    summary["commit_url"] = getattr(commit_info, "commit_url", None)
    summary["commit_oid"] = getattr(commit_info, "oid", None)
    return summary


def mirror_dec2026_progress_prize(
    src_repo_id: str = DEFAULT_SRC_REPO,
    dst_repo_id: str = DEFAULT_DST_REPO,
    github_url: str = DEFAULT_GITHUB_URL,
    workspace_root: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Server-side mirror finalized Dec 2026 Progress Prize deliverables into a dedicated public HF repo."""
    return _mirror_release(
        release="dec2026",
        src_repo_id=src_repo_id,
        dst_repo_id=dst_repo_id,
        github_url=github_url,
        allow_fn=is_allowed_dec2026_artifact,
        expected_pth_count=12,
        local_figures=LOCAL_RELEASE_FIGURES,
        model_card=build_dec2026_model_card(github_url=github_url, hf_repo_id=dst_repo_id),
        commit_message=(
            "Mirror finalized December 2026 Vesuvius Progress Prize weights (Runs 0..5), "
            "eval logs, figures & CC-BY-NC 4.0 abstract"
        ),
        workspace_root=workspace_root,
        dry_run=dry_run,
    )


def mirror_jan2027_progress_prize(
    src_repo_id: str = DEFAULT_SRC_REPO,
    dst_repo_id: str = JAN2027_DST_REPO,
    github_url: str = DEFAULT_GITHUB_URL,
    workspace_root: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Server-side mirror finalized Jan 2027 Phase 2 Progress Prize deliverables into a dedicated public HF repo."""
    return _mirror_release(
        release="jan2027",
        src_repo_id=src_repo_id,
        dst_repo_id=dst_repo_id,
        github_url=github_url,
        allow_fn=is_allowed_jan2027_artifact,
        expected_pth_count=15,
        local_figures=JAN2027_LOCAL_RELEASE_FIGURES,
        model_card=build_jan2027_model_card(github_url=github_url, hf_repo_id=dst_repo_id),
        commit_message=(
            "Mirror finalized January 2027 Vesuvius Progress Prize Phase 2 weights (P2-0..P2-4), "
            "5-suite eval logs, figures & CC-BY-NC 4.0 abstract"
        ),
        workspace_root=workspace_root,
        dry_run=dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", choices=("dec2026", "jan2027"), default="dec2026")
    parser.add_argument("--src-repo", default=DEFAULT_SRC_REPO)
    parser.add_argument("--dst-repo", default=None)
    parser.add_argument("--github-url", default=DEFAULT_GITHUB_URL)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.release == "jan2027":
        dst = args.dst_repo or JAN2027_DST_REPO
        result = mirror_jan2027_progress_prize(
            src_repo_id=args.src_repo,
            dst_repo_id=dst,
            github_url=args.github_url,
            dry_run=args.dry_run,
        )
    else:
        dst = args.dst_repo or DEFAULT_DST_REPO
        result = mirror_dec2026_progress_prize(
            src_repo_id=args.src_repo,
            dst_repo_id=dst,
            github_url=args.github_url,
            dry_run=args.dry_run,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
