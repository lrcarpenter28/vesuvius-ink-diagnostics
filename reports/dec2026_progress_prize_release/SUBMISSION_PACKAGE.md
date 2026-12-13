# December 31, 2026 Monthly Progress Prize — Release & Submission Package

**Target Track:** Vesuvius Challenge Monthly Progress Prize (December 31, 2026 cutoff; early public open-source release ~Dec 20–23, 2026)
**Author / Team Lead:** Aaron Thomas Carpenter
**Code License:** MIT (`LICENSE`) | **Weights & Derived Artifacts License:** CC-BY-NC 4.0
**Public GitHub Repo (MIT):** https://github.com/lrcarpenter28/vesuvius-ink-diagnostics
**Public HF Weights & Abstract Mirror (CC-BY-NC 4.0):** https://huggingface.co/bedraggler/vesuvius-dec2026-progress-prize
**Live Upstream PR:** https://github.com/ScrollPrize/villa/pull/2996 (`OPEN`, `MERGEABLE`, CI green, recommended for merge by `villa-review`)
**Upstream Base Commit:** `ScrollPrize/villa@f182f60bde294c50583515b7a1e97e44386af848`

---

## 1. Executive Impact Summary

This open-source contribution delivers four tightly coupled engineering and scientific upgrades for the Vesuvius Challenge ink-detection pipeline:

1. **Upstream Bugfix PR (`ScrollPrize/villa#2996`) — Eliminated 100% Pure-Validation Patch Leakage:**
   - Root-caused bitwise negation (`~`) applied to non-boolean `uint8`/`float32` `validation_mask` arrays in `patch_finding_default.py` and `patch_finding_subtiling.py`, which silently inverted `uint8(1) -> 254` (nonzero!) and caused **`2,975 / 2,975 (100.0%)`** pure-validation windows on `PHerc. 0139 / w016_2025010815` to leak into training lists while raising `TypeError` on `float32` masks.
   - Verified **`100.0% -> 0.0%`** leak elimination on real scroll masks (`figures/pr_patch_finding_before_after_w016.png`) and **`441+` passing upstream tests**.
2. **$O(N)$ Connected-Component Spatial Embargo Splitter & 3D Macroscopic Void Evaluator:**
   - Enforces a `>= 256 px` spatial embargo dead-zone around held-out blocks with `0` split ink components and **`0.00%` CT voxel overlap** across overlapping patches, paired with verified ink-free **hard-negative blank-papyrus blocks** (`282,624 px`) and a 17-slice Z-mean 3D macroscopic crack/void detector (`25.76%` true void pixels vs. `98.7%` false void rate from single-slice 2D Otsu checks).
3. **Physically Scale-Matched Isotropic (`7.91–9.60 µm`) Multi-Scroll Harvester & 2-Minute Colab Python 3.14 Wheel Bootstrap:**
   - Aligns `PHerc. Paris. 4 / w00` (`7.91 µm` Level-0 dense ROI), `PHerc. 0139` (`9.60 µm` Level-2), and unseen `PHerc. 0814` (`8.00 µm` Level-2) in `1.12 GB` with zero HF `429`s, and cuts Python 3.14 Colab C++/CUDA bootstrap from ~3.5 hours to ~2 minutes via pre-compiled wheel caching (`tools/colab_api.py`, `scripts/colab_bootstrap_villa.sh`).
4. **Cross-Scroll Radiometry, `SurfaceLock-Attn-Z`/`LogSumExp-Z`, and `AMbLS-HN` Calibrated Hard-Negative Loss (6-Run Isotropic Ablation):**
   - Replaced symmetric `0.5` label smoothing (which caused `81.19%` blank-papyrus FPR@0.5 under isotropic sampling) with `AMbLS-HN` + `scroll_anchored`, jumping Embargoed Intra-Scroll AUPRC **`+19.2%` relative (`0.6270 -> 0.7471`)**, jumping unseen `PHerc. 0814` AUPRC **`+10.8%` relative (`0.3152 -> 0.3491`)**, and cutting blank-papyrus FPR@0.5 by **`-89.4%` relative (`81.19% -> 8.62%`)** while eliminating late-training FPR doubling.
   - Analytically diagnosed Run 2's constant-logit saddle ($z^* \approx -1.323, p^* \approx 0.2103$), showed `SurfaceLock-Attn-Z` (Run 3) broke out cleanly (`4.01%` blank-papyrus FPR, `-95.1%` vs Run 0), and proved in Wave 3 (`2.38 CU` on Colab `L4`) that pairing `600`-step training-only `lam_hn` warmup + lean `16`-channel `surface_lock_lse` + `Dropout2d(0.10)` + `AdamW` + `EMA` sets **new all-time records across all 4 regimes with `0/100` AMP overflows**: **Run 4 (`EB-Dual` `C=2`)** hit **#1 Unseen `PHerc. 0814` AUPRC (`0.3565`, `+12.1%` rel vs Run 0 Final)**, **#1 Embargoed Intra-Scroll AUPRC (`0.7875`, `+21.5%` rel vs Run 0 Final; `w00` L0 `0.8049` / F1 `0.8028`)**, **#1 3D Macro-Void AUPRC (`0.5554`, `+11.8%` rel)**, and **`5.00%` blank-papyrus FPR@0.5 (`-93.8%` rel)**; **Run 5 (`EB-Phys3` `C=3`, adding Paganin $-\partial^2/\partial z^2$ curvature)** hit **#1 Unseen `0814` AUROC (`0.5233`, AUPRC `0.3501`)**, **#1 3D Macro-Void AUROC (`0.6117`, AUPRC `0.5531`)**, and dominated the heavily fractured `PHerc. 0139` segments (**`0139/w016` AUPRC `0.3827`**, **`0139/w029` AUPRC `0.5147` / F1 `0.5441` / AUROC `0.7216`**) at `5.12%` blank-papyrus FPR@0.5 (`reports/phase1c_wave3/SUMMARY.md`).

### Embedded Visual Evidence (`figures/`)
- `figures/pr_patch_finding_before_after_w016.png` — Real `PHerc. 0139 / w016` before/after leak proof (`2,975 / 2,975 -> 0 / 2,975`).
- `figures/p1c_visual_comparison.png` — 6-column Wave-2 (`Runs 0..3`) isotropic comparison with `2 mm` scale bars.
- `figures/p1c_wave3_full6_visual_comparison.png` — Unified 8-column (`Runs 0..5`) isotropic comparison across `814`, `0139/w016`, `0139/w029`, and `phercparis4/w00` L0 with scale bars.

---

## 2. Vesuvius Discord Announcement Draft (`#ink-detection` / `#show-and-tell`)

> **Leakage-Free Ink Validation, Upstream PR `#2996` Bugfix & Isotropic Multi-Scroll Radiometry/AMbLS-HN Toolkit (Open Source / MIT)**
>
> Hey everyone! Sharing an open-source diagnostic & training toolkit we built around `ScrollPrize/villa` while benchmarking cross-scroll ink transfer across `PHerc. Paris. 4`, `PHerc. 0139`, and unseen `PHerc. 0814`:
>
> 1. **Upstream Bugfix PR (`ScrollPrize/villa#2996`)**: Caught a bitwise `~` bug in both flat patch finders (`patch_finding_default.py` / `patch_finding_subtiling.py`) where `~uint8(1) == 254` leaked **100% (`2,975/2,975`)** of pure-validation windows on `0139/w016` into training (and threw `TypeError` on `float32` masks). Fixed down to `0/2,975` leaks — `villa-review` reproduced it and recommended merging!
> 2. **Zero-Leakage Embargo Splitter + 3D Macro-Void Eval**: An $O(N)$ connected-component splitter enforcing a `>= 256 px` spatial moat (`0.00%` CT voxel overlap, zero split letters) plus automatic blank-papyrus hard-negative blocks and a 17-slice Z-mean macroscopic crack/void metric (`25.76%` true cracks vs `98.7%` false flags from single-slice 2D Otsu).
> 3. **Isotropic `7.91–9.60 µm` Multi-Scroll Ablation (`Runs 0..5`)**: Fixed the `4×` physical scale mismatch (`w00` at L0 `7.91 µm` vs `0139`/`0814` at L2 `8.0–9.6 µm`) and benchmarked `scroll_anchored`, `EB-Dual`, `EB-Phys3`, `SurfaceLock-Attn-Z`/`LogSumExp-Z`, and `AMbLS-HN` loss against stock `robust_mad + 0.5` label smoothing:
>    - Eliminating symmetric `0.5` smoothing via `AMbLS-HN` + `scroll_anchored` lifted Embargoed Intra-Scroll AUPRC **`+19.2%` rel (`0.627 -> 0.747`)**, unseen `PHerc. 0814` AUPRC **`+10.8%` rel (`0.315 -> 0.349`)**, and crushed blank-papyrus FPR@0.5 by **`-89.4%` (`81.2% -> 8.6%`)** with zero late-training FPR doubling.
>    - Adding `600`-step `lam_hn` warmup + lean `16`-channel `surface_lock_lse` + `Dropout2d` + `AdamW`/EMA on `EB-Dual` (`Run 4`) and `EB-Phys3` (`Run 5`) pushed Embargoed Intra-Scroll AUPRC to **`0.788`** (`+21.5%` rel vs baseline; `w00` L0 `0.805`), lifted unseen `PHerc. 0814` to **`0.356` AUPRC** (`Run 4`) / **`0.523` AUROC** (`Run 5`), boosted 3D Macro-Void AUPRC to **`0.555`**, raised fractured `0139/w029` AUPRC **`+77%` (`0.291 -> 0.515`, F1 `0.544`)** on `EB-Phys3`, and held blank-papyrus FPR@0.5 at **`5.0%`** (`-93.8%` vs baseline) with `0` AMP overflows.
> 4. **Fast 2-Minute Colab Pro+ Python 3.14 Wheel Cache**: Drops `volume-cartographer`/`vc-reader`/`vc-object-store` Colab installs from ~3.5 hours to ~2 minutes with headless HF sync.
>
> Repo (MIT): https://github.com/lrcarpenter28/vesuvius-ink-diagnostics
> Upstream PR: https://github.com/ScrollPrize/villa/pull/2996
> Weights & eval logs (CC-BY-NC 4.0): https://huggingface.co/bedraggler/vesuvius-dec2026-progress-prize
>
> Feedback and edge cases very welcome!

---

## 3. Official December 2026 Monthly Progress Prize Form Answers (`https://scrollprize.org/prizes`)

- **Submission Title:** Leakage-Free Embargoed Ink Validation, Upstream `ScrollPrize/villa#2996` Patch-Discovery Fix, and Isotropic Multi-Scroll Radiometry / `AMbLS-HN` Ablation Toolkit
- **Contributor Name(s):** Aaron Thomas Carpenter
- **Public GitHub Repository URL (MIT License):** `https://github.com/lrcarpenter28/vesuvius-ink-diagnostics`
- **Upstream PR Link:** `https://github.com/ScrollPrize/villa/pull/2996`
- **Public Hugging Face Artifacts URL (CC-BY-NC 4.0):** `https://huggingface.co/bedraggler/vesuvius-dec2026-progress-prize` *(selective mirror of finalized Dec 2026 Progress Prize Runs 0..5 weights, eval JSONs, figures & abstract only; working repo `bedraggler/vesuvius-p1-ink-ablation` stays strictly private)*
- **Discord Thread Link:** `<DISCORD_POST_URL>` *(fill immediately after posting the draft above)*
- **Datasets Verified On (Public Open Data):** `PHerc. Paris. 4 / w00_20231016151002` (Level 0 `7.91 µm`), `PHerc. 0139 / w016_2025010815` & `w029_202601261946` (Level 2 `9.60 µm`), unseen `PHerc. 0814 / 814_46527_2um_try2` (Level 2 `8.00 µm`), plus 10 anonymous S3 OME-Zarr volumes profiled in Phase 1A (`s3://vesuvius-challenge-open-data/`).
- **Reproduction Summary:** `uv sync && uv run pytest -v` passes all local unit, embargo-leakage, S3 streaming, and CUDA smoke tests; `patches/01` + `03` + `04` pass `442+` upstream `vesuvius/tests/ink_detection` tests on Python 3.14; all 6 runs reproduce end-to-end via `tools/colab_api.py` + `scripts/colab_run_p1c_wave2.sh` / `colab_run_p1c_wave3.sh`.

---

## 4. Release Execution & Post-Publish Steps

1. **Public MIT GitHub repository (`lrcarpenter28/vesuvius-ink-diagnostics`):**
   ```powershell
   git add -A
   git commit -m "feat: December 2026 Vesuvius Progress Prize diagnostic, embargo, radiometry, and AMbLS-HN toolkit"
   gh repo create lrcarpenter28/vesuvius-ink-diagnostics --public --source=. --remote=origin --push
   ```
2. **Selective server-side CC-BY-NC 4.0 Hugging Face mirror (`bedraggler/vesuvius-dec2026-progress-prize`):**
   ```powershell
   uv run python scripts/mirror_progress_prize_hf.py --dry-run
   uv run python scripts/mirror_progress_prize_hf.py
   ```
   *(Standing rule: keeps `bedraggler/vesuvius-p1-ink-ablation` permanently `private=True` and mirrors only finalized, submitted Progress Prize deliverables + abstract model card.)*
3. **Post the Discord draft in `#ink-detection` / `#show-and-tell`** and submit the December 2026 Google Form at `https://scrollprize.org/prizes` before **December 31, 2026 (11:59 PM PT)**.
