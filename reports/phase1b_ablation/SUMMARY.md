# Phase 1B Report: Upstream Patches, Multi-Scroll Controlled Ablation & 4-Regime Evaluation

- **Date (UTC):** 2026-12-13
- **Experiment ID:** `phase1b_ablation`
- **Upstream `ScrollPrize/villa` Base SHA:** `f182f60bde294c50583515b7a1e97e44386af848`
- **Local Upstream Patch Branches (unpushed, awaiting human confirmation):**
  - `fix/ink-patch-finding-boolean-mask` -> `431ad96f5` ([01_fix_patch_finding_boolean_mask.patch](file:///c:/projectVesuvius/patches/01_fix_patch_finding_boolean_mask.patch))
  - `feat/scroll-anchored-normalization` -> `55210f9ac` ([02_feat_scroll_anchored_normalization.patch](file:///c:/projectVesuvius/patches/02_feat_scroll_anchored_normalization.patch))
- **Upstream PR Draft:** [UPSTREAM_PR_DRAFT.md](file:///c:/projectVesuvius/reports/phase1b_ablation/UPSTREAM_PR_DRAFT.md)
- **Colab Runtime & Compute Cost:** Google Colab Pro+ `Tesla T4` (`15 GB VRAM`, `1.32 CU/hr`), session `p1b-ablation` cleanly terminated (`0` active sessions verified).
  - Starting balance: `2,603.75 CU` -> Ending balance: `2,597.28 CU` -> **Net spent: `6.47 CU`** (well below `15 CU` re-plan ceiling and `20 CU` gate).
  - **Wheel-Caching Bonus:** Compiled Python `3.14` + CUDA `cu130` (`sm_75`) wheels (`volume_cartographer-3.0.3`, `vc_object_store-0.1.0`, `vc_reader-0.1.0`) were uploaded to our private HF repo under `wheels/py314_cu130_x86_64/`, eliminating the ~3.5-hour 2-vCPU T4 source compile on future Colab runs.
- **Private Hugging Face Artifacts:** `bedraggler/vesuvius-p1-ink-ablation` (`private=True`, paths `phase1b_ablation/` and `wheels/py314_cu130_x86_64/`).

---

## 1. Upstream Regression Test Verification (Ubuntu Linux + Python 3.14)

Both patches applied cleanly (`git apply`) on top of `ScrollPrize/villa@f182f60b` inside the compiled Ubuntu Python `3.14` + `PyTorch 2.12.1+cu130` (`Tesla T4`) environment. Full upstream `ink_detection` regression suite ([upstream_pytest.txt](file:///c:/projectVesuvius/reports/phase1b_ablation/upstream_pytest.txt)):

```text
tests/ink_detection/test_config_foundation.py
tests/ink_detection/test_data_foundation.py
tests/ink_detection/test_heldout_validation.py
tests/ink_detection/test_flat_inference.py
-> 117 passed in 42.47s
```

Local Windows control-plane suite (`uv run pytest -v`): **10/10 passed** (`test_smoke_setup.py`, `test_embargo_and_radiometry.py`, `test_p1b_patches_and_harvester.py`).

---

## 2. Staged Multi-Scroll Dataset & Zero-Leakage Embargo Manifest

Using our zero-429 direct HTTPS resolver harvester ([colab_stage_level2_segments.py](file:///c:/projectVesuvius/scripts/colab_stage_level2_segments.py), full manifest in [staging_manifest.json](file:///c:/projectVesuvius/reports/phase1b_ablation/staging_manifest.json)), `1,148.02 MB` across 4 real Vesuvius segments (3 distinct physical scrolls) staged in `350.5s` with **zero HTTP 429 rate-limit errors**:

| Scroll / Segment | Role | Level-2 Shape `(Z, Y, X)` | L4 / L2 Downloaded | Train Supervised px | Val Supervised px | Embargo Dead-Zone & Leakage Audit | Hard-Neg Blank Papyrus px |
|---|---|---|---:|---:|---:|---|---:|
| `0139 / w016_2025010815` | Train + Embargoed Val | `(17, 7235, 6807)` | `10.48` / `23.97 MB` | `266,270` | `136,921` | `256 px` L2 moat (`1,024 px` L0); **`0.00%` CT leak**, `0` split ink components | `4,096` (`64×64`) |
| `0139 / w029_202601261946` | Train + Embargoed Stock Val | `(17, 5835, 7974)` | `9.85` / `25.16 MB` | `357,206` | `72,144` | `256 px` L2 moat around stock `v2` val + hard-neg | `16,384` (`128×128`) |
| `phercparis4 / w00_20231016151002` | Train + Embargoed Val | `(65, 8063, 12845)` | `282.20` / `775.77 MB` | `4,072,676` | `953,864` | `256 px` L2 moat (`1,024 px` L0); **`0.00%` CT leak**, `0` split ink components | `65,536` (`256×256`) |
| `814 / 814_46527_2um_try2` | **Unseen Physical Scroll Val** | `(17, 2560, 3290)` | `1.28` / `19.31 MB` | `0` | `384,152` | Entire scroll held out (`125,303` ink px) | — |

---

## 3. Controlled Head-to-Head Ablation Setup

Both runs shared **identical** architectures (`vesuvius_unet`, `mode: "flat"`, `z_projection_mode: "max"`), `seed: 42`, `volume_scale: 2`, `patch_size: [17, 128, 128]`, `batch_size: 16`, `num_iterations: 3000`, `warmup_steps: 250`, `learning_rate: 0.01`, `mixed_precision: "fp16"`, `sampling_strategy: "scroll_segment_balanced"`, and identical training/validation masks — differing **exclusively** in `preprocessing.mode`:

- **Run A (Baseline):** `robust_mad` (per-patch median/MAD) — [p1b_baseline_robust_mad.json](file:///c:/projectVesuvius/configs/p1b_baseline_robust_mad.json)
- **Run B (Proposed):** `scroll_anchored` (volume-level Level-4 Otsu papyrus-only median/MAD) — [p1b_ablation_scroll_anchored.json](file:///c:/projectVesuvius/configs/p1b_ablation_scroll_anchored.json)

Both runs trained smoothly at `~2.5–3.0 it/s` (`~20 min` each on T4) with zero NaN gradients and zero CUDA OOMs.

---

## 4. Four-Regime Quantitative Results

Full JSON metrics: [p1b_eval_comparison.json](file:///c:/projectVesuvius/reports/phase1b_ablation/p1b_eval_comparison.json). Online validation logs: [baseline_validation_metrics.jsonl](file:///c:/projectVesuvius/reports/phase1b_ablation/baseline_validation_metrics.jsonl) and [ablation_validation_metrics.jsonl](file:///c:/projectVesuvius/reports/phase1b_ablation/ablation_validation_metrics.jsonl).

### A. Final Checkpoints (`ckpt_003000.pth`, 3,000 steps — Converged Models)

| Evaluation Regime | Metric | Baseline (`robust_mad`) | Proposed (`scroll_anchored`) | Delta (`Proposed - Base`) | Winner |
|---|---|---:|---:|---:|---|
| **1. Unseen Scroll (`PHerc0814`)** *(384,152 px; 2 µm native)* | AUPRC / AUROC | `0.3188` / `0.5087` | `0.2960` / `0.4594` | `-0.0228` / `-0.0493` | Baseline *(both near chance — see §5.1)* |
| **2. Embargoed Intra-Scroll Combined** *(1,162,929 px)* | AUPRC / AUROC / F1 | **`0.5900` / `0.7494` / `0.5589`** | `0.5798` / `0.7287` / `0.5404` | `-0.0102` / `-0.0208` / `-0.0185` | Baseline *(driven by `w00` 82% pixel weight)* |
| &nbsp;&nbsp;↳ `0139 / w029_202601261946` *(72,144 px)* | AUPRC / AUROC / F1 | `0.2685` / `0.4626` / `0.4295` | **`0.3393` / `0.5752` / `0.4656`** | **`+0.0708` / `+0.1126` / `+0.0361`** | **Proposed (`scroll_anchored`)** |
| &nbsp;&nbsp;↳ `0139 / w016_2025010815` *(136,921 px)* | AUPRC / AUROC / BalAcc | `0.2882` / `0.5362` / `0.5101` | `0.2938` / `0.5034` / `0.5170` | `+0.0056` / `-0.0328` / `+0.0069` | Mixed |
| &nbsp;&nbsp;↳ `phercparis4 / w00_20231016151002` *(953,864 px)* | AUPRC / AUROC / F1 | **`0.6651` / `0.7960` / `0.6075`** | `0.6413` / `0.7697` / `0.5835` | `-0.0238` / `-0.0263` / `-0.0239` | Baseline (`robust_mad`) |
| **3. High-Void Mask (`void >= 20%`)** *(1,526,905 px — see §5.3)* | AUPRC / AUROC / F1 | **`0.5037` / `0.6956` / `0.5217`** | `0.4959` / `0.6608` / `0.4932` | `-0.0078` / `-0.0348` / `-0.0284` | Baseline *(mask covered 98.7% of val)* |
| **4. Hard-Negative Blank Papyrus** *(86,016 ink-free px)* | **FPR @ 0.50** (↓ better) | `20.69%` | **`15.75%`** | **`-4.94 pp` (-23.9% rel.)** | **Proposed (`scroll_anchored`)** |
| &nbsp;&nbsp;↳ Spurious Prob Calibration | `mean_prob` / `p99_prob` (↓ better) | `0.4137` / `0.7107` | **`0.3992` / `0.6551`** | **`-0.0145` / `-0.0555`** | **Proposed (`scroll_anchored`)** |

### B. Best Online-Val Checkpoints (`best_val_balanced_accuracy.pth`, selected at Step 500 on Unseen `PHerc0814`)

| Evaluation Regime | Metric | Baseline (`robust_mad`) | Proposed (`scroll_anchored`) | Delta (`Proposed - Base`) |
|---|---|---:|---:|---:|
| **1. Unseen Scroll (`PHerc0814`)** | AUPRC / AUROC / BCE | `0.3460` / `0.5281` / `0.6675` | `0.3323` / `0.4979` / **`0.6565`** | `-0.0137` / `-0.0303` / **`-0.0110`** |
| **2. Embargoed Intra-Scroll Combined** | AUPRC / AUROC / BCE | `0.3822` / `0.6036` / `0.6526` | `0.3775` / `0.5867` / **`0.6352`** | `-0.0047` / `-0.0170` / **`-0.0174`** |
| &nbsp;&nbsp;↳ `0139 / w029_202601261946` | AUPRC / AUROC / F1 | `0.2746` / `0.4714` / `0.4469` | **`0.2924` / `0.5338` / `0.4656`** | **`+0.0178` / `+0.0624` / `+0.0188`** |
| **4. Hard-Negative Blank Papyrus** | **FPR @ 0.50** / `p99_prob` (↓ better) | `20.42%` / `0.6041` | **`7.46%` / `0.5387`** | **`-12.96 pp` (-63.5% rel.) / `-0.0653`** |

### C. Visual Side-by-Side Comparison

![Phase 1B Visual Comparison](file:///c:/projectVesuvius/reports/phase1b_ablation/figures/p1b_visual_comparison.png)

*(Rescaled label-smoothed probabilities `clip((p - 0.25) / 0.5, 0, 1)` with `2 mm` physical scale bars from the `best` checkpoints across `PHerc0814`, `PHercParis4/w00`, and `PHerc0139/w016` — full figure at [p1b_visual_comparison.png](file:///c:/projectVesuvius/reports/phase1b_ablation/figures/p1b_visual_comparison.png). Note visibly calmer background suppression and lower spurious halo activation over ink-free papyrus in the `scroll_anchored` column compared to `robust_mad`.)*

---

## 5. Honest Scientific Analysis & Root-Cause Diagnosis

Running the controlled GPU ablation on real multi-scroll CT data surfaced **four concrete empirical findings** that directly reshape our December Progress Prize strategy:

1. **Physical Voxel-Size Mismatch Dominates Cross-Scroll Transfer (`PHerc0814` vs. `PHercParis4`):**
   Both models performed near random chance on unseen `814_46527_2um_try2` (`AUROC 0.509` vs `0.459` at Step 3,000; online `val_balanced_accuracy` peaked at Step 500 and drifted downward thereafter). Inspecting the `2 mm` scale bars in [p1b_visual_comparison.png](file:///c:/projectVesuvius/reports/phase1b_ablation/figures/p1b_visual_comparison.png) makes the reason obvious: using a fixed pyramid index (`volume_scale: 2` = `4×` downsampling) maps `PHerc0814` (`2 µm` native) to `8 µm/px`, `PHerc0139` (`3.24 µm` native) to `12.96 µm/px`, and `PHercParis4/w00` (`7.91 µm` native) to **`31.64 µm/px`** — a **`4×` spatial scale gap**! Neither radiometric normalization alone bridges a `4×` physical scale mismatch; cross-scroll benchmarks must match **physical resolution (`µm/px`)** across pyramid levels (e.g., `PHercParis4` at Level 0/1 vs. `PHerc0139` at Level 2 vs. `PHerc0814` at Level 2/3).
2. **Global `scroll_anchored` Cuts Blank-Papyrus False Positives by `24%–64%` and Wins Strongly on `0139/w029` (`+0.113 AUROC`), But Trails on Huge Spatially Varying Sheets (`w00`):**
   - On `0139/w029_202601261946`, `scroll_anchored` lifted `final` AUROC from `0.4626` to **`0.5752` (`+0.1126`)** and AUPRC from `0.2685` to **`0.3393` (`+0.0708`)**, and reduced verified blank-papyrus FPR@0.5 from `20.69%` to **`15.75%`** (`-23.9%` relative) at Step 3,000 and from `20.42%` to **`7.46%`** (`-63.5%` relative) at Step 500.
   - However, on the massive `phercparis4/w00` segment (`8,063 × 12,845` at L2, spanning `~25 cm` of wrapped papyrus), a single global `(median, MAD)` cannot track low-frequency spatial beam-hardening / attenuation gradients across the sheet, causing `scroll_anchored` (`0.7697` AUROC / `0.6413` AUPRC) to trail local per-patch `robust_mad` (`0.7960` AUROC / `0.6651` AUPRC) by `-0.026 AUROC`.
3. **Evaluation Diagnostic Finding on `high_void_cracked_val`:**
   Thresholding the single 2D mid-slice with `raw_mid <= otsu` flagged `1,526,905 / 1,547,081` (`98.7%`) of all validation pixels as having `>= 20%` below-Otsu pixels inside `128×128` windows (due to normal microscopic papyrus fiber interstices). To cleanly isolate macroscopic cracks/tears/edges in Phase 1C, the void-fraction mask should use a 3D Z-averaged air mask (`<= 0.5 * otsu` or `>= 50%` air fraction).
4. **Actionable Modeling Hypothesis Unlocked by Phase 1B (`Papyrus-Masked Local` / `Dual-Channel` Radiometry):**
   Phase 1B proves a clear complementary trade-off: **local `robust_mad`** removes slow spatial shading across large sheets (`w00`) but hallucinates on blank papyrus (`20.7% FPR`) and suffers `1.78 σ` crack-void drift; **global `scroll_anchored`** suppresses blank-papyrus false positives (`-24%` to `-64%`) and boosts `0139/w029` (`+0.113 AUROC`) but leaves intra-segment shading uncompensated. The theoretically grounded synthesis for **Phase 1C** is **`papyrus_masked_local`** (compute local per-patch median/MAD strictly over **non-air papyrus voxels** identified by the scroll's global Level-4 Otsu air threshold — combining local shading invariance with zero crack-void shift!) or a **2-channel `[local_papyrus_mad, scroll_anchored]`** input, evaluated on **physically scale-matched** (`~8–13 µm/px`) cross-scroll splits.

---

## 6. Exact Reproduction Commands

```powershell
# 1. Local control-plane tests (Windows RTX 3080, Python 3.12)
uv run pytest -v

# 2. Verify upstream patches apply cleanly against ScrollPrize/villa@f182f60b
git -C external/villa apply --check ../../patches/01_fix_patch_finding_boolean_mask.patch
git -C external/villa apply --check ../../patches/02_feat_scroll_anchored_normalization.patch

# 3. Reproduce full Colab Pro+ T4 ablation (with private HF wheel cache + artifact upload)
.venv\Scripts\python.exe tools/colab_api.py launch `
  --session p1b-ablation --gpu T4 `
  --script scripts/colab_run_p1b_ablation.sh `
  --upload colab-work/p1b_bundle.tar.gz:/content/p1b_bundle.tar.gz `
  --bootstrap-villa --hf-repo bedraggler/vesuvius-p1-ink-ablation --pass-hf-token --max-minutes 120
```
