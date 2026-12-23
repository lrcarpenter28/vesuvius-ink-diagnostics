# January 31, 2027 Monthly Progress Prize — Release & Submission Package

**Target Track:** Vesuvius Challenge Monthly Progress Prize (January 31, 2027 cutoff; recommended public release Jan 1–11, 2027)  
**Author / Team Lead:** Aaron Thomas Carpenter  
**Code License:** MIT (`LICENSE`) | **Weights & Derived Artifacts License:** CC-BY-NC 4.0  
**Public GitHub Repo (MIT):** https://github.com/lrcarpenter28/vesuvius-ink-diagnostics  
**Public HF Weights & Abstract Mirror (CC-BY-NC 4.0):** https://huggingface.co/bedraggler/vesuvius-jan2027-progress-prize  
**Live Upstream PR:** https://github.com/ScrollPrize/villa/pull/2996 (`OPEN`, `MERGEABLE`, CI green)  
**Upstream Base Commit:** `ScrollPrize/villa@f182f60bde294c50583515b7a1e97e44386af848`

---

## 1. Executive Impact Summary

Building directly on our December 2026 leakage-free validation and isotropic radiometry toolkit (`patches/01..04`), this open-source **Phase 2 (`patches/05..07`)** release delivers five rigorously verified, anti-leakage cross-scroll and 3D-crop ink-detection upgrades across **five strictly held-out evaluation suites** (`PHerc. 0841`, `PHerc. 1447`, Track-A `256³` volumetric crops, `Elai` / Hessian $H_{nn}$ 3D Anti-Bleed, and Phase-1C Continuity on unseen `PHerc. 0814`, embargoed intra-scroll segments, 3D Macro-Void, and `282,624 px` Blank Papyrus):

1. **Zero-Retrain $Q_4^{\text{FFT}}$ `FiberAxisCanonicalizer` & `ConfiguredModel.patch_size` Native-Context Fix:**
   - Bandpass 4-fold Fourier weave-axis canonicalization (`src/vesuvius_lab/phase2_operators.py`, avoiding the 45° spatial 4th-order cross-term sign flip on orthogonal papyrus weaves) boosts pretrained `reader-v3` across **all 3 held-out `PHerc. 0841` units with zero retraining** (`mean ROC-AUC 0.8320 -> 0.8395 [+0.0075]`, **`mean clDice_cv 0.5334 -> 0.6225 [+8.91 pp]`**, `0841_agA +14.53 pp clDice / -4.80 pp FA@80`) while acting as an exact `0.0000`-regression near-identity on already-aligned `PHerc. 1447`.
   - Fixed scalar `int` `ConfiguredModel.patch_size` resolution in `scripts/colab_eval_phase2.py`, restoring `reader-v3`'s native `384×384` inference window (`0841` mean AUC `0.8320 -> 0.8524`, `1447` `0.7885 -> 0.8161`, Track-A `256³` `0.7375/0.7839 -> 0.7700/0.8204`) and fixing its `@OBCD` spread orientation on `1447_w058` from wrong `FOR` to canonical `REV`.
2. **Native-9 µm Multi-Scroll Corpus Expansion (`P2-0` Option A) & Cosine-Tail vs. Early `val_loss` Proof:**
   - Expanding from Wave-3's 2-scroll pooled corpus to 9 prize-legal segments (`Z >= 21`, `7,389` patches including native `9.362 µm / 113 keV` `PHerc. 0139`, `PHerc. Paris. 4`, and `PHerc. 1667`) eliminated Wave-3's saturated papyrus-fiber false-positive haze and lifted `P2-0` **`+0.1390` `0841` AUC (`0.5230 -> 0.6620`, `0841_agA = 0.7407`)** and **`+0.0730` `1447` AUC (`0.5305 -> 0.6035`)**.
   - Sub-step 2C.1 (`reports/phase2_wave2/stage2c_step1000_diagnostic.json`) and Stage 2C proved late cosine-tail weights beat early Step-1,000 `val_loss` minima by **`+0.037` to `+0.073` cross-scroll AUC** across every `0841`/`1447` unit (paired 512-px bootstrap 95% CI strictly positive on both `0841_w00` and `1447_w058`).
3. **`SteerableSO2Stem3D` ($C_8$ Circular Harmonics) + `InstanceNorm` Hybrid Stem + `AMbLSClDiceLoss` + `Native9umPSFTransferAug` (`P2-3` `EB-Phys3` + `P2-4` `EB-Dual`):**
   - Fixed the polar-harmonic origin singularity ($R_m(0) = 0$ for $m \ge 1$) in `SteerableSO2Stem3D._build_rotated_basis` (`0.6746 -> 6.5e-6` 90° C8 equivariance error) and engineered a `5.4×`-faster `1× SteerableSO2Stem3D(norm_type="instance", use_checkpoint=True) + 1× Conv3d` hybrid stem (`patches/06` + `patches/07`), completely eliminating Wave-1's post-Step-1,000 cross-scroll BN validation drift (`ema_val_loss = 0.9172–0.9345` vs `1.0155–1.0946`).
   - **Statistically significant `PHerc. 1447` cross-scroll win:** `p2_run3_final2400` hit **`1447_w058` AUC = `0.6334` (`+0.0329` vs `P2-0`, paired 512-px tile bootstrap 95% CI `[+0.0063, +0.0553]`, `n=24` tiles)**, **`1447` mean AUC = `0.6297` (`+0.0262`)**, and Track-A `256³` `PHerc1447` **`3D-AUC = 0.6287` (`+0.0436` vs `P2-0`)**; complementary ensemble `p2_ens_34_final2400` hit **`0841_w00` AUC = `0.6424` (`+0.0143`) / `clDice = 0.3650` (`+8.61 pp`)** and **`1447_w060` AUC = `0.6282` (`+0.0218`)**.
   - **Massive unseen `PHerc. 0814` & Blank-Papyrus generalization leap:** Unseen `0814` AUROC jumped **`0.5710 -> 0.6859` (`+11.49 pp`)** and AUPRC **`0.4031 -> 0.5147` (`+11.16 pp`)**, 3D Macro-Void AUROC jumped **`0.5752 -> 0.6394` (`+6.42 pp`)**, and Blank-Papyrus `FPR@0.5` plummeted **`-99.8%`** (`0.02222 -> 0.000046`).
4. **Decoupled `band_hessian` & `NormalRayAirBarrier` 3D Anti-Bleed Backprojection (`src/vesuvius_lab/crop3d_adapter.py`):**
   - Benchmarked side-by-side against naive `(-1..+2)` extrusion on identical cached `atlas-mini-h-allowed` 2D sheet probabilities: `band_hessian` (`|d - c| <= 2` band support + peak-normalized recto gate) slashed `elai_air_spill` by **43%–53%** (`P2-0`: `0.4933 -> 0.2311`; `P2-3`: `0.3309 -> 0.1886`, **half** of `reader-v3`'s `0.3764`), cut `hessian_air_spill` by **66%** (`0.40 -> 0.134`), and lifted `hessian_sheet_energy` from **`0.754 -> 0.903`** (`PHerc1447`) and **`0.711 -> 0.862`** (`PHerc0841`) while retaining **97.5%** of `3D-AUC` (curing Wave-1's `-0.08` full-geodesic AUC drop).
5. **5-Suite Anti-Leakage Benchmark & 13-Scroll 3D Ink Prize Compliance Auditor (`src/vesuvius_lab/prize_3d_compliance.py`):**
   - Cross-verified exact `floor(2*Z/3)` top-1/3 Z holdout bounds directly against live anonymous S3 OME-Zarr headers for all 13 Grand Prize 8–9 µm scrolls, paired with `<= 2.5 mm` 3D crop-extent validation and automated contamination guards blocking `#2946` (`DINOVOL v3 9.6 µm`) and `jeff-sub8` (`445 passed, 8 skipped` upstream Python 3.14 tests; `42+` local unit & RTX 3080 CUDA tests).

### Embedded Visual Evidence (`figures/`)
- `figures/phase2_operator_diagnostics.png` — 4-panel mathematical & numerical verification of geodesic anti-bleed barrier, $C_8$ steerable equivariance + $Q_4^{\text{FFT}}$ weave recovery, `AMbLS-clDice` saddle-free gradient escape, and `2.4 -> 9 µm` optical MTF transfer.
- `figures/p2_wave1_0841_1447_visuals.png` — Wave-1 (`P2-0..P2-2`) vs Wave-3 & `reader-v3` crops on `0841_w00` and `1447_w058` showing elimination of papyrus-fiber false-positive haze.
- `figures/p2_wave2_0841_1447_visuals.png` — Stage 2C (`reader-v3` @ native `384²`, `P2-0`, `P2-3 SteerableSO2`, `P2-4 EB-Dual`, `P2-3 + P2-4` ensemble) on `0841_w00` and `1447_w058`.
- `figures/p2_wave2_p1c_continuity.png` — 4-scroll isotropic continuity comparison showing `+11.0 pp` AUPRC / `+11.5 pp` AUROC stroke isolation on unseen `PHerc. 0814` and `-99.8%` blank-papyrus FPR.

---

## 2. Vesuvius Discord Announcement Draft (`#ink-detection` / `#show-and-tell`)

> **Phase 2 Open-Source Release: Zero-Retrain Q4-FFT Alignment, SteerableSO2 + InstanceNorm Stem, `band_hessian` 3D Anti-Bleed & 13-Scroll 3D Compliance Auditor (MIT)**
>
> Sharing our Phase 2 upgrade (`patches/05..07`) to `vesuvius-ink-diagnostics` for `ScrollPrize/villa`, evaluated across 5 held-out suites (`PHerc. 0841`, `PHerc. 1447`, Track-A `256³`, `Elai`/Hessian 3D Anti-Bleed, and unseen `PHerc. 0814` + `282k px` blank papyrus):
>
> 1. **Zero-Retrain Q4-FFT Alignment (`FiberAxisCanonicalizer`)**: Bandpass 4-fold Fourier alignment lifts `reader-v3` on all 3 `0841` units (`+8.91 pp` mean `clDice`, `0841_agA +14.53 pp`, `+0.0075` AUC) with `0.000` regression on `1447`. Fixed scalar `int` `ConfiguredModel.patch_size` resolution (restoring `reader-v3` `384²`: `0841` `0.8524`, `1447` `0.8161`, fixing `1447_w058` spread side).
> 2. **SteerableSO2 (C8) + InstanceNorm (`P2-3` `EB-Phys3`, `P2-4` `EB-Dual`)**: Fixed polar-origin singularity (`6.5e-6` C8 error) & eliminated BN drift (`ema_val_loss 1.016->0.917`). Cosine-tail `p2_run3_final2400` beat `P2-0` sig. on `1447_w058` (`0.6334`, `+0.0329`, 95% CI `[+0.0063,+0.0553]`) & Track-A `1447` (`3D-AUC 0.6287`, `+0.0436`). Ensemble `p2_ens_34_final2400` hit `0841_w00 0.6424` (`clDice +8.61 pp`). Unseen `0814` jumped `+11.5 pp` AUROC (`0.571->0.686`, AUPRC `+11.2 pp`), Macro-Void `+6.4 pp`, Blank FPR `-99.8%` (`2.22%->0.0046%`).
> 3. **`band_hessian` 3D Anti-Bleed**: Cuts `elai_air_spill` `-43%..-53%` (`0.331->0.189`, half of `reader-v3`) & `hessian_air_spill` `-66%` (`H_sheet 0.754->0.903`) at `97.5%` `3D-AUC` retention.
> 4. **13-Scroll 3D Compliance Auditor (`prize_3d_compliance.py`)**: S3-verified `floor(2*Z/3)` holdouts, `<=2.5 mm` crops & `#2946`/`jeff-sub8` guards (`445` upstream tests passing).
>
> Code (MIT): https://github.com/lrcarpenter28/vesuvius-ink-diagnostics
> Weights (CC-BY-NC 4.0): https://huggingface.co/bedraggler/vesuvius-jan2027-progress-prize

---

## 3. Official January 2027 Monthly Progress Prize Form Answers (`https://scrollprize.org/prizes`)

- **Submission Title:** Zero-Retrain $Q_4^{\text{FFT}}$ Fiber-Axis Alignment, $C_8$ `SteerableSO2` + `InstanceNorm` Multi-Scroll Ink Stack, Decoupled `band_hessian` 3D Anti-Bleed Backprojection, and 13-Scroll 3D Ink Compliance Harness
- **Contributor Name(s):** Aaron Thomas Carpenter
- **Public GitHub Repository URL (MIT License):** `https://github.com/lrcarpenter28/vesuvius-ink-diagnostics`
- **Upstream PR Link:** `https://github.com/ScrollPrize/villa/pull/2996` *(companion upstream base fix)*
- **Public Hugging Face Artifacts URL (CC-BY-NC 4.0):** `https://huggingface.co/bedraggler/vesuvius-jan2027-progress-prize` *(selective mirror of finalized Phase 2 `P2-0..P2-4` checkpoints, 5-suite eval JSONs, upstream pytest logs, figures & abstract only; working repo `bedraggler/vesuvius-p1-ink-ablation` remains permanently private)*
- **Discord Thread Link:** `<DISCORD_POST_URL>` *(fill immediately after posting the draft above early in January 2027)*
- **Datasets Verified On (Public Open Data):**
  - Training (strictly outside held-out scrolls & 256-px spatial embargoes): 9 prize-legal `Z >= 21` segments (`7,389` patches) across `PHerc. 0139` (`9.362 µm / 113 keV`: `w035, w040, w041, w044`), `PHerc. Paris. 4` (`w00` outside embargo, `w01, w05`), and `PHerc. 1667` (`w023, w029`).
  - Strictly Held-Out Evaluation (5 Suites): `PHerc. 0841` (`w00, agA, agB`), `PHerc. 1447` (`w058, w060` canonical `REV`), Track-A `256³` volumetric crops (`16` cubes/scroll on `PHerc. 1447` & `PHerc. 0841` via `atlas-mini-h-allowed`), unseen `PHerc. 0814` (`814_46527_2um_try2` L2 `8.00 µm`), unseen `PHerc. 0139` (`w016, w029`), embargoed `PHerc. Paris. 4 / w00`, `282,624 px` blank papyrus, and live anonymous S3 headers for all 13 Grand Prize 8–9 µm scrolls (`s3://vesuvius-challenge-open-data/`).
- **Reproduction Summary:** `uv sync && uv run pytest -v` passes all local unit, compliance, equivariance, anti-bleed, mirror-allowlist, S3 streaming, and CUDA tests; `patches/01 + 03 + 04 + 05 + 06 + 07` pass **`445 passed, 8 skipped`** upstream `vesuvius/tests/ink_detection` tests on Python `3.14`; all 5 Phase 2 runs (`P2-0..P2-4`) and 5-suite evaluations reproduce end-to-end via `tools/colab_api.py` + `scripts/colab_run_phase2_wave1.sh`, `scripts/colab_run_phase2_wave2.sh`, and `scripts/colab_eval_only_wave2.sh`.

---

## 4. Release Execution & Post-Publish Steps (Human Confirmation Gate)

> **Timing Note:** Because our December 31, 2026 Progress Prize submission is currently under review on `lrcarpenter28/vesuvius-ink-diagnostics` and the \$150,000 3D Ink Detection Prize closes January 10, 2027, keep these publish commands gated until you explicitly approve pushing (recommended window: **January 1–11, 2027**).

1. **Commit, tag, and push MIT code to GitHub (`lrcarpenter28/vesuvius-ink-diagnostics`):**
   ```powershell
   git add -A
   git commit -m "feat: January 2027 Vesuvius Progress Prize — SteerableSO2, Q4-FFT, band_hessian 3D anti-bleed & 5-suite harness"
   git tag -a v0.2.0-jan2027 -m "January 2027 Monthly Progress Prize Release"
   git push origin main --tags
   ```
2. **Selective server-side CC-BY-NC 4.0 Hugging Face mirror (`bedraggler/vesuvius-jan2027-progress-prize`):**
   ```powershell
   uv run python scripts/mirror_progress_prize_hf.py --release jan2027 --dry-run
   uv run python scripts/mirror_progress_prize_hf.py --release jan2027
   ```
   *(Standing policy: keeps `bedraggler/vesuvius-p1-ink-ablation` permanently `private=True` and mirrors only the `43` finalized Phase 2 Wave 1 + Wave 2 deliverables [`15` `.pth` checkpoints] + `4` figures + CC-BY-NC 4.0 abstract model card; blocks `wheels/`, `phase2_cache/`, `phase1b_ablation/`, `first_letters/`, and `title/`.)*
3. **Post the `<= 1,950`-char Discord draft in `#ink-detection` / `#show-and-tell`** and submit the January 2027 Google Form at `https://scrollprize.org/prizes` before **January 31, 2027 (11:59 PM PT)**.
