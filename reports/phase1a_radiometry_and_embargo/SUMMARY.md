# Phase 1A Experiment & Audit Report: Live Colab Pro+ Round-Trip, Real-Scroll Validation Leakage & Bug Proof, and Multi-Energy CT Radiometry

- **Date:** December 12–13, 2026
- **Outer Workspace:** `c:\projectVesuvius`
- **Upstream `ScrollPrize/villa` HEAD:** `f182f60bde294c50583515b7a1e97e44386af848`
- **Progress Prize Alignment (`external/villa/scrollprize.org/docs/34_prizes.md`):** Pairs (1) a verified upstream `vesuvius.ink_detection` patch-finder bug fix + zero-leakage embargo splits on real scroll segments with (2) Scroll-Anchored Physical Radiometric Normalization aimed at directly improving cross-scroll and cracked/delaminated ink detection in Phase 1B.

---

## 1. Live Colab Pro+ Detached Runner Verification (`0.00 CU` Net Cost)

Verified end-to-end headless Windows -> Google Colab Pro+ GPU execution without MCP or Google Cloud Platform (GCP):

| Check | Verified Output |
| :--- | :--- |
| Session & GPU | `p1-smoke` — `Tesla T4, 15360 MiB, driver 580.82.07` |
| Ephemeral Disk (`/content`) | `236 GB` available (`1%` used) |
| Detached Execution | PID `4295`, `state: COMPLETED`, `exit_code: 0` (`1s` runtime) |
| Headless Auth & Network | `HF_TOKEN` injected via `0600` env file (`bedraggler`, auto-deleted on `EXIT` trap); `s3://vesuvius-challenge-open-data/` HTTP `200` |
| Teardown & Balance | `teardown` verified `0` active sessions; balance unchanged at **`2,604.01 CU`** |

Evidence artifact: [colab_smoke_proof.json](file:///c:/projectVesuvius/reports/phase1a_radiometry_and_embargo/colab_smoke_proof.json)

---

## 2. Real `scrollprize/datasets/ink` Mask Leakage Audit & Upstream Bug Proof

### 2.1 Upstream Bitwise-Invert Bug (`patch_finding_default.py:128` & `patch_finding_subtiling.py:162`)
Both upstream modules compute `np.any(np.asarray(supervision_patch) & ~np.asarray(validation_patch))` instead of boolean masking `np.any((np.asarray(supervision_patch) > 0) & ~(np.asarray(validation_patch) > 0))`. Because real scroll datasets store `validation_mask` inside `supervision_mask` (`2,821,331` overlapping pixels on `0139/w016`, `3,641,237` on `0139/w028`, `1,154,247` on `0139/w029`):

- **Binary `0/1` `uint8` validation mask vs. `0/255` `uint8` supervision mask:** `255 & ~uint8(1) == 254 != 0`. On real `0139/w016_2025010815`, **3,167 / 3,167 (100.0%)** of validation patches silently leak into `training` (`identical_bbox_count: 3,167`).
- **`float32` masks** (explicitly supported by `_label_tile_is_empty` at `patch_finding_subtiling.py:16`): crashes with `TypeError: ufunc 'invert' not supported for the input types`.

### 2.2 Sliding-Window CT Receptive-Field Leakage on Real Segments & Embargoed Splits

| Segment & Config | Train Patches | Val Patches | Identical Train+Val BBoxes | Overlapping Val Patches | Val CT Voxel Leak | Split Ink Components | Hard-Neg Blank Papyrus |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `0139/w016` **Stock v2** (`128×128`, ov `0.25`) | 8,271 | 3,167 | **541** | **949 (30.0%)** | **26.46%** | — | None |
| `0139/w016` **Stock v2** (`256×256`, ov `0.50`) | 262 | 245 | **30** | **64 (26.1%)** | **19.33%** | — | None |
| `0139/w016` **Stock v2 + `0/1` val bug** (`128×128`) | 10,897 | 3,167 | **3,167** | **3,167 (100.0%)** | **100.00%** | — | None |
| `0139/w016` **Embargoed** (`128×128`, moat `256 px`) | 7,435 | 1,185 | **0** | **0 (0.0%)** | **0.00%** | **0** | `640 × 640 px` (`409,600 px`) |
| `0139/w016` **Embargoed** (`256×256`, moat `512 px`) | 188 | 123 | **0** | **0 (0.0%)** | **0.00%** | **0** | `640 × 640 px` (`409,600 px`) |
| `0139/w028` Stock v2 (`128×128`, ov `0.25`) | 23,439 | 3,682 | 0 | 0 (0.0%) | 0.00% | — | None (`3.64M` sup∩val px) |
| `0139/w029` Stock v2 (`128×128`, ov `0.25`) | 7,793 | 1,204 | 0 | 0 (0.0%) | 0.00% | — | None (`1.15M` sup∩val px) |
| `phercparis4/w00` **Embargoed** (`256×256`, moat `512 px`) | 2,131 | 719 | **0** | **0 (0.0%)** | **0.00%** | **0** (`19`/`5`) | `1,024 × 1,024 px` (`1,048,576 px`) |

Evidence artifacts:
- JSON report: [leakage_audit.json](file:///c:/projectVesuvius/reports/phase1a_radiometry_and_embargo/leakage_audit.json)
- Figures: [w016_leakage_before_after.png](file:///c:/projectVesuvius/reports/phase1a_radiometry_and_embargo/figures/w016_leakage_before_after.png), [w00_embargo_split.png](file:///c:/projectVesuvius/reports/phase1a_radiometry_and_embargo/figures/w00_embargo_split.png)

---

## 3. Multi-Scroll Dual-Energy S3 Radiometric Profiling (10 Live Volumes)

Streamed coarse Zarr v3 slices anonymously from `s3://vesuvius-challenge-open-data/` across **10 real volumes spanning 5 scrolls and 8 beam energies (`53–116 keV`)**:

| Volume Key | Energy | Voxel (µm) | Air `p50` | Otsu Cutoff | Papyrus `p50` | Papyrus IQR | Papyrus `p99` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PHercParis4_74keV` | 74 keV | 45.53 | 51.0 | 76.0 | 103.0 | 23.0 | 155.0 |
| `PHercParis4_110keV` | 110 keV | 45.53 | 50.0 | 77.4 | 106.0 | 25.0 | 147.0 |
| `PHercParis4_78keV_2um` | 78 keV | 2.40 | 56.0 | 78.9 | 101.0 | 20.0 | 131.0 |
| `PHerc0139_77keV` | 77 keV | 2.40 | 54.0 | 87.5 | 115.0 | 27.0 | 161.0 |
| `PHerc0139_113keV` | 113 keV | 9.36 | 67.0 | 83.6 | 101.0 | 19.0 | 134.0 |
| `PHerc0009B_77keV` | 77 keV | 2.40 | 59.0 | 98.4 | 132.0 | 26.0 | 180.0 |
| `PHerc0009B_116keV` | 116 keV | 8.64 | 53.0 | 78.7 | 108.0 | 19.0 | 142.0 |
| `PHerc1667_59keV` | 59 keV | 1.13 | 35.0 | 71.9 | 106.0 | 33.0 | 169.0 |
| `PHerc1667_78keV` | 78 keV | 2.40 | 44.0 | 68.2 | 89.0 | 21.0 | 126.0 |
| `PHerc0172_53keV` | 53 keV | 7.91 | **135.0** | 144.5 | **155.0** | 11.0 | 174.0 |

> Notice `PHerc0172_53keV` interior air (`135.0`) sits **above** `PHerc1667_78keV`'s 99th-percentile papyrus (`126.0`).

### 3.1 Same-Scroll Dual-Energy Papyrus Alignment (Wasserstein-1 Distance)

| Same-Scroll Dual-Energy Pair | Fixed Global Z-Score `W1` | Scroll-Anchored `W1` | `W1` Reduction |
| :--- | ---: | ---: | ---: |
| `PHerc1667` (59 vs. 78 keV) | 0.5094 | **0.0302** | **-94.06%** |
| `PHerc0009B` (77 vs. 116 keV) | 0.7211 | **0.0723** | **-89.97%** |
| `PHerc0139` (77 vs. 113 keV) | 0.3880 | **0.0605** | **-84.41%** |
| `PHercParis4` (74 vs. 110 keV) | 0.0755 | **0.0545** | **-27.76%** |

### 3.2 Crack / Delamination Void-Fraction Distortion (`PHerc0139_77keV`)

| Patch Air / Void Fraction | Upstream Per-Patch `robust_mad` Papyrus Median (`|Drift|`) | Upstream `robust_mad` Papyrus IQR | Proposed `scroll_anchored` Papyrus Median (`|Drift|`) | Proposed `scroll_anchored` Papyrus IQR |
| ---: | ---: | ---: | ---: | ---: |
| `0%` | `-0.052` (`0.000 σ`) | `1.401` | `-0.050` (`0.000 σ`) | `1.349` |
| `25%` | `+0.300` (`0.352 σ`) | `1.012` | `-0.050` (`0.000 σ`) | `1.349` |
| `50%` | `+0.586` (`0.638 σ`) | `0.597` (-57% contrast) | `-0.050` (`0.000 σ`) | `1.349` |
| `70%` | `+1.724` (**`1.776 σ`**) | `1.012` | `-0.050` (**`0.000 σ`**) | `1.349` |

Evidence artifacts:
- JSON profiles: [radiometric_profiles.json](file:///c:/projectVesuvius/reports/phase1a_radiometry_and_embargo/radiometric_profiles.json)
- Figure: [radiometric_alignment_and_void_drift.png](file:///c:/projectVesuvius/reports/phase1a_radiometry_and_embargo/figures/radiometric_alignment_and_void_drift.png)

---

## 4. Exact Reproduction Commands

```powershell
# 1. Automated test suite (frontmatter, RTX 3080 CUDA smoke, Colab API, S3 Zarr v3, embargo & radiometry invariants)
uv run pytest -v

# 2. Live Colab Pro+ T4 detached round-trip + guaranteed teardown
uv run python tools/colab_api.py launch --session p1-smoke --gpu T4 --script scripts/colab_p1_smoke.sh --pass-hf-token --max-minutes 10
uv run python tools/colab_api.py poll --session p1-smoke --tail 40
uv run python tools/colab_api.py teardown --session p1-smoke

# 3. Real HF ink mask audit + zero-leakage embargoed splits
uv run python scripts/build_embargoed_splits.py

# 4. 10-volume multi-energy S3 radiometric profiler
uv run python scripts/profile_scroll_radiometry.py
```

---

## 5. Staged Phase 1B Deliverables (Awaiting Human Confirmation)

1. **Upstream Bugfix PR to `ScrollPrize/villa`:** Fix the `supervision_patch & ~validation_patch` bitwise-invert bug in `patch_finding_default.py:128` and `patch_finding_subtiling.py:162` (plus optional `validation_embargo_px` safeguard and unit tests), backed by our real `0139/w016` evidence per `external/villa/CONTRIBUTING.md`.
2. **Phase 1B Colab Pro+ A100 Head-to-Head Training Ablation (~10–14 CU total out of 2,604 CU):** Run [configs/p1b_baseline_robust_mad.json](file:///c:/projectVesuvius/configs/p1b_baseline_robust_mad.json) vs. [configs/p1b_ablation_scroll_anchored.json](file:///c:/projectVesuvius/configs/p1b_ablation_scroll_anchored.json) via [scripts/colab_run_p1b_ablation.sh](file:///c:/projectVesuvius/scripts/colab_run_p1b_ablation.sh), persisting checkpoints to private Hugging Face repo `bedraggler/vesuvius-p1-ink-ablation` and scoring zero-shot on held-out `PHerc1667` + embargoed `w016`/`w00` + hard-negative blank papyrus FPR to produce direct real-scroll ink-detection metrics for the December 31 Progress Prize.
