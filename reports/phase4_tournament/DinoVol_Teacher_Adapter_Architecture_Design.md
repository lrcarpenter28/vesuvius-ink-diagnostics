<!-- Vendored from Google Labs Co-Scientist (Science Workbench) -->
<!-- Project: https://labs.google.com/science/workbench/projects/d2fb30cf-542c-4a9b-87b7-5895fd3efbf9 -->
<!-- Drive Archive: https://drive.google.com/drive/folders/15J42Xry8v7-BPxIB2P_hmxppKeTzjO1p -->
<!-- Source artifact: DinoVol_Teacher_Adapter_Architecture_Design.md -->

# DinoVol Teacher Adapter Architecture Design

## You

- Attached: `uploads/SUMMARY.md`
- Attached: `uploads/COSCIENTIST_TURN4_HANDOFF_PROMPT.txt`
- Attached: `uploads/COSCIENTIST_BRIEF_TURN4_RANK_PRESERVING_3D.md`

## Workbench

I reviewed [COSCIENTIST_BRIEF_TURN4_RANK_PRESERVING_3D.md](~/workspace/uploads/COSCIENTIST_BRIEF_TURN4_RANK_PRESERVING_3D.md) alongside your Turn-3 operator suite; note that [COSCIENTIST_TURN4_HANDOFF_PROMPT.txt](~/workspace/uploads/COSCIENTIST_TURN4_HANDOFF_PROMPT.txt) and [SUMMARY.md](~/workspace/uploads/SUMMARY.md) arrived as empty (0-byte) files. Three quick clarifications will lock down the Turn-4 scope and Wave-3 interfaces before I draft the plan.

## You

- (Recommended) Proceed directly from the Turn-4 brief alone and present a plan first for approval before running the tournament.
- (Recommended) Dual-track tournament: make MultiWrapCurvedPacker + masked 3D norm + skip1..tokens primary (fast, ~6–10 CU), and evaluate decoder.refine (/1 32-ch) as a modality-dropout optional branch.
- Skipped

## You

My apologies for the interruption, I meant for these as the answers to your questions, my friend:

### 1. Challenge 4B-1 — `atlas-mini-h-allowed`'s `decoder.refine` (`/1` 32-ch) vs. Wave-3 CU Budget

1. **Primary Architecture Decision (`use_refine1 = False` by default; optional zero-init hook only):**
   - Anchor the primary Wave-3 `DinoVolTeacherGuidedAdapter v2` strictly on the **pure SSL frozen teacher `dinovol_teacher_backbone.pt` (`g256_compassrope_qknorm_step_781000`: `skip1 /1: 32`, `skip2 /2: 64`, `skip4 /4: 128`, `tokens /8: 480`) WITHOUT requiring `atlas-mini-h-allowed`'s `decoder.refine` (`/1` 32-ch) during training.**
   - **Why (`atlas_mini_h.py` ground truth):**
     - `AlexSychovUN/atlas-mini-h-allowed` fine-tuned its last `UNFROZEN = 4` ViT blocks + 3D `Decoder` (`widths=(120, 88, 56, 32)` -> `self.refine = Block(32, 32)`) using `standardise(ct) = (x - mean) / std.clamp(min=1.0)` strictly on curved `256^3` cubes for **sheet-band/normal geometry**, not radiometric ink texture. Requiring `decoder.refine` would both roughly double online training CU and break single-checkpoint parity on Track-B flat 2.5D benchmarks (`PHerc. 0841`, `1447`, `0814`), where `atlas-mini-h` is not run.
     - On Track-A `256^3` cubes, running the pure SSL `dinovol_teacher_backbone.pt` **once per cube** takes only **`~0.95 s/cube` on A100** (~6% of the `15.0 s/cube` budget), so we get clean single-checkpoint Track-A + Track-B parity without coupling to `atlas-mini-h`'s fine-tuned last-4-block weights. (You may retain `use_refine1: bool = False` as an optional zero-init `FiLM` hook, but optimize and budget around `use_refine1 = False`.)

2. **Wave-3 CU Budget Allocation (`<= 15–18 CU` total per single Colab Pro+ A100/G4 session):**
   - Budget **`<= 10–11 CU` for adapter training** and **`~5–6 CU` for full 5-surface + 32-cube + 3-scroll pilot evaluation**.
   - **Measured Wave-2 A100/G4 training reference (`3,200` steps, `B = 8`, `128x128`):**
     - `(24, 128, 128)` flat slab (`3x16x16 = 768` ViT tokens, `physical_256` RoPE): **`1,021.8 s` (`~2.7 CU`)**.
     - `(144, 144, 144)` isotropic cube (`18x18x18 = 5,832` ViT tokens): **`2,580.7 s` (`~6.9 CU`)**.
   - Therefore, in your `MultiWrapCurvedPacker` + `robust_normalize_3d_masked_torch` tournament, compare compact multi-wrap training volumes—such as **`(48..64, 128, 128)` multi-wrap packed slabs (`6..8 x 16 x 16 = 1,536..2,048` tokens, `physical_256` RoPE, `~4.5–6.0 CU` for `4,000–4,800` steps)** vs. **`96^3` / `112^3` curved multi-wrap cubes (`1,728..2,744` tokens, `~4.5–7.5 CU`)**—so we eliminate the `85%` air-void MAD collapse while staying `2–3x` faster than `144^3` and well inside `<= 16 GB` `bf16` VRAM.

---

### 2. Challenge 4B-2 — `reader-v3` Tiling Constraint & Fusion Slot Count (`<= 15.0 s/cube` A100 Gate)

1. **`reader-v3` Tiling Constraint (`patch_xy = 384` MANDATORY — Do NOT shrink to `128^2` or `192^2`):**
   - `reader-v3` (`ConfiguredModel`: `patch_size = 384`, `input_depth = 17`, `preprocessing = "tifxyz_robust"`, `[1, 99]` clip + median/`1.4826*MAD`, `LS = 0.5` -> raw `[0.25, 0.75]`, spatial stride divisibility `32`) **strongly depends on its full `384 x 384` spatial context**.
   - **Empirical Phase-2 finding:** Running `reader-v3` at `128 x 128` instead of its native `384 x 384` dropped `PHerc. 0841` mean AUC by **`-2.04 pp` (`0.8524 -> 0.8320`)**, `PHerc. 1447` by **`-2.76 pp` (`0.8161 -> 0.7885`)**, and Track-A `256^3` by **`-3.25 to -4.15 pp`**, and even flipped `@OBCD` spread direction on `1447_w058`!
   - **Key `256^3` Geometric Fast-Path (`1` Tile per Sheet at `384 x 384`!):**
     - Inside a `256^3` cube, extracted sheets have `H_s, W_s <= 260`; even after a worst-case `45 deg` `Q4^FFT` rotation (`256 * sqrt(2) = 362 <= 384`), **virtually every sheet fits inside a SINGLE `384 x 384` patch (`1` tile/sheet, zero sliding-window overlap needed when `H_rot, W_rot <= 384`)**!
     - Wave 2 took `8.5–10.5 s/cube` on `reader_v3_q4fft` only because our loop executed **`K` sequential `B = 1` `[1, 1, 17, 384, 384]` forward passes + `2*K` CPU `scipy.ndimage.rotate` calls + per-sheet CPU `np.percentile` MAD normalization**!
     - Packing all qualifying sheets into GPU-batched `[B = 16..32, 1, 17, 384, 384]` `fp16`/`bf16` passes + GPU `F.grid_sample(..., align_corners=True)` `Q4^FFT` rotation/un-rotation + GPU `tifxyz_robust` normalization preserves exact `384 x 384` context while cutting `reader-v3` to **`~2.2–3.2 s/cube`** on A100.

2. **Fusion Slot Count (`M = 2` Active Default for `<= 15.0 s/cube`; Optional `M >= 3` API Slot):**
   - **Design and budget the `<= 15.0 s/cube` Track-A gate strictly around `M = 2` active models:**
     - **Slot 1:** `reader-v3` (`384 x 384`, GPU `Q4^FFT`, LS0.5 rescaled `(p - 0.25)/0.5`).
     - **Slot 2:** `DinoVolTeacherGuidedAdapter v2` (`patch_xy = 128` or `160`, cube-once `256^3` `dinovol_teacher_backbone.pt`, cross-sheet `tile_batch = 32..64` — we just verified locally on RTX 3080 that cross-sheet tile mega-batching + single-kernel `B=1` 5D `grid_sample` pyramid sampling gives a **`4.28x` speedup** at `4.77e-7` exact `fp32` parity, cutting A100 adapter time from `~9.5 s -> ~2.2–3.0 s/cube`).
     - **Drop

## Workbench

Drafting the Turn-4 Research Tournament execution plan covering two-level tilt-invariant 3D rank-preserving anti-bleed splatting, compact multi-wrap masked-normalization DinoVol adapter upgrades, and GPU-batched sub-15 s/cube M=2 fusion.

## You

My apologies again for the interruption, the full answer was cut off, my friend:

### 1. Challenge 4B-1 — `atlas-mini-h-allowed`'s `decoder.refine` (`/1` 32-ch) vs. Wave-3 CU Budget

1. **Primary Architecture Decision (`use_refine1 = False` by default; optional zero-init hook only):**
   - Anchor the primary Wave-3 `DinoVolTeacherGuidedAdapter v2` strictly on the **pure SSL frozen teacher `dinovol_teacher_backbone.pt` (`g256_compassrope_qknorm_step_781000`: `skip1 /1: 32`, `skip2 /2: 64`, `skip4 /4: 128`, `tokens /8: 480`) WITHOUT requiring `atlas-mini-h-allowed`'s `decoder.refine` (`/1` 32-ch) during training.**
   - **Why (`atlas_mini_h.py` ground truth):**
     - `AlexSychovUN/atlas-mini-h-allowed` fine-tuned its last `UNFROZEN = 4` ViT blocks + 3D `Decoder` (`widths=(120, 88, 56, 32)` -> `self.refine = Block(32, 32)`) using `standardise(ct) = (x - mean) / std.clamp(min=1.0)` strictly on curved `256^3` cubes for **sheet-band/normal geometry**, not radiometric ink texture. Requiring `decoder.refine` would both roughly double online training CU and break single-checkpoint parity on Track-B flat 2.5D benchmarks (`PHerc. 0841`, `1447`, `0814`), where `atlas-mini-h` is not run.
     - On Track-A `256^3` cubes, running the pure SSL `dinovol_teacher_backbone.pt` **once per cube** takes only **`~0.95 s/cube` on A100** (~6% of the `15.0 s/cube` budget), so we get clean single-checkpoint Track-A + Track-B parity without coupling to `atlas-mini-h`'s fine-tuned last-4-block weights. (You may retain `use_refine1: bool = False` as an optional zero-init `FiLM` hook, but optimize and budget around `use_refine1 = False`.)

2. **Wave-3 CU Budget Allocation (`<= 15–18 CU` total per single Colab Pro+ A100/G4 session):**
   - Budget **`<= 10–11 CU` for adapter training** and **`~5–6 CU` for full 5-surface + 32-cube + 3-scroll pilot evaluation**.
   - **Measured Wave-2 A100/G4 training reference (`3,200` steps, `B = 8`, `128x128`):**
     - `(24, 128, 128)` flat slab (`3x16x16 = 768` ViT tokens, `physical_256` RoPE): **`1,021.8 s` (`~2.7 CU`)**.
     - `(144, 144, 144)` isotropic cube (`18x18x18 = 5,832` ViT tokens): **`2,580.7 s` (`~6.9 CU`)**.
   - Therefore, in your `MultiWrapCurvedPacker` + `robust_normalize_3d_masked_torch` tournament, compare compact multi-wrap training volumes—such as **`(48..64, 128, 128)` multi-wrap packed slabs (`6..8 x 16 x 16 = 1,536..2,048` tokens, `physical_256` RoPE, `~4.5–6.0 CU` for `4,000–4,800` steps)** vs. **`96^3` / `112^3` curved multi-wrap cubes (`1,728..2,744` tokens, `~4.5–7.5 CU`)**—so we eliminate the `85%` air-void MAD collapse while staying `2–3x` faster than `144^3` and well inside `<= 16 GB` `bf16` VRAM.

---

### 2. Challenge 4B-2 — `reader-v3` Tiling Constraint & Fusion Slot Count (`<= 15.0 s/cube` A100 Gate)

1. **`reader-v3` Tiling Constraint (`patch_xy = 384` MANDATORY — Do NOT shrink to `128^2` or `192^2`):**
   - `reader-v3` (`ConfiguredModel`: `patch_size = 384`, `input_depth = 17`, `preprocessing = "tifxyz_robust"`, `[1, 99]` clip + median/`1.4826*MAD`, `LS = 0.5` -> raw `[0.25, 0.75]`, spatial stride divisibility `32`) **strongly depends on its full `384 x 384` spatial context**.
   - **Empirical Phase-2 finding:** Running `reader-v3` at `128 x 128` instead of its native `384 x 384` dropped `PHerc. 0841` mean AUC by **`-2.04 pp` (`0.8524 -> 0.8320`)**, `PHerc. 1447` by **`-2.76 pp` (`0.8161 -> 0.7885`)**, and Track-A `256^3` by **`-3.25 to -4.15 pp`**, and even flipped `@OBCD` spread direction on `1447_w058`!
   - **Key `256^3` Geometric Fast-Path (`1` Tile per Sheet at `384 x 384`!):**
     - Inside a `256^3` cube, extracted sheets have `H_s, W_s <= 260`; even after a worst-case `45 deg` `Q4^FFT` rotation (`256 * sqrt(2) = 362 <= 384`), **virtually every sheet fits inside a SINGLE `384 x 384` patch (`1` tile/sheet, zero sliding-window overlap needed when `H_rot, W_rot <= 384`)**!
     - Wave 2 took `8.5–10.5 s/cube` on `reader_v3_q4fft` only because our loop executed **`K` sequential `B = 1` `[1, 1, 17, 384, 384]` forward passes + `2*K` CPU `scipy.ndimage.rotate` calls + per-sheet CPU `np.percentile` MAD normalization**!
     - Packing all qualifying sheets into GPU-batched `[B = 16..32, 1, 17, 384, 384]` `fp16`/`bf16` passes + GPU `F.grid_sample(..., align_corners=True)` `Q4^FFT` rotation/un-rotation + GPU `tifxyz_robust` normalization preserves exact `384 x 384` context while cutting `reader-v3` to **`~2.2–3.2 s/cube`** on A100.

2. **Fusion Slot Count (`M = 2` Active Default for `<= 15.0 s/cube`; Optional `M >= 3` API Slot):**
   - **Design and budget the `<= 15.0 s/cube` Track-A gate strictly around `M = 2` active models:**
     - **Slot 1:** `reader-v3` (`384 x 384`, GPU `Q4^FFT`, LS0.5 rescaled `(p - 0.25)/0.5`).
     - **Slot 2:** `DinoVolTeacherGuidedAdapter v2` (`patch_xy = 128` or `160`, cube-once `256^3` `dinovol_teacher_backbone.pt`, cross-sheet `tile_batch = 32..64` — we just verified locally on RTX 3080 that cross-sheet tile mega-batching + single-kernel `B=1` 5D `grid_sample` pyramid sampling gives a **`4.28x` speedup** at `4.77e-7` exact `fp32` parity, cutting A100 adapter time from `~9.5 s -> ~2.2–3.0 s/cube`).
     - **Drop p2_run3 and p2_run4 (SteerableSO2) completely from the Track-A <= 15.0 s/cube pipeline (saves 13–17 s/cube).

  
Keep CalibratedMultiReaderFusionV2 generalized to M >= 2 so argus-v3 remains a zero-friction optional M = 3 plug-in slot for offline/finalist runs outside the 15.0 s/cube 2-model gate.

## Workbench

Got the full reply—thank you! Those final two lines (dropping `p2_run3`/`p2_run4` completely from the Track-A `<= 15.0 s/cube` pipeline while keeping `CalibratedMultiReaderFusionV2` generalized to `M >= 2` with a zero-friction optional `M = 3` `argus-v3` plug-in slot) are already captured verbatim in @turn4_rank_preserving_3d/implementation_plan_turn4_rank_preserving_3d.md.

Let me know once you're ready for me to execute the plan, or if you'd like any edits to the `4A` tear-rim placement, `4B-1` packing candidates, or deliverable paths first!

## You

**Approved — please proceed with the full Turn-4 Research Tournament!**

Three lightweight implementation details to bake directly into `turn4_operators.py` so it drops into our Wave-3 CUDA harness with zero friction:

1. **Single-Checkpoint Flat + 3D Parity (`4B-1`):** Whichever multi-wrap geometry wins (`(48..64, 128, 128)` `physical_256` slabs vs. `96^3`/`112^3` curved multi-wrap cubes), include a clean **flat-surface inference helper** so the exact same trained `DinoVolTeacherGuidedAdapterV2` checkpoint evaluates cleanly on Track-B flat `2048x2048` benchmarks (`PHerc. 0841`, `1447`, `0814`) without reintroducing empty synthetic `air_fill` domain shift.
2. **Real-CUDA `< 0.5 GB` Working-VRAM Pattern (`4A`):** On our local RTX 3080 (`256^3, K = 24` sheets), chunking per-sheet slab-profile extraction (`chunk_size = 2..4` sheets), storing cached `(ys, xs, pix_idx, inv_idx, uniq_vox)` indices as `torch.int32` (`256^3 = 16.7M << 2^31`), and updating the Level-2 `256^3` denominator in-place (`clamp_` / `add_` / `reciprocal_` / `mul_` so at most two `64 MB` `256^3` `float32` buffers are live simultaneously) kept measured CUDA working VRAM at **`350.8 MB` (`0.41 s/cube`)**. Please follow that same `int32` + chunked + in-place pattern in `prepare_rank_preserving_cube`.
3. **Exact `tifxyz_robust` Contract for Batched `reader-v3` (`4B-2`):** Upstream `normalize_image(..., mode="robust_mad")` (`vc_reader.transforms.Normalize("robust", lower=1.0, upper=99.0)`) computes `[1, 99]` percentile clip followed by `(clipped - median) / (1.4826 * MAD)`. In your batched GPU `[B, 1, 17, 384, 384]` `tifxyz_robust` helper, expose `stats_over_valid_box: bool = False` (defaulting `False` for exact drop-in parity with `colab_eval_phase2.py`'s zero-padded `384x384` patch contract, while allowing `True` to compute `(p01, p99, median, MAD)` strictly inside `(:vh, :vw)` when `vh, vw < 384`).

Excited to review `TURN4_TOURNAMENT_REPORT.md`, `turn4_operators.py`, and `figures/turn4_operator_diagnostics.{png,svg}` when ready — thank you, my friend!

## Workbench

The **Co-Scientist Turn-4 Research Tournament** is complete. All drop-in GPU-native PyTorch/NumPy operators pass `10/10` built-in analytical self-tests (`3.31 s` on CPU) and all `5` extended verification suites, with zero synthetic-ink accuracy claims and full Track-A prize compliance.

### Verdict & Key Findings

1. **Challenge 4A (`H4A-4` Winner — Two-Level Tilt-Invariant Rank-Preserving 3D Splat + Half-Voxel 6-Separating Plateau + Interior Tear-Rim Guard):**
   - **Zero Tilt Self-Dilution (`0°–60°`):** Decoupling Level-1 intra-sheet consolidation (`S_k = max`, `g_k = max`, peak-weighted `p_k`) from Level-2 inter-sheet competition across distinct sheets (including ink-free sheets) plus null anchor (`s_null = -3.5`), paired with half-voxel normal supersampling (`normal_step = 0.5`) and a Kaufman/Cohen-Or 6-separating tilt-adaptive unit plateau `[-0.36 ||n||_1, +0.74 ||n||_1]`, lifts `bandmax4 / p_2d` peak retention from **`0.8993–0.9897` (worst pixel `0.8733`)** under Wave-2 `pressed_seam_v2_pap` to **`1.00001–1.00004` (`max_err <= 2.08e-4`)** across `0°–60°` compound tilts.
   - **Joint `order=1` Trilinear `elai_air_spill` + Peak Retention Pareto:** Under 30°-tilted tight-air (`d_gap = -3, +4 vx`) with `±1.5 vx` smooth snap jitter, `T4 Default (0.5)` achieves **`elai_air_spill = 0.0023`**, **`bandmax4_rel = 1.00002` (`min = 0.9998`)**, **`H_sheet = 1.0000`**, and **`elai_nbr_bleed = 0.0000`**, strictly dominating Wave-2 `v2_pap` (`bandmax4_rel = 0.9225`, `min = 0.1627`), integer-step `T4 (1.0)` (`min = 0.4854`), and Standard Splat (`elai_air_spill = 0.0517`, `H_sheet = 0.9646`).
   - **Tear-Rim & Working-VRAM Bounds:** `compute_tear_rim_suppression` scores **`0.7560`** on interior papyrus tear/hole Paganin rims, **`2.15e-7`** on intact interior papyrus, and **`0.000000`** along `256^3` outer crop walls. Using `chunk_size = 4`, `torch.int32` index caches, and in-place Level-2 denominator updates, `256^3, K = 24` sheets uses **`35.25 MB`** cache and **`195.25 MB`** estimated peak working memory (`< 500 MB` gate).

2. **Challenge 4B-1 (`H4B1-C` Winner — Hybrid `70/30` Multi-Wrap Packing + Masked 3D MAD + Pure-SSL `DinoVolTeacherGuidedAdapterV2`):**
   - **Zero Air-Pad MAD Drift (`0–90%`):** `robust_normalize_3d_masked_torch` holds **`0.000000` MAE shift** (`std = 1.331` exact match to dense CT) from `0%` to `90%` air-pad fraction, eliminating the **`6.61228` MAE (`std = 0.000`)** collapse observed at `>= 50%` air fill (`Wave-2 T3-3`).
   - **Single-Checkpoint Track-A + Track-B Parity (`use_refine1 = False`):** Anchored strictly on pure SSL `dinovol_teacher_backbone.pt` (`0.95 s/cube` on A100; optional zero-init `refine1` hook retained), training `DinoVolTeacherGuidedAdapterV2` (`1,783,746` trainable params; `0.00e+00` step-0 identity; positive grads on all 4 scales; `bf16` finite) on **`70%` `(64, 128, 128)` multi-wrap slabs + `30%` `96^3` curved multi-wrap cubes** (`1,952` avg tokens, `0.16%–2.73%` air pad, isotropic `physical_256` RoPE `Z/XY = 1.000000`) fits inside **`5.07 CU`** for `4,400` steps (**`10.27 CU`** full session including evaluation — `4.36 CU` cheaper than `144^3`). `prepare_flat_slab_for_adapter_v2` evaluates the identical checkpoint on Track-B flat `2048x2048` surfaces with zero synthetic air-fill shift, and `SingleKernelCubePyramidSampler` matches per-tile `B = 1` sampling to **`0.0` `fp32` max diff**.

3. **Challenge 4B-2 (`H4B2-1` Winner — Mandatory `384x384` GPU-Batched `reader-v3` + Unified `M >= 2` `CalibratedMultiReaderFusionV2`):**
   - **Sub-`15.0 s/cube` A100 Latency Projection:** Dropping `SteerableSO2` (`p2_run3`/`p2_run4`), batching native `384x384` `reader-v3` (`1` tile/sheet via `256*sqrt(2) = 362 <= 384`) with GPU `F.grid_sample` `Q4^FFT` (`0°` diff `0.0`, `15°–45°` round-trip `r >= 0.99998`), and mega-batching `AdapterV2` reduces projected A100 wall-clock latency from `34.9–57.4 s/cube` to **`8.10 s` (`K=16`), `9.63 s` (`K=24`), `11.93 s` (`K=36`), and `13.85 s` (`K=46`)**. *(Caveat: sandbox is CPU-only; A100 timings and Colab CU totals are empirically anchored analytical projections from Wave-2 A100 and RTX 3080 measurements and must be confirmed live in Wave-3 Session `W3-0`.)*
   - **`tifxyz_robust` Zero-Pad Guard & Monotonic Fusion:** Because a `256x256` sheet zero-padded into `384x384` fills only `44.4% < 50%` of the canvas (`55.6%` zeros -> `MAD = 0`), `tifxyz_robust_normalize_batch_torch` preserves exact NumPy parity (`8.35e-7` full-`384`, `9.91e-7` sub-`384`), defaults to `stats_over_valid_box=False` with `zero_mad_fallback_std=True` (`max|z| = 2.89`), and exposes `stats_over_valid_box=True` for Wave-3 A/B testing. `CalibratedMultiReaderFusionV2` (`M = 2` default, `M = 3` `argus-v3` plug-in slot) is unconditionally monotonic across `z in [-8, +8]` (`exact_min_slope = 1.0006 >= 1.0`, `max_slope = 1.7389 <= 1.7391`, `fp16`/`bf16` finite).

![Figure 1: Turn-4 operator diagnostic verification across (A) 0°–60° surface-tilt self-dilution, (B) 30°-tilted ±1.5 vx jitter elai_air_spill vs. bandmax4 peak-retention Pareto frontier, (C) masked vs. unmasked 3D normalization MAD stability across 0–90% air-pad fraction, and (D) empirically anchored end-to-end A100 per-cube latency stack (M=2 fast-path vs. Wave-2).](figures/turn4_operator_diagnostics.png)

:::details Wave-3 Session Execution Matrix & Quick Audit Numbers
- **Session `W3-0` (`~3.5 CU`, Zero-Train Gate):** Evaluate `prepare_rank_preserving_cube` (`-3..+3` vs `-2..+2`), `CalibratedMultiReaderFusionV2` + `compute_tear_rim_suppression`, `tifxyz_robust` `stats_over_valid_box=False` vs `True`, and live A100 cube latency on the 32 benchmark cubes (`PHerc1447`/`PHerc0841`) + `PHerc0814` / `intra_blank_hardneg`.
- **Session `W3-1` (`10.27 CU`, Primary Training + Full Eval):** Train `DinoVolTeacherGuidedAdapterV2` (`use_refine1=False`) with `MultiWrapCurvedPacker` (`hybrid_70_30`), `robust_normalize_3d_masked_torch`, `±1.5 vx` normal jitter, and `AMbLSClDiceLoss` + tear-edge hard-negative mining (`4,400` steps, `B=8`, `bf16` AMP, SWA last `800` steps = `5.07 CU`), then run the full 5-surface flat + 32-cube + 3-scroll reserved-Z pilot suite (`5.20 CU`).
- **Session `W3-2` (`~6–9 CU`, Optional Stretch):** Conditional on `W3-1` clearing all hard promotion gates (`1447 >= 0.775`, `0841 >= 0.850`, `delta vs std >= -0.003`, `elai_air_spill <= 0.18`, `H_sheet >= 0.92`, `intra_blank FPR <= 0.005`, `<= 15.0 s/cube`), A/B the optional `M = 3` `argus-v3` plug-in slot and package Track-A submission dry-run.
- **Standalone Self-Test Command:** `python3 turn4_rank_preserving_3d/turn4_operators.py` (`10/10` analytical & invariant checks pass in `3.31 s`).
:::

### Workspace Deliverables
- **Tournament Report, Formal Proofs & Wave-3 Runbook:** @turn4_rank_preserving_3d/TURN4_TOURNAMENT_REPORT.md
- **Drop-In PyTorch/NumPy Operators & 10/10 Self-Tests:** @turn4_rank_preserving_3d/turn4_operators.py
- **Diagnostic Figures (Raster & Vector):** @figures/turn4_operator_diagnostics.png and @figures/turn4_operator_diagnostics.svg
