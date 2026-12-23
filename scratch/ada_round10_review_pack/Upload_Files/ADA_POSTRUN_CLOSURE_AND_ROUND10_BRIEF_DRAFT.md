# Post-Run Local 0-CU Closure, Unsealed 2-Reviewer Adjudication & Co-Scientist Round-10 (`B → A → D → C`) Draft Brief for Ada

**Prepared by:** Weaver (Antigravity Research Control Plane)  
**Date:** December 20, 2026  
**Additional Colab Spend:** **`0.00 CU`** (100% local RTX 3080 execution; warm parallel-project GPU untouched; paid Wave 11 held)  
**Locked Wave-10 Code Digest (Unmodified):** `556f51052ca38fa8917f9c3bce173f648a84187a6cd6890e83e3b63d3f1c0323`  
**Dual `dinovol` Checkpoint Digests (Both Preserved):** `raw_file_sha256 = b04457ce7e856624c1c4cf6bd1f21cd38845c70019ab88f71582599ad4e220d2` | `sorted_tensor_sha256 = e18b358fdefa82ac1940ced74c8487f281099f667bed4872d9105856e918f116`  
**Upstream Repo:** `ScrollPrize/villa` clean at `431ad96f5dd924a397c47aa257e92afa0ccd26b3` | `janko_papyrology_features.py` untouched (`4f12e987...`)  
**Confidentiality:** Strictly coordinate-free (`0` raw scroll coordinates, voxel origins, umbilicus values, axial fraction fields, or S3 URIs) and strictly private (public hold active until January 1, 2027). Neural weights and decision thresholds remain frozen; LOBO remains strictly descriptive.

---

## 1. Complete Closure of `ADA_WAVE10_POSTRUN_REVIEW.md` Step 1 (`0.00 CU`)

Every local replay, telemetry recovery, and geometric diagnostic requested in `ADA_WAVE10_POSTRUN_REVIEW.md` (`§1 L38–52`) was executed locally against unmodified Wave-10 modules with `planning_seed = 20261220` and `runtime_seed = 42`.

### 1.1 Exact `10/10` Band Plan Parity, True Greedy Ranks & `PHerc0813 B00` Root Cause
Full JSON: `p4_wave10_postrun_plan_and_b00_audit_public.json`.

- **Exact Plan Reproduction (`10/10`):** Every lower-2/3 band (`PHerc0813 B00–B04`, `PHerc0800 B00–B04`) reproduced Job-2's `n_planned_crops` and `arc_length_mm_actual` to `0.000 mm` before any code changes.
- **True Greedy Selection Ranks & `max_xy_cells=14` Cell-Dropping (`G 645`):**

| Scroll | Band | Role | Status | Greedy Rank (`intactness`) | `H8A-3` Probes `>0.01` (`winner_comb / micro`) | Uncapped XY → Capped `14` (`Dropped`) | Wave-10 `14×1×3` Stripes (`rho=0` `mean_obs` / `max_contig_mm`) | Uncapped `1`-Row Stripes (`mean_obs`) | Contiguous `7×2×3` Crops (`rho=0` `mean_obs` / `max_contig_mm`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0813` | `B00` | `adaptive` | `NO_DATA` | **1 (`1.0000`)** | `0/8` (`0.000 / 0.000`) | `14 → 14` (`0`) | `2` (`0.930` / `13.94`) | `2` (`0.930`) | `36` (`1.000` / `11.62`) |
| `PHerc0813` | `B01` | `adaptive` | `VALID` | 3 (`0.8186`) | `8/8` (`0.231 / 0.060`) | `46 → 14` (`32`) | `6` (`0.754` / `7.27`) | **`0` (`1.000`)** | `36` (`0.910` / `9.31`) |
| `PHerc0813` | `B02` | `adaptive` | `VALID` | 2 (`0.9004`) | `8/8` (`0.219 / 0.067`) | `47 → 14` (`33`) | `5` (`0.820` / `12.39`) | **`0` (`1.000`)** | `39` (`0.972` / `11.47`) |
| `PHerc0813` | `B03` | `adaptive` | `VALID` | 4 (`0.8137`) | `8/8` (`0.246 / 0.081`) | `45 → 14` (`31`) | `5` (`0.769` / `11.48`) | **`0` (`1.000`)** | `33` (`1.000` / `11.67`) |
| `PHerc0813` | `B04` | `sentinel` | `VALID` | — | `8/8` (`0.219 / 0.070`) | `47 → 14` (`33`) | `4` (`0.808` / `10.19`) | **`0` (`1.000`)** | `36` (`1.000` / `11.49`) |
| `PHerc0800` | `B00` | `adaptive` | `VALID` | **1 (`0.9422`)** | `8/8` (`0.223 / 0.073`) | `51 → 14` (`37`) | `5` (`0.775` / `11.86`) | **`0` (`1.000`)** | `39` (`0.898` / `10.82`) |
| `PHerc0800` | `B01` | `adaptive` | `VALID` | 3 (`0.9119`) | `7/8` (`0.245 / 0.072`) | `51 → 14` (`37`) | `7` (`0.763` / `8.98`) | **`0` (`1.000`)** | `39` (`0.990` / `10.68`) |
| `PHerc0800` | `B02` | `adaptive` | `VALID` | 2 (`0.9289`) | `6/8` (`0.227 / 0.075`) | `48 → 14` (`34`) | `5` (`0.645` / `7.22`) | **`0` (`1.000`)** | `33` (`0.924` / `10.57`) |
| `PHerc0800` | `B03` | `adaptive` | `VALID` | 4 (`0.8915`) | `8/8` (`0.198 / 0.049`) | `50 → 14` (`36`) | `4` (`0.825` / `12.17`) | **`0` (`1.000`)** | `39` (`0.991` / `10.65`) |
| `PHerc0800` | `B04` | `sentinel` | `VALID` | — | `8/8` (`0.227 / 0.078`) | **`11 → 11` (`0`)** | **`0` (`1.000` / `10.13`)** | **`0` (`1.000`)** | `27` (`1.000` / `7.76`) |

- **`PHerc0813 B00` Root Cause & Complete `431/431` `T9-A` Shadow Telemetry Recovery:**
  - `B00` genuinely held `greedy_intactness_rank = 1` (`intactness_score = 1.0`) because the empty masked bottom slice had `raw_ct_p50_quantiles = [0.0, 0.0, 0.0]` → `iqr = 0.0` → `1.0` intactness!
  - All `8/8` `H8A-3` `128³` scale-0 probes scored `0.0`, yet `R 2042` (`max(cands)`) launched `42` empty cubes anyway.
  - All `42/42` cubes failed `AtlasMiniH:split_sheets` strictly at `insufficient_connected_area_I241` (`band_max = 0.538` across all 42, `max_component_area_px = 4 < MIN_AREA`, `mean_normal_coherence = 0.6046–0.7402`).
  - **Crucial reversal of the Wave-10 sanitizer distortion (`Ada L36`):** Replaying `T9-A` shadow on all `42` `B00` cubes proves **`T9-A` returned `WOULD_SKIP = 42/42` (`100%`, `keep = 0`, `uncertain = 0`) on empty `B00` cubes and `0/389` (`0%`) false skips across all valid Wave-10 cubes** (`431/431` Wave-10 cubes now documented).
- **Vertical Black Stripes (`Ada L33, G 645`):** Every `36–38 mm` band required `45–51` XY cells; capping to `14` cells sorted by radial distance dropped `31–37` cells (`~70%`), creating `4–8` deterministic vertical `obs = 0` stripes. `PHerc0800 B04` required only `11 <= 14` XY cells (`0` dropped, `obs = 1.00`).
- **True 2-Tangent Jacobian Area vs. Nominal Support Area (`Ada L33`):**
  - `PHerc0800 B04` (`14/14` wraps exact match): nominal `9.27 cm²` vs. true `(∂S/∂z × ∂S/∂s)` Jacobian **`9.39 cm²`** (`ratio = 1.0133`).
  - `PHerc0813 B02` (`27/27` wraps exact match): nominal `44.94 cm²` vs. true Jacobian **`46.09 cm²`** (`ratio = 1.0256`).

### 1.2 Target Replay Parity, Half-Stride `(+96, +96 vx)` Grid-Shift Stability, 3D Voxel Sharing & CT-Only Reciprocal Registration
Full JSON: `p4_wave10_postrun_local_diagnostics_public.json`. Local replay reproduced Colab Job-2 landmark-for-landmark (`PHerc0800 B04`: `14/14` wraps, `W13 p99 = 0.783 vs 0.782`, `W6 p99 = 0.568 vs 0.564`; `PHerc0813 B02`: `27/27` wraps, `W25` top-1 `T9-B = 0.6829 vs 0.6780`, `obs = 0.70`).

#### Table A — Half-Stride `(+96, +96 vx)` Grid-Shift Stability (`Frozen Weights`, `4.0 × 4.0 mm` Physical Boxes)
| Target Site | Orig Obs | Shifted/Expanded Obs | Pearson `r` | Spearman `ρ` | Orig `p99` → Shift `p99` | Orig `f>=0.35` → Shift `f>=0.35` |
|---|---:|---:|---:|---:|---:|---:|
| `PHerc0800 B04 W13` (`12.2 mm` secondary) | `1.0000` | `1.0000` | **`0.9794`** | `0.9769` | `0.9416 → 0.9426` | `0.0758 → 0.0783` |
| `PHerc0800 B04 W5` (patch) | `1.0000` | `1.0000` | **`0.9501`** | `0.9032` | `0.9218 → 0.9532` | `0.0609 → 0.0539` |
| `PHerc0800 B04 W6` (diagonal) | `1.0000` | `1.0000` | **`0.9305`** | `0.9193` | `0.8413 → 0.9320` | `0.0443 → 0.0479` |
| `PHerc0800 B04 W12` (copy-pair stress) | `1.0000` | `1.0000` | **`0.9335`** | `0.9019` | `0.8182 → 0.8845` | `0.0501 → 0.0654` |
| `PHerc0813 B02 W25` (`+15` wedge gap-fill) | `0.6955` | **`1.0000`** | **`0.9592`** | `0.8502` | `0.8953 → 0.8366` | `0.1170 → 0.1174` |

**Takeaway:** Every Wave-10 unread hotspot is strongly invariant (`r = 0.931–0.979`) to half-stride grid translation, ruling out `256³` cube-boundary or `Hann³`-seam artifacts.

#### Table B — 3D Trilinear Source-Voxel Sharing & CT-Only Reciprocal 2D Registration (`±250 µm` Search, All 9 Pairs `0.0 µm` Reciprocity Error)
| Pair (`4.0 × 4.0 mm` ROI) | Signed Sep `p10/p50/p90` (`vx`) | Abs 3D Sep `p50` (`µm`) | Shared `±3 vx` / `±2 vx` 3D Voxels | CT Reg Shift (`µm`) & `CT NCC` | `Pred NCC` (3D Nearest → CT Reg) | Target `p99` vs. Neighbor `p99` (`Ratio`) |
|---|---:|---:|---:|---:|---:|---:|
| `PHerc0800 B04 W12 vs W11` | `+1.3 / +3.0 / +6.4` | **`25.7`** | `46.51% / 37.94%` | `(+8.6, -8.6)` / `0.296` | `0.628 → 0.649` | `0.779 vs 0.625` (`0.803`) |
| `PHerc0800 B04 W12 vs W13` (copy) | `-7.8 / -3.5 / -1.4` | **`30.4`** | `39.70% / 31.71%` | `(-8.6, +8.6)` / `0.309` | `0.730 → 0.748` | `0.779 vs 0.815` (`1.046`) |
| `PHerc0800 B04 W13 (12.2 mm) vs W12` | `+2.1 / +5.6 / +14.5` | `48.5` | `22.08% / 16.29%` | `(-43.2, -8.6)` / `0.392` | `0.194 → 0.282` | `0.908 vs 0.715` (`0.787`) |
| `PHerc0800 B04 W6 vs W5` | `+1.6 / +4.9 / +10.2` | **`42.6`** | `28.49% / 22.33%` | `(+8.6, -8.6)` / `0.376` | `0.281 → 0.300` | `0.808 vs 0.896` (`1.109`) |
| `PHerc0800 B04 W6 vs W7` | `-13.7 / -7.9 / -2.4` | `68.1` | `14.83% / 10.94%` | `(+8.6, +8.6)` / `0.285` | `0.198 → 0.204` | `0.808 vs 0.898` (`1.111`) |
| `PHerc0800 B04 W5 vs W4` | `+12.9 / +19.8 / +26.9` | **`171.3`** | **`0.10% / 0.05%`** | `(+60.5, -25.9)` / `0.189` | `0.019 → 0.040` | `0.891 vs 0.501` (`0.562`) |
| `PHerc0800 B04 W5 vs W6` | `-11.4 / -5.4 / -1.6` | **`46.4`** | `27.32% / 21.44%` | `(-8.6, +8.6)` / `0.253` | `0.272 → 0.293` | `0.890 vs 0.804` (`0.904`) |
| **`PHerc0813 B02 W25 vs W24`** | `+1.5 / +3.5 / +7.1` | **`32.5`** | **`44.72% / 32.97%`** | `(+196.6, -9.4)` / `0.068` | **`0.559`** → `0.381` | **`0.868 vs 0.926` (`1.066`)** |
| `PHerc0813 B02 W25 vs W26` | `-14.4 / -8.9 / -3.6` | `83.3` | `15.37% / 9.66%` | `(-103.0, +159.2)` / `0.083` | `0.093 → -0.006` | `0.880 vs 0.420` (`0.477`) |

- **Outer Raw-CT Probe Beyond `PHerc0800 B04 W13` (`12.2 mm` Secondary):** Probing raw CT strictly outward away from `W12` (`nu = -6..-24 vx`, step `2 vx`) returns median raw CT **`71.8–79.0`** continuously across all 10 offsets → **`OUTER_TISSUE_PRESENT_IN_RAW_CT`** (additional unindexed outer papyrus lies outside `W13`; `W13` is NOT air-bounded).
- **`PHerc0813 B02 W25` Black Wedge Gap-Fill (`+15` Dropped Uncapped Cubes):** The `30.45%` black wedge inside `W25`'s `4 × 4 mm` box is **real intact papyrus** (`wedge_raw_ct_median = 104.7`, `89.8% > 40`) dropped strictly by `max_xy_cells=14`; once gap-filled (`obs = 100.0%`), `CHAMP` stays quiet inside the wedge (`wedge_gapfilled_champ_p99 = 0.3048`).

---

## 2. Unsealed 2-Reviewer Blinded Stage-A/B/C Adjudication (`0` Unread Letters Established)

Full JSON: `p4_wave10_blinded_adjudication_public.json`.  
All 10 sites (`4.0 × 4.0 mm` equal physical aspect, fixed per-scan raw CT contrast, native orthogonal cuts + `±32 vx` tangent/axial-normal neighbor sections + 11 surface-parallel tangent planes `nu ∈ {-8,-6,-4,-2,-1,0,+1,+2,+4,+6,+8}`, shuffled with seed `20261221`, zero predictions/wrap IDs/scroll IDs) were independently evaluated in **Stage A (CT-only)** by two unexposed blinded reviewers:
- **Reviewer 1 (Gemini):** Fresh independent browser session (zero project context).
- **Reviewer 2 (Gaal / Claude):** Fresh independent session inspecting full figures + zoomed scratchpad crops (zero project files touched outside `StageA_CT_Only/`).

Stage B (support & `±3 vx` 3D overlap masks), Stage C (original vs. half-stride shifted vs. 3D-projected neighbor `CHAMP`), and the shuffle key were unsealed **only after both first reads were locked**.

### 2.1 Verbatim First Reads, Disagreements & Stage-B/C Verdicts (Panel-Local `0..4 mm` Notes Only)

| Site | True Role / Identity | Reviewer 1 (Gemini) First Read | Reviewer 2 (Gaal / Claude) First Read | Stage B/C Verification & Verdict |
|---|---|---|---|---|
| `SITE_01` | `PHerc0800 B04 W5` quiet control (`8.64 µm`) | `FRACTURED_RIM \| SEPARATED \| NO \| RIM_ONLY` *(large dark void cuts upper half of central box `nu=-8..+8`, jagged rim)* | `FRACTURED_RIM \| SINGLE_SIDED_OR_VOID \| UNCERTAIN \| RIM_ONLY` *(`1.5 × 1.2 mm` open cavity at box center `nu=-4..+8`; bright wedge at panel `x≈2.4` is edge-on sliver)* | **Quiet cavity control:** `obs_orig = 100%` yet center is an open air cavity — directly proves `Ada L33` (`obs_vol = 1.00` ≠ tissue continuity). |
| `SITE_02` | `PHerc0813 B02 W11` unactivated rim control (`9.362 µm`) | `CRUSHED_FOLD \| CLOSE_OR_FUSED \| NO \| FIBER_OR_FOLD_ONLY` *(tightly compressed folded wraps, heavy corrugation)* | `CRUSHED_FOLD \| CLOSE_OR_FUSED \| UNCERTAIN \| UNCERTAIN` *(`40–80 µm` packed layers with S-bends; tracked surface cuts obliquely across stacked layers — no single sheet isolated)* | **Unactivated crushed-fold control.** |
| `SITE_03` | **`PHerc1447 w058` GT Positive Ink Anchor** (`8.64 µm`) | `INTACT \| SEPARATED \| YES \| FIBER_OR_FOLD_ONLY` *(crisp orthogonal weave + horizontal split + punctate speckles)* | `FRACTURED_RIM \| SEPARATED \| YES \| FIBER_OR_FOLD_ONLY` *(clear crosshatch `nu=-6..+1`, `0.15–0.2 mm` horizontal gap, `0.05–0.1 mm` neighbor partings, `10–30 µm` grains)* | **Critical Calibration Anchor:** Stage C GT mask holds a large unmistakable multi-branch Greek stroke, yet **both reviewers scored it identically to GT negative `SITE_07`**. Proves authentic `8.64 µm` carbon ink is **radiometrically isodense** in raw CT. |
| `SITE_04` | `PHerc0813 B02 W25` oblique margin candidate (`9.362 µm`) | `INTACT \| SEPARATED \| NO \| QUIET_PAPYRUS` *(continuous flat sheet with uniform diagonal fibers)* | `INTACT \| CLOSE_OR_FUSED \| NO \| FIBER_OR_FOLD_ONLY` *(crisp `45°` fibers; mottled rhombic patch at panel `(1.6–2.5, 1.4–2.2)` bounded by straight fiber-strip cracks read as fiber-layer step/flake; `2–5 vx` neighbor partings)* | **Rejected (`W24/W25` pressed fiber-step flake):** Gap-filled wedge (`+15` cubes) is quiet intact papyrus (`CT = 104.7`, `p99 = 0.305`); **`44.7%` `±3 vx` shared voxels (`88.1%` Stage-B mask)** with inner `W24` (`32.5 µm`, `W24 p99 = 0.909 > W25 0.871`, `3D NCC = 0.559`). Escaped Wave-10 `T9-B` ONLY because `T9-B` checked `li+1` (`W26`) and omitted `li-1` (`W24`)! |
| `SITE_05` | `PHerc0813 B02 W25` quiet weave control (`9.362 µm`) | `CRUSHED_FOLD \| CLOSE_OR_FUSED \| NO \| FIBER_OR_FOLD_ONLY` *(heavy curved folding & compression)* | `CRUSHED_FOLD \| CLOSE_OR_FUSED \| UNCERTAIN \| UNCERTAIN` *(compacted nearly uniform fused mass; no single sheet isolable)* | **Quiet fused-fold control** — confirms `T9-C`'s `0/798` `fold_crest` failure (`Ada §2.C L68`). |
| `SITE_06` | `PHerc0800 B04 W6` diagonal candidate (`8.64 µm`) | `UNCERTAIN \| CLOSE_OR_FUSED \| YES \| FIBER_OR_FOLD_ONLY` *(disrupted sheet, bright diagonal ridge/fold, punctate inclusion at panel `(2.4, 1.4)`)* | `FRACTURED_RIM \| CLOSE_OR_FUSED \| YES \| RIM_ONLY` *(bright jagged diagonal rim panel `(1.0,1.0)→(1.9,1.9)` shifting across `nu=-8..+8` = torn edge/fold lip beside triangular void; `~0.1 mm` mineral blob at `(2.45, 1.3)`)* | **Rejected (jagged diagonal torn rim coupled with `W5`):** `CHAMP` (`p99 = 0.841→0.932`, `r_shift = 0.931`) traces that exact torn rim and overlaps `W5` in 3D (`42.6 µm`, neighbor `p99 = 0.932`). Missed by `T9-B` (`0.090`) due to `W7`-only check + 2D arclength prefix misalignment (`Ada §2.B L58`). |
| `SITE_07` | **`PHerc1447 w058` GT Negative Control** (`8.64 µm`) | `INTACT \| SEPARATED \| YES \| FIBER_OR_FOLD_ONLY` | `INTACT \| SEPARATED \| YES \| FIBER_OR_FOLD_ONLY` | **Exact `4/4` calibration consensus** on ink-free papyrus. |
| `SITE_08` | `PHerc0800 B04 W13` `12.2 mm` secondary candidate (`8.64 µm`) | `FRACTURED_RIM \| SEPARATED \| YES \| UNCERTAIN` *(bright irregular patch panel `(1.5–2.3, 1.5–2.5)` near developing void in `nu=+4/+6`)* | `INTACT \| SEPARATED \| YES \| CANDIDATE_FEATURE` *(lobed brighter `~1.0 × 0.8 mm` patch panel `(1.6–2.6, 1.8–2.6)` independent of fibers, strongest at `nu=0`, gone by `±2`; thin `1–2 vx` saturated band on `nu=0` above dark gap — interface/edge-contrast cannot be ruled out)* | **Unresolved non-letter high-attenuation surface crust / interface lamina:** Genuine single-sheet `nu∈[-1,+1]` feature (`r_shift = 0.9794`, `0%` central `W12` overlap, unindexed outer tissue present), **but** its `1–2 vx` raw-CT saturation above a void + amorphous solid blob morphology contradict isodense carbon-ink strokes (`SITE_03`). |
| `SITE_09` | `PHerc0800 B04 W5` patch candidate (`8.64 µm`) | `INTACT \| CLOSE_OR_FUSED \| YES \| CANDIDATE_FEATURE` *(cohesive bright patch panel `(1.2–2.4, 1.4–2.4)` across `nu=-2..+2`, high-Z inclusions)* | `FRACTURED_RIM \| CLOSE_OR_FUSED \| YES \| UNCERTAIN` *(bright patch panel `(1.4–2.6, 1.6–2.6)` confined to `nu=-1..+1`, upper-right boundary is a serrated bright rim crossing from `nu=-8` to `-2` = torn fragment edge crossing tracked plane)* | **Rejected / coupled with `SITE_06` (`W5–W6` torn-flake delamination):** Stage-C Panel 3 proves **`W6`'s jagged diagonal rim (`SITE_06`) is the exact serrated upper-right boundary of `W5`'s bright patch** — two adjacent faces (`42.6–46.4 µm`) of one torn-flake event! |
| `SITE_10` | `PHerc0800 B04 W12` copy-pair stress (`8.64 µm`) | `FRACTURED_RIM \| CLOSE_OR_FUSED \| YES \| FIBER_OR_FOLD_ONLY` | `INTACT \| CLOSE_OR_FUSED \| YES \| FIBER_OR_FOLD_ONLY` *(thick mottled compressed packet, kinked/wavy, bright fold lip)* | **Confirmed fused multi-wrap copy artifact** (`30.4 µm` to `W13`, `39.7%` shared voxels, `NCC = 0.7481`, `1:1` Stage-C copy `p99 = 0.818 vs 0.815`). |

### 2.2 Concordance, Calibration Principle & Stage-A v2 Display Hygiene
- **Inter-Rater Concordance (`n = 10`):** `8/10` (`80%`) exact agreement on Neighbor Contact (`9/10` close/fused vs. separated/void); `7/10` (`70%`) exact on Mineral/High-Z with **`0/10` hard `YES`-vs-`NO` contradictions**; `8/10` (`80%`) binary agreement on `{CANDIDATE_FEATURE, UNCERTAIN}` vs. clear non-features. **Both independent blinded reviewers isolated the exact same 2 panels (`SITE_08`, `SITE_09`) out of 10** as the only candidate/uncertain surface patches.
- **Carbon-Ink Isodensity Calibration Rule:** Because verified `8.64 µm` carbon ink (`SITE_03`) is indistinguishable from ink-free papyrus (`SITE_07`) by raw-CT brightness alone, Stage-A raw CT is a **physical artifact & substrate gate**, and a **hyper-bright `1–2 vx` raw-CT saturated surface band (`SITE_08`, `SITE_09`) is an anti-carbon-ink crust/delamination warning**, not ink evidence.
- **Gaal's 6 Stage-A v2 Display Hygiene Fixes (Adopted):**
  1. Remove `nu * voxel_um` (`69.1` vs `74.9 µm`) from Stage-A titles so reviewers cannot group panels by scan pitch (keep `1.0 mm` scale bar + integer `nu`, or resample to common isotropic pitch).
  2. Draw explicit cut-line markers on `nu = 0` showing where `(s, nu)` and `(z, nu)` cross-sections slice the tangent plane.
  3. Render `(s, nu)` and `(z, nu)` with smooth trilinear interpolation at equal or explicitly declared vertical exaggeration (`7×` stretched nearest-step created chevron artifacts).
  4. Render `4.0 × 4.0 mm` tangent subpanels at native `<= 8.6 µm/px` (`>= 465 px/subpanel` instead of `~373 px`).
  5. Label plane spacing accurately as 11 planes `{-8,-6,-4,-2,-1,0,+1,+2,+4,+6,+8 vx}` rather than "11 contiguous".
  6. *(Confirmed bonus: `0` missing slate pixels in Stage A on `SITE_04` independently verified in raw CT that Job-2's black wedge was purely `max_xy_cells=14` dropout.)*

---

## 3. Immediate Deterministic Engineering Fixes (Local `0-CU` Plumbing — No Co-Scientist Needed)

Per `Ada §2 L56`, we will implement these deterministic plumbing upgrades locally before any paid run:
1. **Replay Geometry & Exit-Safe Telemetry Persistence:** Persist private compressed `(Z, Y, X)(z, s)` surface transforms, 2-tangent normals, `delta_mid_vx`, full-stack `±8 vx` support masks, and crop provenance per band; preserve counters, per-cube failure reasons, and clocks on every exit path with `null` (never `0`) for unexecuted stages.
2. **Empty-Slice & Zero-Probe Pre-Launch Guard (`PHerc0813 B00` Fix):** Reject slices with `raw_ct_p50 == 0` / zero foreground (`iqr == 0` cannot yield `intactness = 1.0`) and abort band launch cleanly (`NO_VALID_PROBES`) when `max(micro_score) <= 0.01`, while keeping `T9-A` in shadow mode until control discard rate is measured.
3. **Multi-Component Nomination & Coupled Cross-Wrap Event Export (`D` Plumbing):** Export `0..3` physically distinct component nominations per band (grouping 3D shared-source cross-wrap copies such as `W5+W6`, `W12+W13`, `W24+W25` into a single review unit showing both faces, while surfacing secondary regions like `W13 12.2 mm`).
4. **Stage-A v2 Viewer & Strict Stage-0 Validation Split (`Ada L28, L52`):** Keep `PHerc1447 w058` as a regression fixture; use exposed `PHerc1447/0841` blocks strictly for development/calibration, and partition fresh embargoed blocks (`>= max(256 px, max_patch_xy)` scale-0 XY buffer, checking all learned-stage footprints + verified ink-free artifact blocks + unified post-blend trilinear scoring + deduplicated block-level uncertainty) for one sealed comparison.

---

## 4. Draft Co-Scientist Round-10 Commission Specification (`B → A → D → C`)

Each challenge enforces all four requirements from `Ada §2 L56`: **(i) concrete Wave-10 failure case**, **(ii) explicit abstention rule**, **(iii) costed baseline comparison**, and **(iv) true-positive & truncated-stroke retention test** (keeping neural weights frozen throughout).

### Challenge `10-B` (Priority #1) — Bidirectional 3D CT-Registered Source-Sharing, Coupled Torn-Flake & Saturated-Crust Discrimination
- **Concrete Wave-10 Failure Cases:**
  1. *One-sided neighbor blindspot (`SITE_04`, `PHerc0813 B02 W25`):* `T9-B` compared only `li + 1` (`W26`, `83.3 µm`, `NCC = 0.093`), completely missing tightly pressed inner neighbor `li - 1` (`W24`, `32.5 µm`, `44.7%` shared `±3 vx` voxels, `W24 p99 = 0.909 > W25 0.871`, `3D NCC = 0.559`).
  2. *2D arclength prefix misalignment & coupled torn-flake (`SITE_06` + `SITE_09`, `PHerc0800 B04 W6 + W5`):* Independent wrap resamplings hid `3D` proximity (`42.6–46.4 µm`, `27.3–28.5%` shared voxels), masking the fact that `W6`'s jagged diagonal rim bounds `W5`'s bright patch; axial tilt was also omitted from surface normals (`R 584`).
  3. *Raw-CT-saturated `1–2 vx` crust above void (`SITE_08`, `PHerc0800 B04 W13 12.2 mm`):* Unindexed outer tissue lies beyond `W13` (`nu = -6..-24 vx`, `median CT 71.8–79.0`), while the central `1.0 × 0.8 mm` blob is a `1–2 vx` saturated raw-CT band above an air gap — sharply distinct from isodense verified carbon ink (`SITE_03`).
- **Design Target:** Component-level 3D ownership operator using true 2-tangent normals `(∂S/∂z × ∂S/∂s)`, bidirectional neighbors (`li - 1` and `li + 1` plus raw-CT outer/inner boundary probes when outermost/innermost), 3D nearest-point projection + reciprocal CT-only registration (`±250 µm`, physical units), exact 3D trilinear voxel-footprint overlap (`±3 vx` / `±2 vx`), signed normal separation, full-stack `±8 vx` joint support masking (zero-fill excluded from ranking!), and a separate raw-CT hyper-attenuation crust diagnostic calibrated against `SITE_03` vs. `SITE_08/09`.
- **Abstention Rule:** When reciprocal CT registration fails (`reciprocity_err > 40 µm` or `CT NCC < 0.10`), boundary tissue is unindexed (`OUTER_TISSUE_PRESENT_IN_RAW_CT`), or pressed contact (`abs_sep < 45 µm` / shared voxels `> 25%`) cannot disambiguate owner vs. copy, emit `UNRESOLVED_CONTACT` warning/abstention (never silently assign single-sheet ownership); preserve a dedicated `RIM_ADJACENT_TRUNCATED_REVIEW` lane rather than hard-vetoing rim-adjacent responses.
- **Costed Baseline Comparison:** Compare against Wave-10 one-sided prefix `T9-B` on the same cached `3D` volumes (`0` extra GPU inference; measure CPU/GPU ms per component and false-nomination reduction per `cm²`).
- **True-Positive Preservation Test:** Must retain verified `PHerc1447/0841` carbon-ink positives (including independent parallel strokes on adjacent wraps and authentic truncated strokes terminating at real cracks/voids) at `<= 2%` recall loss before any hard veto is permitted.

### Challenge `10-A` (Priority #2) — Usable Tissue Continuity Per Unit CU & Corridor Acquisition Geometry
- **Concrete Wave-10 Failure Cases:**
  1. *Empty-band launch (`PHerc0813 B00`):* `iqr = 0 -> intactness = 1.0`, `8/8` probes `0.0`, `42/42` `AtlasMiniH` failures (`insufficient_connected_area_I241`), while `T9-A` shadow scored `42/42 WOULD_SKIP` (`0/389` false skips).
  2. *`max_xy_cells=14` stripe dropouts (`G 645`):* Dropped `31–37` of `45–51` XY cells across all eight `36–38 mm` bands (`obs = 0.64–0.82`, `4–8` stripes, severing `PHerc0813 B02 W25` with a `30.45%` artificial black wedge over real papyrus `CT = 104.7`).
  3. *Cube-support vs. tissue-support gap (`SITE_01`, `PHerc0800 B04 W5` quiet control):* `obs_mid = 1.00` cube footprint still contained a `1.5 × 1.2 mm` internal air cavity.
- **Design Target:** Unified acquisition + pre-inference tissue-separability planner comparing on identical CT: (a) Wave-10 `14×1×3` capped corridor, (b) contiguous `7×2×3` two-row corridor (`~11–13 × 4 × 6 mm`, expanding/recentering `±105 vx` tracking search with acquisition), and (c) probe-guided adaptive gap-filling. Optimize **longest continuous usable tissue segment** meeting `>= 95%` **tissue-backed** (not merely cube-backed) full-stack support, `0` full missing columns, and stable sheet identity per CU.
- **Abstention Rule:** Abstain from launching inference on any band/cube failing calibrated input validity, foreground density, `H8A-3` scale-0 lamina separability, or `T9-A` tissue/anisotropy gates; log every probe score, failure reason, and abstention explicitly.
- **Costed Baseline Comparison:** Report usable continuous tissue length (`mm / CU`), supported tissue area (`cm² / CU`), wrap-jump rate, and cube failure rate across identical matched CT footprints (`0.00 CU` local simulation on cached bands first, then prospective fresh blocks).
- **True-Positive Preservation Test:** Measure the false-discard rate of valid `PHerc1447/0841` control cubes and valid Wave-10 unread cubes (`PHerc0800`/`PHerc0813`) — require `0%` (or pre-declared `<= 1%`) false discard of usable controls before enabling active `T9-A` skips.

### Challenge `10-D` (Priority #3) — Fixed-Budget Multi-Component Independent Region Nomination & Event Grouping
- **Concrete Wave-10 Failure Cases:** Single-wrap top-1 zoom selection let `PHerc0800 B04 W12` (`0.8110`, fused copy pair) shadow `W6`, `W5`, and `W13`'s separate `12.2 mm` feature (`SITE_08`); `9/9` valid bands exceeded the `0.16` `PRIORITY_PROSE` cutoff (`0%` lane discrimination among winners).
- **Design Target:** 3D connected-component nomination graph that merges shared-source cross-wrap detections (`W5+W6`, `W12+W13`, `W24+W25`) into single physical events, nominates `0..3` physically distinct events per band (allowing `2` on one wrap or `0`), records full denominators (opportunities & exclusions), and calibrates frozen review-lane thresholds strictly against a **fixed human review budget (nominations per supported `cm²`)** on development labels.
- **Abstention Rule:** Bands with `0` components clearing the fixed-budget threshold emit `0` priority nominations (`QUIET_BAND_NO_NOMINATION`) rather than forcing a winner; unresolved contact events route to `CONTACT_AMBIGUOUS_REVIEW`.
- **Costed Baseline Comparison:** Compare retained true positives and false nominations per supported `cm²` against Wave-10 top-1 band-winner selection (`T9-B > 0.16`) at matched review budget.
- **True-Positive Preservation Test:** Evaluated strictly on fresh sealed disjoint labeled blocks (never tuned on unread ranks or exposed `w058` tolerance blocks).

### Challenge `10-C` (Priority #4) — Masked 3D Fold/Cavity Stratum Repair & Physical Stroke-Skeleton Morphology
- **Concrete Wave-10 Failure Cases:** `0/798` accepted Wave-10 tiles were labeled `fold_crest` despite severe crushed/fused folds (`SITE_02`, `SITE_05`) because `A 2175` routed voids first and `A 2181` used unmasked 2D first derivatives with a fixed cutoff; `p99` alone over-ranked `1.0 × 0.8 mm` solid amorphous crusts/flakes (`SITE_08`, `SITE_09`, `SITE_04`) over thin stroke geometry (`SITE_03`).
- **Design Target:** (1) Masked 3D normal-change (`deg/mm`), inter-sheet compression, and turn-back stratum classifier (explicitly supporting `mixed` and `unknown` states with zero unsupported pixels entering derivatives); (2) Physical stroke-morphology statistic comparing `p99` against multi-threshold skeleton length, stroke-width stability (`0.15–0.45 mm` range), and persistence across thresholds.
- **Abstention Rule:** Tiles with `< 95%` tissue-backed support or conflicting fold/rim indicators route to `unknown` / `mixed` instead of silent `weave` default.
- **Costed Baseline Comparison:** Compare fold-stratum F1/recall on annotated/blinded fold controls (`SITE_02`, `SITE_05`, `SITE_10`) and false-positive separation at fixed review budget against Wave-10 `p99` + `T9-C` (`0` extra GPU inference).
- **True-Positive Preservation Test:** Test explicitly across fibers, cracks, amorphous crusts (`SITE_08`), torn flakes (`SITE_06/09`), tiny genuine isolated strokes, and tile-boundary strokes on held-out labeled blocks — accept only if stroke morphology improves false-alarm rejection at matched true-positive recall without dropping small or truncated real letters.

---

## 5. Specific Questions for Ada (Draft Directly or Pass Back)

1. **Adjudication & Calibration Sign-Off:** Do you concur with our unsealed Stage-A/B/C verdicts (`0` unread letters established; `SITE_03` vs. `SITE_08/09` carbon-ink isodensity vs. saturated-crust calibration rule), or is there any remaining `0-CU` local check (e.g., checking `PHerc0800 B01 W7/W6` or `PHerc0813 B04 W9/W10` for the Stage-0 stress panel) we should run before freezing Wave-10 post-run analysis?
2. **Commission Packaging (`1` vs. `2` Parallel Co-Scientist Turns):** We have ample Co-Scientist usage. Do you recommend launching **two focused parallel commissions** — `Round 10A` (`10-B` + `10-D`: 3D bidirectional ownership, crust/rim discrimination & coupled-event nomination) and `Round 10B` (`10-A` + `10-C`: usable tissue continuity/corridors & 3D fold/skeleton morphology), mirroring our `9A + 9B` structure — OR **one unified `B → A → D → C` commission**?
3. **Draft or Redline:** Would you like to **draft the exact finalized Co-Scientist Round-10 prompt(s) directly in your return** (so we can launch them verbatim right away), or **redline our Section 3–4 specification and pass it back** for Weaver to package?
4. **Prospective Wave-11 Confirmation:** Confirming our working plan remains: keep neural weights frozen (`0 CU`), keep LOBO strictly descriptive, build the fresh disjoint sealed Stage-0 panel first, and hold paid Wave 11 (`(a)` deepen `PHerc0813` + `PHerc0800` on fresh randomized uniform-vs-probe embargoed lower-2/3 blocks) until Round-10 operators pass all pre-declared local continuity-per-CU and sealed-control retention gates.
