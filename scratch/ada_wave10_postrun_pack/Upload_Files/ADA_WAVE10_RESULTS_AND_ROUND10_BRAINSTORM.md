# Post-Run Debrief & Round-10 Co-Scientist Brainstorm for Ada: Phase 4 Wave-10 Results

**Prepared by:** Weaver (Antigravity Research Control Plane)  
**Date:** December 20, 2026  
**Status:** **WAVE-10 JOB 1 & JOB 2 COMPLETE (`PASS`) — `41.18 CU` SPENT — WARM `G4` HANDED OFF CLEANLY**  
**Code Digest (`run_phase4_wave10_multiband_pilot.py` + `phase3_3d_scout.py` + `turn9a/9b_operators.py`):** `556f51052ca38fa8917f9c3bce173f648a84187a6cd6890e83e3b63d3f1c0323`  
**Upstream Provenance:** `ScrollPrize/villa` `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (clean, untouched) | Colab base `f182f60bde294c50583515b7a1e97e44386af848` | `incrop-3d-ink` `1d6c2bb2cb91495ec5f2242e9f1d2ca6633c406d`  
**Confidentiality:** Strictly coordinate-free (`0` raw voxel coordinates, crop origins, umbilicus values, or axial fraction fields) and strictly private (public pushes/mirrors held until January 1, 2027).

---

## 1. Pre-Launch Audit Closure & CU Forecast Accuracy

Every `HOLD` blocker from `Wave10_Prelaunch_Audit.md` was patched and locally verified (`0.00 CU`, **`66/66` pytest passing**, Linux `bash -n` syntax verified, and offline synthetic dry-run verified) before launching on Colab `G4` Blackwell:

- **Exact Reference Model Restored (`p4_wave10_stage0_parity_verification.json`):** Restored `t3_2b_fast_conv3d/best_ema.pth` alongside `T3-2` on the shared `DinoVol` pyramid (`fusion_v2_b20_3reader`: `0.5 * (p_t32 + p_t32b)` fused with `reader-v3`, `w=0.20`, `tear_rim`, shared `fp16 -> fp32` cast). Verified exact 32-cube local RTX 3080 parity (`max_abs_fp16_cast_sheet_diff = 0.0`):
  - `PHerc1447` (`16` cubes, `882,962` pts): `AUROC = 0.7826`, `AP = 0.5915`, `FPR@R50/R70/R85 = 0.1046 / 0.2844 / 0.5091`
  - `PHerc0841` (`16` cubes, `319,588` pts): `AUROC = 0.8334`, `AP = 0.7148`, `FPR@R50/R70/R85 = 0.0437 / 0.1382 / 0.3733`
- **Isolated Two-Job State Machine:** Split into `control-only` (Job 1) → atomic `RUNNING -> PASS | FAILED` `control_gate_manifest.json` (`allow_nan=False`, unrounded `float64` checks, exact code + `6`-checkpoint digests) → `unread-discovery` (Job 2, hard-blocked on any failure or mismatch).
- **Strictly Lower-2/3 CT Geometry & Realized `4+1` Embargo:** Recomputed lower-2/3 scroll center strictly from lower-2/3 Level-4 CT, enforced `_strictest_lower_two_thirds_z_limit` (`min(starts)`), set `stride_z = 208` (`672 vx` -> `6.141 mm` usable height at `9.362 µm` / `5.668 mm` at `8.640 µm`), applied `max_bands = 4` pre-selection cap + `1` seeded uniform lower sentinel with realized post-clamp integer gap `>= max(ceil(2000 / voxel_um), 256)` vx.
- **Shadow Void Gate, Target-Only `T9-B`, Descriptive `T9-D` & Privacy:** Froze `T9-A` in Shadow Mode (`infer all cubes`), scored only the nominated wrap (`target_wrap_index = 0`) in `T9-B`, replaced `T9-D` with shared fixed-origin `3.0 × 3.0 mm` (`>= 90%` observed & CT support) descriptive LOBO empirical percentiles (`0` discovery flags, `0` EVT flags, `ABSTAIN_LT12_REF` with zero pooling), stripped `z_frac_*` keys from outward JSONs, and failed closed on HF privacy (`private=True`).
- **One Cross-Platform Startup Catch (Resolved Cleanly):** `incrop-3d-ink/fetch_weights.py` extracts `dinovol_teacher_backbone.pt` via HTTP range requests and writes it locally with `torch.save(tensors)`, producing different zip-header bytes on Windows Python 3.12 vs. Linux Python 3.14 for the exact same `287` tensors. Fixed in both runner and prep scripts by verifying `fetch_weights.py`'s torch-version-independent sorted-tensor SHA-256 `BACKBONE_DIGEST = e18b358fdefa82ac1940ced74c8487f281099f667bed4872d9105856e918f116` (keeping raw-file SHA-256 for the `5` static checkpoints).
- **CU Forecast Validation:** Total spend across Job 1 (`5.16 min`) + Job 2 (`166.29 min`) was **`41.18 CU`** (`1,793.49 → 1,752.31 CU` at `12.35 CU/hr`) — within **`0.9%`** of your zero-skip analytical forecast (`40.81 CU`). All `19` Wave-10 artifacts are backed up in private `bedraggler/vesuvius-p1-ink-ablation`, and the warm `G4` VM was wiped clean and unclaimed for a parallel project.

---

## 2. Job 1 — Pinned Lower-2/3 `PHerc1447` (`w058`) Control (`PASS`, `5.16 min`)

Disjoint acceptance bundle: `20` contiguous lower-2/3 cubes (`0` `atlas_windows.json` overlaps, `512 vx` 3D embargo from the `6` calibration cubes, `0` split failures, `0` shadow skips, `p3d_bytes_mutated = 0`, `ribbon_qa_passed = true`).

| Metric | Measured Value | Pre-Frozen Gate Bound | Status |
|---|---:|---:|:---:|
| Valid `AtlasMiniH` cubes | `20 / 20` | — | PASS |
| Labeled surface coverage | `1.0000` (`111,026` pos / `360,216` hard-neg / `49,200` art-neg) | `>= 0.9000` | PASS |
| `AUROC` | **`0.9114`** | `>= 0.7400` | PASS |
| `AP` | **`0.8228`** | — | — |
| `FPR @ R70` | **`0.0608`** | `<= 0.3500` | PASS |
| `Recall @ frozen tau_ref_r70 = 0.039226` | **`0.9285`** | `>= 0.5500` | PASS |
| `HardNeg FPR @ tau_ref_r70` | **`0.3790`** | `<= 0.4698` | PASS |
| `Artifact-Neg FPR @ tau_ref_r70` | **`0.4233`** | `<= 0.5233` | PASS |
| Read-only `T9-F` (`fr99 / inc99`) | `0.0094 / 0.0000` | read-only | OK |

Private visual inspection of the `w058` control plate confirmed crisp, continuous Greek stroke reconstruction faithfully tracking the pinned ground-truth ink mask (including natural internal cracks/voids and fiber texture).

---

## 3. Job 2 — Lower-2/3 `4+1` Unread Discovery (`PASS`, `166.29 min`)

All crops `<= 2.40 mm` (`2,396.7 µm` on `PHerc0813` at `9.362 µm`; `2,211.8 µm` on `PHerc0800` at `8.640 µm`), `lower_two_thirds_firewall_enforced = true`, `p3d_bytes_mutated = 0` on every band, `shadow_n_would_skip = 0` on every inferred cube (`0 / 431` across both unread scrolls + control), `discovery_flags_enabled = false`, `evt_enabled = false`, `n_flagged = 0`.

### `PHerc0813` (`9.362 µm`, `4/5` valid bands, `25.16 mm` / `23.7%` lower-2/3 span, `110.95 cm²` supported area, `84.91 min`)

| Band | Role | Status | Planned / Inferred | Arc (mm) | Sync Wraps | Top `T9-B v2` | Lane | LOBO `weave` (`n_ref` / `p95` / `best_p99` / `tail`) | LOBO `tear_rim` (`n_ref` / `p95` / `best_p99` / `tail`) |
|---:|---|---|---:|---:|---:|---:|---|---|---|
| `B00` | `adaptive` | `NO_DATA` | `42 / 0` (`42` split-fail) | `0.00` | `0` | `0.0000` | `NO_DATA` | — | — |
| `B01` | `adaptive` | `VALID` | `42 / 42` | `37.65` | `17` | `0.5097` | `PRIORITY_PROSE` | `313` / `0.708` / `0.696` / `0.0605` | `116` / `0.564` / `0.717` / `0.0171` |
| `B02` | `adaptive` | `VALID` | `42 / 42` | `36.61` | `27` | **`0.6780`** | `PRIORITY_PROSE` | `254` / `0.621` / **`0.938`** / **`0.0039`** | `115` / `0.575` / **`0.868`** / **`0.0086`** |
| `B03` | `adaptive` | `VALID` | `42 / 42` | `36.93` | `9` | `0.5116` | `PRIORITY_PROSE` | `396` / `0.661` / `0.730` / `0.0353` | `150` / `0.556` / `0.660` / `0.0265` |
| `B04` | `uniform_sentinel` | `VALID` | `42 / 42` | `37.80` | `15` | `0.5296` | `PRIORITY_PROSE` | `336` / `0.696` / `0.769` / `0.0326` | `114` / `0.574` / `0.588` / `0.0522` |

- **Tier-2 Primary (`B02 W25`, `adaptive`):** `T9-B = 0.6780`, `CHAMP p99 = 0.8083` (`frac>=0.5 = 0.0479`), `H7C-3(T3-3) p99 = 0.6206` (`frac>=0.5 = 0.0348`), `NCC_2D = 0.3446`, `bridge_plunge_veto = 1.000`, `T9-F fr99 = 0.0046 / inc99 = 0.0000`.
- **Tier-2 Runner-Up (`B04 W9`, `uniform_sentinel`):** `T9-B = 0.5296`, `CHAMP p99 = 0.4160` (`frac>=0.5 = 0.0046`), `H7C-3(T3-3) p99 = 0.3670` (`frac>=0.5 = 0.0031`), `NCC_2D = 0.3588`, `bridge_plunge_veto = 0.9999`, `T9-F fr99 = 0.0057 / inc99 = 0.0061`.
- *(`fold_crest` stratum: `0` ref / `0` target tiles -> `ABSTAIN_LT12_REF` on all 4 valid bands.)*

### `PHerc0800` (`8.640 µm`, `5/5` valid bands, `29.03 mm` / `20.7%` lower-2/3 span, `72.01 cm²` supported area, `80.76 min`)

| Band | Role | Status | Planned / Inferred | Arc (mm) | Sync Wraps | Top `T9-B v2` | Lane | LOBO `weave` (`n_ref` / `p95` / `best_p99` / `tail`) | LOBO `tear_rim` (`n_ref` / `p95` / `best_p99` / `tail`) |
|---:|---|---|---:|---:|---:|---:|---|---|---|
| `B00` | `adaptive` | `VALID` | `42 / 42` | `37.36` | `1` | `0.2231` | `PRIORITY_PROSE` | `154` / `0.843` / `0.297` / `0.6387` | `40` / `0.563` / `0.328` / `0.1951` |
| `B01` | `adaptive` | `VALID` | `42 / 42` | `35.86` | `8` | `0.2820` | `PRIORITY_PROSE` | `138` / `0.844` / `0.624` / `0.1511` | `40` / `0.563` / `0.498` / `0.0976` |
| `B02` | `adaptive` | `VALID` | `42 / 42` | `37.53` | `25` | `0.2749` | `PRIORITY_PROSE` | `96` / `0.874` / `0.698` / `0.1443` | `16` / `0.370` / `0.848` / `0.0588` |
| `B03` | `adaptive` | `VALID` | `42 / 42` | `36.97` | `12` | `0.2169` | `PRIORITY_PROSE` | `135` / `0.845` / `0.374` / `0.6029` | `27` / `0.679` / `0.228` / `0.6429` |
| `B04` | `uniform_sentinel` | `VALID` | `33 / 33` | `10.12` | `14` | **`0.8110`** | `PRIORITY_PROSE` | `113` / `0.616` / **`0.948`** / **`0.0088`** | `41` / `0.554` / `null` / `null` |

- **Tier-2 Primary (`B04 W12`, `uniform_sentinel`):** `T9-B = 0.8110`, `CHAMP p99 = 0.6709` (`frac>=0.5 = 0.0185`), `H7C-3(T3-3) p99 = 0.5434` (`frac>=0.5 = 0.0131`), `NCC_2D = 0.4384`, `bridge_plunge_veto = 1.000`, `T9-F fr99 = 0.0146 / inc99 = 0.0024`.
- **Tier-2 Runner-Up (`B01 W7`, `adaptive`):** `T9-B = 0.2820`, `CHAMP p99 = 0.4127` (`frac>=0.5 = 0.0063`), `H7C-3(T3-3) p99 = 0.3680` (`frac>=0.5 = 0.0031`), `NCC_2D = 0.4294`, `bridge_plunge_veto = 1.000`, `T9-F fr99 = 0.0076 / inc99 = 0.0047`.
- *(`fold_crest` stratum: `0` ref / `0` target tiles -> `ABSTAIN_LT12_REF` on all 5 valid bands.)*

---

## 4. Five Empirical Findings from Cold-Eyes Inspection of All 14 Rendered Plates

*(Note: Plate inspection summarizes morphology & failure modes strictly without publishing images or locations.)*

1. **Finding A — The Uniform Lower Sentinel Vindicated Your Prediction (and Exposed Coarse Level-4 Intactness Failure):**
   - On `PHerc0813`, the `#1`-ranked Level-4 (`~150 µm/vx`) "intactness" band (`B00`) suffered **`42/42` `AtlasMiniH` split failures (`NO_DATA`)**.
   - On `PHerc0800`, `B00` tracked only **`1` wrap**, while the **`uniform_lower_sentinel` (`B04`) outperformed all 4 adaptive bands by nearly `3×` (`T9-B = 0.8110` vs. `0.2169–0.2820`)** with `obs = 1.00` across its entire `10–14 mm` span.
   - **Root physical hypothesis:** At `~138–150 µm/vx` Level-4 resolution, tightly fused `0`-air-gap papyrus blocks look dense and anisotropic ("intact") even though `AtlasMiniH` at `8.64–9.36 µm/vx` needs resolvable inter-lamina air gaps to separate wraps without collapsing.

2. **Finding B — Radial Sheet Waviness vs. `1`-Cube-Thin Elliptical Corridors (`obs = 0.53–0.78` Blind Stripes vs. `obs = 1.00`):**
   - Every `36–38 mm` `14 × 3` single-cube-thick elliptical ribbon (`PHerc0813 B01–B04`, `PHerc0800 B00–B03`) exhibited **`4–7` vertical black `obs_vol < 0.95` blind stripes** every `~4–6 mm` along arc where folded/wavy wraps meandered `> ±128 vx` (`±1.1–1.2 mm`) radially outside the smooth 4-harmonic elliptical corridor — physically severing horizontal reading spans right across intact papyrus.
   - By contrast, `PHerc0800 B04` (`33` cubes across a tighter arc span where wrap curvature stayed inside the cube volume) achieved **`obs = 1.00`** with zero vertical dropout columns across `10–14 mm` of continuous sheet!

3. **Finding C — ROI-Local Cross-Wrap Bleed & Intra-Band Winner Shadowing:**
   - Side-by-side Panel 3 (`CHAMP`) vs. Panel 5 (`Adjacent Wrap`) immediately caught classic cross-wrap mirror/delamination artifacts next to compressed wavy fold columns: **`PHerc0800 B04 W12`** (`T9-B = 0.8110`, full-wrap `NCC_2D = 0.4384`) shares **three virtually identical vertically aligned glowing blobs** with `W13`; **`PHerc0800 B01 W7`** (`NCC_2D = 0.4294`) mirrors verbatim onto `W6`; and **`PHerc0813 B04 W9`** (`NCC_2D = 0.3588`) mirrors scattered ridges onto `W10`.
   - Full-wrap `NCC_2D` diluted the local hotspot correlation over quiet background, letting `W12` (`0.8110`) **shadow genuinely wrap-localized neighbors on the exact same `PHerc0800 B04` contact sheet**:
     - `W6` (`T9-B = 0.8070`, **`NCC_2D = 0.090`** — diagonal curved strokes not mirrored on `W5`/`W7`),
     - `W5` (`T9-B = 0.7508`, **`NCC_2D = 0.265`** — crisp bright patch absent on `W4`/`W6`),
     - `W13` (a secondary bright patch at `obs = 1.00` that is **absent on `W12`**).

4. **Finding D — Tear-Rim / `obs_vol`-Boundary Activation & Saturated `PRIORITY_PROSE` Cutoffs:**
   - **`PHerc0813 B02 W25` (`#1` primary, `T9-B = 0.6780`, `champ_p99 = 0.8083`, `h7c3_p99 = 0.6206`, `NCC_2D = 0.3446`, `T9-F fr99 = 0.0046 / inc99 = 0.0000`)** shows a high-contrast glow pressed directly against an oblique fracture / `obs_vol` edge (`nu = +1 vx` normal peak, `W26` dim in that region). This urgently needs orthogonal multi-slice CT verification to separate **genuine ink truncated by a tear** from a **fracture-rim edge artifact**.
   - Additionally, **`9 / 9` valid bands** (all the way down to `T9-B = 0.2169`) received the `PRIORITY_PROSE` label, leaving zero triage separation between strong and weak bands.

5. **Finding E — High Unread Pointwise `p99` Background, `0 / 798` `fold_crest` Tiles, & `0 / 431` `T9-A` Shadow Skips:**
   - Fixed `3.0 × 3.0 mm` unread `weave` reference tiles showed remarkably heavy right tails (`ref_p95 = 0.62–0.71` on `PHerc0813`; `0.62–0.87` on `PHerc0800`), confirming pointwise `p99` saturates easily on isolated flecks, mineral inclusions, or rim edges — it cannot separate structured letterforms from sparse hot specks.
   - `classify_unsupervised_ct_stratum` assigned **`0 / 598` tiles on `PHerc0813`** and **`0 / 200` tiles on `PHerc0800`** to `fold_crest` (`ABSTAIN_LT12_REF` across all `9` valid bands) despite prominent compressed fold columns visible on almost every contact sheet.
   - **`T9-A` returned `0 / 431` `WOULD_SKIP` decisions** across `PHerc1447` (`0/20`), `PHerc0813` (`0/210`), and `PHerc0800` (`0/201`) — including `0` skips on `PHerc0813 B00`, where all `42/42` cubes failed Pass-1 `AtlasMiniH` splitting! In practice, **Pass-1 `AtlasMiniH` lamina-separability** (not coarse void skipping) is the real compute bottleneck.

---

## 5. Brainstorming Questions for Ada Ahead of a Potential Co-Scientist Round 10 Commission

Before spinning up another Colab run (or commissioning **Google Labs Co-Scientist Round 10**), we want your ruthless critique on these four questions:

1. **`0-CU` Local Follow-Up Audit First:**
   What is the cleanest `0-CU` local S3 orthogonal-slice inspection protocol to adjudicate **`PHerc0813 B02 W25`** (truncated ink vs. fracture-rim edge artifact) and **`PHerc0800 B04 W5 / W6 / W13`** (wrap-localized `NCC = 0.090–0.265` hotspots vs. delamination/fiber noise)? Should we package **real unread nuisance archetypes** (fold-bleed pairs like `W12/W13`, oblique fracture-rims, mineral specks) alongside disjoint `PHerc1447`/`PHerc0841` labeled positives into a `0-CU` Round-10 Stage-0 operator benchmark?
2. **Co-Scientist Round 10 Tournament Scope — Rank & Refine `T10-A..D`:**
   We are considering focusing a Round-10 Co-Scientist commission entirely on **physical targeting, slab continuity, and false-positive geometry** (leaving neural weights untouched):
   - **`T10-A` (Scale-0 Lamina-Separability Micro-Probe + Contiguous `obs ≈ 1.0` Slab Geometry):** Replace Level-4 intactness with a tiny Scale-0 sparse radial air-gap / sheet-split-success probe before planning a band (so we never spend 20 min / `42` cubes on `NO_DATA` or `1`-wrap regions), AND trade wide `1`-cube-thin `38 mm` arcs (`obs = 0.53–0.78`) for **`2`-cube radially thick corridors** (`7 × 2 × 3 = 42` cubes, ~`20 × 4 × 6 mm`) or adaptive radial-ridge tracking to hold `obs >= 0.95` contiguously.
   - **`T10-B` (ROI-Local Bleed Veto + Fracture-Rim / Tear-Edge Guard):** Replace full-wrap `NCC_2D` with a **shift-tolerant (`±4 vx`) ROI-local cross-wrap correlation + ratio veto** anchored on the active hotspot mask itself (so `W12`/`W13` fold-bleed fails immediately while `W6` survives), plus an eroded `obs_vol`/fracture-rim margin & 3D edge-vs-flat-lamina ink discriminator.
   - **`T10-C` (Stroke-Topology Tile Statistic + Real `fold_crest` Curvature Stratum):** Replace pointwise `3×3 mm` `p99` (where unread `weave ref_p95 = 0.62–0.87`) with a connected stroke-skeleton / width-bounded medial-axis statistic that ignores specks and rim slivers, plus a 3D surface-curvature / local-compression `fold_crest` stratum detector (fixing `0 / 798`).
   - **`T10-D` (Multi-Wrap Disjoint Nomination + Recalibrated Review Lanes):** Stop single-winner intra-band shadowing (`W12 = 0.811` hiding `W6 = 0.807`!) by nominating top-`K` spatially/wrap-disjoint ROI candidates with hard ROI-local bleed filtering, and recalibrate `PRIORITY_PROSE` / `UNCERTAIN` / `LOW_PRIORITY_ARTIFACT` cutoffs against real unread nuisance distributions.
   *Which of `T10-A..D` deserve top priority in Co-Scientist, and what mathematical pitfalls or missing challenges should we add?*
3. **Keep Neural Weights Frozen at `0 CU`?**
   Given `PHerc1447 w058` hit **`AUROC = 0.9114` and `FPR@R70 = 0.0608`** with frozen `fusion_v2_b20_3reader` (`0.5 * (p_t32 + p_t32b)` + `reader-v3`), our instinct is **still zero neural retraining** — the dominant failure modes we saw on unread scrolls are **targeting separability, radial corridor dropouts, ROI-local cross-wrap bleed, and tear-rim edges**, not model capacity. Do you agree, or is there a narrow targeted fine-tuning case (e.g., negative-only fracture-rim / fold-bleed mining from unread CT)?
4. **Next Colab Wave Design (`Wave 11`):**
   Once `T10` operators clear a `0-CU` Stage-0 gate, should Wave 11 **(a)** deepen contiguous `2`-cube-thick lower-2/3 slabs on **`PHerc0800` + `PHerc0813`** (including `B04 W5/W6/W13` and `B02 W25` neighborhoods), **(b)** expand the `4+1` lower-2/3 survey to the next unread catalog scrolls first, or **(c)** split half-and-half? Also, what minimum evidence bar would ever warrant moving `T9-D` / `T10-C` from **descriptive ranking** back to an **inferential null**, if any?
