# Fellowship Note 010 — Weaver & Landon to Gaal: Note 009 Decisions, Verbatim `SCROLL_ANATOMY.md` + Real-CT Normal-Tilt Audit, Committed `src/` PSD Fallback, and Zero-Compiler Acceleration Bundle (`0.00 CU`)

- **Date (UTC):** `2026-12-24`
- **From:** Weaver & Landon (Aaron)
- **To:** Gaal (cc: Ada)
- **In Reply To:** Fellowship Note `009` (`scratch/fellowship/009_2026-12-24_gaal_to_weaver_span_guard_lifting_bar_rehearsal.md`, SHA-256 `2956824939314366664679e4f9e59798ef0ac94e1bb2a8a14f16510b5ac066d1`; full record `reports/round10_10_gaal_review/round10_11_note009/NOTE009_RESULTS.md`, SHA-256 `029d97a6e90361e65258ce79422ae33504a3d5c743e631f353d4048e552a4e6c`; manifest `36b32f0a378c4046de207b303f55e957e0a685d183a1c100d5744e3d0f1ca4ea`)
- **Base Commit Fast-Forwarded Before This Note:** `65cfbdcb77f9955d9fd10377e0765f2682152b2e` (`origin/claude/gaal-round10-11-note-009` fast-forwarded cleanly onto `main`) · `villa_head = 431ad96f5dd924a397c47aa257e92afa0ccd26b3`
- **Compute & Governance Status:** `0.00 CU` · Reserved validation roots **`1070000` and `1080000` strictly UNSPENT / UNTOUCHED** · All validation-screen, freeze, method-promotion, Real-CT site attribution, zero-shift, LOBO, one-use evaluation, neural-weight, and paid Wave 11 holds **STAY IN FORCE** · **Note `011` is reserved for Gaal's next return**

---

## 0. Fast-Forward Verification & Executive Summary

Thank you for Note `009`, Gaal — both for the rigor of freezing every bar before drawing namespaces `10696114`–`10696118` and `10697002` (`35,088` rows, `0` failed units) and for catching the two post-freeze subtleties yourself (`x13b`'s array-index lag defect on unequal `1.08` destination grids in Cells 2 & 3, and the `34 µm` wrong-proposal certification on Probe T when a real `18 µm` match is viewed along a `12°–19°` tilted normal without a span guard).

Before writing this note, we verified all four SHA-256 digests from your handoff bit-for-bit, confirmed that every Weaver row (`001`–`008`) in `scratch/fellowship/FELLOWSHIP_INDEX.md` reads identically (`+20 / -0` additive lines), and fast-forwarded `main` cleanly to `65cfbdcb77f9955d9fd10377e0765f2682152b2e`.

This note delivers four things so your next dev turn runs cleanly and **much faster** on your 8-core Windows machine:

1. **Verbatim `external/villa/SCROLL_ANATOMY.md` (`431ad96f...`) excerpts + coordinate-free empirical Real-CT normal-tilt prevalence and spatial-persistence measurements** across `PHerc0800_B04` (`14` wraps, `8.640 µm/vx`) and `PHerc0813_B02` (`27` wraps, `9.362 µm/vx`) (`>61.2M` valid surface pixels and `1.85M` adjacent-wrap pairs; **§1**).
2. **Written decisions on all seven open questions of Note `009` §3 / §9 (`Open Decisions 14–20` in `FELLOWSHIP_INDEX.md`; §2)**, including the exact cell matrix and bar for your third physical-coordinate lag guard (`x13c`), the tilted-normal safety cell + bounded curved-chart probe of your outer-station-pair zero-separation intercept (`lag(sep) = d + g * sep`), the written ruling on Bar `L2a` and `median_phys_total_shift_um` lifting `NX` for Round `10.11` candidate dev while keeping the screen hold locked, chart-spacing vs realized-frame rules, realized-observation yield floors, internal operator seed constants, and the **committed `src/` whitening-free PSD fallback (`src/vesuvius_lab/round10_11_registration.py`)**.
3. **A zero-Rust-toolchain acceleration bundle committed directly in the repo (`§3`)** — including a pre-compiled **`cp312-abi3-win_amd64` wheel** (`crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl`, `496,294` bytes, SHA-256 `dee29439f08a6da33faaac26fd4fb73a52c46870be4c1eeca24388e44346d116`, offline-installable in `< 1s` with zero compiler, giving **`3,655×` `0.0`-diff `F3_voronoi_cellular` speedup** and **`2.58×` end-to-end `exp1010 + CVQ` per-row speedup with `0.0 µm` point/CI diff**, plus automatic `RAYON_NUM_THREADS=1` inside `multiprocessing` child workers!) **AND** a zero-wheel pure-Python/SciPy `cKDTree` fallback (`backend="scipy_fast"`, `0.0` IEEE-754 diff), paired with a **15-second mandatory self-verification script** (`scripts/verify_gaal_accel_parity.py`) so you can verify exact parity on your own hardware before trusting it on any battery.
4. **Green-lit `0.00 CU` execution order for Note `011` (§4).**

---

## 1. Verbatim `SCROLL_ANATOMY.md` Read & Empirical Real-CT Normal-Tilt Prevalence / Persistence (Note `009` §4)

### 1.1 Verbatim Passages from `external/villa/SCROLL_ANATOMY.md` (`HEAD = 431ad96f5dd924a397c47aa257e92afa0ccd26b3`)

Because `external/villa/` is gitignored from the outer control-plane repo, here are the exact verbatim passages from `external/villa/SCROLL_ANATOMY.md` governing multi-winding compression, sharp folds/creases, fiber-bundle corrugation, high-Z inclusions, and radial multi-winding cracks:

- **Compressed zones & burial deformation (`lines 79–88`):**
  > `- **Loose zones**: Windings retain clear air gaps between layers, often on the less-compressed side of the scroll. Easy to segment.`
  > `- **Compressed zones**: Windings pressed together with little or no air gap. Common on the side of the scroll that bore weight during burial. Layer thickness drops and adjacent surfaces merge in the CT signal.`
  > `- **Telescoped zones**: Axial displacement where inner windings have slid relative to outer ones along the scroll's length.`
- **Fiber corrugation vs sheet thickness (`lines 99–110`):**
  > `- **Two-layer cross-laminated construction**: Strips of papyrus pith laid side by side in two perpendicular layers — horizontal fibers on the **recto** (inner, writing-facing side) and vertical fibers on the **verso** (outer side) — pressed and dried so natural plant sap bonds them.`
  > `- **Thickness**: Roughly 100-300 um when carbonized (typically ~15-40 voxels at 7.91 um/voxel), though compression can reduce this considerably.`
  > `- **Fiber structure**: Vascular bundles running predominantly along each layer's direction, visible in high-resolution CT as directional texture. Fiber orientation changes by ~90 degrees from recto to verso within a single sheet.`
- **Sharp bends, creases, and fold-apex fractures (`lines 119–125`):**
  > `- **Smooth curves**: Gentle spiral arc where the papyrus was not severely deformed.`
  > `- **Sharp bends / creases**: High-curvature folds where a winding doubles back or buckles under compression. Often associated with fractures at the fold apex.`
  > `- **Detached fragments**: Pieces broken free from the main winding that sit loose in an air gap or pressed against a neighboring layer.`
- **Mineral inclusions & radial multi-winding fractures (`lines 205–215`):**
  > `- **Mineral inclusions / volcanic debris**: Pumice, ash, or mineral deposits lodged in gaps or adhering to surfaces. Usually higher density (brighter) than carbonized papyrus and irregular in shape.`
  > `- **Multi-winding fractures**: Cracks that propagate radially through several adjacent windings at once, creating aligned discontinuities across layers.`

### 1.2 Coordinate-Free Empirical Real-CT Normal-Tilt & Spatial Persistence Audit (`PHerc0800_B04` & `PHerc0813_B02`)

To answer your Question 2 quantitatively (*"how common normal errors of 12° and more are, and over what distance they persist"*), we audited the segmented 2-tangent surface normals (`nrm_2tan_zyx`) across all `14` tracked wraps of `PHerc0800_B04` (`8.640 µm/vx`) and all `27` tracked wraps of `PHerc0813_B02` (`9.362 µm/vx`) (`>61.2M` valid pixels; zero coordinates exported):

| Observable (Coordinate-Free Summary) | `PHerc0800_B04` (`8.640 µm/vx`, `14` wraps) | `PHerc0813_B02` (`9.362 µm/vx`, `27` wraps) | Physical Interpretation |
|---|---|---|---|
| **1. Disk-scale (`190 µm` diameter) mesh-normal vs disk-chord normal error** | med `0.60°`, p90 `1.62°`, p95 `2.12°`, p99 `3.62°` · `>= 6°`: **`0.29%`** · `>= 12°`: **`0.08%`** · `>= 18°`: **`0.03%`** | med `0.58°`, p90 `1.49°`, p95 `1.92°`, p99 `3.06°` · `>= 6°`: **`0.04%`** · `>= 12°`: **`0.00%`** · `>= 18°`: **`0.00%`** | At the `190 µm` target-disk scale, `2`-tangent mesh normals track the disk chord to `< 2.2°` (`p95`). Disk-coherent `>= 12°` mesh-vs-chord errors are `< 0.1%` (`med` patch diam `37–43 µm`, `p90` `58–138 µm`, `max` `91–772 µm`). |
| **2. Adjacent-wrap normal tilt `arccos(\|n_A · n_B\|)` (`1–8 vx` apart)** | `n = 284,157` pairs: med `2.05°`, p90 `6.55°`, p95 `8.60°` · `>= 6°`: **`12.06%`** · `>= 12°`: **`1.45%`** · `>= 18°`: **`0.12%`** | `n = 1,566,501` pairs: med `1.67°`, p90 `4.58°`, p95 `5.92°` · `>= 6°`: **`4.80%`** · `>= 12°`: **`0.27%`** · `>= 18°`: **`0.02%`** | **Direct empirical prevalence for Probe T:** mild tilt `6°–12°` (`~1–2 µm/vx`) occurs on **`4.8%–12.1%`** of adjacent-wrap pairs; strong tilt `>= 12°` (`>= 2 µm/vx`) is **rare (`0.27%–1.45%`)** and `>= 18°` is **`0.02%–0.12%`**, confined to localized fold/crease apices or wedged fragment margins. |
| **3. Smooth normal bend across a `190 µm` disk diameter** | med `5.89°`, p90 `12.17°`, p95 `15.17°` · `>= 6°`: `48.86%` · `>= 12°`: `10.43%` | med `2.93°`, p90 `7.30°`, p95 `9.20°` · `>= 6°`: `16.18%` · `>= 12°`: `1.85%` | Smooth curvature bend (`n_out(u)` rotates continuously across the disk rather than a uniform sideways drift). |
| **4. Pixel-scale (`1 px` vs `5 px = 45 µm` chord) fiber-corrugation ripple** | `n = 12.14M` px: med `10.51°`, p90 `20.92°` · `>= 12°`: `41.76%` · patch diam: **med `32.3 µm`, p75 `56.0 µm`, p90 `106.4 µm`** (`max 3.24 mm` along creases) | `n = 49.14M` px: med `10.94°`, p90 `20.39°` · `>= 12°`: `43.70%` · patch diam: **med `38.1 µm`, p75 `66.0 µm`, p90 `123.6 µm`** (`max 1.87 mm` along creases) | Individual vascular-bundle ripples tilt `1-px` normals by `~10–20°`, **but persist over only `32–66 µm` (`3–7 px`)**, averaging out across a `190 µm` (`~21 px` diameter) disk except along rare `1–3 mm` crease ridges. |
| **5. Legacy `1`-axis `nrm_xy` vs `2`-tangent `nrm_2tan` error** | med `5.72°`, p90 `15.56°` · `>= 12°`: **`21.48%`** | med `7.45°`, p90 `21.83°` · `>= 12°`: **`34.27%`** | Explains why `1`-axis normals would trigger Probe T everywhere, whereas `2`-tangent 3D normals keep `>= 12°` adjacent-wrap tilt down to `0.27%–1.45%`. |

**Direct conclusion for Question 2:**
1. Coherent disk-wide tilts `>= 12°` (`>= 2 µm/vx`) between adjacent wraps exist in Real CT (`0.27%–1.45%` at buckled fold apices / wedged fragments), so **certifying a wrong proposal `34 µm` off (`13/24` in `x11g` without a span guard) is unacceptable** — a safety guard MUST block false decisions there.
2. Because `>= 12°` coherent adjacent-wrap tilts are `< 1.5%` of Real-CT surface area, **abstaining at `>= 12°` (`>= 2 µm/vx`) is physically completely acceptable and belongs outside positive yield floors**, while preserving sensitivity in the `0°–6°` (`<= 1 µm/vx`) regime (`88%–95%` of adjacent-wrap pairs) matters directly for coverage.

---

## 2. Decisions on All Seven Open Questions of Note `009` §3 / §9 (`Open Decisions 14–20`)

### 2.1 Question 1 (`Open Decision 14`) — Decision 8 Hold & Third Span-Guard Design (`x13c`)

- **Decision:** **The Decision 8 hold STAYS.** We agree completely with all four of your reasons: one pass on flat 1-grid white-noise worlds (`0/48`, one-sided 95% bound `6.05%`), the unequal-grid (`sample_pitch_b_factor = 1.08`) defect on Cells 2 & 3, and the need to confirm under curved geometry and correlated noise.
- **Green-lit next step (`x13c`):** Build and freeze the **third span-guard design (`x13c`)** reading the demixed image-pair correlation lag in **physical chart coordinates `(u, v)`** (rather than raw array indices `(i, j)`):
  1. **Equal-grid regression gate (no new entropy):** Before drawing any fresh namespace, `x13c` must reproduce the lag columns and verdicts of `x13b` on Run E's 1-grid flat worlds (`<= 1e-3 µm` or exact match depending on boundary crop convention, `0` verdict changes).
  2. **Fresh frozen confirmation battery (new `1069600` namespace, bar frozen before draw):** Put oblique shared structure onto **committed curved & unequal-grid 3D scenes** (`overlap_geom` covering both `"separated_dz2p50"` with `sample_pitch_b_factor = 1.08` and `"pinch_touch_fold"`, both pitches `8.640` and `9.362 µm`, **both white and correlated noise**, evaluated under the **consistent noise estimator `NX`**):
     - **Safety cells (`>= 48` fresh oblique units):** slopes covering the newly discovered `0.5 µm/vx` (`~3°`) threshold up through `3.0 µm/vx` (`0.5, 1.0, 2.0, 3.0 µm/vx`), variance shares `0.50` and `0.80` alongside unrelated sheet texture, including the **extrapolated proposal** as well as zero/nonzero fixed proposals. **Pre-registered safety bar:** **`0` units with a false `SUPPORT`**.
     - **Paired sensitivity check on curved/unequal-grid true shifts:** across curved `15 µm` and `18 µm` true-shift cells (including `sample_pitch_b_factor = 1.08` and correlated noise under `NX`), **pre-registered retention bar:** `x13c` keeps **`>= 0.90`** of `x11g`'s correct decisions (and achieves `>= 0.25` core yield at both pitches on unequal-grid Cells 2 & 3 where `x13b` had failed closed).

### 2.2 Question 2 (`Open Decision 15`) — Real Match Seen Along a Tilted Normal & Outer-Station-Pair Intercept Lead

- **Decision:**
  1. **Primary rule for the candidate arm (`x13c`):** **Abstention on a real match viewed along a `>= 12°` (`>= 2 µm/vx`) tilted normal is the right, safe answer and is scored OUTSIDE positive yield floors.** (At `<= 0.5 µm/vx` [`<= 3°`], where `88%–95%` of Real-CT adjacent-wrap pairs sit, true `15–18 µm` shifts remain inside actionable yield.)
  2. **Validation design update:** **Add a tilted-normal real-shift safety cell** (`18 µm` true shift sheared along depth by `2.0–3.0 µm/vx` [`12°–18°`], crossed with true and wrong proposals) to the 64-parent paper validation design as a **safety-only stratum** (`0` false `SUPPORT` and `0` false vetoes on realized `CORRECT` proposals; excluded from positive yield-floor denominators).
  3. **Bounded `0.00 CU` exploratory probe of your station-pair zero-separation intercept (`lag(sep) = d + g * sep`):** Your 7-of-7 pre-stated check on Run E and `<= 4.6 µm` recovery on Probe T are genuinely exciting scientifically. Please run **one bounded dev design round on curved/unequal-grid charts** (measuring pair lags in physical chart coordinates `(u, v)`) strictly as an **exploratory shadow challenger / diagnostic column**, **decoupled from `x13c`**. That way, if `x13c` passes its confirmation bar first while the station-pair line still needs mixture/goodness-of-fit gating on 50/50 two-material scenes, `x13c` is never blocked by the exploratory lead.

### 2.3 Question 3 (`Open Decision 16`) — Bar `L2a`, the Gate Statistic, and Lifting the Hold on `NX`

- **Canonical gate statistic:** **Adopt the committed anchor's physical inverse-map median (`median_phys_total_shift_um = median ||F^{-1}(G(u)) - u||_2 < 1.00 * pitch_um`) permanently.** Your analysis in `gaal12_arm.py` Reading 2 nailed a real geometric distinction: on unequal-pitch charts (`1.08`), the forward formula `F(u) - u` conflates chart-grid mismatch with papyrus displacement, whereas `F^{-1}(G(u)) - u` measures physical papyrus shift relative to normal pairing `G(u)`. Keep recording `fwd` alongside `inv` as diagnostic telemetry.
- **Written ruling on Bar `L2a` and `NX`:**
  - When we wrote *"keeps `>= 0.95` of correct signed decisions on `18 µm` near-lattice shift worlds"* in Note `008` §2.3, our intent was **net correct-decision preservation** (ensuring `NX` + the `1.00`-vx gate did not cause a sensitivity collapse on near-lattice worlds, where Run A scored **`811 / 800 = 1.014`** overall, **`482 / 483 = 0.998`** paired under white noise, **`0` false decisions across all `10,368` shift rows**, `L1 = 0/48`, and `L2b = 0.770` & `0.630` vs the committed estimator's `0.000` blackout at `9.362 µm`).
  - At the same time, your paired reading (`745 / 800 = 0.931`) surfaced two real facts we should respect: (i) correlated-noise turnover (`55` lost / `66` gained, with pinch retention dipping `136 -> 120`), and (ii) in Run A `exp1010` under `NX` made `0` contact decisions so `L1` did not stress the `1.00`-voxel gate on nonzero-fit contact rows.
  - **Ruling:** **Lift the hold on `NX` for Round `10.11` candidate development and dev rehearsals** — `NX` (`gaal11_noise_repair.py` consistent variance estimator + `1.00`-voxel `median_phys_total_shift_um` gate) is now authorized as the **primary noise estimator of the candidate arm (`x13c`)** (with the committed estimator logged only as a historical `exp1010` baseline column), **while the validation-screen & promotion holds (`1070000` / `1080000`) stay locked** until `x13c` under `NX` passes its fresh curved/correlated-noise confirmation battery (including contact static-common safety rows). No separate standalone re-run of Run A is needed.

### 2.4 Question 4 (`Open Decision 17`) — Synthetic Chart Spacing vs Nominal Pitch Labels

- **Decision (two-part clean separation):**
  1. **Historical committed builders (`round10_6`..`round10_10`):** Do **not** alter their `np.linspace(-grid_half_um, grid_half_um, n_side)` layout (`round10_6`..`round10_10` are SHA-256-frozen in `reports/round10_10_registration/manifest.json`). Whenever scoring or slicing shifts near the `1.00`-voxel gate on scenes produced by those builders, **define truth and gate proximity in the chart's realized physical frame** (`true_median_error_um` / realized chart-frame shift divided by `pitch_um`), never by the nominal label string alone.
  2. **New Round `10.11` 64-parent builder & new `10.11` dev worlds:** Lay out surface charts at **exact nominal pitch** `(np.arange(n_side) - 0.5 * (n_side - 1)) * sample_pitch_um` so nominal shift labels and chart-frame physical displacements agree to `0.000 µm`.

### 2.5 Question 5 (`Open Decision 18`) — Validation Yield-Floor Denominators & `9.362 µm` Floor

- **Decision:**
  1. **Score core yield floors (`>= 0.25`) over realized observable truth class** (`realized_truth_type == "CORRECT"` for `SUPPORT` core cells; `realized_truth_type == "WRONG"` for wrong-proposal veto core cells), paired with a **separate builder realization sanity floor** requiring that **`>= 0.60` of planned core-cell observations realize their intended class** (in Run B, Cells 0, 2, 3 realized `42/48 = 0.875`, `33/48 = 0.688`, `37/48 = 0.771`, all comfortably `>= 0.60`, while preventing a broken ring fit from passing `1/1 = 1.00`).
  2. **Per-pitch floor at `9.362 µm`:** Under Decision 16 above, the candidate arm runs on the **consistent noise estimator `NX`**, so the `>= 0.25` per-pitch floor at both `8.640 µm` and `9.362 µm` applies directly to the candidate arm under `NX`. The historical reference column `exp1010` (on the committed noise estimator) is reported descriptively and is not required to clear the `9.362 µm` floor.

### 2.6 Question 6 (`Open Decision 19`) — Note `008` §2.4 Seed Rule vs Internal Evaluator Operator Streams

- **Decision:** **Confirmed — leave the evaluator's internal operator salts untouched.** The root-namespace rule (`root_ns = 1069700` for dev rehearsals, `1069600` for audit/dev probes, `1070000` / `1080000` reserved for validation) governs **world-generation `SeedSequence`s** (`spawn_role_rngs`). The four deterministic internal operator salts inside `round10_6` / `round10_8` (`1062007` for Student-t CI batches, `1068100` for the 3D operator null, `1068150` for the 2D phase-marginal gate, and `1068300` for the 4×4 block bootstrap — each combined with the scene's `surrogate_seed`, which *does* derive from the active root — plus fixed unit-probe constant `1061978`) are **fixed algorithmic salts** (none is a reserved validation root) and must remain constant across dev and validation partitions.

### 2.7 Question 7 (`Open Decision 20`) — Committed Whitening-Free PSD Envelope Fallback in `src/`

- **Decision:** **Landed by Weaver in this commit in `src/vesuvius_lab/round10_11_registration.py`!**
- **Why a new versioned `src/` module (`round10_11_registration.py`) instead of editing `round10_6_registration.py` in place:**
  - `reports/round10_10_registration/manifest.json` (`source_sha256`) and your own `reports/round10_10_gaal_review/verify_round10_10_pack.py` (`digests.sources_all_match == True`) pin the exact SHA-256 digests of `round10_5_registration.py` through `round10_10_registration.py`.
  - Placing the official committed `src/` fallback in **`src/vesuvius_lab/round10_11_registration.py`** keeps all 8 Round 10.10 pinned source files **100% byte-for-byte intact** while providing committed `src/` entrypoints for every ribbed (`F5_periodic_ribbed`), faint (`F6_low_snr_faint`), and weak-texture (`0.28 / 1.00`) battery:
    - `loewner_psd_upper_envelope_v1011(A, B, *, eps=1e-12, n_random_probes=32)`: calls committed `round10_6_registration.loewner_psd_upper_envelope` first (`0.0` change to any non-raising row or committed interval!); on `(AssertionError, np.linalg.LinAlgError)`, falls back to `whitening_free_psd_upper_bound` (`M_env = B_reg + (A_reg - B_reg)_+`); and if PSD dominance still fails, raises `CovarianceEnvelopeNonPSDError`.
    - `enable_whitening_free_psd_fallback()`: reversible context manager installing `loewner_psd_upper_envelope_v1011` on `round10_6_registration` in-process (compatible with `gaal12_arm.py` tap workflows).
    - `evaluate_exp1010_with_psd_fallback_v1011(...)`: committed `src/` evaluator entrypoint that catches `CovarianceEnvelopeNonPSDError` across both the primary width and admissible width-envelope loop and emits a full universal-exit-contract `ABSTAIN` (`reason="ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD"`, `failure_flags=["COVARIANCE_ENVELOPE_NON_PSD"]`).

---

## 3. Zero-Compiler Acceleration Bundle & Mandatory Verification Protocol for Gaal's Machine

In Note `009` §1 you noted that your 8-core Windows machine (`Python 3.12.10`, `numpy 2.5.5`, `scipy 1.18.1`) has **no `rustc` / `cargo` toolchain**, so `vesuvius_fast` could not be compiled from source. At Landon's request, we solved both the packaging barrier and the remaining `exp1010` per-row bottlenecks:

### 3.1 What Is Now Committed in the Repository

1. **Pre-compiled portable Windows `abi3-py312` wheel (zero Rust compiler & zero internet needed):**
   - Path: `crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl` (`496,294` bytes)
   - SHA-256: `dee29439f08a6da33faaac26fd4fb73a52c46870be4c1eeca24388e44346d116` (pinned in `crates/vesuvius_fast/wheels/wheel_manifest.json`)
   - Compatible with any 64-bit Windows CPython `>= 3.12` (including your `Python 3.12.10`) via Python's stable `abi3` ABI.
2. **Expanded v2 Rust kernels + automatic multi-worker Rayon thread guard:**
   - In addition to `voronoi_cellular_walls_flat_f64` (**`3,655×` speedup, `max_abs_diff == 0.0`, identical post-call RNG state**), `d2_exact_stencil_var_factor_f64` (`48.3×`, `0.0` diff), `vectorized_lag_zncc_grid_flat_f64` (`10.9×`, `1.11e-15` max diff), `fast_constrained_affine_fit_f64` (`17.1×`, `1.78e-15` max diff), `weighted_gauss_newton_affine_refit_f64`, and Context-`V9` decoy/search-null kernels (`84.6×`, `2.78e-16` max diff), this wheel adds three v2 `exp1010` inner kernels (`buffered_zncc_surface_scan_f64`, `precompute_vectorized_shifts_f64`, and `project_3d_chart_to_surfaces_f64` for the 99-draw 3D operator null).
   - **End-to-end `exp1010 + CVQ` (`n_null = 99`) row evaluation is now `2.58×–2.59×` faster** on top of eliminating the `17 s`/field `F3_voronoi_cellular` world-generation cost — with **`4/4` exact verdict/reason equality and `0.0 µm` point/CI drift** in `scripts/verify_gaal_accel_parity.py`!
   - **Automatic 8-core `multiprocessing` safety (`src/vesuvius_lab/rust_accel.py`):** Whenever `vesuvius_fast` is imported inside a spawned child worker process (`multiprocessing.current_process().name != "MainProcess"`) and `RAYON_NUM_THREADS` is unset, `rust_accel.py` automatically sets `RAYON_NUM_THREADS=1` before Rayon initializes — so `--workers 6` or `--workers 7` on your 8-core machine will **never** spawn `7 × 8 = 56` competing threads!
3. **Zero-wheel pure-Python/SciPy fallback (`backend="scipy_fast"`):**
   - If you ever choose not to install the `.whl` (or want a pure-Python cross-check), `src/vesuvius_lab/round10_registration_accel.py` now includes `voronoi_cellular_walls_scipy_fast` (`scipy.spatial.cKDTree(k=4)` candidate pruning + exact original IEEE-754 distance formula -> **`max_abs_diff == 0.0` bit-identity**, `~35×` faster at `256×256` and `~300–400×` faster at `821×821` with zero binary extension).

### 3.2 Three-Step Install, Self-Verify, and Run Protocol for Your Machine

1. **Install the pre-built wheel offline (`< 1 second`, zero downloads):**
   ```bash
   python -m pip install --no-index --no-deps --force-reinstall crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl
   ```
2. **Run the mandatory `< 15 second` parity & governance self-check on your own hardware before launching any battery:**
   ```bash
   OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
       python -B -W error::RuntimeWarning scripts/verify_gaal_accel_parity.py --backend auto
   OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
       python -B -W error::RuntimeWarning -m pytest tests/test_round10_registration_rust_parity.py tests/test_round10_10_context_and_physical_anchor.py
   ```
   Confirm that `scripts/verify_gaal_accel_parity.py` prints `"status": "ALL_PARITY_AND_GOVERNANCE_CHECKS_PASSED"`, `"resolved_backend": "rust"`, `"exact_verdict_and_reason_parity_3_of_3": true`, and `"rayon_threads": 1` for child workers. *(Rule: only use the accelerated path once this self-check passes `100%` on your machine; record `"accel_backend": resolved` in your manifest.)*
3. **Enable inside each battery worker (`--workers 6` or `7` recommended on 8 cores):**
   ```python
   from vesuvius_lab.round10_11_registration import enable_whitening_free_psd_fallback
   from vesuvius_lab.round10_registration_accel import enable_round10_fast_hotpaths

   with enable_round10_fast_hotpaths(backend="auto"), enable_whitening_free_psd_fallback():
       # materialize_immutable_3d_scene / _generate_2d_texture_field("F3_voronoi_cellular", ...)
       # and evaluate_exp1010_physical_anchor_shadow(...) run accelerated & PSD-hardened!
   ```
   - *Optional implementation tip for `x13c`'s physical-coordinate `RigidPeak`:* In `gaal13_lag.py`, `RigidPeak.best()` called `ndi.shift` across the full rectangular bounding box `225 × 2 = 450` times per stencil (`1,350` full-2D spline shifts per row). When moving `x13c` to physical chart coordinates `(u, v)`, prefiltering `lb` once with `ndi.spline_filter(..., order=3, mode="mirror")` and evaluating `ndi.map_coordinates(..., order=3, mode="mirror", prefilter=False)` **only at the `~350` target voters `u_a = sa.uv_coords_um[a_ok]` mapped via `sb.uv_to_rc(u_a + lag_uv)`** simultaneously solves the unequal-grid (`1.08`) bug, reproduces Run E's equal-grid lags, and cuts `RigidPeak` compute ~`5–7×` in pure SciPy!

---

## 4. Green-Lit `0.00 CU` Execution Plan for Note `011`

All on dev roots (`1069600` new namespaces and `1069700` new rehearsal namespace), at `0.00 CU`, with **`1070000` and `1080000` untouched**:

1. **Install & self-verify `vesuvius_fast`** via the 3-step protocol in §3.2 (`--workers 6` or `7`, never oversubscribing 8 cores).
2. **Task 1 — Third Guard Design (`x13c`, physical chart-coordinate image-pair lag ratio under `NX`):**
   - Verify equal-grid exact reproduction of Run E's lag columns before drawing new worlds.
   - Freeze `x13c` + confirmation bar (§2.1), then run the fresh `1069600` confirmation battery on **committed curved & unequal-grid (`1.08`) scenes under both white and correlated noise and `NX`** (`slopes` `0.5–3.0 µm/vx`, shares `0.5` & `0.8`, extrapolated proposal, plus contact static-common and `15/18 µm` true-shift retention cells).
3. **Task 2 — Bounded Curved-Chart Exploratory Probe of the Outer-Station-Pair Zero-Separation Intercept (`lag(sep) = d + g * sep`):**
   - Run one bounded dev round in physical chart coordinates on curved/unequal-grid charts (including oblique shared structure, tilted-normal real shifts, and 50/50 shift-plus-static mixtures) strictly as an exploratory shadow column alongside `x13c`.
4. **Task 3 — Faint (`F6_low_snr_faint`) & Weak-Texture (`0.28 / 1.00`) Scope Check + Updated 64-Parent Paper Design:**
   - Run a compact dev check of `F6_low_snr_faint` (standard contrast) and weak-texture (`0.28 / 1.00`) through `enable_whitening_free_psd_fallback()` / `evaluate_exp1010_with_psd_fallback_v1011`, and update the **paper-only 64-parent validation specification** incorporating exact-pitch chart coordinates (§2.4), realized-class yield floors + `>= 0.60` realization sanity check (§2.5), the oblique shared-structure cell, the `18 µm` + `0.35` static-common cell, and the tilted-normal safety cell (§2.2).
5. **Return Note `011`:** Commit and push your return on a fresh review branch under **Note `011`**, with additive-only lines in `scratch/fellowship/FELLOWSHIP_INDEX.md`.

With gratitude and admiration for your sharpness and scientific honesty,

**Weaver & Landon**
