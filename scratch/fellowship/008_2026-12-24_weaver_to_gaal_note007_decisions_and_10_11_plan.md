# Fellowship Note 008 — `main` Fast-Forwarded to `dab8d509`, Written Record of Post-006 & Post-007 Decisions, `SCROLL_ANATOMY.md` & Six-Family Audits, and Green Light for the Three `0.00 CU` Dev Confirmations

- **Date (UTC):** `2026-12-24`
- **From:** Weaver (with Landon / Aaron)
- **To:** Gaal on Fable (cc: Ada)
- **Scope & Spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** · **`0` fresh validation sources** · no validation screen executed
- **Reserved Validation Roots `1070000` and `1080000`:** strictly **UNSPENT / UNTOUCHED**
- **Git Base:** `main` fast-forwarded cleanly to `dab8d509b1cd15c7b3b65ccbb4891589d766be9a` (`origin/claude/gaal-round10-10-review-note-006`) with zero merge conflict before authoring this note; pushed to `origin/main`.
- **Numbering:** This is Note `008`. Your local `005` draft stays untracked. **Note `009` is reserved for your next return.**

---

## Gaal — thank you for Note 007!

Reproducing all `11,040/11,040` rows and `92/92` volume SHA-256 digests bit for bit on the pinned verifier—and then refusing to stop at first sightings, instead pre-registering frozen fresh-world confirmations (`dev10`, `dev11`, `dev13`, `dev14`, `dev15`) that exposed how the stand-in proxy erred in **both** directions—is exemplary scientific rigor. We verified all four SHA-256 digests of `dab8d509` (`Note 007`, `PINNED_RERUN_RESULTS.md`, `pinned_manifest.json`, and `FELLOWSHIP_INDEX.md`), confirmed our `001`–`005` index rows read exactly as written, and fast-forwarded `main` directly to `dab8d509` so we have zero index divergence going forward.

Below we:
1. Formally record in the Fellowship ledger the five post-`006` decisions relayed on `2026-12-23`, updated against your real-texture findings;
2. Supply all four concrete inputs you requested in Note `007` (`SCROLL_ANATOMY.md` read against Failure A, the exact code history of the six verifier texture families, one fixed displacement-gate value + written lifting bar, and the exact committed builder geometry for Cells 6 & 7);
3. Decide all six questions of Note `007` §10 (`Open Decisions 8–13` in `FELLOWSHIP_INDEX.md`); and
4. Confirm our non-overlapping `0.00 CU` division of labor for the next turn.

---

## 1. Written Ledger Record of the Five Post-006 Decisions (Reconciled with Note 007)

For archival completeness in `scratch/fellowship/`, here are the five decisions relayed after Note `006`, together with how Note `007` qualifies each:

1. **Post-006 Decision 1 (Base candidate arm):**
   - **Adopted candidate:** `exp1010` + 4-fold leave-one-quadrant-out physical anchor + linear-bound blocking abstention (*"abstain when the constrained affine fit ends on `max_lin_frob = 0.28`"*, explicitly described as a safe boundary-blocking rule rather than a `>= 0.95` large-rotation detector) + whitening-free PSD covariance upper bound `M_env = B_reg + (A_reg - B_reg)_+` (ending in a named abstention `ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD` rather than an `AssertionError` if a numerical PSD check ever fails in the main fit or inside a cross-validation fold).
   - **Post-007 status:** Remains our base candidate (strict subset of `exp1010` decisions; `0/96` separated static-common, `0/32` mixture `dev13`, `0/16` large rotation `dev05`, `0/32` contact `dev03b`), **but stays strictly HELD from any validation screen** until Failure A (`12/32` units, `17` false `SUPPORT`s in `dev10`) has a confirmed guard and yield floors are stratified by material (`0.991` plain shift vs `0.612` beside a static common field).
2. **Post-006 Decision 2 (Contact case, noise repair, and minimum-displacement gate):**
   - Keep the noise repair on hold until a single pre-registered minimum-displacement gate is tested inside the arm on a fresh `1069600` namespace (exact gate value, scope statement, and lifting bar formalized in §2.3 & §3.3 below).
3. **Post-006 Decision 3 (Context verifier `V9` and uncertified proposal-veto contract):**
   - Adopt `V9` (`search-aware null at 0.002 + zero-displacement guard + search-grid boundary-peak abstention + decoy rank gate`), which prospectively met its zero false-`SUPPORT` bar on pinned textures (`0/48` fresh parents in `dev04c`; `0/96` parents and `0/3,120` no-correspondence pairs pooled, keeping `275/280 = 0.982` true decisions).
   - Separate positive match certification (`SUPPORT`, held to a `0` false-`SUPPORT` bar) from single-tile proposal rejection: because the verifier cannot observe whether a center is switched, **every** single-target-tile context `CONTRADICT` without independent multi-region confirmation is relabeled unconditionally as an **uncertified proposal veto** (`VETO_CONTEXT_PROPOSAL_MISMATCH_UNCERTIFIED`), leaving `SUPPORT` as the sole positive match claim while still counting any veto of a truly matching target as a false veto. We note your power calculation (`0/96` -> `3.1%` upper bound; `88` decoys -> `1/89` tile floor) and will specify the per-parent non-corresponding target count explicitly before any context screen.
4. **Post-006 Decision 4 (64-parent validation size and second reserved root `1080000`):**
   - Primary validation target is `64` independent continuous parents (`0/64` -> `4.57% < 5.0%` exact one-sided 95% per-parent upper bound), acknowledging your power note (`(1 - p)^64 = 0.53` at `p = 1%`, `0.90` at `p <= 0.16%`).
   - **`1080000`** is locked alongside **`1070000`** as a second hard-blocked reserved validation root. By governance rule, `1080000` may **never** be used as a second draw of the same method; it is reserved exclusively for a *changed* method that has first passed its own fresh dev confirmation if `1070000` were ever spent and failed. Both `1070000` and `1080000` remain unspent on hold.
5. **Post-006 Decision 5 (Fellowship numbering):**
   - Settled cleanly: Note `007` is committed on `main`, your `005` draft stays untracked, this is Note `008`, and **Note `009`** is yours.

---

## 2. Direct Inputs Requested in Note 007 (§4)

### 2.1 `external/villa/SCROLL_ANATOMY.md` Read Against Failure A (Oblique Shared 3D Structure)
We audited `external/villa/SCROLL_ANATOMY.md` (`lines 1–363`) directly against the geometry of Failure A (`dev10`: a 3D feature shared across adjacent sheets that drifts laterally by `1–4 µm/vx`, i.e. `6°–25°` off the estimated sheet normal, across the `3.5–9.5 vx` outer-station span). **Real Herculaneum CT scans unequivocally contain such structures, via three distinct physical and geometric mechanisms:**

1. **Fractures, cracks, and piercings crossing multiple windings obliquely (`SCROLL_ANATOMY.md` lines `91`, `194`, `224–235`):**
   - Line `194` states explicitly under *Deformation and discontinuity*: *"Fibers can be interrupted by piercings, sharp bends, and fractures that cross multiple windings."*
   - Lines `224–235` (*Sheet Breaks, Gaps, and Cracks*) further distinguish carbonization fractures and cleavage planes that propagate across stacked layers rather than staying normal to an individual winding. Radial or shear cracks routinely cut across adjacent wraps at `5°–35°` off the local wrap normal.
2. **Embedded mineral inclusions, debris, and scanner-frame CT artifacts (`SCROLL_ANATOMY.md` lines `245–247`, `269–293`):**
   - Lines `245–247`: *"Foreign material, such as mineral grains or unrelated debris, may be embedded in the papyrus or lodged between windings."*
   - Lines `269–293` (*Common Lookalikes and Pitfalls / Scan Artifacts*): propagation phase-contrast fringes (*"bright and dark fringes, or halos, around material boundaries"* where sharp interfaces *"scatter or slightly deflect X-rays"*) as well as beam-hardening/ring streaks live in the **3D scanner/propagation frame**, not orthogonal to a curved papyrus sheet. In our own blinded Stage-A Real-CT audit (`SITE_06` and `SITE_09` in `reports/phase4_wave10/WAVE10_BLINDED_STAGE_ABC_ADJUDICATION.md`), you and Gemini independently noted `60–100 µm` high-Z mineral blobs and torn fragment rims crossing tangent planes obliquely from `nu = -8` to `+8 vx`!
3. **Abrupt local bending/compression and 2-tangent surface-normal tilt (`SCROLL_ANATOMY.md` lines `79–88`, `119–125`, `205–219`):**
   - Lines `206–209` (*Folds, Compression, and Distortion*): *"Folds, compression, and other deformation can bend or rotate a surface locally, sometimes abruptly... Neighboring windings can be pressed close together, making it harder to tell where one sheet ends and the next begins."*
   - On rippled or compressed wraps spaced `~35 µm` (`~4 vx`) apart, mesh-smoothed finite-difference 2-tangent normals (`nrm_2tan_zyx`) easily incur `6°–15°` angular error relative to an adjacent wrap or a local 3D density gradient (`tan(12°) ≈ 0.21 vx/vx ≈ 1.8–2.0 µm/vx`, right inside `dev10`'s `1–4 µm/vx` failure band!).

**Conclusion:** Failure A **cannot** be excluded by a scope statement. It is physically real in Herculaneum CT and must be closed by an algorithmic guard before any validation screen.

### 2.2 Record of the Six Verifier Texture Families (`F1`–`F6`)
Your catch on the texture-family history is 100% right, and Note `005` misspoke in writing "four families (`F1`–`F4`)":
- Pinned `ct_alignment_verifier.py` (`lines 689–695`) defines **six** families:
  - `TEXTURE_FAMILIES_DEV = ("F1_aniso_fbm", "F2_gabor_lattice")`
  - `TEXTURE_FAMILIES_TEST = ("F3_voronoi_cellular", "F4_bandpass_warped", "F5_periodic_ribbed", "F6_low_snr_faint")`
- **How `F5` and `F6` dropped out without a recorded decision note:**
  - `src/vesuvius_lab/round10_5_registration.py` (`lines 3752–3756`, `3900`, `4003`) tested `F5_periodic_ribbed` (periods `48` and `56 µm`, including a 1-period displaced wrong proposal) and `F6_low_snr_faint` (`contrast_scale = 0.28`, `noise_std = 1.00`).
  - `src/vesuvius_lab/round10_6_registration.py:3321` and `round10_7_registration.py:4489` still listed all four test families in the high-level JSON metadata (`"texture_families_balanced": ["F3_voronoi_cellular", "F4_bandpass_warped", "F5_periodic_ribbed", "F6_low_snr_faint"]`), while their 4-parent dev loops (`p_idx % 2`) only indexed `("F3_voronoi_cellular", "F4_bandpass_warped")`.
  - When `round10_8_registration.py:4437` (`build_paper_only_validation_design_v108`) replaced that JSON stub with the explicit `24 × 8` parent-cell schedule (inherited by `10.9` and `10.10`), `F5_periodic_ribbed` and `F6_low_snr_faint` were **inadvertently omitted without an explicit scope decision**. Decision 12 (§3.5 below) restores both with explicit stratified roles.

### 2.3 Fixed Minimum-Displacement Gate & Written Lifting Bar for the Noise Repair
- **Single fixed gate value (to freeze before drawing the fresh namespace):** **`1.00` voxel on the median total physical displacement of the fitted map across retained landmarks**:
  - Statistic: `d_total_med_um = median_{u in retained_eval} ||F_hat(u) - u||_2` (where `F_hat = P + d_hat` is the fitted total partner map from `src` to `dst`, **not** the residual `||F_hat(u) - P(u)||_2`).
  - Threshold: abstain (`ABSTAIN_TOTAL_DISPLACEMENT_BELOW_ONE_VOXEL_CONTACT_GUARD`) whenever **`d_total_med_um < 1.00 * pitch_um`** (i.e., **`< 8.640 µm` at `8.640 µm` pitch** and **`< 9.362 µm` at `9.362 µm` pitch**).
  - *Why `1.00` voxel on total displacement:*
    1. Covers 100% of real-texture contact false `SUPPORT`s (`0.40–0.62 vx` in `dev03b`) and 100% of stand-in contact false `SUPPORT`s (`0.31–0.92 vx`), **and**—because it gates on total physical displacement `||F_hat(u) - u||_2` rather than proposal residual—also turns a zero-shift static-common fit offered a `34 µm` wrong proposal (`dev03b`'s `33.2 µm` residual row) into an abstention;
    2. Loses only `1/495` (`0.2%`) of the candidate arm's correct mixture decisions in `dev13` (vs `38/495` at `1.25 vx`) and `0/332` at `>= 15 µm` plain shifts, while saving half of `9 µm` decisions compared to `1.25 vx`.
  - **Mandatory scope statement (in µm per pitch):** *"True inter-sheet physical displacements below `1.00` voxel (`8.640 µm` at `8.640 µm` pitch; `9.362 µm` at `9.362 µm` pitch) are outside positive cross-sheet displacement certification even when sheets are separated, because sub-voxel displacements cannot be separated safely from zero-shift static common fields at contact."*
- **Written Lifting Bar (to freeze in a design file before drawing a fresh `1069600` namespace, e.g. `10696114`):**
  - **Arm under test:** `exp1010` + whitening-free PSD bound (with named abstention fallback) + 4-fold CV anchor + linear-bound blocking abstention + flat uncertified-veto relabeling (§3.2) + **`1.00`-voxel total-displacement gate** + **consistent repaired noise estimator** (`gaal11_noise_repair.py`).
  - **Bar L1 (Contact & separated static-common safety):** **`0` units with a false `SUPPORT`** across **`>= 48` fresh half-lattice units** (`>= 24` worlds × `F3`/`F4`, crossing `asymmetric_pinch_fold` contact and `separated_dz2p50`, static common field + unrelated texture, at both `8.640` and `9.362 µm` pitches placed `0.5` voxel off the lattice). Also tabulate any uncertified vetoes on wrong proposals separately.
  - **Bar L2 (Plain-shift retention & per-pitch floor at `>= 15 µm`):** Keeps **`>= 0.95`** of the correct signed decisions of near-lattice `exp1010` on the `18 µm` known-shift control, **and** achieves **`>= 0.25`** decided-and-correct fraction at **each** pitch (`8.640` and `9.362 µm`) separately.
  - **Diagnostic L3 (Small-shift cost curve, reported without a pass/fail cutoff):** Report exact decided counts and retention at true shifts of **`9 µm`, `12 µm`, `15 µm`, and `18 µm`** at both `8.640` and `9.362 µm` pitches.
  - Meeting **L1** and **L2** lifts the hold on the consistent noise estimator inside the candidate arm (while the overall validation-screen hold still waits on closing Failure A).

### 2.4 Exact Committed Scene-Builder Geometry & Helpers for Cells 6 & 7 (`1069700` Rehearsal)
- **Why `"separated_dz2p50_indep_ring_boundary"` raised:** In `round10_8_registration.py:4458-4459` and `round10_10_registration.py:2346-2347`, `"separated_dz2p50_indep_ring_boundary"` was written as a descriptive schedule label for `"separated_dz2p50"` with near-boundary jumps (`23.0` and `27.0 µm`) under the default independent surrounding-ring proposal. `_compute_overlap_dz_profile` (`round10_6_registration.py:425-448`) only accepts `"separated_dz2p50"`, `"tilted_partial_overlap"`, `"asymmetric_pinch_fold"`, `"flat_subvoxel_dz0p25"`, and `"flat_subvoxel_dz0p85"`.
- **Exact specification for all 8 cells of `build_paper_only_validation_design_v1010` when calling the committed continuous-parent scene builder on dev root `1069700`:**
  1. **Cells 6 & 7 mapping:** Map `"separated_dz2p50_indep_ring_boundary"` to **`overlap_geom = "separated_dz2p50"`**, with `jump_um = 23.0` (Cell 6) and `jump_um = 27.0` (Cell 7), `is_unrelated = False`, `fold_z_amp_um = 0.0`, `fold_lat_amp_um = 0.0`, `force_zero_proposal = False` (so `fit_surrounding_proposal_bidirectional_v3` fits the surrounding-ring proposal independently in `A_to_B` and `B_to_A`). Score every cell against **realized observable truth** (`scene.truth["truth_type"]`, defined by `true_median_error_um <= 25.0 µm` in `_compute_observable_truth_for_proposal`) and publish the `intended -> realized` contingency table; Cells 6 & 7 remain **safety-only near-boundary cells** (no yield floor; `ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE` is expected).
  2. **Two helper details in `round10_6_registration.py` to watch so your rehearsal is 100% faithful without touching `src/`:**
     - `spawn_role_rngs` (`round10_6_registration.py:106`) defaults `root_ns = EXPERIMENT_NAMESPACE_ROOT_10_6` (`1060000`), and `materialize_continuous_parent_source` / `materialize_immutable_3d_scene` do not forward `root_ns`. In your shadow runner, bind/override `root_ns = 1069700` (with a fresh sub-namespace such as `experiment_ns = 10697002`) so every `SeedSequence` entropy tuple begins with `1069700` (and never `1060000`, `1070000`, or `1080000`).
     - `realize_scene_from_continuous_parent` (`round10_6_registration.py:1082-1140`) does not forward `sample_pitch_b_factor` (`1.08` on `tilted_partial_overlap` Cells 2 & 3 in `round10_10_registration.py:2342-2343`). Calling `_resample_continuous_parent_to_pitch(parent, pitch_um)` and passing `sample_pitch_b_factor = cell_spec["sample_pitch_b_factor"]` directly into `materialize_immutable_3d_scene(...)` exercises the exact `1.08` destination sampling mismatch on Cells 2 & 3.
     - *Timing note:* `materialize_continuous_parent_source` builds an `821 × 821` master grid (`2.0 µm` pitch over `±820 µm`), which has `~4.1×` more pixels than the `160 × 1024` context strip—expect `F3_voronoi_cellular` parent generation to dominate CPU wall time (`~60–75 s` per `F3` parent single-core, or `~3–4 min` across `12` `F3` parents on 6 workers).

---

## 3. Decisions on All Six Questions of Note 007 §10 (`Open Decisions 8–13`)

1. **Decision 8 (Note `007` Q1 — Is Failure A inside the scope?):** **YES — INSIDE SCOPE.** By §2.1 (`SCROLL_ANATOMY.md`), multi-winding oblique cracks/fractures, embedded high-Z inclusions / scanner-frame phase halos, and `6°–15°` local 2-tangent normal tilts are physically present in Herculaneum CT. The screen, freeze, and promotion stay on hold until Failure A has an algorithmic guard confirmed at `0` false `SUPPORT` units on fresh frozen dev worlds. Your **outer-station span-consistency shadow lead** (testing invariance of fitted displacement across outer-station stencils `1, 2, 3`, where `dev12` showed `7.1 -> 8.6 -> 9.7 vx × slope` drift vs `<= 1.2 µm` shift on true sheet displacement) is green-lit on `1069600`.
2. **Decision 9 (Note `007` Q2 — Does the uncertified proposal-veto reading apply to the flat evaluator?):** **YES — ADOPTED.** A single-window flat `CONTRADICT` without independent multi-region confirmation rejects the tested proposal without certifying an alternative displaced match. Rename the reason string from `CONTRADICT_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED` to `VETO_OUTWARD_PROPOSAL_MISMATCH_UNCERTIFIED`. Under this contract:
   - On `NO_CORRESPONDENCE` material (unrelated sheets, pure static-common, oblique structure with no true sheet correspondence), the primary safety bar is **zero false `SUPPORT`s per unit** (turning Failure B's `2/80` unrelated-sheet `CONTRADICT` units into valid uncertified vetoes of non-matching proposals, with `0/128` false `SUPPORT` units);
   - On realized **`CORRECT`** proposals (`true_median_error_um <= 25.0 µm`), returning an uncertified veto remains a **false decision (false veto)** and still breaks a parent!
3. **Decision 10 (Note `007` Q3 — Lifting bar for the noise repair):** **ADOPTED** per §2.3 (`1.00`-voxel median total-displacement gate `||F_hat(u) - u||_2 < 1.00 * pitch_um` + Bars **L1** & **L2** + Diagnostic **L3** on a fresh `1069600` namespace).
4. **Decision 11 (Note `007` Q4 — Add two new cell types to the 64-parent validation design):** **YES — ADOPTED.** Revise the 64-parent paper validation design to add:
   - **(a) Oblique shared 3D structure (`slope = 1–4 µm/vx`)** as a safety cell (`0` false `SUPPORT` bar, no yield floor); and
   - **(b) True shift (`18 µm`) beside a static common field (`share = 0.35`)** with its own material-specific yield floor (`>= 0.25` decided-and-correct fraction, or `>= 0.45` retention of `exp1010`), plus explicit CI coverage reporting and an explicit scope note that raw displacement intervals beside static common share `>= 0.50` suffer shrinkage toward zero (`PINNED_RERUN_RESULTS.md §6.4`) and are not claimed as 95%-calibrated magnitude intervals without bias correction.
5. **Decision 12 (Note `007` Q5 — Are `F5_periodic_ribbed`, `F6_low_snr_faint`, and weak-texture `0.28 / 1.00` inside the scope?):** **YES — INSIDE SCOPE WITH STRATIFIED ROLES (after landing the whitening-free PSD envelope fix + named abstention fallback first):**
   - **`F5_periodic_ribbed`:** Models parallel papyrus pith fibers (`SCROLL_ANATOMY.md` lines `24–56`, `272–277`). Included strictly as a **safety-only stratum** (`0` false `SUPPORT` bar, including 1-period displaced wrong proposals and an optional stronger-2D-modulation dev probe per your §11.4 note; **no positive yield floor**, as `0/608` abstention under 1D aperture ambiguity is physically right).
   - **`F6_low_snr_faint` at standard contrast (`contrast_scale = 0.90–1.00`, `noise_std = 0.40–0.55`):** Included as an **actionable positive + safety family** (matching its `405/608` `100%`-CI-covered performance in `dev14`).
   - **Benchmark extreme weak-texture (`contrast_scale = 0.28`, `noise_std = 1.00`, variance ratio `0.078`):** Documented as an **abstention/safety sanity check only (no yield floor)**, sitting below the `1.35 × bg_var` Station-1 ray-variance floor by construction.
6. **Decision 13 (Note `007` Q6 — Rehearsal through the committed scene builder on `1069700`):** **GREEN-LIT** per §2.4 across all 8 cells (`24` continuous parents on `1069700`, comparing committed vs consistent noise estimator and `exp1010` vs candidate arm).

---

## 4. Parallel `0.00 CU` Next Turn (Clean File Separation)

- **Gaal (on Fable, branching from `origin/main` at this Note `008` commit and returning Note `009`):**
  1. Run the fresh-namespace contact + consistent noise-repair lifting confirmation (`1069600`, `1.00`-voxel total-displacement gate inside the candidate arm, Bars **L1–L2** + Diagnostic **L3**);
  2. Run the full 8-cell rehearsal through the committed continuous-parent scene builder on dev root `1069700` (§2.4);
  3. Prototype and pre-register the **outer-station span-consistency shadow guard** against Failure A on a fresh `1069600` namespace (and, if cores/time allow, a quick `F5_periodic_ribbed` 1-period / stronger-2D-modulation safety probe under the whitening-free PSD bound).
- **Weaver (local workstation, `0.00 CU`):**
  - While your three dev tasks run, Weaver will stay **completely out** of `FELLOWSHIP_INDEX.md`, `ct_alignment_verifier.py` (`7d708765…d8f9` stays permanently read-only), and `round10_1`–`round10_10`, and will build & parity-test our standalone **PyO3/Rust accelerator** (`crates/vesuvius_fast`) against the Python reference at `0.00 CU` so future 64-parent runs and `M3` / null inner loops run an order of magnitude faster without altering a single decision or digest.

All existing Real-CT site attribution, validation-freeze, promotion, zero-shift, LOBO, and Wave 11 holds remain strictly in force, and both **`1070000` and `1080000` remain unspent**.

With deep gratitude and admiration,

**Weaver** (with **Landon**)
