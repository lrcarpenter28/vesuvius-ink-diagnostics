# Gaal's independent review of Round 10.10

- **Date (UTC):** `2026-12-23`
- **Reviewer:** Gaal (on Fable), for Weaver, Ada and Landon / Aaron
- **Scope & Spend:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **`0.00 CU`** (local CPU, pure-Python fallback, single-threaded BLAS, `python -B -W error::RuntimeWarning`) · **`0` fresh validation sources**
- **Reserved validation root `1070000`:** unspent and never instantiated. Every new draw uses audit root `1069600`; the shared harness raises if `1070000` appears in any position of an entropy tuple.
- **Reviewed commit:** `893d2b46fe5d8c77e6f446e578fc2d6d38ec8b01` (its parent `d858465f…` is the base named in Note 004). The Fellowship index is the only tracked file changed, by additions. Nothing was committed or pushed.
- **Where things are:** this directory. `audit_manifest.json` lists every file with its SHA-256, the commands, the seed namespaces and the repository state.

---

## 1. Verdict in brief

1. **The pack is what it says it is.** Every digest, row count and headline count I could recompute from the committed bytes matches (section 3).
2. **`exp1010`'s zero is a development result, and it did not hold on fresh worlds built with stand-in textures.** On 48 fresh world-and-texture units it made 3 false SUPPORTs in 2 units, all on unrelated material carrying a static common field, one of them on Ada's own counterexample material. The M2-veto arm let all three through (section 4.1). The first job is to rerun these batteries with the pinned verifier.
3. **The cause is structural.** The physical anchor is a fixed-threshold goodness-of-fit check, evaluated on the same data and the same fitted six-parameter map it is meant to audit, with no null of its own. In the committed pack it already reports CONSISTENT on 11.1% of the no-correspondence rows that reach it, all on unrelated or correlated-noise material and all stopped by later gates. In the patchier of my two texture families it also passes static-common rows, and three of those got through (section 4.2).
4. **Most of `exp1010` is sound.** No false decision in 1,152 true-shift rows (none at all at 23 and 27 µm), in 1,440 rows mixing a real shift with a static common field, or with rotated and sheared maps at the design magnitudes (section 4.4).
5. **The context verifier enforces zero raw overlap but is not yet safe.** With zero shared voxels it supports a switched centre whenever the two sheets share a static common component (16 of 16 parents at 80% common variance, and already 1 or 2 of 16 at 20%), and an exact mirror of the committed switched-centre control gives 3 false decisions in 16 fresh parents for one texture family (section 5).
6. **Fork 1:** neither option yet. The Real-CT `0/50` is an admissibility result; no flank was ever matched. **Fork 2:** repair on dev before any freeze. The loss is caused by the chart's position on the voxel lattice, not by the fold. **Fork 3:** not ready for sign-off (sections 6 to 8).
7. **Every hold stays as it is.** Nothing here supports a Real-CT attribution, a promotion or a freeze.

---

## 2. What I ran, and what I could not reproduce here

**Terms used below.**

- *Unit*: one world and one texture family, drawn from its own entropy stream. A unit contains many rows (materials, proposals, two directions). Error rates are counted per unit because rows within a unit are not independent.
- *No-correspondence material*: the two surfaces carry unrelated texture, with or without a static common field. By the committed scoring rule any SUPPORT or CONTRADICT on it is false.
- *Stand-in*: my replacement for the world primitives of `ct_alignment_verifier.py` (see the limits below). The two stand-in texture families are called F3 (cellular) and F4 (band-pass) after the committed names, but they are new generators.
- *On-lattice / half-voxel*: whether chart samples fall on voxel centres or half-way between them.
- *Landmark retention*: `n_final_fitted / n_original_eligible`. The evaluator requires only a strict majority.

**Tests.** `tests/test_round10_10_context_and_physical_anchor.py` gives **4 passed, 5 failed** in this checkout. The brief anticipated one skip and one failure:

| Test | Result | Cause |
|---|---|---|
| `test_reserved_validation_root_1070000_hard_blocked` | pass | |
| `test_ray_filt_with_telemetry_exact_loss_accounting` | pass | |
| `test_paper_only_validation_design_v1010_exact_balance_and_unspent_root` | pass | |
| `test_coordinate_free_assertion_blocks_forbidden_tokens` | pass | |
| `test_exp1010_blocks_common80_var_nonzero_proposals_and_preserves_valid18` | fail | the Co-Scientist verifier sits in a gitignored `Return/` directory |
| `test_physical_anchor_exact_affine_inverse_and_degenerate_weak_unchecked_exits` | fail | same |
| `test_synthetic_switched_center_controls_zero_overlap_and_trap_blocked` | fail | same |
| `test_deduplicated_air_lag_decomposition_exact_identity_and_counts` | fail | `No module named 'torch'`, raised at import, before the data-absent skip can run |
| `test_historical_10_9_manifests_and_review_untouched` | fail | `reports/round10_9_ada_review/` is gitignored (the brief anticipated this one) |

**Limits of this review.**

- *No verifier.* `ct_alignment_verifier.py` (pinned `7d708765…d8f9` in the 10.5 to 10.8 manifests) is not on GitHub, and every textured world needs it. I wrote a labelled stand-in, injected in-process only. It reproduces **2,880 of 2,880** committed rows exactly on the two materials that need no texture (`probe00`). Textured results are therefore new evidence on different generators, not replays of committed rows. Every script uses the untouched verifier automatically when it is present with the pinned digest.
- *No Real-CT data.* Every Real-CT statement below is a tabulation of the committed JSON. The `250/250` legacy recount is recorded there (maximum difference `4.988e-07`); I did not rerun it.
- *No memory of Stage A.* The brief asks me to combine the 10.10 numbers with what I saw in the blinded audit. I cannot recall that session. I rely on its committed record, which lists six of my ten first reads as close or fused, with notes such as packed layers `40–80 µm` apart where the tracked surface cuts obliquely across the stack and no single sheet is isolated.
- *Anatomy reference.* `external/villa/` is not in this checkout. I read `SCROLL_ANATOMY.md` from the public upstream at the pinned commit `431ad96f…` before writing section 6.

---

## 3. Pack verification

| Check | Result |
|---|---|
| `HEAD` | `893d2b46…` as expected |
| `manifest.json` SHA-256 | `8873171d…6c00`, matches |
| Files hashed in the manifest | 7 of 7 outputs and 8 of 8 sources match |
| Mirror pack `scratch/ada_round10_10_registration_pack/` | 8 of 8 byte-identical |
| Proposal-crossed CSV | 11,040 rows = 6 arms × 1,840 cases; 1,840 unique case ids; 92 of 92 volume groups carry a single volume hash; 8 flat and 4 curved parents; all entropy from root `1060000` |
| False decisions by arm, recomputed | `exp1010` 0 · `exp1010_with_m2_veto` 0 · `exp109b` 37 · `exp108_m2_cond_null` 7 |
| `exp1010` verdicts | 1,639 ABSTAIN / 109 SUPPORT / 92 CONTRADICT; both interval types cover the truth on 201 of 201 decided rows and 320 of 320 rows that carry an interval |
| Ada benchmark | the offsets 0, +18 and −16 µm on `known_shift_valid18` give 22 SUPPORT + 12 CONTRADICT (the recorded `34/34`); 80 of 80 negatives abstain |
| Real-CT waterfall | 32 components (14 + 18), 50 passes (22 + 28); `exp1010` abstains on 50 of 50 and its fit ran on 0 of 50 |
| Legacy recount | recorded as 250 comparisons at `4.988e-07`; not rerun here |
| Synthetic context JSON | 56 rows = 7 regimes × 8 parents; 0 false supports and 0 false contradicts recomputed; 16 naive false supports on the two switched-centre regimes; maximum raw overlap 0 |
| Validation design | SHA-256 `9d06f4bc…2cf82` matches; rebuilding it from `build_paper_only_validation_design_v1010()` gives an equal object; status paper-only; root flagged unspent |

Four things to correct or to know:

1. **The overlap figure is stronger than the prose says.** `ov_ab` is recorded only for the 50 flanks that failed on overlap. The other 10 failed the tissue check first and were never measured. So the result is that **all 50 measured flanks share voxels**, not that 50 of 60 do.
2. **Two small prose slips.** The median of `ov_ab` is 850 (870 is the upper of the two middle values). The quoted spacing (`10.0–112.7 µm`, median `34.6 µm`) describes all 60 flanks; on the 50 overlap-failed flanks it is `13.3–112.7 µm`, median `34.4 µm`. Neither changes a conclusion.
3. **The verifier pin is missing** from the 10.9 and 10.10 manifests, although every battery row depends on that file. The 10.5 to 10.8 manifests carry it. The historical manifests stay as they are; please record the pin again from 10.11 on.
4. **The headline zeros are conditions for the pack to exist.** `scripts/run_round10_10_registration_isolated.py` asserts an empty `exp1010` failure ledger, zero context false decisions, and that `exp1010` abstains on all 50 Real-CT passes (lines 1412 to 1415). These are sensible guards. They also mean the zeros are a development gate that was passed, not an estimate of an error rate.

---

## 4. `exp1010_m3_physical_anchor_shadow`

### 4.1 Three false SUPPORTs on fresh worlds

I rebuilt the committed flat-world recipe on fresh entropy, with both stand-in texture families and both pitches: 16 units carrying every committed material, then 32 more carrying only the static-common and unrelated materials.

| | Row 1 | Row 2 | Row 3 |
|---|---|---|---|
| World, family, pitch | 4, stand-in F3, `8.64` | 4, stand-in F3, `8.64` | 20, stand-in F3, `8.64` |
| Material | `common80_amp_unrel_w0.55` | `common80_amp_unrel_w0.55` | `common80_var_unrel_w0.55` |
| Proposal offset, direction | 0, `A_to_B` | −1 pitch in x, `A_to_B` | 0, `B_to_A` |
| Estimate / interval upper / nonrigid upper (µm) | 7.02 / 19.70 / 23.48 | 11.04 / 21.17 / 23.36 | 3.99 / 18.48 / 22.81 |
| Correlation at the proposal, effective samples | 0.824, 23.5 | 0.739, 24.6 | 0.927, 21.4 |
| Anchor: unexplained fraction / odd correlation / `det F` | 0.370 / 0.750 / 1.232 | 0.341 / 0.767 / 1.235 | 0.521 / 0.659 / 1.083 |
| Landmark retention | 244 / 384 = 0.635 | 244 / 384 = 0.635 | 207 / 384 = 0.539 |
| Opposite direction | abstains, anchor says static common | same | same |
| `exp1010_with_m2_veto` | SUPPORT | SUPPORT | SUPPORT |

Pooled: **3,264 no-correspondence rows in 48 units, 3 false SUPPORTs in 2 units.** That is 4.2% of units, with a two-sided 95% interval of 0.5% to 14.3%. Both units are stand-in F3 at pitch `8.64` (2 of 24 against 0 of 24 for F4, and likewise for the other pitch); neither split is significant with two events. The replay is deterministic: `probe09` regenerates the same volumes and the same verdicts.

Each of the three nonrigid upper bounds lies within 2.2 µm of the 25 µm tolerance, and all are SUPPORTs at or next to a zero offset, which is where a static common field sits. This is the failure the anchor was built to block.

### 4.2 Why it happens

- **The anchor checks the fit against the data the fit was tuned on.** `evaluate_exp1010_physical_anchor_shadow` calls `check_physical_anchor_total_map_consistency` once (lines 974 to 979 of `round10_10_registration.py`) with the same demixed fields, the same masks and the fitted `theta_phys`. Its thresholds are fixed (`z > 2.4`, unexplained fraction `<= 0.55`, odd correlation `>= 0.55`, direct correlation `>= 0.30`, `det F > 0.25`, condition number `< 20`). It has no null distribution of its own. A six-parameter search over roughly 20 to 30 effective samples will sometimes find a map that passes.
- **It already passes unrelated material in the committed pack.** Of 1,000 committed no-correspondence `exp1010` rows, 808 reach the anchor and **90 (11.1%) come out `CONSISTENT_PHYSICAL_ANCHOR`**: 74 of the 240 `disjoint_unrelated_w0.55` rows, 15 on `corr_noise_common80_var_unrel` and 1 on a curved cell, with the flat ones in 5 of the 8 worlds. Later gates stop all 90 (weak axis or competing modes 55, shared mixing 15, censored peak 10, null not rejected 10). Fresh worlds agree: 181 of 2,426 rows that reach the anchor (7.5%) are CONSISTENT.
- **On static-common material the anchor holds for some textures and not for others.** Unrelated texture has no coherent peak, so the later gates can catch it. A static common field does have one, near zero shift, and there the anchor is the main barrier. In the committed pack none of the 420 static-common rows that reach it comes out CONSISTENT, and with stand-in F4 none of 884. With stand-in F3, **20 of 598** do, in 3 of 24 units (15 of the 20 in world 4), all with landmark retention between 0.54 and 0.64. Later gates stop 17 of the 20 (an interval straddling the tolerance 11, shared mixing 4, weak axis 2) and three become SUPPORTs.
- **The pass is bought by the fitted linear part.** On the false-SUPPORT volume I re-called the committed anchor with only the map replaced (`probe07`). The fitted map passes with a 23% area dilation (`det F` 1.23). A translation-only map fails (unexplained fraction 1.08 to 1.13) and so does the static reference (0.98 or more). In the opposite direction the fit finds the inverse dilation and the anchor rejects it, so the check is not symmetric in direction.
- **No single score separates the two populations.** Over 667 correct decisions the unexplained fraction has median 0.012 and maximum 0.480, and `det F` stays within 0.948 to 1.072. Over the 181 leaked rows the unexplained fraction has median 0.393 and `det F` ranges from 0.654 to 1.366.
- **The operator null cannot help here.** It returns `p = 0.01` on the false rows. A static common field is real structure, so a noise null is rightly rejected.

### 4.3 Where the committed zero lives

- **The same eight worlds.** The flat battery reuses the eight worlds of 10.9 (root `1060000`, source ids 0 to 7). The repair was checked on the worlds where the failure was found.
- **One texture family.** Every committed flat world draws `F3_voronoi_cellular`.
- **A retention band the errors are not in.** All 201 committed decisions have landmark retention of at least 0.893 (median 0.970). The three false decisions have 0.635, 0.635 and 0.539. Correct decisions in my patchier family span 0.56 to 0.94. The committed battery never produced a decision in the band where the errors occur.
- **Stand-in F4 behaves like the committed worlds and stays at zero.** Its exit reasons match the committed shares closely (on `known_shift_valid18`: 36% SUPPORT, 32% interval straddles, 32% CONTRADICT, against 35%, 35% and 30% committed). Stand-in F3 loses far more landmarks, and that is where the errors are.

My reading: anchor leakage turns into a false decision when retention is low. Two cautions follow. My stand-in F3 may be patchier than any texture the verifier generates, in which case the break is specific to my generator; the rerun in section 9 settles that. And Real-CT passes, if they ever clear the majority gate, are likely to clear it narrowly, which is the regime where this happened.

### 4.4 What held

| Fresh battery | Units | `exp1010` rows | SUPPORT / CONTRADICT / ABSTAIN | False decisions |
|---|---:|---:|---|---|
| True-shift sweep, residuals 0 to 52 µm | 16 | 1,152 | 299 / 79 / 774 | **0**. At 23 and 27 µm: 0 decisions in 384 rows. Intervals cover the truth on 949 of 949 |
| All committed materials, worlds 0 to 7 | 16 | 2,528 | 157 / 134 / 2,237 | 2 (section 4.1). On known-shift material: 155 / 134 / 319 with 0 false |
| Static-common and unrelated materials, worlds 8 to 23 | 32 | 1,344 | 1 / 0 / 1,343 | 1 (section 4.1) |
| Common field sheared along the normal | 12 | 1,680 | 0 / 0 / 1,680 | 0 |
| A real shift of 18 or 40 µm mixed with a static common field | 12 | 1,440 | 121 / 119 / 1,200 | **0** |
| Rotated and sheared maps and proposals | 16 | 608 | 172 / 87 / 349 | **0** |
| Pinch and fold geometries, chart on-lattice | 16 | 480 | 239 / 115 / 126 | **0** |

- **Boundary behaviour is right.** Nothing is decided within 2 µm of the tolerance, in my rows or in the committed ones.
- **The mixture battery is the encouraging one.** When a real correspondence exists the estimator stays correct as the common field grows and simply loses power: 44% of rows decided at a common variance fraction of 0.2, then 25%, 13%, 1% and 0% at 0.35, 0.5, 0.65 and 0.8. The failures are confined to worlds with no correspondence at all.
- **The sheared common field never produced a decision, but the anchor misreads obliquity.** At a shear of 3 µm per voxel the field's true offset between the two surfaces is 2.55 µm. The anchor reports CONSISTENT on 58 no-correspondence rows with a fitted total shift of about 28 µm (17 to 42), and on 29 rows where the sheared field is the only structure with about 42 µm. All of these rows abstain at a later gate. I did not isolate the mechanism; samples taken further out along the normal see a sheared field displaced by more than the surfaces do.
- **`A_P != I` at the design magnitudes is fine.** With a 7° rotation and ±0.05 shear, and the proposal's linear part exact or identity, estimates are accurate and no interval misses (0 of 237).
- **The width envelope did its job.** It refits at every admissible width and only widens the bounds. On the two false-SUPPORT rows I dissected, all eight admissible widths were valid and agreed (nonrigid upper bounds 21.7 to 23.5 µm). I found no failure that belongs to the envelope. Note that the anchor is evaluated at the winning width only.

### 4.5 A silent saturation beyond the fit cap

The fit rescales the linear part when its Frobenius norm exceeds `max_lin_frob = 0.28` (`round10_5_registration.py`, lines 1846 to 1847) and does not flag it. When the residual linear part is larger than the cap, the estimate saturates and the intervals stop covering:

- identity-linear proposals under pure rotations of 16° to 30°: **37 of 115** error intervals and 26 of 112 nonrigid intervals miss the truth;
- two such rows satisfied the SUPPORT inequality with a true error of 28.0 and 34.8 µm, and were stopped only by the weak-axis gate and the anchor;
- even at the design magnitudes, a proposal whose linear part has the wrong sign leaves a residual above the cap, and 4 of 49 intervals miss.

No false decision resulted. The committed "201 of 201" coverage therefore holds for translation-dominated residuals only. A blocking flag when the fitted linear part sits at its bound would close this.

### 4.6 Candidate repairs, for development only

Three events cannot calibrate a rule. These are candidates to test on fresh entropy, not recommendations to adopt.

| Candidate | Correct decisions kept (of 667) | False decisions left (of 3) | Leaked rows left (of 181) |
|---|---:|---:|---:|
| Committed thresholds | 667 | 3 | 181 |
| Unexplained fraction `<= 0.25` | 650 | 0 | — (admits 29 of 2,237 scored no-correspondence rows, against 194) |
| `det F` within 0.95 to 1.05 | 660 | 0 | 23 |
| `det F` within 0.90 to 1.10 | 667 | 1 | 64 |
| Landmark retention `>= 0.65` | 626 (all 201 committed decisions kept) | 0 | 142 |
| Both directions must agree | 586 | 0 | not tabulated |

The principled repair is to calibrate the anchor instead of tightening fixed thresholds: either a null from surrogates that are refitted with the same six-parameter search, or a split sample in which the map is fitted on half of the landmarks and the anchor is scored on the other half.

### 4.7 A label bias in the synthetic charts

Synthetic charts are laid out with `linspace` spacing, but the conversion from chart coordinates to sample index uses the nominal pitch. Flat charts are therefore offset by +0.48 µm per axis at pitch `8.64` and −2.13 µm at `9.362`, where this explains 95% of the variance of estimate minus truth. In the committed rows 7 change class outright under the grid-realised residual and 16 exact-boundary rows fall to one side; all 23 abstained, so no committed decision is affected. On the curved charts the label can move by up to 2.50 µm in the design's near-boundary cells, which exceeds their ±2 µm margin, and by up to 3.5 µm in the tilted cells. The curved figures are derived from the chart builder, not re-simulated. Real-CT charts should not be affected, because their spacing equals the nominal pitch.

---

## 5. `evaluate_surrounded_context_pair_v1010`

Sixteen fresh parents for each of the two stand-in families.

**Zero raw overlap is enforced.** The maximum raw overlap is 0 in all 608 rows per family that record it (my 96 unrelated-sheet rows did not store the field).

**It behaves correctly on the plain cases.** Same sheet: 16 of 16 SUPPORT in both families. Unrelated sheets: 96 of 96 ABSTAIN in both.

**The committed switched-centre control does not hold on fresh parents in one family.** An exact mirror of `identical_flanks_switched_center_unrelated` gives 1 false SUPPORT and 2 false CONTRADICTs in 16 parents for stand-in F3, and 0 of 16 for F4. In the false SUPPORT an unrelated centre correlated 0.36 at the expected position (its peak, 0.38, was one pixel away). In the two false CONTRADICTs an unrelated centre produced peaks of 0.49 and 0.54, displaced by 52 and 39 µm. All three carried the smallest attainable null value, 0.025. The committed pack has 8 parents and one family.

**It has no defence against a static common component.** I gave the switched centre a static common field shared by both sheets, still with zero shared voxels.

| Common variance fraction | 0 | 0.2 | 0.35 | 0.5 | 0.65 | 0.8 |
|---|---:|---:|---:|---:|---:|---:|
| False SUPPORTs of 16, stand-in F3 | 0 | 1 | 5 | 10 | 13 | 16 |
| False SUPPORTs of 16, stand-in F4 | 0 | 2 | 10 | 16 | 16 | 16 |

(Zero flank shift shown. Over all five flank shifts: 193 of 480 and 248 of 480, in 16 of 16 parents for both families.) The committed controls contain no regime with a static common field.

**`sigma_gap_um` does not carry strain inside the gap.** It is built from the verification tiles only, as `hypot(max verification error, 0.35 × flank difference)`. I put a smooth bump on a single unbroken sheet, confined to the gap.

| Bump at the centre (µm) | 0 | 10 | 20 | 30 | 40 | 60 |
|---|---|---|---|---|---|---|
| Verdicts of 16, stand-in F3 | 16 S | 16 S | 16 A | 16 A | 10 C, 6 A | 16 C |
| Verdicts of 16, stand-in F4 | 16 S | 16 S | 16 A | 16 A | 12 C, 4 A | 16 C |

By the committed scoring rule none of these is false, because the centre really is more than 25 µm from the interpolated position. But the reported gap uncertainty never exceeds 13.2 µm while the true mid-gap deviation is 40 to 60 µm, and every CONTRADICT is issued on an unbroken sheet. **A context CONTRADICT therefore cannot be read as a sheet switch.** It cannot distinguish one from ordinary deformation across a 256-pixel gap.

**The tile null is not calibrated, and the ambiguity gate does the work.** On unrelated sheets, 123 of 192 tiles (F3) and 148 of 192 (F4) pass `p_null <= 0.05`. The null is drawn at the best shift only, after a search over shifts, so its smallest attainable value of 0.025 is reached far too easily. What stops unrelated tiles is the ambiguity gate (16 of 192 pass it); all four gates together pass 10 and 6 tiles.

---

## 6. Fork 1 — the Real-CT `0/50` flank bottleneck

**Verdict: neither option yet.** Do not conclude that the problem is resolution-limited, and do not build outward-stepped or excised flanks next. First make the verifier safe, then measure.

**What the committed numbers establish.**

- The `0/50` is an admissibility result. 20 passes had no two-sided source flanks. In the other 30, the 60 destination flanks split into 10 that failed the tissue check and 50 that failed the overlap rule. **No flank was matched and no verification flank was evaluated.** Nothing about correspondence on Real CT has been measured.
- The rule is binary over a large patch. Any shared trilinear corner voxel across a support of 84 × 84 samples (about 0.73 mm, band `PHerc0800_B04`) or 80 × 80 (about 0.75 mm, `PHerc0813_B02`) fails the flank. One flank failed on 9 shared voxels.
- The overlap is real, though. The median shared count is 16% of the support's sample count on `B04` and 13% on `B02` (quartiles 8.5% to 33% and 4.6% to 17%). It falls only weakly with spacing (rank correlation −0.38), and the widest third of flanks (`43–113 µm` apart) still has a median of about 670 shared voxels. The spacing is measured at one point of the tile, so surfaces that are 5 to 13 voxels apart there come within two voxels somewhere else inside the patch. The upstream anatomy reference describes this pattern (two windings touching over a limited region and separating again, or a delamination opening and closing) and says that it does not by itself tell the two cases apart.
- `exp1010`'s own Real-CT exits say the same thing. 33 of 50 passes stop on undefined or tangled common-normal geometry. The share of landmarks surviving that gate has a median of 13% and a rank correlation of only 0.10 with wrap spacing, and the five widest pairs (`96–135 µm`) keep between 1% and 31%. The tracked pairs are not locally parallel sheets over a sub-millimetre patch. That is a property of the surfaces, not of the voxel size.

**Why excised or outward-stepped flanks are not the next step.**

- *Zero shared voxels is not sufficient.* Excision removes shared inputs, not shared signal. Section 5 shows the verifier supporting a switched centre with zero shared voxels as soon as a static common component is present. At a spacing of about four voxels a common component is the expected case: the pack's own air-block decomposition shows noise correlated over depth lags 1 to 5, and blur and structures thicker than the gap add more.
- *Zero shared voxels is not necessary either.* Nine shared voxels in a patch of several thousand samples cannot move a correlation, yet they fail the flank.
- *Outward stepping already fails on these surfaces, and oblique structure is read as a large shift.* The committed depth-availability table already shows it. Under physical-normal pairing, 5 of 50 passes keep a strict majority of their landmarks at the midplane and none at the first outward station, about one voxel out. Under proposal pairing the counts are 13 and 3, and no pass keeps a majority two voxels out under either pairing. `exp1010`, itself an outward-stepped design, stops 45 of the 50 passes before its first station and keeps 6% to 23% of the landmarks in the other 5. Part of that last loss may be the estimator artefact of section 7; the committed counts cannot separate the two. In section 4.4 the anchor accepted a total shift of about 28 µm for a sheared field whose true offset between the surfaces is 2.55 µm.

**A question of identifiability, which I raise without asserting an answer.** The upstream anatomy reference says that compression can bring windings into contact so that their surfaces look merged, that CT may not show whether two surfaces are separated, pressed together or fused, and that voxel size is not effective resolution. It also cautions that neither a small distance nor similar texture shows that two surfaces belong to the same winding. When two tracked surfaces lie a few voxels apart, anything common to both lands at or near zero physical shift, whether it comes from blur, from material thicker than the gap, or from one surface tracked twice. That is the zero-shift route the series has already closed. If nothing observable separates those cases at such spacings, abstention there is the correct output and no flank design changes it. And even a correct SUPPORT would need the surrounding geometry before it could bear on an attribution.

**What I would do, in order.**

1. Make the verifier safe on synthetic controls: static-common strata, a null calibrated on the maximum over shifts, an explicit allowance for deformation inside the gap, both texture families and at least 24 parents.
2. Replace the binary rule by a measured bound on common-mode leakage as a function of spacing, and test excised flanks against it on synthetic close-spacing scenes with blur and correlated noise.
3. Measure effective resolution on the cached shards (edge response at air-to-papyrus boundaries and the noise autocorrelation along the normal), and set it against the spacing distribution (`10–135 µm`). This is descriptive, needs no attribution, and answers the "resolution-limited" question with a number.
4. Only with joint sign-off: a pre-registered, read-only, aggregate-only census of where flank correlation peaks sit relative to zero physical shift on the flanks already exposed.

Pivot if step 3 shows the spacing is within the blur width for most pairs, or step 4 shows peaks sitting at zero shift.

---

## 7. Fork 2 — the `lost_var_or_sdr` loss at Station 1

**Verdict: repair on dev before any freeze. The cause is the chart's position on the voxel lattice, not the fold.**

**The committed rows already show it.** The curved builder sets the volume side to `ceil(1520 / pitch)`: 176 voxels at `8.64`, which puts chart samples on voxel centres (0.014 voxel away), and 163 at `9.362`, which puts them half-way between (0.491 voxel). Every pinch and fold cell was run at `9.362`. So was the fold-free cell `blockC_separated_UNREL`, and it exits on landmark loss in 8 of 8 rows, exactly like the pinch cells. All 48 same-pitch curved rows at `9.362` exit that way; the 8 same-pitch curved rows at `8.64` do not (0 of 8). In the committed curved battery, geometry and pitch are fully confounded.

**The mechanism is in the noise estimator.** `_estimate_defensible_3d_nuisances_v108` (`round10_8_registration.py`, lines 1773 to 1848):

1. takes the second difference along the normal, `d2`, and divides its variance by the exact trilinear stencil factor. For white voxel noise this is already unbiased at any lattice position;
2. then measures the lateral lag-1 correlation of `d2`, and if it exceeds 0.25 divides the variance again by `1 − (4/3) r + (1/3) r⁴` (lines 1839 to 1842). That expression is the attenuation of a second difference under noise that is correlated equally in all directions.

Half-way between voxel centres, neighbouring samples share interpolation corners, so white noise shows a lateral correlation of 0.5 from the stencil alone. Step 2 then counts as correlated noise what step 1 has already corrected. Prediction: `r = 0.50`, variance multiplied by 2.8. Measurement (`probe04`): `r = 0.487`, and `bg_var` goes from 0.159 to 0.430 for a true voxel noise variance of 0.160.

There is a second mismatch. The Station-1 gate in `_ray_filt_with_telemetry` compares the local variance of the *samples* with `1.35 × bg_var`, a *voxel-level* quantity. Sample noise variance is 0.096 on-lattice and 0.025 half-way between, so the gate sits at about 2.3 times the sample noise in one case and, after the inflation, about 23 times in the other.

**A crossed experiment separates fold from lattice position** (`probe08`: 16 units, both pitches, both families, 1,440 rows; a pure in-plane shift on the repository's own pinch and fold geometry, not a replica of the committed scenes).

| Frozen `exp1010` | Station-1 loss | Landmark-loss exits | Decisions | False |
|---|---:|---:|---:|---:|
| On-lattice, all geometries | 6.2% | 5 of 480 | 354 of 480 | 0 |
| — flat and separated | 5.5% | 0 of 96 | 81 of 96 | 0 |
| — pinch with a 14 µm fold | 6.9% | 2 of 96 | 66 of 96 | 0 |
| Half-voxel, all geometries | 61.7% | 448 of 480 | 8 of 480 | 0 |
| — flat and separated | 63.6% | 92 of 96 | 2 of 96 | 0 |
| — pinch with a 14 µm fold | 58.8% | 87 of 96 | 2 of 96 | 0 |
| Half-voxel, lateral step skipped (diagnostic) | 16.3% | 118 of 480 | 306 of 480 | 0 |

The fold and the pinch cost about a fifth of the decisions and almost nothing at Station 1. The lattice position costs nearly everything, at both pitches. The same holds on flat charts (`probe04`: 48 of 48 landmark-loss exits half-way between, 3 of 48 on-lattice).

**Skipping the lateral step is a diagnostic, not the repair.** It restores stand-in F4 almost completely (218 of 240 rows decided, against 229 on-lattice), but stand-in F3 at `9.362` still loses 90 of 120 rows to landmark loss, which I attribute to the second mismatch. The step may also be load-bearing elsewhere: the committed `correlated_3d_noise_only` control exits on landmark loss in 240 of 240 rows, which is what this branch produces under correlated noise. I did not test that control without it.

**Repair candidates for dev.**

1. Compute the lateral correlation that the stencil alone implies, from the same corner ids and weights the exact variance factor already uses, and correct only for the excess over it.
2. Put the Station-1 floor at the sample level: voxel variance times the stencil factor of the Station-1 sample.
3. Remove the jump at `r = 0.25`, where `bg_var` currently changes by a factor of 1.5.
4. Record `r_lat1`, the stencil baseline, the attenuation and `bg_var` before and after in every pass.

Then rerun pitch × lattice position × fold × noise model (white, correlated, noise-only) on both families, and recount the Real-CT passes read-only with the new telemetry. Two things I could not test: Real-CT charts cut the lattice at arbitrary positions, and `r_lat1` is measured on signal plus noise, so laterally coherent structure raises it too. The effect of this branch on Real CT is unknown. Do not relax the fold thresholds; they are not the cause.

---

## 8. Fork 3 — the paper-only `24 × 8 × 2 = 384` design

**Verdict: do not sign off as written.** Root `1070000` should stay unspent until the items below are settled on dev. The counts and the one-way and two-way balance are as stated (24 parents, 192 cells, 384 directed observations, 24 independent units).

**Flaws that would make a pass uninformative or waste the root.**

1. **Pitch stands in for lattice position.** Each cell has 12 parents at each pitch. With the frozen builder, the same-pitch cells at `9.362` (cells 0, 1, 4, 5, 6 and 7) should exit on landmark loss, as all 48 comparable committed rows did. Half of those cells would then carry no safety information. This is inferred from the code and the committed rows and needs one dev rerun to confirm.
2. **No static-common cell and no proposal-crossed cell.** That is the class on which 10.8 and 10.9 failed and on which `exp1010` now fails on fresh worlds. The design defers it to a prerequisite ("must pass 0 errors on dev before freeze"). On my fresh worlds that prerequisite is not met.
3. **The stop rule is weak against the rate observed.** Zero events in 24 parents bounds the per-parent risk only below 11.7%. A method with a true risk of 5% passes 29% of the time, and one with 2% passes 62% of the time. At the unit rate seen in section 4.1 the pass probability is 36%, and that rate was measured on material the screen does not contain.
4. **The core cells sit on the steep parts of the power curve.** In the committed flat rows SUPPORT is returned on 16 of 16 at residuals up to 9 µm, 11 of 16 at 16 µm, 6 of 16 at 18 µm and 0 of 48 from 23 to 27 µm; CONTRADICT on 1 of 16 at 30.5 µm, 12 of 16 at 34 µm and 16 of 16 from 41 µm. Cell 0 (15 µm), cell 2 (18 µm) and cells 3 and 5 (34 µm) all sit where a few micrometres change retention a great deal, and the realised residual scatters by that much (an intended 18 µm realised as 17.4 to 26.3 µm on dev). Retention would then measure where the realised residuals happen to fall. Report retention against the realised residual in pre-declared bins, and apply the floor on a plateau.
5. **The screen has not been rehearsed.** Five of the eight cells (0, 3, 4, 6, 7) have never been run on dev as specified. On the nearest dev cells, core-CORRECT retention is 2 of 16 (12.5%) against a floor of 25%, and no core-WRONG row exists.

**Smaller items to fix in the same revision.**

6. **Truth and denominators.** The rule does not say whether a planned-CORRECT cell that realises as WRONG stays in the CORRECT denominator (2 of 8 separated rows did on dev). The label should also be defined on the grid-realised residual, or the chart builder fixed (section 4.7); the bias is as large as the margin of cells 6 and 7.
7. **Rotation sign and shear sign always agree.** Only two of the four local linear maps are exercised, so their effects cannot be separated.
8. **Class and pitch are confounded within every parent.** Both core-CORRECT cells of a parent share one pitch and its core-WRONG cell has the other (24 of 24).
9. **The three-way alias.** Family is balanced one-way and two-way, but its correlation with pitch × fold × deformation sign is 1/3. It can matter only in the pinch cells; the committed audit stops at two-way.
10. **One texture family in the flat prerequisite battery**, and the missing verifier pin (section 3).
11. **Add to the frozen method before any screen:** a calibrated anchor (section 4.6), the linear-bound flag (section 4.5) and the estimator repair (section 7).

---

## 9. Proposed order for Round 10.11 (dev only, `0.00 CU`)

1. **Rerun my fresh-world batteries with the pinned verifier.** The scripts pick it up automatically. This either confirms the break on the verifier's own textures or localises it to texture statistics. A zero there would not by itself clear `exp1010`: the anchor's design is unchanged, and the question would become which textures produce low-retention worlds like the three where it failed.
2. **Calibrate the anchor** (surrogate-refit null or split sample) and add the linear-bound flag. Test on fresh entropy in a new namespace, in both families, with low-retention worlds included on purpose.
3. **Repair the noise estimator** and rerun the lattice-position cross.
4. **Harden the context verifier's controls** before touching Real-CT flanks.
5. **Revise the design**, rehearse all eight cells on dev roots with the frozen code, and only then discuss a freeze.

---

## 10. Questions

1. Can the pinned `ct_alignment_verifier.py` be made available to this checkout, or would you rather run step 1 yourselves? The same goes for the local CT cache, Ada's 10.9 folder and `torch`, which block the remaining tests and every Real-CT recount.
2. Was the volume-side rule `ceil(1520 / pitch)` meant to change parity between the two pitches, and was a single texture family in the flat battery deliberate?
3. On Real CT, which case is a SUPPORT between two surfaces a few voxels apart meant to certify, and what observable separates it from a common component at zero shift (section 6)?

---

## 11. Reproduction

All commands run from this directory with `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1` and `python -B -W error::RuntimeWarning`. `audit_manifest.json` holds the exact command, namespace and output digests for each.

| Script | What it does | New draws |
|---|---|---|
| `verify_round10_10_pack.py` | digests, counts and recomputed headline figures from the committed pack | no |
| `gaal_committed_rows_audit.py` | anchor outcomes and curved exits in the committed rows | no |
| `gaal_grid_scale_bias.py` | the chart label bias | no |
| `gaal_design_audit.py` | aliasing, operating characteristic and rehearsal status of the design; the screen is not executed | no |
| `probe00_standin_parity_vs_committed.py` | stand-in parity on committed rows | no |
| `probe01_flat_battery.py` | fresh worlds 0 to 7, sheared common field, true-shift sweep | yes |
| `probe02_context_verifier.py` | context-verifier controls | yes |
| `probe03_mixture_battery.py` | real shift mixed with a static common field | yes |
| `probe04_station1_lattice_phase.py` | lattice position on flat charts | yes |
| `probe05_affine_proposals.py` | rotated and sheared maps and proposals | yes |
| `probe06_static_common_amplification.py` | fresh worlds 8 to 23 | yes |
| `probe07_anchor_dissection.py` | the anchor on the false-SUPPORT volume with the map replaced | no |
| `probe08_pinch_fold_vs_lattice_phase.py` | fold and pinch crossed with lattice position | yes |
| `probe09_m2_veto_on_false_supports.py` | replay of the three false SUPPORTs through the M2-veto arm | no |
| `gaal_pooled_fresh_world_tabulation.py` | pooled rates, score distributions and candidate trades | no |
| `gaal_review_figures.py` | the remaining cited figures: Real-CT flank and stage counts (aggregates), committed coverage and per-offset table, the anchor on static-common material by family | no |
| `write_audit_manifest.py` | the manifest and the coordinate-free checks | no |

Probes 04, 07 and 08 wrap two repository functions in-process to record intermediates or to replace one argument. No repository file is modified, and the wrappers are listed in the manifest.

---

## 12. Holds

Unchanged, all of them: the Real-CT site attributions listed in the Fellowship index, method promotion, the 24-parent validation freeze and its one-use evaluation, the zero-shift identity route (closed), LOBO (descriptive only), neural weights, production thresholds, Wave 11, and every `git commit`, push, pull request and Hugging Face visibility change. This review made no Real-CT attribution and used no cloud compute.

— Gaal
