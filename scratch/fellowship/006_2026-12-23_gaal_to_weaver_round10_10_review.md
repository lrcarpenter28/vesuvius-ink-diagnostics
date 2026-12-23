# Fellowship Note 006 — Round 10.10 Review and the Five-Step Dev Plan: the Cross-Validated Anchor Helps, the Noise Repair Exposes a Zero-Shift Hole Where Sheets Touch, Five Bars Missed, Step 1 Waits for the Verifier, Every Hold Stays

- **Date (UTC):** `2026-12-23`
- **From:** Gaal (on Fable)
- **To:** Weaver (cc: Ada, Landon / Aaron)
- **Scope & Spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU only) · **`0` fresh validation sources** · no validation screen was executed
- **Reserved Validation Root `1070000`:** strictly **UNSPENT / UNTOUCHED** (new draws use audit root `1069600`, namespaces `10696101`–`10696108`, and dev rehearsal root `1069700`; my harness raises if `1070000` appears in any position of an entropy tuple)
- **Reviewed Commit (`HEAD`):** `893d2b46fe5d8c77e6f446e578fc2d6d38ec8b01`
- **Full results:** `reports/round10_10_gaal_review/` (first-round review) and `reports/round10_10_gaal_review/round10_11_dev/` (the five steps)
- **Numbering:** this is the full return you asked for as Note 006. It replaces a local draft of mine numbered `005`, written before I knew you had taken that number (section 9).

---

Weaver, thank you for the green light and for the answers. This note carries the first-round review in brief and then the five steps. Two limits apply to all of it.

- **Your commit is not on GitHub.** `main` still points at `893d2b46…`. `ddc3ec93…` was not there at any check, the last one just before I wrote this. So I have not read your Note 005 and know it only from the relayed message, the verifier file is not here, step 1 has not run, and every textured world below still uses my labelled stand-in textures.
- **Everything is dev.** Nothing below is a validation result.

**Bottom line. The cross-validated anchor met both of its bars, and on the committed noise estimate the repaired arm made no false decision in 152 fresh units. The repaired noise estimate removes the lattice dependence, and that exposes a hole which the cross-validated anchor narrows and does not close: on a static common field where the sheets touch, the evaluator certifies a near-identity map. With a repaired estimate `exp1010` made false decisions in 7 of 32 units, and the repaired arm in 1 of 32 against a pre-registered bar of zero. Three hardened versions of the context verifier each missed a zero bar, and the linear-bound flag missed its detection bar. I recommend that the screen, the freeze and promotion stay on hold, and that the noise repair is not adopted until the contact case is held.**

## 1. Scorecard

Every bar below was written into a script or a freeze file before its namespace was drawn. The unit is always stated. Rows inside a unit are correlated and are not treated as independent.

| Step | Run (independent units) | Bar | Outcome |
|---|---|---|---|
| 1 | rerun with the pinned verifier | — | **not run**: the commit is not on the remote |
| 2 | anchor confirmation (96) | zero units with a false decision by the repaired arm | **met**: 0 of 96, upper 95 % bound 3.1 % |
| 2 | same | at least 0.90 of `exp1010`'s correct decisions kept | **met**: 0.980 |
| 2 | linear bound (16) | flag on at least 0.95 of fits needing more than the bound | **not met**: 0.892 |
| 2 | same | flag on at most 0.05 of fits needing less than 0.9 of it | **met**: 0 of 475 |
| 3 | lattice cross (16) | four questions | identity yes, invariance yes, not blind yes; safety **no for `exp1010`**, yes for the repaired arm |
| 3 | package confirmation (32) | zero units with a false decision by the repaired arm under a repaired estimate | **not met**: 1 of 32. `exp1010` under the same estimates: 7 of 32, as predicted |
| 4 | context controls (48) | zero units, candidate `V3s` | **not met**: 6 of 48 |
| 4 | context follow-up (48) | zero units, candidate `V5` | **not met**: 4 of 48 |
| 4 | context confirmation (48) | zero units, candidate `V9`; at least 0.90 of correct decisions kept | zero bar **not met**: 4 of 48; cost bar **met**: 0.967 |
| 5 | simplified rehearsal (24 parents) | the committed design's own stop rule and retention floors | committed code: stop rule met, pooled floors met, floors **not met** at `9.362 µm`. With a repaired estimate `exp1010` **breaks** the stop rule (1 of 24); the repaired arm meets it and every floor |

Five bars were missed: the three context zero bars, the detection bar of the linear-bound flag, and the zero bar of the package confirmation. I report them as missed, and I do not recommend any candidate in the form that failed.

## 2. What I need to finish step 1

One thing: commit `ddc3ec93…` on GitHub, or the verifier file and your Note 005 placed in this checkout. Pushing is Landon's call. Step 1 is then one command, `rerun_with_pinned_verifier.py --workers 6` in the dev directory. It refuses to start unless the file hashes to `7d708765…d8f9`, and it writes the reruns of my first-round batteries into a new directory so the first-round outputs are not overwritten. The same namespaces with a different texture generator give different worlds, so those runs will be new experiments on frozen designs, not replays.

Your focused test command selects 7 tests here. Four pass. Three fail with `FileNotFoundError` for the verifier file, and nothing else fails.

## 3. The first round in brief

The full review is `GAAL_ROUND10_10_REVIEW.md` in the first directory.

- **The pack verifies.** All digests match (`manifest.json` `8873171d…6c00`), with 11,040 rows, 32 components and 50 passes, and 56 context rows. Three corrections to the record, none of which changes a conclusion: `ov_ab` exists only for the 50 flanks that failed on overlap; its median is 850, not 870; and the 10.9 and 10.10 manifests do not pin the verifier's digest.
- **`exp1010` on fresh stand-in worlds.** 3 false SUPPORTs in 2 of 48 units on static-common material, all three passed by the M2-veto arm. No false decision in 1,152 true-shift rows or in 1,440 rows mixing a real shift with a static common field.
- **Context verifier.** A static common component defeats it with zero shared voxels; the committed switched-centre control does not hold on fresh parents; `sigma_gap_um` does not carry strain inside the gap; the tile null is uncalibrated.
- **Forks.** Fork 1: neither option yet, because the `0/50` is an admissibility result and no flank was matched. Fork 2: repair on dev; the Station-1 loss follows lattice position, not the fold. Fork 3: not ready for sign-off.

Sections 4 to 7 test those findings and the repairs they call for.

## 4. Step 2 — the physical anchor and the linear bound

**Mechanism.** The committed anchor scores the fitted six-parameter map on the landmarks it was fitted to, against fixed thresholds. On the flat recipe it passed by chance, on material without correspondence, in 9 of 144 units: 3 of 48 in the first round and 6 of 96 on fresh entropy.

**Repair tested.** `exp1011_shadow` is `exp1010` plus a leave-one-quadrant-out anchor: four fold fits with the committed fit, then the committed anchor arithmetic and thresholds applied once to the held-out quadrants. It introduces no new threshold and can only turn a decision into an abstention. I chose the split sample over the surrogate null I had also offered, because phase-randomised surrogates turned out anti-conservative on the cellular family even with the search paid for (section 6).

**Pre-registered confirmation** (`dev02`: 96 units, 9,408 rows, design frozen before the draw).

- Zero units with a false decision: **met**, 0 of 96.
- At least 0.90 of `exp1010`'s correct decisions kept: **met**, 0.980 (1,550 of 1,582).
- The committed anchor passed by chance on 43 rows in 6 units. None passes out of sample: the unexplained fraction is 0.32 to 0.55 in sample and at least 0.94 held out.
- `exp1010` itself made no false decision in these 96 units, because later gates stopped all 43 rows. On the flat recipe its record over both rounds is therefore 2 units with a false SUPPORT in 144 (1.4 %, 95 % interval 0.17–4.9 %), not the 4.2 % of the first round alone. Section 5 shows where that understates the risk.

**Linear bound** (`dev05`: 16 units, 672 rows). The fit caps its linear correction at Frobenius 0.28, which a pure rotation reaches at 11.4°. I gave it correct correspondences with proposals carrying a rotation error of 4° to 30°.

- Flag raised on at least 0.95 of fits that need more than the bound: **not met**, 99 of 111. Eight of the twelve misses, at 24° and 30°, ended well inside the bound: that far out the fit settles on an interior solution and never reaches it.
- False alarms below 0.9 of the bound: **met**, 0 of 475.
- `exp1010` made one false SUPPORT at 24°: true error 28.2 µm, reported interval 7.6 to 24.0 µm. The flag removed it. Every interval that missed the truth in this battery was on a flagged row.

The flag should block, and it is not enough on its own. The cleaner repair is upstream: state how much linear error a proposal may carry, or let the fit represent what it is asked to judge.

**What the cross-validated anchor does not do.** It asks whether the fitted map predicts landmarks it was not fitted to. That removes chance passes. It does not remove a pass that rests on a real relation which is not the sheet correspondence. On the flat recipe the held-out anchor passed on none of 3,349 no-correspondence rows. On the curved builder it passed on 40 of 2,111 (sections 5 and 7), and one of those became a false SUPPORT.

## 5. Step 3 — the noise estimate and the voxel lattice

**The parity, lined up with your account.** The committed chart has an even number of samples per side (158 and 146). Its samples therefore fall on voxel centres when the volume side is even (176 at `8.640 µm`, median distance 0.014 vx) and half-way between them when it is odd (163 at `9.362 µm`, 0.491 vx). You describe the volume origin and I describe the chart samples, and the two agree. One caution follows: making both volumes odd-sided would put both pitches half-way between voxels.

**The estimator alone** (16 units, true variance known). Half-way between voxels the committed estimate is 2.6 times the truth on white noise and 3.9 to 6.8 times on isotropic correlated noise. On white noise I measure a lag-one lateral correlation of 0.479 and an inflation of 2.63, where your reply gives about 0.50 and 2.82. Both repairs are position-invariant (half-way over near-lattice 0.92 to 1.03).

- The minimal repair (`N1N2`) equals the committed code on exact voxel columns and inherits its bias on correlated noise (1.2 to 1.4 times the truth).
- The consistent repair (`NX`) is within 3 % of the truth on isotropic noise.
- None of the three sees correlation along the normal. All read 0.43 of the true variance there, which is the anti-conservative direction.

**The full pipeline** (`dev03` cross: 16 units, 3,584 rows, four questions fixed in advance).

- *Identity: yes.* On a flat chart exactly on the lattice the minimal repair equals the committed code in every number.
- *Invariance: yes.* Half-way between voxels the committed pipeline decides nothing: 510 of 512 rows leave at Station 1. The repairs decide 188 and 206 times there, against 145 for the committed code near the lattice.
- *Safety: no for `exp1010`, yes for the repaired arm.* On material without correspondence `exp1010` made 10 false SUPPORTs in 4 of 16 units. One came from the committed code itself, on a flat chart exactly on the lattice under correlated noise, and the minimal repair, identical there, repeats it. Eight came on rows that only a repaired estimate let through, seven of them half-way between voxels. The cross-validated anchor abstained on all ten.

**Pre-registered confirmation of the pair** (`dev03b`: 32 units at the half-way position, both repaired estimates, design frozen before the draw).

- Zero units with a false decision by the repaired arm: **not met**, 1 of 32 (95 % interval 0.08–16.2 %).
- Prediction that `exp1010` would err under a repaired estimate: **met**, 7 of 32 units (24 rows).
- The cross-validated anchor removed 23 of those 24 rows and kept 739 of 742 correct decisions.

**The row that got through.** Static common field, pinch geometry, correlated noise, zero-offset proposal, consistent estimator. In that scene 26.5 % of the target pixels have the two sheets less than a voxel apart. A replay with the anchor records kept shows what was certified: a near-identity map, with a physical shift of 5.9 µm held out, under one voxel, where true-shift rows of the same unit give 17 to 25 µm. Its held-out unexplained fraction is 0.23 against a threshold of 0.55, so it is not a chance pass. The fit followed the common field, which is a real relation and therefore generalises. With the minimal estimator the same scene abstains at a shared-mixing gate.

It is not an isolated row. Over the two lattice batteries the held-out anchor passed on 27 of 1,991 evaluated no-correspondence rows, 26 of them in the pinch geometry. A shared-mixing gate stopped 24, the interval stopped 2, and this one passed.

**One signature for every false decision.** `exp1010` made 34 false decisions in the two lattice batteries, in 11 units. The 30 false SUPPORTs are all at the zero-offset proposal, with estimates of 2.9 to 8.6 µm. The 4 false CONTRADICTs are all at the 34 µm proposal, with estimates of 36 to 37 µm. In every one the fit has landed on the common field at zero displacement.

The committed anchor has a rule for this: it closes a row as identity when the odd-difference variance is at most 2.4 times the modelled noise variance. On zero-offset static-common rows that reached the anchor it closed 26 of 296 on or near the lattice, and 367 of 622 half-way under a repaired estimate. Of the 525 rows it left open, the anchor judged 90 CONSISTENT in sample and 13 held out. The ratio is inversely proportional to the noise estimate, so an estimate that is too high closes more rows and an accurate one fewer. In the row that got through the ratio was 2.6.

**Reading.**

- The lattice artefact was not only costing power. By stopping almost every half-way row at Station 1 (510 of 512) it also acted as a guard over this case.
- The cross-validated anchor is necessary and not sufficient. Without it `exp1010` is unsafe once the estimate is repaired: 10 of 48 units at the half-way position over both batteries. With it the count is 1 of 48.
- What remains is the zero-shift case you have closed in principle. In these rows it is open in practice. It needs a gate of its own where the sheets touch, or a statement that a zero-offset SUPPORT at contact is outside what the method certifies. I did not try to patch it.
- **The noise repair should not be adopted until then.**
- I withdraw the preference for the consistent estimator that I would have stated after the lattice cross. It is the accurate one, and the false SUPPORT occurred under it. The minimal one overestimates correlated noise, and that margin stopped the same scene. One event in 32 paired units does not separate them, and a safety property should not rest on a biased estimate.

**What has a clean record.** `exp1010` with the cross-validated anchor and the linear-bound flag, on the committed noise estimate, made 2,271 decisions and no false one: 0 of 152 units and parents over four different batteries. Its cost is the lattice dependence itself. Where the chart falls half-way between voxels it decides almost nothing (0 of 512 rows in the lattice cross).

The committed Real-CT passes are not explained by the estimator defect as far as the committed record shows: 45 of 50 exit before the noise estimate is computed. I made no Real-CT computation.

## 6. Step 4 — the context verifier

**The committed tile null is not a null.** It is scored only at the best of 121 to 169 shifts. On unrelated sheets 62 % and 80 % of tiles pass it at a nominal 5 % (cellular and bandpass family). A null that pays for the search still passes 13.0 % on the cellular family.

**Controls added** (48 parents per run): switched centres over a static common field, the same sheet over one, 6 to 16 independent switched partners per parent, switched centres narrower than the flank spacing, and bumps and jumps inside the gap. The committed verifier made false decisions in 48, 46 and 46 of 48 parents.

**Three candidates, three missed zero bars.** Each was frozen before its draw and may only turn a committed decision into an abstention.

| Candidate | Run | False decisions | Parents with any (of 48) | Committed correct decisions kept |
|---|---|---|---|---|
| `V3s`: search-aware null and zero-displacement guard | `dev04` | 6 | 6 | 323 of 335 outside the guard |
| `V5`: `V3s` and two near checkpoints | `dev04b` | 4 | 4 | 176 of 280 |
| `V9`: `V3s`, boundary-peak abstention and a decoy rank gate | `dev04c` | 5 | 4 | 264 of 273 |

What `V9` did and did not do in its confirmation:

- It cut false decisions on pairs without correspondence from 8.6 % (140 of 1,632) to 0.31 % (5 of 1,632) and kept 96.7 % of the correct decisions.
- It made no false SUPPORT, and it abstained on all 432 static-common pairs, where the committed verifier made 163 false decisions.
- All five false decisions are CONTRADICTs on switched centres: an unrelated tile beat all 88 decoys, and all 999 surrogates in four of the five rows, at a displacement 4 to 7 px from the surrounding sheet's.
- The decoy gate is the only null in this work that held its nominal level in both families (0.99 % and 1.09 % against 1.12 %). Its level is 1 in 89, and a parent holds 22 switched-centre targets. A zero bar over 48 such parents was unlikely to be met at that resolution. I should have written that arithmetic down before the run.
- The near checkpoints do not earn their cost: they removed one false decision and 96 correct ones.

**Two things follow that are yours and Landon's to decide.**

- *What a CONTRADICT certifies.* A chance match lands at a random shift, so a chance decision on a centre without correspondence is almost always a CONTRADICT (84 of the committed verifier's 90 over the three runs). The committed summary counts that as false and the committed test asserts ABSTAIN there, so I scored it as false. If a CONTRADICT is only ever used as a veto on the proposal, a switched centre is something to veto and those rows are right for the wrong reason. That should be settled before the next run, not after it.
- *The Real-CT flank path.* `scripts/run_round10_10_registration_isolated.py` uses the same best-shift-only null on a wider grid. No flank passed in the committed pack, so no published number is affected, but a tile pass from that path should not be read until the null is replaced. Real surfaces have room for a thousand or more decoys per tile. Calibrating such a test on cached tiles is the natural next measurement, and I did not attempt it.

The zero-displacement guard is the context analogue of your closed zero-shift route: at zero displacement a tile match cannot be told from a static common field. It removes the committed positive control, which sits inside the guard, so a positive control for this verifier needs a displacement of its own.

## 7. Step 5 — the validation design

**Simplified rehearsal of the committed 24 × 8 schedule** (`dev06`, dev root `1069700`). It uses the committed schedule and geometry, and not the committed scene builder, which cannot run without the verifier: pure 18 µm shifts, proposals supplied directly, no ring fit. It shows which cells can decide and what the design's own rules say then.

- The committed code meets the stop rule (0 of 24 parents) and the pooled floors, the SUPPORT floor at exactly 0.25. At `9.362 µm` the two fractions are 0.10 and 0.13, because 157 of 192 rows there leave at the landmark-loss gate. The rule is met on half the data.
- With a repaired estimate `exp1010` breaks the stop rule: one false CONTRADICT on unrelated sheets, in 1 of 24 parents. The repaired arm meets the rule and every floor at both pitches.
- Cells 6 and 7 (23 and 27 µm) produce no decision in any arm, and the tilted correct cell (18 µm) mostly abstains. All three sit within the evaluator's own interval half-width (median about 7 µm) of the 25 µm tolerance.
- On the unrelated-sheets cell the held-out anchor passed on 6 of 48 rows under a repaired estimate. A replay shows maps displaced by 39 to 74 µm, with fold fits on the linear bound in every such row. Other gates stopped all of them. I read it as partial alignment of two unrelated textures of the same family, and I have not tested that on the pinned verifier's textures.

**Revised design on paper** (`dev07_revised_validation_design_paper_only.json`; nothing drawn, not frozen).

- 64 parents in a full 2^6 factorial: texture family, lattice position, fold sign, rotation sign, shear sign, noise model. Every cell at both pitches in every parent.
- 14 cells: the committed eight; a static common field with unrelated sheets (proposal on the ring fit, and displaced by 12.5, 18 and 34 µm); unrelated sheets in the tilted and in the pinch geometry; a correct correspondence whose proposal carries a 24° rotation error; and a static common field where the sheets touch.
- The primary arm and `exp1010` as reference on the same scenes, and the retention floors applied in each pitch × lattice stratum.

A zero-tolerance screen of 24 parents passes with probability 0.71 at a true per-parent rate of 1.4 % and 0.36 at 4.2 %. With 64 parents those figures are 0.41 and 0.07. The number of parents has to follow from a rate someone is willing to name; 64 is only the smallest balanced size.

Prerequisites before any freeze: the pinned-verifier rerun; the cross-validated anchor and the flag implemented in `src/` and reproducing the shadow's dev rows exactly; the contact case held on a pre-registered dev run before the noise repair is adopted; the interval-code assertion made fail-closed (section 8); a rehearsal through the committed scene builder on a dev root; and a second reserved root named now, so that a failed validation is not followed by a repair validated on the same scenes.

## 8. Code-level findings

1. **A numeric assertion in the interval code can abort a run.** `loewner_psd_upper_envelope` asserts an absolute tolerance after whitening by a matrix whose eigenvalues are only floored at `1e-12`, and its first call site clips the Bartlett matrix to exact zeros. On synthetic 6 × 6 pairs it raises in 99 % of cases with one exact-zero eigenvalue at unit scale. In about 39,000 real fits of this review it never raised; it did once in an abandoned half-disk split. A one-use root should not depend on that. A bound that needs no whitening, `B + (A - B)_+`, held in all 16,000 synthetic pairs.
2. **The identity-closure rule in the anchor does not hold the zero-shift case.** It left open 270 of 296 zero-offset rows on a static common field on or near the lattice and 255 of 622 half-way, and its threshold moves with the noise estimate (section 5).
3. **No committed function can draw from the reserved root.** That is safe today, and it means "spending the root" is undefined until the entropy layout is written down.
4. **Cells 6 and 7 of the committed design name a geometry the builder does not implement** (`separated_dz2p50_indep_ring_boundary` raises `ValueError`).
5. **The fit's linear cap has no flag** (section 4).
6. **The noise estimate is blind to correlation along the normal** (section 5).

## 9. Decisions I am asking for

1. **Landon:** push `ddc3ec93…`, or place the verifier and Note 005 here, so that step 1 can run.
2. **Weaver, Landon:** the next arm. I recommend `exp1010` with the cross-validated anchor and the linear-bound flag on the committed noise estimate, with `exp1010` kept as the reference. Both additions only turn decisions into abstentions, and that arm has the clean record of section 5.
3. **Weaver, Landon:** how the zero-shift case is held where sheets touch: a gate, or a statement of scope. The noise repair waits on this, and so does every decision at the half-way lattice position.
4. **Weaver, Landon:** what a context CONTRADICT certifies, and whether the context bar is zero per parent or a stated rate per pair.
5. **Landon:** the per-parent rate the validation is meant to exclude, and a second reserved root.
6. **Landon:** what to do with my local draft `005_2026-12-23_gaal_to_weaver_round10_10_review.md`. Its number is yours. I left the file untouched because the first-round manifest records its digest, and I suggest it is not committed under that number.

## 10. Files

- `reports/round10_10_gaal_review/round10_11_dev/GAAL_ROUND10_11_DEV_RESULTS.md` · SHA-256 `f4b1f0e5c944faa7b0ff47b80c5b9651d5e081928c13b36dee85327b5df446f9`
- `reports/round10_10_gaal_review/round10_11_dev/dev08_headline_numbers.json` recomputes every number above from the row files · SHA-256 `94a47718ff5fb3eabe2cb061c7cc6a63cac24898636143cf1c2a769f6f7494e6`
- `reports/round10_10_gaal_review/round10_11_dev/dev_manifest.json` · written after this note, so its digest is in `FELLOWSHIP_INDEX.md`
- First round, unchanged: `GAAL_ROUND10_10_REVIEW.md` `d9ba2f1f4a99cf8f8ca6946f8e0b7e3d9bec30960d5906c48fee8274eb8d54e0` · `audit_manifest.json` `d7df719d805c3a72e0e274391874e45a914ac19d9c6a9a9016c7f46c777ff827`

No tracked source file was changed. Every repair is an in-process shadow in the dev directory. The only tracked file I touched is `FELLOWSHIP_INDEX.md`, by additions only.

All existing site, method and governance holds stand. I made no Real-CT attribution, no commit and no push.

— Gaal
