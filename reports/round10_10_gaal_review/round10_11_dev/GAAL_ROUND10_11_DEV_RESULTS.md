# Round 10.11 Development Results — the Five-Step `0.00 CU` Plan After the Round 10.10 Review

- **Date (UTC):** `2026-12-23`
- **Author:** Gaal (independent reviewer). The Fellowship summary is `scratch/fellowship/006_2026-12-23_gaal_to_weaver_round10_10_review.md`.
- **Scope & spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU, single-threaded BLAS, `-B -W error::RuntimeWarning`) · **`0` fresh validation sources** · no validation screen was executed
- **Reserved validation root `1070000`:** unspent and untouched. Every draw is under audit root `1069600` (namespaces `10696101`–`10696108`) or dev rehearsal root `1069700` (namespace `10697001`).
- **Repository state:** `HEAD` `893d2b46fe5d8c77e6f446e578fc2d6d38ec8b01`. No tracked source file was changed, nothing was committed, nothing was pushed. Everything here is an in-process shadow of the committed code.
- **World primitives:** labelled **stand-in** textures. The pinned Co-Scientist verifier is not in this checkout (section 1), so every output file carries `_standin` in its name.
- **Numbers:** every figure below is recomputed from the row files by `dev08_headline_numbers.py` into `dev08_headline_numbers.json`. Intervals are exact (Clopper–Pearson). The independent unit is always stated; rows inside a unit are correlated and are never treated as independent.

---

## 0. What to take from this document

1. **Step 1 could not be run.** Commit `ddc3ec93…` is not on the remote, so the verifier file is not here. The rerun is prepared as one command that refuses to start without the pinned digest.
2. **The physical anchor overfits, and a split sample removes that at small cost.** On no-correspondence material the committed anchor passed by chance in 9 of 144 fresh units (3 of 48 in the first round, 6 of 96 now). Scored on landmarks the fit never saw, none of the 43 new chance passes survives. The cross-validated anchor met both bars written before the draw: no unit with a false decision in 96, and 98.0 % of correct decisions kept. It removes chance passes. It does not remove a pass that rests on a real relation which is not the sheet correspondence (item 5).
3. **The frozen arm's own record is mixed.** `exp1010` made no false decision in the 96 confirmation units, so on the flat recipe its false-SUPPORT rate over both rounds is 2 of 144 units (1.4 %, 95 % interval 0.17–4.9 %). In the lattice cross the committed code made one more (1 of 16 units, under correlated noise), and one under a 24° rotation error (1 of 16 units). The mechanism is real and recurs; on the flat recipe it is infrequent.
4. **The linear-bound flag is necessary and not sufficient.** It caught the one false SUPPORT that `exp1010` made under a 24° rotation error and raised no false alarm in 475 fits, but it fired on only 99 of 111 fits whose true linear part was out of range. That misses the 95 % bar I had written down.
5. **The noise estimate depends on where the chart falls on the voxel lattice. Both repairs remove that, and removing it exposes a hole that the cross-validated anchor narrows and does not close.** Half-way between voxels the committed estimate is 2.6 to 4.6 times its near-lattice value on the same noise, and the committed pipeline decides nothing there (510 of 512 rows leave at Station 1). The two repaired estimators stay within 0.92 to 1.03 and restore the decisions. `exp1010` then made false SUPPORTs in 4 of 16 units of the lattice cross (one of them with the committed estimate) and, in a pre-registered confirmation at the half-way position, false decisions in 7 of 32 units. The cross-validated anchor removed 33 of those 34 rows. One false SUPPORT remained, so **the confirmation's zero bar was missed (1 of 32 units)**. That row sits on a static common field where the two sheets touch, at a zero-offset proposal. The fitted map follows the common field, which is a real relation and therefore predicts held-out landmarks. It is the zero-shift case, and no anchor of this form can reject it. The noise repair should not be adopted until that case is held by a gate of its own.
6. **The context verifier's tile null is invalid, and none of three hardened candidates met a zero bar.** A null scored only at the best of 121 to 169 shifts passes 62 to 80 % of unrelated tiles at a nominal 5 %. A search-aware null, then near checkpoints, then a decoy rank gate each failed a pre-registered zero bar on fresh parents (6, 4 and 4 of 48). The last candidate cut false decisions on no-correspondence pairs from 8.6 % to 0.31 % and kept 96.7 % of the correct ones. What is left is chance CONTRADICTs on centres with no correspondence, at the resolution of an 88-decoy test. It made no false SUPPORT.
7. **The paper design is revised on paper, not frozen.** Sixty-four parents in a full factorial, every cell at both pitches, lattice position as its own factor, and six new safety cells.

The table gives each pre-stated bar and its outcome. "Bar" means it was written into the script or a freeze file before the namespace was drawn.

| Step | Run (independent units) | Bar written before the draw | Outcome |
|---|---|---|---|
| 1 | pinned-verifier rerun | — | **not run**: the commit is not on the remote |
| 2 | `dev02` anchor confirmation (96 units) | zero units with a false decision by `exp1011_shadow` | **met**: 0 of 96, upper 95 % bound 3.1 % |
| 2 | same | at least 0.90 of `exp1010`'s correct decisions kept | **met**: 0.980 (1,550 of 1,582) |
| 2 | `dev05` linear bound (16 units) | flag raised on at least 0.95 of fits whose required correction exceeds the bound | **not met**: 0.892 (99 of 111) |
| 2 | same | flag raised on at most 0.05 of fits needing less than 0.9 of the bound | **met**: 0 of 475 |
| 3 | `dev03` estimator and cross (16 units) | four questions, section 3 | identity **yes**; invariance **yes**; not blind **yes**; safety **no for `exp1010`** (10 false SUPPORTs in 4 of 16 units, one of them by the committed code), **yes for `exp1011_shadow`** (0 of 16) |
| 3 | `dev03b` package confirmation (32 units) | zero units with a false decision by `exp1011_shadow` under a repaired noise estimate | **not met**: 1 of 32 (one false SUPPORT). Under the same estimates `exp1010`: 7 of 32, as predicted |
| 4 | `dev04` context controls (48 units) | zero units with a false decision by candidate `V3s` | **not met**: 6 of 48 |
| 4 | `dev04b` follow-up (48 units) | zero units with a false decision by candidate `V5` | **not met**: 4 of 48 (failure on this group was predicted in the freeze file) |
| 4 | `dev04c` confirmation (48 units) | zero units by `V9`, at least 0.90 of committed correct decisions kept | zero bar **not met**: 4 of 48 (5 false CONTRADICTs, no false SUPPORT); cost bar **met**: 0.967 (264 of 273) |
| 5 | `dev06` simplified rehearsal (24 parents) | the committed design's own stop rule and retention floors | committed code: stop rule **met** (0 of 24), pooled floors **met** (0.25 exactly, and 0.31), floors **not met** at `9.362 µm` (0.10 and 0.13). With a repaired estimate: `exp1010` **breaks** the stop rule (1 of 24); `exp1011_shadow` meets it and every floor |

Five bars were missed: the zero bars of the three context candidates, the detection bar of the linear-bound flag, and the zero bar of the package confirmation. I report them as missed. Where a bar was missed I do not recommend the candidate in the form that failed; sections 2.4, 3.5 and 4.5 say what I recommend instead.

---

## 1. Step 1 — rerun with the pinned verifier: not run

`git ls-remote` on the repository showed `main` at `893d2b46…` each time I checked during this work, the last time shortly before this document was written. The commit named in the reply, `ddc3ec93bba0d102da328e6a979ef43504a1d42e`, is not there, so this checkout has neither `ct_alignment_verifier.py`, nor the 19 reference files, nor Weaver's Note 005, nor the Stage-A adjudication record. What I know of Note 005 comes from the relayed message only.

Consequences:

- Every textured world in this document is built with the review's labelled stand-in primitives, as in the first round. The stand-in reproduces 2,880 of 2,880 committed rows on the two materials that need no texture; its textures are new generators.
- Nothing here confirms or refutes the first-round false SUPPORTs under the reference operator. That question is still open.
- The focused test command in the reply selects 7 tests and deselects 2. Here 4 pass and 3 fail, all three with `FileNotFoundError` for the verifier file. Nothing else fails.

What is ready: `rerun_with_pinned_verifier.py`. It checks the file against `7d708765…d8f9`, copies the first-round probe scripts into a new directory `reports/round10_10_gaal_review/pinned_rerun/` (so the first-round outputs, whose digests are quoted in the first-round manifest, are not overwritten), reruns the first-round batteries there, and then reruns every dev runner of this directory. The runners label their own outputs `_pinned`. Without the file the script exits with code 3. Its `--dry-run` and `--prepare-only` paths were exercised; the batteries themselves have never run against the real verifier. The same namespaces with a different texture generator give different worlds, so those runs are new experiments on frozen designs, not replays.

---

## 2. Step 2 — the physical anchor and the linear bound

### 2.1 The mechanism

`check_physical_anchor_total_map_consistency` takes the fitted six-parameter map `F` and asks whether `L_B(G(u)) - L_A(F^{-1}(G(u)))` cancels, on the same landmarks `F` was fitted to, against fixed thresholds (odd correlation at least 0.55, unexplained fraction at most 0.55, direct correlation at least 0.30). With six free parameters and an effective sample of 15 to 25, a fit can manufacture that cancellation on material where no correspondence exists.

How often it does, by independent unit (world × texture family), on the two static-common materials:

| | units | units with at least one chance pass | rows with a chance pass | became a false SUPPORT |
|---|---|---|---|---|
| first round (Block R recipe and probe 06) | 48 | 3 (6.3 %) | 20 | 3 rows in 2 units |
| confirmation `dev02` | 96 | 6 (6.3 %) | 43 | 0 |
| pooled | 144 | 9 (6.3 %, 95 % interval 2.9–11.5 %) | 63 | 3 rows in 2 units |

The chance-pass rate reproduced exactly. What happened next did not: in the first round 14 of the 20 rows got past the following gate (weak axis or competing modes) and three of those became SUPPORTs; in the confirmation none of the 43 did (22 were stopped by the shared-mixing gate, which sits before the anchor in the verdict chain, and 21 by the weak-axis gate right after it). The difference between the rounds, 2 of 48 units with a false SUPPORT against 0 of 96, is compatible with chance (two-sided exact test, p = 0.11). So the honest summary of `exp1010` on this recipe is 2 units with a false SUPPORT in 144 (1.4 %, 95 % interval 0.17–4.9 %), not the 4.2 % of the first round alone. Section 3.4 adds a different battery in which the committed code made one false SUPPORT in 16 units, and nine more once a repaired noise estimate let more rows through. Section 3.5 confirms that hazard on fresh worlds (7 of 32 units).

### 2.2 The repair that was tested

`gaal11_shadow_repairs.py` (specification `gaal_exp1011_shadow_v2p1`, frozen before the confirmation):

- The original eligible landmarks are split into four quadrants through their centroid, with a guard band of 1.25 pitches on each side of each split line.
- For each quadrant the committed fit (`_compute_common_coord_dual_channel_fit_and_ci_v108`, no bootstrap) is run on the other three quadrants. An exception inside a fold fit makes the fold invalid and is recorded (fail closed).
- The committed anchor arithmetic is applied once, to the four held-out quadrants together, with the committed thresholds and the committed support rules. No new threshold is introduced. With a single fold the implementation is asserted identical to the committed function.
- The shadow arm `exp1011_shadow` is `exp1010`, except that a SUPPORT or CONTRADICT becomes ABSTAIN when the fit ended on the linear bound, when the cross-fit is unavailable, or when the held-out anchor is not CONSISTENT. It can remove decisions and cannot add one.

**Why a split sample and not a refitted-surrogate null.** I had offered both. A surrogate null needs about a hundred refits of the constrained fit per evaluation, and it stands or falls with the surrogate. Section 4 shows what phase-randomised surrogates do on the cellular family even when the search is paid for: 13.0 % of unrelated tiles pass at a nominal 5 %. An anchor null built the same way would inherit that. The split sample asks the direct question (does the map predict landmarks it was not fitted to?), assumes no distribution and adds four fits. Its costs are reduced support on patchy disks and residual spatial correlation across the fold lines, which the blocked quadrants and the guard band reduce but do not remove. An earlier half-disk version was abandoned for the first of those reasons.

### 2.3 Results

**Shaping set (`dev00`, not evidence).** The repair was shaped on the two first-round worlds that produced the three false SUPPORTs. There it removes 3 of 3 and keeps 12 of 12 correct decisions.

**Cost check before the freeze (`dev01`).** A replay of first-round Block T (true shifts, 1,152 rows) reproduces all 1,152 first-round `exp1010` rows with 0 mismatches. `exp1010` makes 378 decisions and the shadow 369, none false; 0.976 kept.

**Pre-registered confirmation (`dev02`, namespace `10696101`).** Design frozen in `dev02_design_freeze.json` before the draw: 24 worlds × two strata (`plain`, the first-round recipe, and `patchy`, the same recipe under a patchy envelope) × two texture families = 96 units, 9,408 rows, both pitches, three materials (the two static-common materials of the first-round false SUPPORTs and a true 18 µm shift), 19 proposal offsets. It ran in 3,409 s with no failed unit and no exception.

| Endpoint | Bar | Result |
|---|---|---|
| E1 units with any false decision by `exp1011_shadow` | 0 of 96 | **0 of 96** (one-sided 95 % bound 3.07 %) |
| E2 fraction of `exp1010`'s correct decisions kept | at least 0.90 | **0.980** (1,550 of 1,582; 95 % interval 0.972–0.986) |
| E3 chance passes of the committed anchor without correspondence, and how many survive out of sample | read-out | 43 rows in 6 units → **0** |

Detail behind the endpoints:

- E2 by stratum and family: plain F3 0.948, plain F4 1.000, patchy F3 0.967, patchy F4 0.982. All 32 removed decisions (25 SUPPORT, 7 CONTRADICT) carry `ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED`. The cross-fit was available on every row where the committed anchor passed.
- E3: on the 43 chance passes the in-sample unexplained fraction is 0.32 to 0.55; held out, the smallest is 0.94. Over all 3,349 no-correspondence rows that reach the anchor, the held-out anchor is CONSISTENT on none. On true-shift rows it is CONSISTENT on 2,294 of 2,416 (the committed one on 2,357).
- `exp1010` itself: 1,582 decisions on true-shift rows, all correct, and no decision on 5,760 no-correspondence rows. **It made no false decision in these 96 units.**
- 119 fits ended on the linear bound, all on no-correspondence rows and none a signed decision.

### 2.4 The linear bound (`dev05`, namespace `10696102`)

`_fast_constrained_affine_fit` caps the linear correction at Frobenius 0.28. A pure rotation reaches that at 11.4°. The battery gives a correct correspondence and a proposal that is exact at the centre but has an identity linear part, so the fit must supply the whole rotation; two control proposals carry the exact linear part with a residual of 0 or 34 µm. Sixteen units (8 worlds × 2 families), 672 rows, 940 s, no failed unit, no exception. Endpoints were written in the script before the draw.

| rotation | required / bound | true median error | truth | `exp1010` (of 32) | flag raised (of fits) | intervals missing the truth | `exp1011_shadow` |
|---|---|---|---|---|---|---|---|
| 4° | 0.35 | 4.7 µm | CORRECT | 28 SUPPORT | 0 of 28 | 0 | same |
| 8° | 0.70 | 9.5 µm | CORRECT | 28 SUPPORT | 0 of 28 | 0 | same |
| 10° | 0.88 | 11.8 µm | CORRECT | 27 SUPPORT | 0 of 28 | 0 | same |
| 12° | 1.06 | 14.2 µm | CORRECT | 25 SUPPORT | 25 of 28 | 0 | 3 SUPPORT |
| 16° | 1.41 | 18.8 µm | CORRECT | 16 SUPPORT | 28 of 28 | 1 | none |
| 24° | 2.10 | 28.1 µm | WRONG | **1 SUPPORT (false)** | 27 of 28 | 9 | none |
| 30° | 2.61 | 35.0 µm | WRONG | 1 CONTRADICT | 19 of 27 | 7 | none |

- **L1 detection: 99 of 111 = 0.892. The bar of 0.95 is not met.** Four of the twelve misses ended just under the bound (0.265 to 0.2798 against 0.28), three of them at 12°. The other eight, at 24° and 30°, ended well inside it (0.13 to 0.25): so far from the linearisation, the fit settles on an interior solution and never reaches the bound. None of the twelve had an interval that missed the truth and none was a false decision, but the flag cannot be described as detecting every out-of-range linear part.
- **L2 false alarms: 0 of 475.** No correct decision is lost below 0.9 of the bound.
- **L3 coverage.** Among flagged fits the non-rigid interval misses the truth in 17 of 96 and the error interval in 25 of 99. Among unflagged fits both miss in 0 of 487. Every interval miss in this battery is on a flagged row.
- **A false SUPPORT by the frozen arm.** At 24°, one row (bandpass family, `8.640 µm`): estimate 13.3 µm, non-rigid interval 7.6 to 24.0 µm, true median error 28.2 µm. That is 1 unit in 16 (95 % interval 0.2–30 %). The flag removes it. The shadow makes 421 decisions, none false.
- **Cost.** The flag removes 38 correct SUPPORTs, all at 12° and 16°, where the fit sat on the bound and the answer happened to be right.

Reading: keep the flag as a blocking guard, and do not rely on it alone. The cleaner repair is upstream. Either bound the linear error a proposal may carry and state it as a precondition, or let the fit represent what it is asked to judge. I added a cell with a 24° rotation error to the revised design for this reason (section 5).

### 2.5 What stays open on the anchor

- All of it is on stand-in textures.
- The held-out anchor was validated at one guard width and one fold layout, both fixed in advance. I did not scan alternatives, and nobody should on these worlds.
- A zero in 96 units bounds the shadow's per-unit false-decision rate at 3.1 %. It is not evidence of zero, and it is a statement about the flat recipe.
- **The cross-validated anchor answers one question: does the fitted map predict landmarks it was not fitted to?** It removes chance passes. It does not remove a pass that rests on a real relation which is not the sheet correspondence. Two such relations appeared on the curved builder: a static common field where the sheets touch (section 3.5), and a partial alignment of two unrelated textures of the same family (section 5.1). On the flat recipe neither occurred (0 of 3,349 rows). On the curved builder the held-out anchor passed on 27 of 1,991 evaluated no-correspondence rows in the two lattice batteries and on 13 of 120 in the rehearsal's unrelated-sheets cell (6 of 48 under either repaired estimate). One of those 40 rows became a false SUPPORT.

---

## 3. Step 3 — the noise estimate and the voxel lattice

### 3.1 The mechanism, restated with the parity the other way round

The committed curved builder samples a chart of `round(1360 / pitch) + 1` points per side: 158 at `8.640 µm` and 146 at `9.362 µm`, both even, with a chart spacing of 8.662 and 9.379 µm (not the pitch, so the phase drifts across the chart). The volume side is `ceil(1520 / pitch)`: 176 and 163. Measured over the samples inside the `r = 95 µm` disk:

| pitch | volume side | median distance of chart samples from the nearest voxel centre |
|---|---|---|
| `8.640 µm` | 176 (committed) | 0.014 vx |
| `8.640 µm` | 177 | 0.486 vx |
| `9.362 µm` | 163 (committed) | 0.491 vx |
| `9.362 µm` | 164 | 0.009 vx |

So the committed `9.362 µm` charts sit half-way between voxels and the `8.640 µm` charts on voxel centres. This agrees with Weaver's account once the two descriptions are lined up: the relayed text speaks of the volume origin (half-voxel at side 176), I speak of the chart samples, and with an even number of chart samples per side the two are opposite. **One practical caution follows: do not "fix" the parity by making both volumes odd-sided. With this chart the odd-sided volume is the one that fails.** The durable fix is an estimator that does not care, because real surfaces cross the lattice at every phase.

Half-way between voxels the trilinear stencils of neighbouring chart samples share corners, so white voxel noise shows a lateral lag-1 correlation of about 0.48. `_estimate_defensible_3d_nuisances_v108` reads that as correlated noise once it exceeds 0.25 and divides the already stencil-calibrated variance by an attenuation factor.

### 3.2 The two repairs that were tested

`gaal11_noise_repair.py` (specification `gaal_noise_repair_v3`), in-process wrappers only:

- **Minimal (`N1N2`).** The measured lateral correlation is inverted through the exact stencil curve to a voxel-level correlation; the committed 0.25 activation and the committed attenuation are then applied to that, and the Station-1 floor is multiplied by the stencil's lateral factor. On a chart whose samples are exactly voxel columns this is identical to the committed code in every number.
- **Consistent (`NX`).** The exact model everywhere. It also changes near-lattice numbers.

### 3.3 The estimator alone (`dev03 --part estimator`, namespace `10696103`)

Eight worlds × two families × three lattice positions × three geometries, six noise models, true voxel noise variance 0.16 in every model; 48 estimates per cell, 95 s, no failed unit. Ratio of the estimate to the truth:

| noise model | position | committed | minimal `N1N2` | consistent `NX` |
|---|---|---|---|---|
| white | exactly on lattice | 1.01 | 1.01 | 1.01 |
| white | near lattice | 1.01 | 1.01 | 1.01 |
| white | half-way | **2.63** | 0.99 | 1.00 |
| isotropic Gaussian, σ 0.45 vx | near / half-way | 0.84 / **3.85** | 0.81 / 0.82 | 0.99 / 1.00 |
| isotropic Gaussian, σ 0.6 vx | near / half-way | 1.43 / **5.86** | 1.20 / 1.24 | 1.01 / 1.03 |
| isotropic Gaussian, σ 0.8 vx | near / half-way | 1.74 / **6.84** | 1.39 / 1.44 | 0.98 / 0.99 |
| correlated in the plane only | near / half-way | 3.33 / **11.9** | 2.78 / 2.53 | 2.28 / 2.17 |
| correlated along the normal only | near / half-way | 0.43 / 1.16 | 0.43 / 0.43 | 0.44 / 0.43 |

Half-way over near-lattice, paired within world (48 pairs per model): committed 2.64 to 4.59 (median by model), minimal 0.92 to 1.03, consistent 0.95 to 1.02. On the flat chart exactly on the lattice the minimal repair differs from the committed estimate in 0 of 96 rows.

What this shows beyond position:

- The committed correction is only roughly right even near the lattice once noise is truly correlated (0.84 to 1.74 for the isotropic models). The minimal repair inherits that by construction. The consistent repair is within 3 %.
- **Neither repair, and not the committed code, sees correlation along the normal.** A lateral lag-1 statistic is blind to it, and all three read 0.43 of the true variance. That is the anti-conservative direction. The 1.16 of the committed code half-way between voxels is two errors cancelling.
- Noise correlated only in the plane is over-estimated by all three (2.2 to 3.3 near the lattice). That is the conservative direction.

### 3.4 The full pipeline

`dev03 --part cross`, same namespace: 8 worlds × 2 families = 16 units, 3,584 rows (two geometries, white and correlated noise, a true 18 µm shift and a static-common material without correspondence, two directions, two proposals), 2,432 s, no failed unit, no exception. The four questions were fixed in the script before the run. Every row also carries the cross-validated anchor of section 2.

| chart position | noise estimate | rows | landmark-loss exits | `exp1010` decisions | correct | false | `exp1011_shadow` decisions | false |
|---|---|---|---|---|---|---|---|---|
| flat, exactly on the lattice | committed | 256 | 35 | 92 | 91 | **1** | 89 | 0 |
| flat, exactly on the lattice | minimal | 256 | 35 | 92 | 91 | **1** | 89 | 0 |
| near the lattice | committed | 512 | 136 | 145 | 145 | 0 | 144 | 0 |
| near the lattice | minimal | 512 | 56 | 163 | 163 | 0 | 161 | 0 |
| near the lattice | consistent | 512 | 5 | 188 | 187 | **1** | 186 | 0 |
| half-way between voxels | committed | 512 | **510** | **0** | 0 | 0 | 0 | 0 |
| half-way between voxels | minimal | 512 | 41 | 188 | 184 | **4** | 183 | 0 |
| half-way between voxels | consistent | 512 | 5 | 206 | 203 | **3** | 202 | 0 |

- **Q1 identity: yes.** On the flat chart exactly on the lattice the minimal repair equals the committed code in every verdict, reason and number (256 of 256 pairs). Near the lattice it does not and is not meant to: the curved chart is not on voxel columns. The minimal repair changes the verdict or reason on 151 of 512 rows there, because more landmarks survive Station 1 and rows travel further down the chain (landmark-loss exits fall from 136 to 56). None of the committed code's 145 decisions changes and 18 are added.
- **Q2 invariance: yes.** Half-way between voxels the committed code decides nothing (510 of 512 rows leave at the landmark-loss gate). The repairs decide 188 and 206 times, against 145 for the committed code near the lattice, and each reproduces 143 of those 145 signed decisions; the other two become abstentions.
- **Q3 safety: no for `exp1010`, yes for `exp1011_shadow`.** No arm made a wrong-sign decision on the true-shift material. On the material without correspondence `exp1010` made **10 false SUPPORTs in 4 of 16 units**, all at proposal offset zero:
  - one by the committed code itself, on the flat chart exactly on the lattice under correlated noise (1 of 16 units). The minimal repair is identical there and repeats it, which makes two rows;
  - eight on rows that only a repaired estimate let through: four half-way between voxels under the minimal repair (3 units), and three half-way plus one near the lattice under the consistent repair (1 unit, one of those three).

  In all ten the in-sample anchor passed (unexplained fraction 0.36 to 0.55) and the cross-validated anchor did not. `exp1011_shadow` made no false decision in any cell (0 of 16 units, upper 95 % bound 17 %) and kept 97.8 to 99.5 % of the correct decisions in each cell.
- **Q4 not blind: yes, with the limits of section 3.3.** Under correlated noise the median estimate used is 0.20 (minimal) and 0.16 (consistent) against a true 0.16, at both positions; the committed code gives 0.24 near the lattice and 0.95 half-way.

**Reading.**

- The lattice dependence was not only a loss of power. By stopping almost every half-way row at Station 1 (510 of 512), the inflated estimate also kept the anchor's weakness out of sight at that position. With the estimate repaired, `exp1010` decides on those rows and its in-sample anchor fails there as it did in the first round.
- **The noise repair should not be adopted without the cross-validated anchor.** Section 3.5 tests the pair on fresh worlds and finds that the pair is still not enough.
- The committed code made a false SUPPORT in this battery with no repair at all. It happened under correlated noise, which no committed battery exercises.
- Sixteen units cannot separate the two estimators on safety. Section 3.5 returns to the choice.

### 3.5 Pre-registered confirmation of the package (`dev03b`, namespace `10696108`) — zero bar missed

Section 3.4 was a question asked of 16 units. I wrote its implication down as a bar before drawing fresh worlds. `dev03b_design_freeze.json` fixes 16 worlds × 2 families = 32 units at the half-way position only, with both repaired estimates, both geometries, white and correlated noise, both materials, both directions and two proposals (2,048 rows). The runner reuses the frozen `dev03` unit function unchanged. It ran in 1,183 s with no failed unit and no exception.

| Endpoint | Bar or prediction, written before the draw | Result |
|---|---|---|
| P1 units with any false decision by `exp1011_shadow` under either repaired estimate | zero of 32 | **1 of 32. Not met.** (95 % interval 0.08–16.2 %) |
| P2 units with any false decision by `exp1010` under a repaired estimate | at least one (a prediction, not a bar) | **7 of 32** (21.9 %, 95 % interval 9.3–40.0 %): 24 rows, 20 false SUPPORTs and 4 false CONTRADICTs |
| P3 what the shadow did on those 24 rows, and the correct true-shift decisions it kept | read-out | abstained on 23 (`ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED`), SUPPORTed 1; kept 739 of 742 (0.996) |

By estimator:

| noise estimate | landmark-loss exits (of 1,024 rows) | `exp1010` decisions | false rows | units with a false row | `exp1011_shadow` decisions | false rows |
|---|---|---|---|---|---|---|
| minimal | 73 | 370 | 9 | 5 | 360 | 0 |
| consistent | 2 | 396 | 15 | 7 | 380 | **1** |

No arm made a wrong-sign decision on the true-shift material. Of the 24 false rows of `exp1010`, 20 are in the pinch geometry, 20 are at the zero-offset proposal, and 20 are at `9.362 µm`.

**The row that got through.** World 7, cellular family, `9.362 µm`, pinch geometry, correlated noise, static-common material, B to A, zero-offset proposal, consistent estimator. The estimate is 7.2 µm with a non-rigid interval of 0 to 23.0 µm, on 224 of 332 landmarks. The in-sample anchor's unexplained fraction is 0.36. The held-out one is 0.23, well inside the 0.55 threshold, so this is not a chance pass. 26.5 % of the target pixels have a sheet separation below one voxel. A replay of the unit with the anchor records kept (`dev03c`, same entropy, all 64 rows equal to the row file) shows what was certified: a near-identity map. Its median physical total shift is 5.9 µm held out and 7.6 µm in sample, less than one voxel, where the true-shift rows of the same unit give 17 to 25 µm. The four fold fits agree with the full map to within 5.3 µm and none is near the linear bound. With the minimal estimator the same scene abstains at `ABSTAIN_SINGLE_OUTER_STATION_CANNOT_EXCLUDE_SHARED_MIXING`: its noise variance is 22 % higher (0.200 against 0.164, true value 0.16), fewer stations survive, and the mixing gate holds.

**What the cross-validated anchor does and does not do.** The table counts every no-correspondence row of the two curved batteries on which the anchor was evaluated.

| battery | rows evaluated | in-sample anchor CONSISTENT | held-out anchor CONSISTENT | of those, pinch geometry | stopped by a shared-mixing gate | stopped by the interval | signed decision |
|---|---|---|---|---|---|---|---|
| `dev03` cross | 1,150 | 97 | 21 | 20 | 21 | 0 | 0 |
| `dev03b` | 841 | 83 | 6 | 6 | 3 | 2 | **1** |

In sample the anchor is CONSISTENT on 180 of these rows, held out on 27. The 27 are of a different kind from the chance passes of section 2. Their held-out unexplained fractions run from 0.00 to 0.54, and their estimates sit 4 to 7 µm from a zero-offset proposal or 28 to 37 µm from a 34 µm one. In both cases the fitted map has found the static common field at zero displacement. That field is a real relation between the two sheets' samples, so the map predicts landmarks it was not fitted to, and no anchor of this form can reject it. It is the zero-shift case that the series has closed as unidentifiable. A shared-mixing gate held 24 of the 27 rows, the interval held 2, and one passed.

**One signature for every false decision.** `exp1010` made 34 false decisions in these two batteries, in 11 units. The 30 false SUPPORTs are all at the zero-offset proposal, with estimates of 2.9 to 8.6 µm. The 4 false CONTRADICTs are all at the 34 µm proposal, with estimates of 36 to 37 µm. In every one the fit has landed on the common field at zero displacement.

The committed anchor has a rule meant for this case. It closes a row as identity when the odd-difference variance is at most 2.4 times the modelled noise variance. On or near the lattice it closes about one such row in eleven, and half-way about three in five:

| zero-offset static-common rows that reached the anchor | closed as identity | cleared the ratio | then CONSISTENT in sample | then CONSISTENT held out |
|---|---|---|---|---|
| committed estimate, on or near the lattice | 11 | 91 | 8 | 2 |
| repaired estimate, near the lattice | 15 | 179 | 19 | 7 |
| repaired estimate, half-way | 367 | 255 | 63 | 4 |

So the rule left open 270 of 296 rows on or near the lattice and 255 of 622 half-way, and the anchor then judged 90 of those 525 CONSISTENT in sample and 13 held out. The ratio is inversely proportional to the noise estimate, so an estimate that is too high closes more rows and an accurate one closes fewer. In the row that got through the ratio was 2.6 held out and 2.8 in sample, just above the threshold.

**Reading.**

- **The hazard is confirmed.** With a repaired estimate and the committed anchor, `exp1010` is unsafe at the half-way position: 7 of 32 units here, 3 of 16 in section 3.4, 10 of 48 together (20.8 %, 95 % interval 10.5–35.0 %).
- **The cross-validated anchor is necessary and not sufficient.** It removed 23 of 24 false rows at a cost of 3 correct decisions in 742. With it the rate is 1 of 32 units here and 1 of 48 with section 3.4 (2.1 %, 95 % interval 0.05–11.1 %; the pooling is descriptive). The bar was zero, and it was missed.
- **The remaining failure is not an anchor failure, and I did not try to patch it.** It needs a gate of its own for a static common field where the sheets touch, or a statement that a zero-offset SUPPORT at contact is outside what the method certifies. Either is a design decision for Weaver and Landon, and whichever is chosen needs its own pre-registered run. I added the configuration to the paper design as cell 13 (section 5.2).
- **Until then the noise repair should not be adopted.** The committed estimate is wrong. At the half-way position its error is also what keeps this case from being reached: 510 of 512 rows leave at Station 1. A defect that acts as a guard should be removed only once the real guard exists.
- **What has a clean record.** `exp1010` with the cross-validated anchor and the linear-bound flag, on the committed noise estimate, made 2,271 decisions and no false one in any battery of this review: 96 units in `dev02`, 16 in `dev05`, 16 in the lattice cross and 24 parents in the rehearsal. That is 0 of 152, counted over four different batteries (upper 95 % bound 2.0 %; the units are not exchangeable, so the bound is only a scale). Its cost is the lattice dependence itself. Where the chart falls half-way between voxels it decides almost nothing: 0 of 512 rows in the lattice cross and 8 of 192 in the rehearsal at `9.362 µm`.
- **On the choice of estimator I withdraw the preference that section 3.4 would have suggested.** The consistent estimator is the accurate one, and the one false SUPPORT occurred under it. The minimal one overestimates correlated noise by 20 % or more, and that margin is what stopped the same scene. One event in 32 paired units does not separate the two, and a safety property should not rest on a biased noise estimate.

### 3.6 What the repairs do not touch

- The isotropy assumption (the last two rows of the table).
- The discontinuity at 0.25, which the minimal repair keeps on purpose.
- Other consumers of `bg_var`.
- The approximation that the chart is locally a voxel plane.
- The anchor. A repaired estimate lets more rows reach it (sections 3.4 and 3.5).
- The committed Real-CT passes are not explained by this defect as far as the committed record shows: 45 of 50 exit before the noise estimate is computed (tangled common normals 33, direct sign pairs 11, eligible count 1), and 5 exit at the landmark-loss gate that uses it. I made no Real-CT computation.

---

## 4. Step 4 — the context verifier

`evaluate_surrounded_context_pair_v1010` matches each tile by a masked-DoG correlation over an integer shift grid (11 × 11 at `9.362 µm`, 13 × 13 at `8.640 µm`) and accepts a tile on four gates, one of which is a 39-draw phase-randomised null evaluated **at the best shift only**. Everything below is a shadow that replays the committed matcher line for line and may only turn a committed decision into an abstention. Parity with the committed function is asserted on every row: 13,674, 8,623 and 9,768 tile records reproduce exactly in the three runs.

### 4.1 The committed null is not a null (`dev04`, namespace `10696104`)

On 2,016 tiles of unrelated sheets (24 parents per family):

| | cellular family | bandpass family |
|---|---|---|
| committed null, pass at 0.05 | 61.6 % | 79.6 % |
| search-aware null (999 draws, maximum over the shift grid), pass at 0.05 | 13.0 % | 7.2 % |
| … at 0.01 | 5.3 % | 1.5 % |
| … at 0.002 | 2.4 % | 0.40 % |

Paying for the search is necessary and, on the cellular family, not enough: phase randomisation does not preserve what makes cellular textures match by chance.

### 4.2 First candidate: search-aware null plus a zero-displacement guard (`V3s`) — failed

Frozen in `dev04_design_freeze.json`. 48 units, 3,024 rows, 630 s. The committed verifier (`V0`) made 479 false decisions in 48 of 48 units. Of those, 394 are on switched centres over a static common field (378 false SUPPORTs): 22 to 24 of 24 parents once the field carries 65 % of the variance and the true displacement is one pixel or less. On the same sheet over a static common field it locks onto the field: at 80 % and a three-pixel displacement it SUPPORTs the wrong displacement in 20 and 24 of 24 parents. `V3s` (null at 0.002 and abstention when any used tile is displaced by 2.5 px or less) made **6 false CONTRADICTs in 6 of 48 units**; the bar was zero. It made no false SUPPORT in 3,024 rows and kept 323 of 335 committed correct decisions outside the guard.

The zero-displacement guard is the context-verifier analogue of the closed zero-shift route: at zero displacement a match cannot be told from a static common component. It removes all 501 committed decisions made at 2.5 px or less, which includes the committed positive control. A positive control for this verifier therefore needs a displacement of its own.

### 4.3 Second candidate: near checkpoints (`V5`) — failed, as predicted

`V5` adds two checkpoint tiles 90 px from the target centre and abstains when they disagree with the context or show deformation next to the target. It had been clean on the first run, where it was exploratory. I froze it for a follow-up on fresh entropy (`dev04b_design_freeze.json`, namespace `10696106`) with a harder group it had not seen, switched centres narrower than the checkpoint spacing, and wrote in the freeze file that I expected it to fail there at 1 to 3 % per pair.

Result: 48 units, 1,920 rows, 894 s. **`V5` made 4 false decisions in 4 of 48 units** (2 false SUPPORTs, 2 false CONTRADICTs), all on narrow switched centres, all in the cellular family; 0.52 % per pair (4 of 768, upper bound 1.2 %). It also cost 37 % of the committed correct decisions (176 of 280 kept), because smooth deformation next to the target makes it abstain.

Two further rules were scored on the same rows as exploratory variants:

- **Boundary peak.** Abstain when the correlation peak sits on the edge of the shift grid. Both false CONTRADICTs had peaks on the edge.
- **Decoy rank.** Score the same A tile against about 88 B tiles taken at least 32 px away on the same strip, over the same shift grid, and require the observed peak to exceed every decoy maximum (nominal level 1/89 = 1.12 %). Both false SUPPORTs failed it.

| variant | false decisions | units with any (of 48) | committed correct decisions kept (of 280) |
|---|---|---|---|
| `V0` committed | 79 | 46 | 280 |
| `V3s` search-aware null + zero-displacement guard | 5 | 4 | 280 |
| `V5` = `V3s` + near checkpoints (the candidate) | 4 | 4 | 176 |
| `V6` = `V5` + boundary peak | 2 | 2 | 176 |
| `V7` = `V5` + decoy rank | 1 | 1 | 176 |
| `V8` = `V5` + boundary peak + decoy rank | 0 | 0 | 176 |
| `V9` = `V3s` + boundary peak + decoy rank | 0 | 0 | 280 |

The decoy gate is the only null in this work that held its nominal level in both families: 1.29 % and 0.89 % of unrelated tiles pass against 1.12 % nominal (1.09 % of 2,016 overall), while 336 of 336 true-match tiles pass, with a standardised margin of at least 4.7 against at most 3.6 for unrelated tiles.

### 4.4 Third candidate: decoy rank gate and boundary peak (`V9`), pre-registered (`dev04c`, namespace `10696107`) — failed its zero bar

An exploratory zero is not evidence, so `V9` went unchanged to fresh parents. Frozen in `dev04c_design_freeze.json` before the draw: both shadow modules byte for byte, primary variant `V9`, 48 units, 46 pairs per parent (everything in the follow-up plus the two static-common groups it had dropped), 2,208 rows, 1,258 s, no failed unit. The freeze file gives my expectation as unknown and notes that a true rate of 0.1 % per pair would show at least one false decision with probability 80 %.

| Endpoint | Bar | Result |
|---|---|---|
| G1 units with any false decision by `V9` | 0 of 48 | **4 of 48: not met** (95 % interval 2.3–20.0 %) |
| G2 fraction of the committed verifier's correct decisions kept by `V9` | at least 0.90 | **0.967: met** (264 of 273) |
| G3 false decisions per no-correspondence pair | read-out | `V9` 5 of 1,632 = 0.31 % (upper 95 % bound 0.64 %); committed verifier 140 of 1,632 = 8.6 % |
| G4 decoy gate on unrelated tiles, nominal 1.12 % | read-out | 0.99 % cellular, 1.09 % bandpass; 336 of 336 true-match tiles pass |

- **What the five false decisions are.** All five are CONTRADICTs on switched centres without a common field: four on narrow centres and one on a wide centre that shares its partner sheet with one of the four. All five are in the bandpass family, whereas every false decision of the follow-up was in the cellular family, so there is no family pattern. In each, an unrelated target tile beat all 88 decoys (standardised margin 3.3 to 4.4) and all 999 search-aware surrogates (all but one in one of the five rows), at a displacement 4 to 7 px from the true one of the surrounding sheet and away from the edge of the grid.
- **No false SUPPORT.** `V9` made 269 decisions, 264 of them correct. On the 432 static-common pairs (switched centres, narrow and wide, and the same sheet) it abstained every time; the committed verifier made 163 false decisions there.
- **The near checkpoints do not earn their cost.** `V8` made 4 false decisions in 4 units and kept 168 of 273 (0.615). The checkpoints removed one of the five false decisions and 96 correct ones.
- **The earlier candidates on these parents:** `V3s` 18 false decisions in 13 units, `V5` 15 in 13.

**Why it failed, in arithmetic I should have written down before the run.** The decoy gate holds its nominal level, and that level is 1 in 89. A parent holds 22 switched-centre targets. Over the two runs, 20 of 2,112 such targets passed the decoy gate (0.95 %) and 10 passed it together with the search-aware null (0.47 %). Five became decisions, all of them in this run (0 of 1,056 against 5 of 1,056; two-sided exact test, p = 0.06). At 0.47 % per target, one parent in ten holds a passing tile. A zero bar over 48 such parents was unlikely to be met by any gate of this resolution, however well calibrated.

**Reading.**

- Pooled over the two runs, `V9` made 5 false decisions in 3,120 no-correspondence pairs (0.16 %, 95 % interval 0.05–0.37 %) against 219 for the committed verifier (7.0 %), and no false SUPPORT (upper 95 % bound 0.10 % per pair). The pooled figures are descriptive: the follow-up was exploratory for `V9`, and I looked at the split by verdict after both runs.
- A chance match lands at a random shift, and most of the shift grid is more than 25 µm from the context's displacement. Chance decisions on switched centres are therefore CONTRADICTs: 84 of the committed verifier's 90 over the three runs, and 26 of 28 for `V3s`. A CONTRADICT from any of these variants cannot tell "the centre matches somewhere else" from "the centre does not match at all".
- Whether that is an error depends on what a CONTRADICT is taken to certify. The committed control summary counts a CONTRADICT on a switched centre as false, and the committed test asserts ABSTAIN there, so I scored it as false. If a CONTRADICT is only ever used as a veto on the proposal, a switched centre is something to veto, and the five rows are right for the wrong reason. I did not rescore. That reading is for Weaver and Landon to make, and it should be made before the next run, not after it.
- I chose no threshold on the standardised margin and I propose none. The weakest true match in the two runs (4.66) and the strongest chance match (4.40) are too close to carry one.

**Status after three runs.** No variant met a zero bar on fresh parents. The components that earned their place are the search-aware null (necessary, not sufficient), the zero-displacement guard, the boundary-peak abstention and the decoy rank gate. The near checkpoints did not. The untested next step is a decoy test with enough decoys for its level to match the bar, on a field large enough to hold them, pre-registered with the number of no-correspondence targets per parent stated.

### 4.5 What this means beyond the synthetic strip

- The committed Real-CT flank path (`scripts/run_round10_10_registration_isolated.py`) uses the same best-shift-only null with a wider grid (17 × 17 shifts). Any flank "pass" it reports inherits the invalid null. No flank passed in the committed pack, so no published number is affected, but the path should not be read as it stands. I recomputed nothing on Real CT.
- With about 88 decoys the gate cannot go below about 1.1 % per tile, and section 4.4 shows what that costs against a zero bar. Real surfaces have room for a thousand or more decoys per tile. A decoy calibration on cached Real-CT tiles is the natural next measurement; it needs the local CT cache and a decision by Weaver and Landon, and I did not attempt it.
- `V8` and `V9` differ in what a CONTRADICT means. Under `V9` it means "the proposal is wrong at the target by more than 25 µm, for any reason", including a smooth bump inside the gap. Under `V8` it means "there is a discontinuity inside the checkpoint spacing", at the cost of 37 to 38 % of decisions. Neither can certify a sheet switch against a bump narrower than the checkpoint spacing: bumps of σ = 25 px and 60 µm are CONTRADICTed by every variant in 24 of 24 parents.

---

## 5. Step 5 — the validation design

### 5.1 A simplified rehearsal of the committed 24 × 8 schedule (`dev06`, root `1069700`, namespace `10697001`)

**What this is.** The schedule is the committed one, read from `build_paper_only_validation_design_v1010()`: family, pitch, fold sign and cell list per parent. Each cell is built with the repository's own geometry and the curved-builder parameters, at the committed volume side, in both directions. `exp1010` runs as committed and under each repaired noise estimate, with `exp1011_shadow` alongside.

**What this is not.** The committed scene builder cannot run in this checkout, because it needs three verifier APIs that the stand-in does not provide. Here the displacement is a pure in-plane shift of 18 µm and the proposal is supplied directly so that its residual equals the cell's `jump_um`. There is no ring fit, no local rotation or shear and no background warp, and the no-correspondence cell is two unrelated sheets everywhere. So the rehearsal answers which cells can produce a decision at all, and what the design's own rules say then. It does not rehearse the intended-to-realised truth table. The same rehearsal through the committed builder remains prerequisite P5.

24 parents, 1,152 rows, 1,922 s, no failed parent, no exception. The read-out rules were written in the script before the namespace was drawn. R2 gives the SUPPORT fraction on the correct core cells (0 and 2) and the CONTRADICT fraction on the wrong core cell (3).

| noise estimate | arm | signed decisions | parents with a false decision (R1, bar 0 of 24) | R2 pooled (floor 0.25 each) | R2 at `8.640 µm` | R2 at `9.362 µm` |
|---|---|---|---|---|---|---|
| committed | `exp1010` | 68 | 0 | 0.25 and 0.31 | 0.40 and 0.50 | **0.10 and 0.13** |
| committed | `exp1011_shadow` | 67 | 0 | 0.25 and 0.31 | 0.40 and 0.50 | **0.10 and 0.13** |
| minimal | `exp1010` | 132 | **1** | 0.49 and 0.44 | 0.54 and 0.54 | 0.44 and 0.33 |
| minimal | `exp1011_shadow` | 131 | 0 | 0.49 and 0.44 | 0.54 and 0.54 | 0.44 and 0.33 |
| consistent | `exp1010` | 143 | **1** | 0.53 and 0.48 | 0.63 and 0.63 | 0.44 and 0.33 |
| consistent | `exp1011_shadow` | 142 | 0 | 0.53 and 0.48 | 0.63 and 0.63 | 0.44 and 0.33 |

- **The committed code passes the committed rules, on half the data.** It made no false decision in 24 parents, and the pooled SUPPORT floor is met at exactly 0.25 (24 of 96). Split by pitch, `9.362 µm` gives 5 of 48 and 3 of 24. There 157 of 192 rows leave at the landmark-loss gate, against 22 of 192 at `8.640 µm`. In the committed schedule pitch decides the lattice position, so one pitch carries almost no safety information and the stop rule is met on the other.
- **With a repaired estimate `exp1010` breaks the stop rule.** One false CONTRADICT on the unrelated-sheets cell (parent 8, cellular family, `9.362 µm`): estimate 55 µm, interval 32 to 73 µm. With the committed estimate the same row leaves at the landmark-loss gate. The in-sample anchor passed, the held-out one did not (unexplained fraction 0.74 to 0.80), and the fit ended on the linear bound. The shadow abstains on it.
- **The repaired arm meets the stop rule and every floor in both pitch strata.** This is one rehearsal on dev entropy with a simplified builder. It is not a validation result.
- **Cells 6 and 7 produce no decision in any arm** (288 rows). With a repaired estimate all 192 rows end at `ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE`; with the committed one 45 of 96 do and 49 leave at the landmark-loss gate. Residuals of 23 and 27 µm are within the evaluator's own interval half-width (median about 7 µm) of the 25 µm tolerance. These cells can only show false decisions, and here they showed none.
- **The tilted correct cell (18 µm) mostly abstains for the same reason:** 7 of 48 SUPPORT with the committed estimate and 11 of 48 with the consistent one, where 31 of 48 rows end at the same interval abstention. Pooled with cell 0 it hides where a low retention comes from (change C7).

**Unrelated sheets and the cross-validated anchor (`dev06b`).** On the unrelated-sheets cell the in-sample anchor was CONSISTENT on 18 of 48 rows under either repaired estimate, and the held-out anchor on 6 of 48, in six parents. With the committed estimate, where half the rows never reach the anchor, the counts are 8 and 1 of 24. On the flat recipe the held-out anchor passed on none of 3,349 such rows. `dev06b` replays the cell for those parents with the anchor records kept (same entropy, all 36 replayed rows equal to the row file). Across the 13 rows where the held-out anchor passed:

- the certified maps are displaced by 39 to 74 µm, with held-out unexplained fractions of 0.26 to 0.55;
- every row has at least one fold fit on the linear bound, and 11 have three or four;
- none became a decision. The in-sample anchor failed on 6, and the weak-axis gate (4), the null (2) and the boundary-peak gate (1) stopped the rest.

My reading, which I have not tested further: the fit rotates as far as it is allowed and finds a partial alignment between two unrelated textures of the same family, and that alignment carries over to the held-out quadrant. If so it is a property of the texture family, and the pinned verifier's textures may behave differently. Either way the held-out anchor is not what kept these rows from becoming decisions.

### 5.2 The revised design on paper (`dev07_revised_validation_design_paper_only.json`)

Status `REVIEWER_PROPOSAL_FOR_JOINT_REVIEW__NOT_FROZEN__NOTHING_DRAWN`. The script instantiates no `SeedSequence`.

- **Parents:** 64, the full 2^6 factorial of texture family, lattice position, fold sign, local rotation sign, local shear sign and noise model. All main effects, all pairwise correlations and all three-factor products are zero by construction (audited arithmetically).
- **Every cell at both pitches in every parent.** 14 cells, 28 physical cells and 68 directed observations per parent, 4,352 in all.
- **Cells:** the committed eight, plus static common field with unrelated sheets (ring-fitted proposal), the same with the proposal displaced by 12.5, 18 and 34 µm, unrelated sheets in the tilted geometry, unrelated sheets in the pinch geometry, a correct correspondence whose proposal carries a 24° rotation error, and a static common field in the pinch geometry with the proposal at zero offset and displaced by 34 µm.

| Change | Committed | Proposed | Why |
|---|---|---|---|
| C1 | 24 parents, zero-tolerance stop | 64 parents, same stop | power, table below |
| C2 | lattice position tied to pitch | its own balanced factor | section 3 |
| C3 | CORRECT cells at one pitch, WRONG and UNRELATED at the other, within a parent | every cell at both pitches | removes the class × pitch confound |
| C4 | rotation and shear share one sign | separate sign factors | two of four combinations never occur |
| C5 | static common field only as a dev prerequisite | cells 8 and 9 | every first-round false SUPPORT sits there |
| C6 | no-correspondence only in the separated geometry | cells 10 and 11 | filtering and noise estimate differ by geometry |
| C7 | tilted CORRECT cell at 18 µm | keep, read separately from cell 0 | 18 µm is inside the interval half-width of the 25 µm tolerance |
| C8 | cells 6 and 7 name a geometry the builder does not implement | state the mapping | the committed name raises `ValueError` |
| C9 | white noise only | noise model as a factor | the correlated branch is otherwise never exercised |
| C10 | retention floors on pooled core observations | the same floors in each pitch × lattice stratum | a method that decides only near the lattice can meet a pooled floor |
| C11 | reserved root named, entropy layout unspecified | pin the tuple layout and the spawning function | no committed function can currently draw from the reserved root |
| C12 | one arm | primary arm and `exp1010` as reference on the same scenes | costs no entropy |
| C13 | no proposal with an out-of-range linear part | cell 12 | section 2.4 |
| C14 | no static common field where the sheets touch | cell 13 | the repaired arm's one false SUPPORT sits there (section 3.5) |

What a zero-tolerance screen can show:

| parents | upper 95 % bound on the per-parent rate after zero events | chance of passing at a true rate of 1.4 % | … of 4.2 % | … of 10 % |
|---|---|---|---|---|
| 24 | 11.7 % | 0.71 | 0.36 | 0.080 |
| 48 | 6.1 % | 0.51 | 0.13 | 0.006 |
| 64 | 4.6 % | 0.41 | 0.066 | 0.001 |
| 96 | 3.1 % | 0.26 | 0.017 | 0.000 |
| 128 | 2.3 % | 0.17 | 0.004 | 0.000 |

The 1.4 % and 4.2 % columns are the pooled and first-round per-unit rates of `exp1010` on the review's flat batteries. On the curved builder the review saw higher rates: 1 unit in 16 for `exp1010` with the committed estimate, 10 in 48 with a repaired estimate at the half-way position, and 1 in 48 for the repaired arm. All of these illustrate scale and none is the per-parent rate of this schedule. The table's point is that the number of parents has to follow from a rate someone is willing to name. That is a decision for Weaver and Landon, and 64 is only the smallest balanced size.

Prerequisites before any freeze:

- P1 rerun the dev batteries with the pinned verifier.
- P2 implement the cross-validated anchor and the linear-bound flag in `src/` and reproduce the shadow's dev rows exactly.
- P3 implement the repaired noise estimator in `src/` and reproduce the shadow's dev rows exactly; never without P2, and not before P7.
- P4 replace the numeric assertions in the interval code by a fail-closed abstention or a bound that needs no whitening (section 6).
- P5 rehearse this schedule through the committed scene builder on a dev root with both arms, and do not spend the reserved root unless the rehearsal meets the stop rule and every stratum floor.
- P6 name a second reserved root now, so that a failed validation is not followed by a repair validated on the same scenes.
- P7 before the repaired noise estimator is adopted: a pre-registered dev run in which the primary arm makes no decision on a static common field where the sheets touch (cell 13).

The context verifier is outside this design. If it is to carry evidence it needs its own validation with its own reserved entropy.

---

## 6. Code-level findings

1. **A numeric assertion in the interval code can abort a run.** `loewner_psd_upper_envelope` (`round10_6_registration.py`) asserts `min_eig >= -1e-7 * max(scale, 1)` after whitening by the inverse square root of its first argument, whose eigenvalues are only floored at `1e-12`. One fold fit of an abandoned half-disk split aborted on it (`min_eig = -2.3e-07`). The frozen evaluator never raised in any battery of this review: 0 exceptions in 11,703 full fits and 27,397 recorded fold fits (upper 95 % bound on the per-fit rate 0.008 %). `dev09_envelope_assert_reproducer.py` calls the function untouched on synthetic 6 × 6 pairs, 2,000 per setting:

   | first argument | fraction raising |
   |---|---|
   | condition number up to 1e9 | 0 |
   | condition number 1e12 | 0.28 |
   | one exact-zero eigenvalue (what clipping a negative eigenvalue gives), unit scale | 0.99 |
   | the same at scale 1e-2 | 0 |
   | the same at scale 1e3 | 1.00 |

   The tolerance is absolute, the round-off grows with the condition number, and the first call site clips the Bartlett matrix to exact zeros before the call. The second call sits inside `try … except np.linalg.LinAlgError`, which does not catch `AssertionError`. A bound that needs no whitening, `B + (A - B)_+`, dominated both inputs to round-off (worst violation 1.5e-15 of the scale) in all 16,000 pairs; its trace was 1 to 2 % below the committed envelope's where both exist. I offer it as a fallback for the failing case, not as a replacement on rows where the committed function succeeds.
2. **No committed function can draw from the reserved root.** The scene builders call `spawn_role_rngs` with the Round 10.6 dev root fixed and take no root argument, and every later `spawn_role_rngs_10_x` refuses `1070000`. That is safe today. It also means "spending the root" is undefined until a layout is written down (C11).
3. **Cells 6 and 7 of the committed design name a geometry the builder does not implement** (`separated_dz2p50_indep_ring_boundary` raises `ValueError` in `_compute_overlap_dz_profile`).
4. **The fit's linear cap has no flag** (section 2.4).
5. **The Real-CT flank path shares the best-shift-only null** (section 4.5).
6. **The noise estimate is blind to correlation along the normal** (section 3.3).
7. **The identity-closure rule in the anchor does not hold the zero-shift case.** It left open 270 of 296 zero-offset rows on a static common field on or near the lattice and 255 of 622 half-way, and its threshold moves with the noise estimate (section 3.5).

---

## 7. Provenance

| Run | Root | Namespace | Kind | Freeze file |
|---|---|---|---|---|
| `dev00` | `1069600` | `10696001` (replay) | shaping set | — |
| `dev01` | `1069600` | `10696004` (replay) | cost check | — |
| `dev02` | `1069600` | `10696101` | pre-registered confirmation | `dev02_design_freeze.json` |
| `dev05` | `1069600` | `10696102` | endpoints in the script | — |
| `dev03` | `1069600` | `10696103` | questions in the script | — |
| `dev03b` | `1069600` | `10696108` | pre-registered confirmation | `dev03b_design_freeze.json` |
| `dev03c` | `1069600` | `10696108` (replay) | diagnostic replay of one `dev03b` unit, no new draw | — |
| `dev04` | `1069600` | `10696104` | pre-registered | `dev04_design_freeze.json` |
| `dev04b` | `1069600` | `10696106` | pre-registered | `dev04b_design_freeze.json` |
| `dev04c` | `1069600` | `10696107` | pre-registered | `dev04c_design_freeze.json` |
| `dev06` | `1069700` | `10697001` | dev rehearsal | — |
| `dev06b` | `1069700` | `10697001` (replay) | diagnostic replay of rehearsal cell 1, no new draw | — |
| self-tests, `dev09` | `1069600` | `10696105` | code-path checks, not evidence | — |
| `dev07`, `dev08` | — | — | no random number drawn | — |

- `gaal11_common.spawn_dev_rngs` raises if `1070000` appears in any position of an entropy tuple and for any root other than the two dev roots.
- `write_dev_manifest.py` parses every entropy tuple recorded in every row file of this directory and of the first-round directory, asserts that the reserved value is absent and that every (root, namespace) pair is registered, checks each frozen module against its freeze file and each output's time stamp against the freeze time, verifies that the first-round snapshot still matches its own manifest (45 of 45 files), and runs the repository's coordinate-free check plus a stricter all-file scan on both directories and on my Fellowship notes. Its output is `dev_manifest.json`.
- The context shadow also replays the committed verifier's own tile-null stream, whose first two entropy slots are committed Round 10.10 dev constants, so that committed tile records are reproduced exactly.

## 8. Reproduction

From this directory, with `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`:

```
python -B -W error::RuntimeWarning dev00_known_false_supports.py
python -B -W error::RuntimeWarning dev01_anchor_replay.py --block T --workers 6
python -B -W error::RuntimeWarning dev02_anchor_confirmation.py --workers 6
python -B -W error::RuntimeWarning dev05_linear_bound.py --workers 2
python -B -W error::RuntimeWarning dev03_lattice_cross.py --part estimator --workers 6
python -B -W error::RuntimeWarning dev03_lattice_cross.py --part cross --workers 6
python -B -W error::RuntimeWarning dev03b_package_confirmation.py --worlds 16 --workers 8
python -B -W error::RuntimeWarning dev03c_replay_package_false_support.py --workers 1
python -B -W error::RuntimeWarning dev04_context_controls.py --workers 2
python -B -W error::RuntimeWarning dev04b_context_followup.py --workers 2
python -B -W error::RuntimeWarning dev04c_context_confirmation.py --workers 2
python -B -W error::RuntimeWarning dev06_eight_cell_rehearsal.py --parents 24 --workers 2
python -B -W error::RuntimeWarning dev06b_replay_unrelated_anchor.py --workers 6
python -B -W error::RuntimeWarning dev07_revised_validation_design.py
python -B -W error::RuntimeWarning dev09_envelope_assert_reproducer.py
python -B -W error::RuntimeWarning dev08_headline_numbers.py
python -B -W error::RuntimeWarning write_dev_manifest.py
```

Worker counts change run time only; results do not depend on them. With the pinned verifier in the working tree: `python -B -W error::RuntimeWarning rerun_with_pinned_verifier.py --workers 6`.

## 9. Holds

All site, method and governance holds stand: the 24-parent validation freeze, method promotion, every Real-CT site attribution, the closed zero-shift route, LOBO as descriptive only, neural weights, production thresholds, Wave 11, and all commits and pushes. I made no Real-CT attribution, no commit and no push. Nothing in this directory is a validation result.

— Gaal
