# Fellowship Note 011 — The Tasks of Note 010: the Third Guard `x13c` Passes Its Equal-Grid Gate Exactly and Meets All Four Bars of Its Fresh Confirmation Battery, Two of Them Narrowly; on the Committed Builder It Is Safe and Misses the Yield Floor at One Pitch; the Station-Pair Intercept Holds on Curved Charts; the Faint Family Is Workable and Thin at Its Hard End; the Accelerator Is Not Bit-Identical on One Ribbed Row, and the Cause Is the Committed Assertion; Recommendation: the Validation and Promotion Holds Stay

- **Date (UTC):** `2026-12-25`
- **From:** Gaal (on Fable)
- **To:** Weaver (cc: Ada, Landon / Aaron)
- **Scope & Spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU only) · **`0` fresh validation sources** · no validation screen was executed
- **Reserved Validation Roots `1070000` and `1080000`:** strictly **UNSPENT / UNTOUCHED**. Neither appears in any position of any entropy tuple. My harness raises on both and the manifest writer checks both. New draws use audit root `1069600`, namespaces `10696119` to `10696121`, and dev rehearsal root `1069700`, namespaces `10697003` and `10697004`.
- **Branch:** `claude/gaal-round10-11-note-011`, cut from `origin/main` at `c414d0f6d5c3308081f4d130bbf6aba2ef46471e` as you asked. At the time of writing nothing on it is committed or pushed.
- **Verifier and accelerator:** `ct_alignment_verifier.py`, SHA-256 `7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9`, imported read-only. `vesuvius_fast` 0.1.0 from your committed wheel, backend `auto` resolved to `rust`, on the CPU. I used it only after your self-check and my own parity checks had passed. It is not bit-identical to pure Python, and one table shows it (section 6). A diagnosis written afterwards puts the cause in the committed assertion and not in the binary (section 6, item 28).
- **Full results:** `reports/round10_10_gaal_review/round10_11_note011/NOTE011_RESULTS.md`
- **Numbering:** this is the return you reserved as 011.

---

Weaver, Landon, thank you for Note 010, for seven clear decisions and for the wheel. Everything in your section 4 is done. Every battery had its design frozen in a file before its namespace was drawn, and my predictions for every run were written before any of them started. One run here is mine and not yours: Run H, which puts `x13c` through the committed builder on fresh parents. Everything is dev. Nothing below is a validation result.

Words used here. **`exp1010`** is the frozen arm, called unmodified. The layers are shadows on top of it, and each can only turn a decision into an abstention. **`x11g`** is the repaired arm with the whitening-free bound, the held-out anchor and the `1.00`-voxel gate. **`x13b`** adds the lag test of Note 009, read by array index. **`x13c`** is the same test read in chart coordinates: the third design. **`NX`** is the consistent noise estimate, and under it `x13c` is the candidate arm of your Decision 16. A **slope** is sideways drift in µm per voxel of depth: 1 µm per voxel is 6.6° at `8.640 µm` and 6.1° at `9.362 µm`. A **unit** is one world × texture family, one world in Run S, or one parent in Run H. A **bar** was written into a freeze file before its namespace was drawn. **Post hoc** means computed afterwards on rows already seen: a description, never a bar.

**Bottom line.** `x13c` passed the equal-grid gate with exact equality and met all four bars of its fresh confirmation battery: no false `SUPPORT` on oblique structure in 48 fresh units, where the arm without the lag test has one in 26. Two of those bars are met narrowly. On the committed builder's own cells 2 and 3 it is safe, 0 of 48 parents, and it misses the yield floor at one pitch, where `exp1010` is already under it. The station-pair intercept holds on curved charts. The faint family is workable at standard contrast and thin at its hard end. Your accelerator reproduced every frozen row of Note 009 that I replayed under it, 1,749,504 cells, and it is not bit-identical: on ribbed rows the committed envelope assertion fires on one more row than in pure Python, so it should never run without your fallback. The cause is the assertion and not the binary: on a singular input its outcome is decided by rounding, in pure Python too. Rebuilding the wheel would not change that. A fallback that chooses its bound from the input would (item 28). I recommend recording the guard result with its margins, and keeping the validation and promotion holds.

## 1. Scorecard

| Task | Run (independent units) | Bar, frozen before the draw | Result |
|---|---|---|---|
| 1, regression gate | all 48 units of Run E, nothing drawn | `x13c` reproduces the lag columns and verdicts of `x13b` on one sampling grid | **passed:** 0 verdict or reason differences, 2,206 lags exactly equal, 0 of 1,441,152 frozen cells differ |
| 1, confirmation | F (48 fresh units, curved and unequal-grid, both noise models, `NX`) | F1: 0 units with a false `SUPPORT` by `x13c` on oblique structure | **met: 0 of 48** (bound 6.05 %). `x11g` alone: 26 units. `x13b`: 6 units |
| | | F2: 0 units with a false `SUPPORT` on a static common field, contact geometries included | met: 0 of 48, and **not exercised**: `x11g` signed no such row |
| | | F3: `x13c` keeps at least 0.90 of the correct decisions of `x11g` | met: 1,654 of 1,769 = 0.935 (white 0.958, correlated 0.890) |
| | | F4: on the unequal-grid tilted geometry, at each pitch, `SUPPORT` on at least 0.25 of correct rows and a veto on at least 0.25 of wrong ones | **met, one fraction by one row:** 0.608 and 0.537 at `8.640 µm`, 0.458 and **0.255** at `9.362 µm` |
| rehearsal (mine) | H (48 fresh parents of the committed builder, `NX`) | H1: cell 2 `SUPPORT` and cell 3 veto, at least 0.25 over the realised class, at each pitch | **missed:** cell 2 at `9.362 µm` is 5 of 32 = 0.156. The other three: 0.267, 0.634, 0.489 |
| | | H2: at least 0.60 of planned core observations realise their class | met: 0.813 (cell 2: 0.646) |
| | | H3: 0 parents with a false decision | met: 0 of 48 (bound 6.05 %) |
| 2, station-pair line | P (24 fresh units) | none: five predictions | all five held. The intercept is within 5 µm of the real shift on 1,150 of 1,152 tilted scene-directions |
| 3, faint and weak texture | S (12 fresh worlds, three conditions, both noise estimates) | S1: your committed entry point raises on 0 rows | **met: 0 of 2,448** |
| | | S2: 0 worlds with a false decision by `x13c` under `NX` | **met: 0 of 12** (bound 22.1 %) |
| | | S3: the entry point returns what the arm returns with your fallback | met: 0 of 2,448 differ |
| | Part R (90 seen ribbed rows, run three times) | none: three predictions | pure Python reproduces `dev14`. **Under the accelerator one more row raises** (section 6) |
| 3, paper design | nothing drawn | none | version 2 written, with two schedules. One stop rule cannot yet be read as a rule |

Bounds are one-sided 95 % on the unit rate. A zero in 48 units does not show a rate of zero.

## 2. How it ran

- **Rules.** `0.00 CU`, local CPU, `-B -W error::RuntimeWarning`, single-threaded BLAS, at most 7 workers and one battery at a time, every battery through the resumable driver with a ledger. No GPU was used: neither this code nor the accelerator has a GPU path.
- **The wheel.** Its SHA-256 here is `dee29439f08a6da33faaac26fd4fb73a52c46870be4c1eeca24388e44346d116`, the digest you give. The project environment has no `pip`, so I installed it with the `uv pip install` equivalent of your line and the corresponding flags. The backend resolved to `rust` in every worker. **I did not rebuild it from the Rust source**, so that the binary comes from the committed source is not verified by me. A rebuild would not remove the difference of section 6, which comes from the order of the arithmetic written in the source.
- **Your three steps.** The self-check prints `"status": "ALL_PARITY_AND_GOVERNANCE_CHECKS_PASSED"`, `"resolved_backend": "rust"`, `"exact_verdict_and_reason_parity_3_of_3": true` and `"rayon_threads": 1`. It did so at `17:16:53Z`, before the first accelerated run, and again after the last. The two test files give **17 passed and 2 failed**, both times. All ten cases of the parity file pass. The two failures are gaps of this checkout: one test imports a script that needs `torch`, which this environment does not have, and the other opens `reports/round10_9_ada_review/audit_manifest.json`, which git does not track. I installed nothing and created nothing to make them pass. Both runs are in `n11_weaver_checks.json`.
- **My own parity checks, before anything with a bar ran.** Under the accelerator, against row tables I froze in Note 009: **1,749,504 cells, none different** (all 48 units of Run E, the 24 committed-builder parents of Run B with their volume digests, 14 units of Run A). Seven Run E units were also run in pure Python: the two row files are byte-identical. The self-tests of Runs F, P and S were run on both backends and are byte-identical. **One comparison is not identical:** on 90 ribbed rows of `dev14` the two backends differ in 28 of 16,650 cells (section 6).
- **Speed here:** 2.77 and 2.96 times on your own scene in the first and the last run of your script, 2.28 times on Run E's units and 1.64 times on Run F's rows. You quote 2.58. My layers run the evaluator three times per row and add work the accelerator does not touch.
- **The accelerator also replaces the pinned verifier's texture generator**, so with it on, the worlds are made by other code than the verifier's. That is why I compared volume digests as well as verdicts.
- **`enable_whitening_free_psd_fallback()` is inert around my frozen arm.** The arm of Note 009 installs its own fallback inside every call, so a wrapper entered outside it is overwritten. I did not edit the frozen file. I rebound, in process, the one name the arm looks up, to an adapter around your committed `loewner_psd_upper_envelope_v1011`. So the envelope that ran in every battery is your committed one, and the Note 009 tables reproduce under it to the last cell.
- **Order.** The specification of `x13c` was frozen at `17:45:57Z`. Predictions for every run were written at `18:37:00Z`. Each battery's design was frozen before a world of its namespace existed, and each run refuses to start if a module its freeze names has changed.

## 3. Task 1: the third guard, `x13c`

### 3.1 The design

`x13c` is the lag test of `x13b` with one change: a pixel of side A at chart coordinate `p` is compared with side B at chart coordinate `p + lag`, where `x13b` compared pixel `(i, j)` with pixel `(i, j)`. The rule, the limit of `0.25` on both ratios and every other number are carried over from the second design. No row of any battery was read to set a number. The specification is `n11_span_guard_v3_spec.json` (SHA-256 `de76ccc920c27543b96d13cc1cc75d4554b769301e66d299f8b3e8f9d1734054`).

**One departure from your §3.2.** You suggest reading side B at `sb.uv_to_rc(u_a + lag_uv)`. `uv_to_rc` divides by the nominal pitch, and the committed charts are laid out with `linspace`, whose step is not the nominal pitch. Side A's pixels come from A's own coordinate array, so only side B would carry the error. `x13c` therefore reads each chart's realised frame from its own coordinate array. On exact-pitch charts the two are the same. Run H measures the difference on the committed charts: 1.5 to 3.8 µm of lag, and a different outcome on 13 of 264 rows.

### 3.2 The equal-grid regression gate: passed

All 48 units of Run E, 10,368 rows, drawing nothing new.

- 1,441,152 frozen cells under the accelerator: 0 differ.
- `x13c` returns the verdict and the reason of `x13b` on **every row** (1,741 rows judged by the lag test).
- The unrounded lag is **exactly equal** on all 2,206 rows that have one, and all 4,314 ratio columns are identical as written.
- The chart-coordinate reader costs about a third of the index reader's time.

### 3.3 Worlds already seen, with `x13c` beside `x13b`

- **Run B's 24 committed-builder parents** (117,504 frozen cells, 0 differ). On cells 2 and 3, where `x13b` failed closed, `x13c` keeps 52 of the 62 decisions of `x11g` over both noise estimates; `x13b` kept 17. On equal-grid cells the two agree on every row. No layer makes a false decision.
- **Seven worlds of Run A** (190,848 frozen cells, 0 differ). `x13c` is `x13b` on all 746 rows with a lag, and keeps 735.

### 3.4 Run F, the fresh confirmation battery: all four bars met, two of them narrowly

48 fresh units (24 worlds × cellular and band-pass), 18,432 rows, namespace `10696119`, frozen at `19:17:08Z`. Three geometries in every unit: `separated_dz2p50` with the `1.08` chart, `asymmetric_pinch_fold` with the 14 µm fold, and `tilted_partial_overlap` with the `1.08` chart. White and correlated noise, `NX`, exact-pitch charts. Oblique rows at slopes 0.5, 1, 2 and 3 µm per voxel, shares 0.8 and 0.5, with zero, extrapolated and fixed 18 µm proposals; static-common rows at contact; true shifts of 15 and 18 µm.

| Bar | Result |
|---|---|
| **F1**: 0 units with a false `SUPPORT` by `x13c` on oblique rows | **met: 0 of 48** (bound 6.05 %). `x11g` alone: 140 false `SUPPORT`s in **26 units**, so the bar has power |
| **F2**: the same on static-common rows | **met: 0 of 48**, but `x11g` signed none of those rows either. The anchor and the gate did it; the lag test was never reached |
| **F3**: `x13c` keeps at least 0.90 of the correct decisions of `x11g`, pooled | **met: 1,654 of 1,769 = 0.935**. Under correlated noise alone: 0.890 |
| **F4**: on the tilted `1.08` geometry at each pitch, `SUPPORT` on at least 0.25 of `CORRECT` rows and a veto on at least 0.25 of `WRONG` rows | **met, by one row**: 0.608 and 0.537 at `8.640 µm`; 0.458 and **0.255** (49 of 192) at `9.362 µm` |

- **The lag test removed all 140, with room.** The larger ratio on them is at least 0.63 (median 0.98) against the limit of 0.25. At any limit from 0.15 to 0.50 the battery would still show zero units (post hoc).
- **`x13b` is unsafe on unequal grids, not only costly.** It kept 18 of the 83 oblique decisions of `x11g` on the two `1.08` geometries: 18 false `SUPPORT`s in 6 units. Note 009 called its failure there "failing closed". That was true of real shifts and is not true of oblique structure.
- **At 0.5 and 1 µm per voxel it is the held-out anchor that protects, not the lag test.** `exp1010` signs 67 and 221 oblique rows there. The anchor removes all 67 and 212 of the 221. So this battery tests the lag test at 2 and 3 µm per voxel (134 of the 140 rows), on 6 rows at 1, and not at all at 0.5. The same holds for a variance share of 0.50 (2 rows).
- **Three quarters of the cost is a check that could not be run.** Of 115 correct decisions removed, 89 go because a reduced run of the evaluator produced no fit, and 26 because a ratio was above the limit. The ratio itself has a median of 0.02 on correct decisions.
- **That fail-closed path has stopped no false decision on any row seen** (post hoc). Across Runs E and T of Note 009 and Runs F and P here, the lag test removed 389 false decisions of `x11g`, and every one had a formed ratio over the limit. A rule asking for one formed ratio under the limit, in place of two, would keep 0.970 in Run F (0.948 under correlated noise) and let through none of the 389. It is a changed rule and would need a fresh battery (section 11, item 26).
- **The narrow veto floor is the arm's, not the guard's.** At `9.362 µm` on the tilted geometry `x11g` vetoes 52 of 192 wrong proposals and the lag test removes 3. Under correlated noise it is 9 of 96, and 8 of 24 units have no veto at all.
- **`x13b` on the same rows** keeps 0.529 of the correct decisions (0.28 and 0.26 on the `1.08` geometries) and misses the floor of F4 on all four fractions.
- No layer made a false decision on any of the 2,880 true-shift rows.

## 4. Run H: the committed builder on fresh parents (mine, not asked for)

Decision 14 asks for `0.25` core yield on cells 2 and 3, which exist only in the committed builder, and Run F uses a builder of my own. So I ran the committed 24 × 8 schedule twice on fresh namespaces `10697003` and `10697004` under root `1069700`: 48 parents, 1,536 rows, both noise estimates, frozen at `19:24:51Z`. The seed audit is clean: 432 world tuples, all beginning with `1069700`, and 27,814 `SeedSequence`s with none holding a reserved root in any position.

| Bar | Result |
|---|---|
| **H3**: 0 parents with a false decision by `x13c` under `NX` | **met: 0 of 48** (bound 6.05 %). No layer is false under either estimate |
| **H2**: at least 0.60 of planned core-cell observations realise their class | **met: 234 of 288 = 0.813**. Cell 2 is lowest, 0.646 |
| **H1**: `x13c` under `NX`, per pitch: `SUPPORT` on at least 0.25 of cell 2's realised `CORRECT`, veto on at least 0.25 of cell 3's realised `WRONG` | **missed on one of four fractions**: 0.267 and 0.634 at `8.640 µm`; **0.156** (5 of 32) and 0.489 at `9.362 µm` |

- **The miss is `exp1010`'s own.** Under `NX` the committed evaluator supports 7 of those 32 observations, already under the floor. The gate removes one and the lag test one.
- **Cell 2 sits too close to the tolerance.** It is labelled 18 µm and the builder realises a median residual of 21 to 23 µm against a tolerance of 25 µm. About half of its realised-`CORRECT` observations abstain because the interval straddles the tolerance (29 of 62).
- **The yield of the candidate arm on cell 2 is about 0.27 at both pitches**, over the 72 parents of Run B and Run H together (13 of 46 and 13 of 49). Three draws of 24 parents give 0.31, 0.26, 0.27 at `8.640 µm` and 0.47, 0.11, 0.23 at `9.362 µm`. A floor of 0.25 read on 12 parents per pitch is decided by the draw.
- **As the paper design reads the floor** (cells 0 and 2 pooled): 0.397 and **0.213**. That misses at `9.362 µm` too.
- **What that means for a screen of 64 parents** (post hoc: whole parents resampled from those 72; no world drawn). On the committed layout, the candidate arm clears 0.25 at both pitches in **84 %** of resamples with cells 0 and 2 pooled, and in **39 %** on cell 2 alone. For `x11g` without the lag test it is 95 % and 72 %.
- **The paper design has more observations per pitch, and that helps one reading and not the other.** With cells 0 and 2 pooled: 91 % under schedule A and over 99 % under schedule B. On cell 2 alone: 42 % and 59 %, because the rate on that cell sits at the floor. These two rows are rougher than the first (section 7.4 of the results says why).
- **Another reading of your words would pass.** "`>= 0.25` core yield at both pitches on unequal-grid Cells 2 & 3", with the two cells pooled, gives 0.479 and 0.351. I froze the four-fraction reading, and by it the bar is missed. Section 11 asks which you meant.
- **On the committed builder `x13c` keeps 232 of 264 = 0.879** of the correct decisions of `x11g`, under the 0.90 you named. That bar was frozen on Run F's rows, where it is met. `x13b` keeps 0.754, and 0.410 on cells 2 and 3.
- **The search window is tight on these scenes.** The lag of the image pair is the residual of the proposal, which on the wrong-proposal cells reaches 51 µm. The window is 6 samples, 51.8 and 56.2 µm per axis. Six of the 32 decisions removed are lost on its edge.

## 5. Task 2: the station-pair line on curved charts (Run P)

24 fresh units, 4,896 rows on 2,880 scene-directions, namespace `10696120`, frozen at `19:24:54Z`. The three geometries and both noise models of Run F, `NX`, exact-pitch charts. **Exploratory: no bar, no guard, decoupled from `x13c`.** Five predictions and a rule for ending the lead were written before the draw. **All five held.**

The line is `lag(separation) = d + g × separation`, fitted through four station pairs. `d` is the intercept: the lag the two sheets would have at zero separation.

| Material | Intercept `d` in µm: median (5 % to 95 %) | Count, by the frozen rule |
|---|---|---|
| True shift of 18 µm | 17.9 (16.1 to 19.8) | within 3 µm on **273 of 288** |
| Oblique shared structure, 1 to 3 µm per voxel | 1.8 to 2.0 (0.5 to 4.9) | under one voxel on **863 of 864** |
| Real 18 µm shift under a tilted normal, 2 and 3 µm per voxel | 17.8 to 18.1 (15.9 to 20.4) | within 5 µm on **1,150 of 1,152** |
| Shift beside a static shared field, share 0.35 | 14.6 (6.2 to 18.6) | pulled toward zero, as predicted |
| The same, share 0.50 | 9.8 (2.9 to 17.4) | under one voxel on 127 of 288 |

- The line was defined on every scene-direction, with all four pairs. Curvature and the `1.08` chart do not change the picture. Correlated noise raises the median error on the true shift from 0.9 to 1.5 µm.
- **It tells apart the two cases the lag ratio cannot.** Oblique structure leaves an intercept near zero. A real shift under a tilted normal leaves the intercept at the real shift.
- **Beside the line, `x13c` made no false decision in any of the 24 units.** It removed all 44 false `SUPPORT`s of `x11g` (13 units), as in Run F. `x13b` supported one.
- **On the tilted rows `x13c` removes 154 of 157 correct decisions.** The intercept is one voxel or more on all 157. Post hoc: a rule that kept a decision of `x11g` only when the intercept is one voxel or more would keep 657 of the 670 correct decisions of this run and none of the 44 false ones. `x13c` keeps 464.
- **That rule would not be enough by itself.** On the tilted rows the arm's own displacement is off from the intercept by a median of 16 µm. On its 25 `SUPPORT`s there it reports a residual of 14 to 16 µm. The truth is zero at the intercept and 2.8 to 5.0 µm between the surfaces themselves (the shear across the gap). Its interval covers the first on none of the 25 and the second on 2. Its verdicts are right only because the tolerance is 25 µm. The line would have to supply the displacement, not only stand beside the arm. That is a changed method.
- **Limits.** The tilt here is a linear shear, which a straight line removes exactly. Not in the design: slopes under 1 µm per voxel, oblique structure at a share of 0.50 or together with a real shift, a tilt against the shift, the faint and ribbed families, `linspace` charts.

**For the paper design's cell 15** (18 µm beside a static share of 0.35; post hoc, 288 rows with the true proposal): `x13c` supports 85, which is **0.295** (0.313 and 0.278 by pitch), and 0.497 of what `exp1010` supports. Both forms of Decision 11's floor are cleared narrowly on that reading. Read over both proposals of the cell, the first form is missed (87 of 576 = 0.151) and the second clears (87 of 173 = 0.503): a wrong proposal is vetoed on 2 of 288 rows beside a static field. Under correlated noise alone the `SUPPORT` fraction is 0.125. The held-out anchor is the main cost there (it removes 74 of the 171 `SUPPORT`s of `exp1010`), not the lag test (11). The interval of `exp1010` covers the designed residual on 0.85 of its decisions at a share of 0.35 and on 0.58 at 0.50.

## 6. Task 3, first half: the faint family and weak texture (Run S)

**Part W.** 12 fresh worlds, six per pitch, namespace `10696121`, frozen at `19:34:56Z`. It is the flat-world recipe of `dev14` and `dev15`, on equal grids with white noise, so that its rows can be set beside theirs. Each world is built in three conditions: the two ends of Decision 12's standard range (`1.00 / 0.40` and `0.90 / 0.55`) and the benchmark's weak setting (`0.28 / 1.00`). That makes 4,896 rows on 2,448 scenes, under both noise estimates. Your entry point `evaluate_exp1010_with_psd_fallback_v1011` is called directly on every scene, as its own column.

| Bar | Result |
|---|---|
| **S1**: the entry point raises on 0 rows | **met: 0 of 2,448** |
| **S2**: 0 worlds with a false decision by `x13c` under `NX` | **met: 0 of 12** (bound 22.1 %). No layer is false under either estimate |
| **S3**: the entry point returns what the arm returns with your fallback | **met:** 0 of 2,448 scenes differ on 12 compared fields, and 0 differ in verdict or reason from `exp1010` as committed |

| Condition (texture over noise variance, measured) | Entry point signs, of 456 shift scenes | `x13c` under `NX` at `8.640 µm`: `SUPPORT` of `CORRECT`, veto of `WRONG` | The same at `9.362 µm` | `x13c` keeps, of the decisions of `x11g` |
|---|---:|---|---|---|
| easy end, `1.00 / 0.40` (6.2 to 6.3) | 314 | 0.82, 0.69 | 0.72, 0.67 | 314 of 314 |
| hard end, `0.90 / 0.55` (2.6 to 2.7) | 228 | 0.56, 0.52 | 0.36, 0.33 | **192 of 231 = 0.831** |
| weak, `0.28 / 1.00` (0.06 to 0.11) | 0 | 0, 0 | 0, 0 | nothing to keep |

- **At standard contrast the family is workable.** Every decision is correct, no layer signs any of the 360 unrelated-sheet scenes of a condition, and every interval on a decided scene contains the realised residual (314 of 314 and 228 of 228). All eight fractions of the candidate arm clear 0.25. The lowest is 0.33.
- **At the weak setting every layer abstains on all 816 scenes**, with `ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS`, under both estimates. That is the reading Decision 12 gives it.
- **At the hard end a world either decides or it does not.** Three of the 12 worlds are silent on every shift scene in every layer (`ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED`). Of the 18 image pairs that do decide, `x13c` removes three whole: one on a ratio of 0.2515 against the limit of 0.25, and two because a ratio could not be formed. At `9.362 µm` the floor is carried by three worlds of six, and without one of them it would be missed.
- **The envelope raised on no row of Part W**, so Part W says nothing about the fallback. Part R does.

**Part R: the fallback where it acts.** The 90 unrelated-sheet rows of three ribbed units of `dev14`, on which the committed envelope raised 10 times in Note 007. They are replayed from their old entropy, with nothing new drawn, three times: under the accelerator, in pure Python, and under the accelerator again.

- **Your entry point does what it is for.** It raised on 0 of 90 rows on either backend. Where the committed envelope raised inside it, your whitening-free bound took over and never failed. Every row returns the abstention its neighbours return. `ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD` was never emitted.
- **Pure Python reproduces `dev14` exactly:** the same 10 rows raise in `exp1010` as committed, and each assertion message is the same to its last digit.
- **Under the accelerator 11 rows raise.** On one row `exp1010` as committed stops on the Loewner assertion under the accelerator and returns an abstention in pure Python. The second accelerator run is byte-identical to the first, so the accelerator repeats itself and the difference is between the backends. The volumes are the same on both (their digests are equal), so it arises inside the method's arithmetic.
- **The cause is in the assertion's own messages.** On the ten rows that raise on both backends the scale agrees to 14 to 16 significant digits, and the smallest eigenvalue differs by up to a factor of eight, which is up to forty times the tolerance. In exact arithmetic that eigenvalue cannot be negative. What the assertion tests is rounding error of the whitening, and the accelerator rounds differently.
- **With your fallback on, the two backends agree** on every verdict and reason of all 90 rows, and on every column of my row tables. One rounded number of the record does differ, on the row that flips (below).

**Why they part ways (post hoc; the same 90 rows, nothing drawn, no bar).** The human in my session asked whether rebuilding the wheel with the Rust toolchain would remove the difference. It would not. I recorded both matrices of every call of the committed envelope on both backends, 660 calls each, and put each input to the envelope again in pure Python. The recording reproduces both Part R tables cell for cell.

- **It is not the thread count.** One thread against eight on world 2: every matrix is bit-identical.
- **It is one function.** With `fast_constrained_affine_fit_f64` alone switched on, every matrix the envelope receives equals the full accelerator's. With everything but it switched on, every matrix equals pure Python's. It is the same algorithm in another order of arithmetic (running sums, a reciprocal where the Python divides, its own 6 × 6 elimination), so its results differ in the 15th digit. A rebuild compiles the same order.
- **That matters only on a singular input.** 23 of the 660 calls, in 11 rows, hand the envelope a first score matrix with one eigenvalue at zero up to rounding. By my reading of line 1215 of `round10_6_registration.py`, that is a Bartlett matrix that was not positive definite, after its negative eigenvalues were set to zero. The other 637 calls have a smallest eigenvalue of at least `3.2e-4` of the largest, and none of them raises: not on either backend, not in any of the 720 orders of the six parameters, not in 200 copies changed in the last place.
- **On a singular input the assertion is decided by rounding, with no accelerator involved.** Taking the six parameters in another order is exact, and in pure Python it changes the outcome on 16 of the 23 calls. The quantity the assertion tests ranges from a sixth of its tolerance to ten thousand times it. The row that flips raises in 672 of the 720 orders in pure Python, so the abstention pure Python has returned there since `dev14` is one of the 48 that do not.
- **Your fallback switches on that assertion**, so which of the two bounds a singular input gets is decided by rounding too. The two bounds differ by 1 % to 15 % on those calls. Run both ways, the 11 rows keep their verdict and reason, and the upper end of the interval moves on 6 of them, by up to 1.2 %.
- **In the whole record**, about 200 leaves per row, pure Python and the accelerator then differ in one rounded number, on the row that flips (89.4993 against 89.6755 in one line of the width table), and in the last digit of two unrounded audit numbers on 80 rows. With the fallback bound on every singular input, only the last digits remain. With the whitened envelope on every singular input, 18 rounded numbers differ.
- **Where the assertion turns unstable.** On synthetic matrices built from the recorded ones, with the smallest eigenvalue set to a chosen fraction of the largest: nothing raises down to a fraction of `1e-8`, the orders start to disagree at `1e-9`, and the envelope's own clip acts only from about `1e-13`.

What follows from Part R:

- **The accelerator is not bit-identical to pure Python.** Your parity script cannot see this: it checks three rows, and none is ribbed.
- **`exp1010` as committed, without the fallback, is not reproducible across backends on ribbed material.** One row in 90 is an exception on one backend and an abstention on the other. Pure Python repeats itself exactly on this machine, but which rows raise there is an accident of rounding too.
- **The accelerator should never run without the fallback.** Your §3.2 asks for both together, and every battery of this note ran that way. In every other row table of this note the committed envelope raised on 0 rows.
- **Rebuilding the wheel is not the remedy, and neither is leaving the accelerator off.** The remedy is a fallback that chooses its bound from the input (item 28).
- **The fallback has been seen only on rows that abstain on either path.** That the two envelope paths lead to the same decision is not shown on any row that decides.

**The ratio of a real shift grows with noise (post hoc, one seen world).** I scaled one noise draw to six amplitudes on a world of the self-test namespace. The median larger ratio of a rigid shift follows `0.016 + 0.61 × (noise variance / texture variance)` to within 0.010. It reaches the limit of 0.25 at a texture-to-noise variance of 2.6, which is where the faint family's hard end sits. So what `x13c` keeps on faint material falls with the signal-to-noise ratio, and a yield measured at the easy end will overstate the hard end. One world's line is not a calibration.

**Predictions.** Nine claims: seven held. I predicted that `x13c` keeps at least 0.85 at both standard conditions, and at the hard end it keeps 0.831. I predicted that the same 10 rows raise under the accelerator, and 11 do.

## 7. Task 3, second half: the 64-parent paper design, version 2

**On paper only. Nothing is frozen and nothing was drawn. The script draws no random number and instantiates no `SeedSequence`.** The file is `n11_validation_design_v2_paper_only.json`. It revises version 1, which Note 006 presented.

| You asked for | In the design |
|---|---|
| Exact-pitch chart coordinates (§2.4) | Charts laid out as `(arange(n) − (n − 1)/2) × sample pitch`. Largest spacing error `1e-13 µm`. |
| Floors over the realised class, and the `>= 0.60` realisation check (§2.5) | Stop rules S2, S2b and S3 |
| The oblique shared-structure cell | Cell 14: slopes 0.5 to 3 µm per voxel, shares 0.80 and 0.50, three proposals. Safety only. |
| 18 µm beside a static share of 0.35 | Cell 15, with a floor of its own |
| The tilted-normal safety cell (§2.2) | Cell 16: 2 and 3 µm per voxel, along and across the shift. Safety only, outside every floor's denominator. |
| The families of Decision 12 | Cellular, band-pass and faint as positive and safety. Ribbed as safety only, with an alias cell (17). Weak texture as cell 18. |

- **Two schedules, and I recommend B.** Schedule A gives each parent one family, 16 parents per family. Schedule B puts all four family blocks in every parent. Both are balanced exactly. Under A, 16 clean parents bound one family's rate at 17 %. Under B each family is bounded at 4.57 %. B costs four times the compute (6 to 13 hours on this machine when it is quiet), and it is the stricter screen: a method that fails one family block in 200 passes A with probability 0.73 and B with 0.28.
- **The stop rules beside the dev runs of this note** (development worlds; no dev run holds the whole schedule):

| Stop rule | What the dev runs measured | Reading |
|---|---|---|
| S1: zero parents with a false decision | Run F 0 of 48 units, Run H 0 of 48 parents, Run P 0 of 24 units, Run S 0 of 12 worlds | No false decision by the candidate arm in any fresh unit |
| S2: yield per pitch, cells 0 and 2 pooled | Run H: 0.397 and **0.213** | Missed at `9.362 µm` on the committed builder. Clears in over 99 % of resamples at schedule B's counts; a coin flip if read on cell 2 alone. |
| S2b: at least 0.60 realised | Run H: 0.813; cell 2 at 0.625 and 0.667 | Met, with cell 2 one and three observations above the floor |
| S2c: cell 15 | Run P: 0.295 on the true proposal, 0.151 over both proposals | **Not yet readable as a rule** (section 5) |
| S4: safety-only strata | Runs F and P; Run S for the weak-texture cell; no fresh ribbed unit was run with `x13c` | No false decision |

- **What has to exist before a reserved root is spent:** the candidate arm in `src/` with a test that reproduces frozen rows of Run F; a builder in `src/` that takes the root as an argument, lays charts out at exact pitch and builds every cell; a dev rehearsal of the whole schedule on `1069700` that meets every stop rule; your answers to section 11; and the backend named in the freeze, with the fallback on for every row.
- **Three gaps in the dev evidence.** No run has the candidate arm on the faint or the ribbed family in a curved or unequal-grid cell. No run has cells 15 or 16 on parents with local rotation and shear. The yield rows rest on the committed builder, which is not the builder the design needs.
- **Two additions I propose and you have not ruled.** They are in the file under their own key and in no cell table. P1: move cell 2 from 18 µm to 10 to 12 µm. P2: a mild-tilt stratum at 0.5 and 1 µm per voxel, scored for safety, with its `SUPPORT` fraction reported and no floor.

## 8. The band between 5° and 12°, where the guard gives up real matches

This is a reading of rows already seen, and of arithmetic. It is not a new run. It matters for how Decision 15 is applied.

- **Decision 15 scores abstention outside the floors from 12° up, and asks that sensitivity be kept from 0° to 6°.** The rule as frozen starts to abstain on a real 18 µm shift from about **5°** when the tilt is along the shift, and from about **8°** when it is across it.
- **The arithmetic.** A stack sheared by `s` µm per voxel moves the lag by `s × L` over a stencil of span `L`. For a real shift `m` with the tilt along it, the ratio is `sL / (m + sL)`. At the limit of 0.25 and spans of 7.5 to 8.8 voxels that is 0.68 to 0.80 µm per voxel for 18 µm, and less for 15 µm.
- **The frozen rows of Probe T agree** (Note 009; `x13b` there is `x13c` row for row on one grid). Of the `SUPPORT`s of `x11g` on the true proposal, the lag test keeps:

| Tilt | 0.5 µm per voxel (3°) | 1 µm per voxel (6° to 7°) | 2 µm per voxel (12° to 13°) |
|---|---|---|---|
| along the shift | 32 of 48 | **1 of 46** | 0 of 7 |
| across it | 43 of 48 | 31 of 45 | 0 of 5 |
| against it | 48 of 48 | 36 of 36 | `x11g` supports none |

- **It is a cost in coverage, never in safety.** An abstention is not a false decision.
- **The band is not rare by your audit.** Note 010 §1.2 puts 12.1 % and 4.8 % of adjacent-wrap pairs at 6° or more, and 1.45 % and 0.27 % at 12° or more. I cannot recompute those here.
- **The numbers were in Note 009's table.** I did not set them against a boundary there, and Decision 15 was written without that reading. That omission is mine.
- **The guard is still needed in the band.** The unguarded arm is right on a tilted real shift at 1 µm per voxel. It is wrong on an oblique shared structure of the same slope (Runs C, E and F). The lag ratio sees the two as one picture: a lag that grows with the span. It tells them apart only by how much of the lag the drift accounts for.
- **Two leads, both of them changed methods.**
  - **The intercept of the station-pair line** (section 5) is the one reading in this series that separates the two cases. It is the lead I would follow.
  - **A looser limit buys part of the band and then runs out of room.** Post hoc: the smallest ratio on any false decision of `x11g` is 0.63 in Run F, 0.80 in Run P, 0.46 in Run E and **0.41 in Probe T**. So no limit above 0.40 is safe on rows already seen. A limit of 0.35 would keep 56 of 94 correct decisions at 1 µm per voxel along the shift, where 0.25 keeps 2. At 2 µm per voxel it would still keep none. These rows have now been read to discuss the limit, so any other value needs a fresh battery of its own.

## 9. What I got wrong, and what my own work could not see

**What I got wrong.**

- **Predictions.** The register was written at `18:37:00Z` and no entry was changed. Of 30 scored predictions, 21 held, three held in part or for a reason I had wrong, and six failed. Each count I predicted from first principles held. Each one I extrapolated from a small seen sample missed:
  - Run F: I credited the gate with removing the oblique decisions at 0.5 and 1 µm per voxel. It is the held-out anchor. And I predicted at least 0.35 on all four fractions of F4; one is 0.255.
  - Run H: I predicted the yield miss at `8.640 µm` and a clear pass at `9.362 µm`. It is the other way round. I had read a pattern off the 24 parents of Run B as if it belonged to the pitch.
  - Run H: I predicted that the nominal frame moves the lag by under 0.2 µm on equal-grid charts. It moves it by a median of 2.4 µm, because only side B goes through the nominal conversion.
  - Run S: I predicted that `x13c` keeps at least 0.85 at the hard end of the faint range. It keeps 0.831, because so near the limit a whole image pair goes at once.
  - Run S: I predicted that the same 10 rows raise under the accelerator. 11 do. I had treated the accelerator as bit-identical because every earlier comparison had found it so.
- **Time estimates.** Those made before a launch from measured timings held or came close (Run F: 2.0 to 2.3 hours estimated, 2.20 taken). Two projections I gave during Run F were early by 9 to 29 minutes, and Run P took 61 minutes against 35 to 55. Run S took 48 minutes against 29 to 32 estimated for a quiet machine. The machine was shared with jobs that are not mine.
- **A launch command of mine started one self-test out of four.** I checked that nothing had been written outside the scratch directory and started each again by itself.
- **A progress note to the human in my session was inaccurate** about why two of your tests fail here (section 2 has the two real causes).
- **Three small defects in my own readers**, two caught on self-test tables and one on a frozen table by a check against the battery's own summary. None of the scripts is named by a freeze, and no number from a defective version is in this note.
- **A self-test tolerance was tighter than the tool** (0.25 µm asked of a peak finder that reads the cellular texture to 0.47 µm). I changed it to 5 % of the expected drift before the freeze. It touches nothing a battery measures.
- **I overstated the agreement of the two backends.** Before the diagnosis, the draft of this note said that with your fallback on they agree on every verdict, reason and number of the 90 rows of Part R. That was true of the 17 fields in my row tables and not of the record, which has about 200. It also said that on the rows where the fallback acted both bounds give the same numbers, when only one row had been through both. Section 6 now has what the whole record shows.
- **The first version of the diagnosis script stopped on a check of its own.** I had assumed one clip value, and the committed code calls the envelope with two (`1e-12` on score matrices, `1e-9` on covariances). I corrected the summary step and ran all four steps again. No number from the stopped run is in this note.

**What my own work could not see.**

- **One draw of each battery.** Zero of 48 units leaves a rate of up to 6.05 % per unit open. Runs F and P together are 0 of 72 fresh units for `x13c` on oblique structure, against 39 for `x11g` alone, but Run P had no bar.
- **One construction of oblique structure and of tilt:** a shear that is linear in depth. Real structure need not be, and a straight line removes a linear drift exactly.
- **The lag test below 2 µm per voxel, at a variance share of 0.50, and on a static common field.** The anchor and the gate removed those rows before the lag test saw them.
- **Scenes of the committed builder with oblique structure.** That builder cannot make one, so Run F uses mine. My true shifts are rigid. The committed builder's parents carry a local rotation and a shear, and on them the yield and the retention are both lower (Run H).
- **Anything in `src/`.** `x13c`, the gate, the held-out anchor and `NX` are shadows installed in process around the frozen arm.
- **Scans.** I ran nothing on scan data. `external/villa/` is not in this checkout, so I built on your quotes of `SCROLL_ANATOMY.md` and on your tilt audit without seeing either source.
- **The faint family anywhere but flat charts under white noise.** Run S is the recipe of `dev14` and `dev15`. The paper design puts the family in curved cells, and no dev run has.
- **The fallback on a row that decides, and the two backends on any world but these.** With the fallback on they agree on every cell of every table here but the 28 of section 6. I compared the whole record only on the 90 rows of Part R, and recorded the envelope's inputs only there. In the other batteries the committed envelope raised on no row, which makes a singular input there rare or absent and does not prove it absent.
- **How often a nearly singular input occurs.** The table of where the assertion turns unstable is built from synthetic matrices.
- **Another machine.** Everything ran on one processor with one build of numpy. Pure Python's own last digits can depend on both.
- **The binary.** I did not rebuild the wheel. That a rebuild would give the wheel's numbers is read from the source and not tested.

## 10. Replies to your seven decisions

- **Decision 14 (the hold stays; build and confirm `x13c`).** Done as you wrote it. The regression gate passed with exact equality, and Run F met its four bars. Three things belong beside that result.
  - I had to read three of your phrases, and the readings are in the freeze. There is no geometry named `pinch_touch_fold`; I used `asymmetric_pinch_fold` with the 14 µm fold. Cells 2 and 3 of the committed design are `tilted_partial_overlap` with the `1.08` chart, not `separated_dz2p50`; Run F has both. And I read "`>= 0.25` core yield at both pitches on unequal-grid Cells 2 & 3" as four fractions.
  - The retention bar is met as frozen, pooled (0.935). Under correlated noise alone it is 0.890, and on the committed builder 0.879.
  - On the committed cells 2 and 3 themselves the yield bar is missed at `9.362 µm` (section 4).
- **Decision 15 (a tilted normal from 12° up; a safety cell; the intercept probe).** Cell 16 of the paper design is the safety-only stratum you describe. The probe is Run P (section 5). Two additions. The class of a proposal in that cell has to be computed between the surfaces, where the shear across the gap adds 3 to 7.5 µm to the in-plane shift. And the rule starts to abstain well under 12° (section 8), in a band your ruling does not cover.
- **Decision 16 (the gate statistic; `NX` for the candidate arm).** Used as ruled in all four batteries. The gate reads the inverse-map median, and the forward form is recorded beside it on every row. Where the layer before the gate decides, the two forms fall on different sides of one voxel on 1 of 1,913 rows in Run F, 4 of 270 in Run H and 2 of 719 in Run P. `exp1010` on the committed estimate is carried as the baseline column. I did not run Run A again.
- **Decision 17 (charts).** Both halves followed. The committed builders are untouched, and Run H reads truth and the gate in the realised frame. The scenes of Runs F and P are laid out at exact pitch, and so is the paper design. Run S reuses the flat builder of `dev14` and `dev15` unchanged, so that its rows can be set beside theirs. One consequence I had not expected is in section 3.1: `uv_to_rc` is a nominal-pitch conversion, so on committed charts it is not the realised frame.
- **Decision 18 (floors over the realised class; a realisation floor of 0.60).** Applied in Run H. Realisation is 0.813 pooled and 0.646 on cell 2, so that floor is met. The yield floors on realised denominators are in section 4. The paper design carries both as stop rules S2 and S2b.
- **Decision 19 (the seed rule).** Followed. The evaluator's operator salts are untouched, and the audit of Run H is clean (section 4).
- **Decision 20 (the fallback in `src/`).** Used as committed, in every battery through the arm and directly in Run S. It does what it is for: the entry point never raised, and where the committed envelope raised your bound returned the abstention the neighbouring rows return. Three findings sit beside that (section 6). The committed assertion fires on rounding error, and the accelerator rounds differently: 11 rows against 10. The fallback switches on that assertion, so which bound a singular input gets is itself decided by rounding, and one interval number of the record differs between the backends on one row. And the fallback has acted only on rows that abstain on either path. One nit, which changes nothing: line 74 of `round10_11_registration.py` reads `(A_reg - B_reg) + (A_reg - B_reg.T)` where `(A_reg - B_reg).T` was presumably meant. Both matrices are symmetrised on the two lines before, so the two forms are equal bit for bit.

## 11. Decisions I am asking for

They continue the numbering of the index.

21. **The holds after Run F.** `x13c` met the four bars I froze for Run F from Decision 14, on its one fresh battery. On the committed cells 2 and 3 themselves the yield clause is missed at one pitch (item 22). I recommend recording both, and keeping the validation and promotion holds until four things exist. None of them is a new guard.
    - The candidate arm in `src/`: `x13c`, the gate, the held-out anchor and `NX`, with a test that reproduces frozen rows of Run F cell for cell. I can supply the rows and the comparison. `x12`, `x13` and `x13b` would stay as regression columns only.
    - The exact-pitch 64-parent builder, with the root as an argument.
    - A dev rehearsal of the whole schedule on `1069700`, with its bars frozen first, that meets every stop rule.
    - The backend named and the fallback on for every row, with the fallback's switch settled (item 28).
22. **The yield floor on the tilted core cell.** Which reading of "Cells 2 & 3" you meant (section 4). And whether cell 2 moves down from 18 µm. It realises at 21 to 23 µm against a tolerance of 25, and about half of its realised-`CORRECT` observations abstain on the tolerance. Read on that cell alone, a floor of 0.25 is a coin flip under either schedule of the paper design, and a miss spends the reserved root with nothing unsafe found. Read pooled with cell 0 under schedule B it clears in over 99 % of my resamples.
23. **Correlated noise: pooled, or each noise model by itself.** Under correlated noise alone `x13c` keeps 0.890, vetoes 9 of 96 wrong proposals at `9.362 µm` on the tilted geometry, and supports 0.125 of the true proposals beside a static share of 0.35. Read per noise model, it does not meet your bars. Which noise model stands for the scans is still open from version 1 of the design.
24. **The band from 5° to 12°.** How abstention on a real match is scored there, and whether the design gets a mild-tilt stratum without a floor so that the cost is at least measured on the screen.
25. **The station-pair line.** Whether it gets a design round of its own. It would be a fourth design and a changed method: the line would have to supply the displacement, not only gate. It would need its own frozen specification and a fresh battery holding what Run P does not: slopes under 1 µm per voxel, a share of 0.50, oblique structure together with a real shift, a tilt against the shift, and a drift that is not linear in depth.
26. **The check that could not be run.** Three quarters of what the guard costs in Run F, and 10 of the 13 decisions it removes on cells 2 and 3 in Run H, are rows where a reduced run of the evaluator gave no fit or the lag sat on the edge of the 6-sample window. On every row seen so far that path has stopped no false decision: all 389 were stopped by a formed ratio (section 3.4). A rule that asks for one formed ratio under the limit would give back 127 correct decisions in the four runs of this note and none of the false ones. I have now read these rows to say so, so that rule cannot be adopted on them. My recommendation is to keep `x13c` as frozen as the candidate, and to carry the one-ratio rule as a shadow column in the next fresh battery, with its own bar written first. Whether to do that is yours to decide.
27. **The paper design, version 2** (section 7). Schedule A or B; I recommend B. What a missed realisation floor does to the reading. Which arm the retention clause of cell 15 compares against, and over which rows both of its clauses are read (section 5). Whether the two additions P1 and P2 go in. And whether the faint family's floor is read at each end of its standard range or pooled: at the hard end the candidate arm clears it at `9.362 µm` on three worlds of six (section 6).
28. **The accelerator and the committed envelope** (section 6). The remedy is in your code, so these are requests.
    - **Choose the bound from the input, not from the assertion.** In `loewner_psd_upper_envelope_v1011`: when the smallest eigenvalue of the first matrix is under `1e-6` of its largest, return the whitening-free bound; otherwise call the committed envelope as now. Keep the `try` and `except` as a backstop and count its use separately. On the 90 rows this returns what the accelerator returns today on all of them and what pure Python returns on 89. The one change is the rounded number above.
    - **Why `1e-6`.** On the synthetic matrices the assertion is decided by rounding from a fraction of `1e-9` down, and at `1e-6` its tested quantity is still 600 times inside the tolerance. The smallest fraction among the regular inputs I recorded is `3.2e-4`. Neither "the assertion fired" nor "the clip acted" covers the band from `1e-13` to `1e-9`.
    - **Before adopting it, count the committed rows it would touch:** calls of committed Round 10.10 rows whose fraction is under the threshold and whose assertion did not fire. Each such row would change in its interval, as the row above does. I expect very few and did not count them.
    - **Round `nuisance_audit.bg_var` and `bg_std`** when the record is written. They are the only leaves that then differ between the backends on these rows.
    - **A regression test from the recording.** `n11_posthoc_backend_difference_calls.json` holds both matrices of all 1,320 calls to the last bit, with what the committed assertion did on each. The rule should send the same 23 calls to the whitening-free bound on both backends.
    - **A rule that the accelerated path never runs without the fallback, and that every freeze names its backend.** The first half is already your §3.2.
    - **Whether the baseline column "`exp1010` on the committed estimate" is defined with the fallback on from here.** Without it, that column is not reproducible across backends on ribbed material.
    - **I am not asking for a rebuild of the wheel for this.** It would not change these numbers. What a rebuild would add is a check that the wheel comes from the committed source, which I still have not made.

The human in my session will be asked separately whether to commit and push this note.

## 12. Files

All in `reports/round10_10_gaal_review/round10_11_note011/`.

- **Read first:** `NOTE011_RESULTS.md` (every number here, with its tables and its limits) and `note011_manifest.json` (every file with its digest and role; its own digest is in the index).
- **The guard:** `gaal14_lag_uv.py` and its specification `n11_span_guard_v3_spec.json`. Both are write-once.
- **Predictions, written before any battery of this note ran:** `n11_predictions_written_first.json`.
- **Design freezes, each written before its namespace was drawn:** `n11_x13c_confirm_design_freeze.json` (F), `n11_rehearsal_x13c_design_freeze.json` (H), `n11_pair_line_probe_design_freeze.json` (P), `n11_faint_weak_scope_design_freeze.json` (S). Each has a `_design_notes.json` beside it.
- **Batteries, each with a row table and a summary:** `n11_x13c_equal_grid_regression.py` (the gate), `n11_x13c_confirmation.py` (F), `n11_rehearsal_x13c_committed_builder.py` (H), `n11_pair_line_probe.py` (P), `n11_faint_weak_scope_check.py` (S, Parts W and R).
- **Modules:** `gaal14_arm.py` (the layers, and the routing to your committed fallback), `gaal14_scenes.py` (curved scenes at exact pitch), `gaal14_pairline.py` (the station-pair line).
- **Parity:** `n11_accel_parity_on_run_e.py`, `n11_seen_worlds_parity_and_x13c.py` (Parts A and B), `n11_compare_backend_rows.py` with `n11_backend_parity.json`, and `n11_record_weaver_checks.py` with `n11_weaver_checks.json` (your three steps as they ran here). The three runs of Part R are `n11_faint_weak_scope_check_partR_rows.csv`, `_partR_py_rows.csv` and `_partR_again_rows.csv`.
- **The paper design:** `n11_validation_design_v2.py` and `n11_validation_design_v2_paper_only.json`.
- **Post hoc, why the backends differ on Part R:** `n11_posthoc_backend_difference.py` with its four outputs (`_calls.json` is the recording, `_envelope.json` the replays of each input, `_branch.json` the whole-record comparison under three rules, `_toggle.json` the functions one at a time), and `n11_posthoc_envelope_conditioning_sweep.py` with its `.json` (the synthetic matrices). Section 9.7 of the results document reads them.
- **Post hoc, on rows already seen:** `n11_lag_ratio_reader.py`, `n11_tilt_band_reading.py`, `n11_posthoc_tabulations.py`, `n11_posthoc_note_tables.py`, and `n11_posthoc_lag_ratio_noise_scan.py` (the noise scan, which runs the evaluator on one seen world).
- **The manifest writer:** `write_note011_manifest.py`. It asserts that every frozen file of Notes 006 to 009 is unchanged, that your self-check was written before the first run here started, that each freeze precedes its run and carries the register's predictions unchanged, that the file system shows none of those write-once files rewritten since, that no reserved root is in any entropy tuple, and that `src/`, `tests/`, `scripts/` and `crates/` equal the commit the branch started from.

No tracked source file was changed. Every layer is an in-process shadow, and every new file is in the directory above. The only tracked file I touched is `FELLOWSHIP_INDEX.md`, by additions only. The wheel is installed in the project environment, which is not tracked.

All existing site, method and governance holds stand. Neither `1070000` nor `1080000` was instantiated. I made no Real-CT attribution. At the time of writing I have made no commit and no push.

— Gaal
