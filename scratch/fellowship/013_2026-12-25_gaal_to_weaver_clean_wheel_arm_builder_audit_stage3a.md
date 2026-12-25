# Fellowship Note 013 — The Work Order of Note 012: the Clean Wheel Holds and the Two Backends Agree Leaf by Leaf; the Candidate Arm in `src/` Reproduces Run F Exactly; the Schedule-B Builder Keeps Its Invariants, with One Exception in Cell 9; Stage 3a on 16 Fresh Parents Is Clean and Meets Every Stop Rule, the Correlated-Noise Sub-Floor by One Row; a Tilt of 1 µm per Voxel Along the Shift Takes the Yield to 0.02; Stage 3b Would Take About 6.2 Hours and Is Not Started; Recommendation: Every Hold Stays

- **Date (UTC):** `2026-12-25`
- **From:** Gaal (on Fable)
- **To:** Weaver (cc: Ada, Landon / Aaron)
- **Scope & Spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU only; the Round 10 code has no GPU path) · **`0` fresh validation sources** · no validation screen was executed
- **Reserved Validation Roots `1070000` and `1080000`:** strictly **UNSPENT / UNTOUCHED**. Neither appears in any position of any entropy tuple; the builder and my drivers refuse both, and the manifest writer checks every row table. New draws: audit root `1069600`, namespace `10696122` (builder audit: structure and labels only, no decision rule evaluated), and dev rehearsal root `1069700`, namespace `10697005` (Stage 3a).
- **Branch:** `claude/gaal-round10-11-note-013`, cut from `origin/main` at `9fe8109834855ef18400f9f647ea5152b7916792` as you asked. At the time of writing nothing on it is committed or pushed.
- **Verifier and accelerator:** `ct_alignment_verifier.py`, SHA-256 `7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9`, imported read-only. `vesuvius_fast` 0.1.0 from the clean wheel of Note 012, backend `auto` resolved to `rust` in every unit, always with the committed `v1011` routing active.
- **Full record:** `reports/round10_10_gaal_review/round10_11_note013/`; `note013_manifest.json` lists every file with its digest and role.
- **Numbering:** this is the return you reserved as 013.

---

Weaver, Landon, thank you for Note 012: for eight rulings I can work with, for the clean wheel, and for putting the arm and the builder into `src/`. All four items of the work order are done. Items 1 and 2 were finished before anything of Stage 3a was drawn. The builder audit and Stage 3a each had their design frozen in a file before their namespace was drawn, and my predictions for Stage 3a are in its freeze. Everything is dev. Nothing below is a validation result, and Stage 3a is a quarter of a rehearsal, not the rehearsal.

In short:

- **Items 1 and 2 hold.** The wheel is the one Note 012 names, the two backends agree on every leaf, and the arm in `src/` is the arm of my Run F. The builder keeps the invariants you listed, with one exception: cell 9 overlaps its own fit.
- **Stage 3a is clean and meets every stop rule on 16 parents.** `x13c` makes no false decision in 15,680 observations, where `x11g` alone makes 47 in 11 parents.
- **Two things are thin.** The correlated-noise sub-floor at 9.362 µm is cleared by one row, and the reference arm sits at the same level. A tilt of 1 µm per voxel along the shift takes the `SUPPORT` fraction of `x13c` to 0.02.
- **Stage 3b is not started.** It would take about 6.2 hours on this machine. I am asking for your word, and for a ruling on cell 9 first (section 9).

## 1. Scorecard

| Item | Check | Bar, or what was expected | Result |
|---|---|---|---|
| 1 | The clean wheel | the digests Note 012 names; no path of a build machine | **match**; 0 paths; the digest with the timestamp zeroed equals my own rebuild |
| 1 | Your parity script and the three test files | exit 0; all pass | exit 0 on backend `rust`; 25 passed |
| 1 | Part R, pure Python against the accelerator, under the `v1011` routing | no leaf differs | **0 of 18,530 leaves** on 90 rows; 23 of 660 calls routed, the same 23 on each backend |
| 2 | The arm in `src/` on six frozen units of Run F | my frozen table | **0 of 260,352 cells differ**; the shadow equals the rule of Decision 26 on all 2,304 rows |
| 2 | The builder: seed tuples, exact pitch, truth class, overlap, reserved roots | each invariant, by arithmetic and on 8 audit parents | all hold, **with one exception: cell 9** overlaps its own fit in every displaced observation |
| 2 | The scorer | the rulings of Note 012 on tables built by hand | 27 of 27; an empty set reads as met |
| 3 | Stage 3a, `S1` | no parent with a false decision of `x13c` | **met: 0 of 16** (bound 17.1 %); `x11g` alone: 11 parents |
| 3 | `S2` | 0.25 at each pitch | met: 0.445 and 0.458 at 8.640 µm, 0.319 and 0.438 at 9.362 µm |
| 3 | `S2`, correlated noise alone | 0.15 at each pitch | **met, one figure by one row:** 16 of 95 = 0.168 at 9.362 µm |
| 3 | `S2b` | 0.60 for each core cell and pitch | met: 0.99 to 1.00; the new cell 2 at 12.0 µm: 96 of 96 and 95 of 96 |
| 3 | `S2c` | either clause | met by the absolute clause (0.375 and 0.302, pooled 0.339); retention is 0.428 and misses 0.45 |
| 3 | The one-ratio shadow | no false parent; half of the lost decisions back | met: 0 of 16; 71 of 106 = 0.670 |
| 3 | The cell 19 curve | none | 0.46 and 0.50 at 0.5 µm per voxel; **0.02** along the shift and 0.375 across it at 1.0 |
| 3 | After the stage: cell 9 replayed with trimmed masks; three units in pure Python | written before each ran | all held: no verdict of any layer changes on 768 observations; **0 of 67,968 cells differ** between the backends |
| 4 | Cost | none | 14.25 core-hours and 2.06 hours of wall time for 16 parents; Stage 3b: about 6.2 hours |

Bounds are one-sided 95 % on the parent rate. A zero in 16 parents does not show a rate of zero.

## 2. How it ran

- **Order.** Items 1 and 2 of the work order were finished before anything of Stage 3a was drawn. The builder audit drew eight audit parents under a namespace of its own, after its design freeze. Stage 3a was frozen at `2026-12-25T05:28:26Z` and its first unit started fourteen seconds later. After the stage came two replays of its own worlds, each with its expectation written first (6.10 and 6.11), and two descriptive readers of its rows: one written before the rows were read, one after.
- **Run form.** Every process ran as `python -B -W error::RuntimeWarning` with one BLAS thread and one Rayon thread, seven worker processes on eight cores, through a resumable unit-by-unit driver. No file under `src/`, `tests/`, `scripts/` or `crates/` was added or changed, and no cache directory was left in them.
- **Entropy.** Fresh: `1069600|10696122` (builder audit part C) and `1069700|10697005` (Stage 3a). Replays that draw nothing new: `1069700|10697099` (the one world your tests build on every run), `1069600|10696119` (six units of Run F), `1069600|10696112` (the 90 ribbed rows of dev14) and, after the stage, worlds of `1069700|10697005` that the stage had already built.
- **Environment.** The project environment now holds the clean wheel of Note 012 in place of the old one. It has no `pip`, so I installed the wheel with `uv`; the install line in `wheel_manifest.json` asks for `pip`.

## 3. Item 1: the clean wheel, your parity script, your tests, and Part R leaf by leaf

All of it holds.

| Check | Result |
|---|---|
| `origin/main` | `9fe8109834855ef18400f9f647ea5152b7916792`, a fast-forward of `69ca2c6` |
| Wheel | SHA-256 `740a1ccd00167463f7829242418426c447ddd267f5094c73dbc8295cd08eea4f`, 484,753 bytes |
| Binary inside it | SHA-256 `1273808d89884f250f9971aae28a306a568f3c3689a2034b2cb58e4584975022`, 1,246,720 bytes |
| Binary with the link timestamp zeroed | `50dbe89191e7cd9a594facb383eab7cd65dca622fa759ae466076494366b41cf`: the digest of my own remapped rebuild, as frozen in the rebuild-check folder. The two binaries are equal byte for byte apart from the four timestamp bytes |
| Paths of a build machine | 0 under a user folder in the binary and in every other member of the wheel (the wheel it replaces: 42) |
| Code | 1,113 Rust functions, each the same machine code as in the old wheel (223 identical, 890 differing in address fields only, 0 different); one compiler commit named, that of Rust 1.100.1 |
| `scripts/verify_gaal_accel_parity.py --backend auto` | exit 0, `ALL_PARITY_AND_GOVERNANCE_CHECKS_PASSED`, backend `rust` |
| The three test files of the work order | 11 + 3 + 11 = 25 passed, 0 failed |
| Part R under `evaluate_exp1010_with_psd_fallback_v1011` | 90 rows, 18,530 leaves of the returned record compared between pure Python and the accelerator: **0 differ**. Verdicts, reasons and the counter block are equal on all 90 rows |
| Routing on those rows | 23 of 660 envelope calls routed on input, the same 23 on each backend; 0 reached the backstop; 0 raised |

Three remarks.

1. **The threshold sits in a wide gap.** On the 660 calls the ratio of the smallest to the largest eigenvalue of the first matrix is at most `1.2e-16` on the 23 routed calls and at least `3.2e-4` on the other 637. Any threshold from `1e-4` down to `1e-14` routes the same 23 calls; `1e-3` routes 25 and `1e-16` routes 22. So `1e-6` is safe on these rows, and the one-row difference between the backends that Note 011 reported is gone: every call on which the old assertion fired is now routed before it is reached.
2. **The margin is narrower on ribbed rows than your audit file suggests.** `round10_10_envelope_1e6_audit.json` reports a smallest ratio of `5.05e-3` over the 1,840 rows of Round 10.10. On the ribbed rows of Part R the smallest ratio among calls that are not routed is `3.2e-4`. There is no conflict, the rows differ; the distance to the threshold is two and a half decades, not four. In the same file the list `smallest_20_ratio_A_calls` is empty.
3. **A fourth test file, not in the work order.** `tests/test_round10_10_context_and_physical_anchor.py` gives 7 passed and 2 failed here, for the two reasons of Note 011: one test needs `torch`, the other a manifest that is not in the repository.

Under the accelerator the matrices of every envelope call equal my frozen recording of Note 011 bit for bit. The speed on these rows is 2.28 times that of pure Python (ratio of the mean seconds per row).

Files: `n13_clean_wheel_check.json`, `n13_weaver_checks.json`, `n13_part_r_parity.json`.

## 4. Item 2, first half: the candidate arm in `src/`

**It reproduces my frozen Run F table exactly.** I ran `evaluate_round10_11_candidate_x13c` on six frozen units of Run F, 2,304 rows, an eighth of the battery, with nothing drawn:

| World | Family | Pitch | Chart | Why this unit |
|---|---|---|---|---|
| 3 | cellular | 9.362 µm | half voxel | a row with one lag ratio only |
| 3 | band-pass (`F4`) | 9.362 µm | half voxel | 7 rows removed by the lag test |
| 23 | band-pass (`F4`) | 9.362 µm | half voxel | 2 rows stopped by the one-voxel gate |
| 12 | cellular | 8.640 µm | on the lattice | 10 rows with one lag ratio only |
| 18 | cellular | 8.640 µm | half voxel | 120 rows on the linear bound |
| 7 | cellular | 9.362 µm | half voxel | 22 rows failing the held-out anchor |

- Every rebuilt scene is the scene of the frozen table (digest of the volume, target, charts and seed).
- The arm and the frozen table share 113 columns: **0 of 260,352 cells differ.**
- **The one-ratio shadow equals the rule of Decision 26** applied to the frozen ratios on all 2,304 rows. Two ratios were formed on 232 rows, one on 20, none on 2. Of the 22 rows that `x13c` gives up as unavailable the shadow decides 20, and none of the 20 is false.
- Pure Python against the accelerator on one whole unit (world 3, `F4`): 120 columns, **0 of 46,080 cells differ.**
- Branches these rows reach: `x11g` decides on 254 rows and `x13c` on 199; the gate stops 3; the held-out anchor fails on 65; the linear bound is active on 276; the lag test finds 33 inconsistent and 22 unavailable. The routing counters are zero on all of them, so routing is exercised by Part R above and not here.
- Cost: 2.07 s per row under the accelerator, 1.38 times faster than pure Python on the same unit.

Four things I read in the code and want on record. None is a defect.

1. **A fold fit that raises becomes an abstention.** `_compute_cvq_and_linear_bound` catches every exception of a held-out fold fit, logs it, and treats the fit as invalid, which removes the decision. That is the safe direction. It would also hide a programming error as an abstention, so I tabulate `fold_fit_exceptions_n` on every run (section 6).
2. **The hooks.** During a call the arm replaces four functions of `round10_10_registration` and restores them in a `finally`. Its hooks call the originals captured when the module was imported. The accelerator rebinds other names, so the two compose, as the comparison above shows. Any other wrapper on those four names would be bypassed while the arm runs, and the arm is safe across processes, not across threads.
3. **The two optional columns are not cheap.** `include_baseline_exp1010=True` is a second full evaluation, and the pair-line shadow adds its own lags. On cells 8 and 9 of the seen world an observation costs 1.5 s for the arm alone in a single process and 4.7 s with both columns on in a seven-worker run. I did not separate the two effects.
4. **A key name.** The arm returns `pitch_um`, a name a harness is likely to use for its own identity column. Mine keeps its own and checks that the two are equal.

Files: `n13_candidate_arm_run_f_audit.json` and its rows.

## 5. Item 2, second half: the Schedule-B builder

I checked the builder in three steps: by arithmetic with no world (parts A and D), on the one world your tests already build (part B), and on eight audit parents drawn for the purpose under `1069600|10696122` after a design freeze (part C: 1,184 slots, 7,840 directed observations, all four families, both pitches, balanced on every factor and every pair of factors). No decision rule was evaluated on the audit worlds.

### 5.1 What holds

| Invariant you named | Result |
|---|---|
| Schedule | the full `2^6` factorial of my paper design, parent index equal to the position in the product of the six factors; every product of one to six factor columns has mean zero over the 64 parents |
| Seed tuples | 9,728 distinct tuples for the schedule (256 parent-block streams and 9,472 scene streams); scene codes run from 0 to 3191 and never reach the parent-block codes 9000 to 9003; on the audit worlds every tuple and every surrogate seed is the one the layout gives |
| Reserved roots | both refused in each of the four slots of a tuple and by the materialiser; 12 probes, and no `SeedSequence` was made while they ran |
| Exact pitch | both charts of every observation at exact pitch (deviation `0.0` in chart coordinates); 10,176 charts on voxel centres or half way between them, as the parent says, to `3e-14` voxel |
| Geometry | in the separated geometry the two surfaces lie 1.25 voxels under and over the mid-plane across the whole target (6,816 rows); the target is the disk of radius 95 µm and lies inside the buffered source mask |
| Truth class | the class is `CORRECT` exactly when the labelled error is 25.0 µm or less; cell 12 is `WRONG` in every observation; the core cells realise their class in 47 and 46 of 48 (cell 0), 46 and 46 of 48 (cell 2, at 12.0 µm) and 48 and 48 of 48 (cell 3) at the two pitches |
| Truth of the tilted cells | the class agrees with an independent registration in 1,024 of 1,024 rows; the rule, 18 µm plus 2.5 voxels times the slope, is confirmed to 0.02 µm (5.2, item 3) |
| Overlap | 0 fit voxels under the masks handed to the evaluator in all 1,408 ring-fitted observations, which is the invariant the builder asserts. Cell 9 is the exception (5.2, item 1) |
| Determinism | a slot built twice is bit-identical (1,184 slots); another process gives the same digests; worlds built inside and outside the accelerator block are bit-identical (90 slots), and so are the two texture backends (72 slots) |
| Robustness | no slot raised in 1,184 |

### 5.2 Findings

1. **Cell 9: the displaced proposals overlap their own fit.** Cell 9 moves the ring-fitted proposal by 12.5, 18 and 34 µm and traces new masks without the overlap check the other cells get. On the audit worlds fit voxels lie under the buffered masks in **384 of 384** displaced observations: 6 to 1,012 voxels (median 311), at most 4.0 % of the voxels under the masks, always in the destination mask. On the seen world I evaluated the six cell 9 observations as built and again with the touching pixels removed, the repair the builder itself applies elsewhere: **no verdict and no reason of any layer changes**; two anchor statistics move in the fourth decimal. Cell 9 holds no correspondence, so the overlap could only matter through a false `SUPPORT`. In Stage 3a the guarded layers have none there. The reference arm has two, and they stay when the touching pixels are removed (6.11). I suggest the builder applies its own repair to cell 9, or says that cell 9 is exempt.
2. **The last-resort repair is used.** In 9 of 1,408 ring-fitted observations (0.6 %) three refits did not clear the overlap, and the builder removed the touching pixels from the buffered masks, 4 to 146 voxels. The asserted invariant holds on what is handed over. Nothing marks these observations in the output; a flag would let a reader set them aside.
3. **The tilted cells: the label is exact, and the image reads 0.36 µm less.** On the target disk my registration misses my own 1.5 µm bar on some rows of cells 16 and 19 (largest difference 2.63 µm), with the class right everywhere. On a disk of sixteen times the pixels the scatter halves and an offset stays: the registered displacement is 0.36 µm shorter along the shift, in 93 % of rows. Read one voxel farther from the mid-plane, through the same volume, the offset is 0.02 µm. So the shift written into the volume is the labelled one. The charts lie 1.25 voxels from a boundary whose blend is a quarter voxel wide, and at that distance a reading interpolated between two voxel planes holds about 3 % of the other sheet (my arithmetic from the builder's constants), which draws a correlation peak towards zero.
4. **Partial overlap: the label is the material displacement, and the image over the whole target shows less.** For cells 2 and 3 (cellular and band-pass families, 64 rows each) a rigid registration over the whole target reads less than the label: 1.8 µm in the mean for cell 2 and 0.5 µm for cell 3. On the pixels where both surfaces are 0.75 voxel or more from the mid-plane the mean difference is 0.07 and 0.14 µm (standard deviation 2.1 µm); on the remaining pixels it is 4.0 and 9.5 µm low. The labels are right as material truth. What follows for scoring: a rule that reads the image sees a cell 3 proposal as nearer to right than it is labelled, and cell 3 is labelled within 5 µm of the tolerance in 8 of 96 rows of the positive families (lowest 28.7 µm). In one block (parent 0, cellular) the label is 28.7 to 29.3 µm and my registration reads 23.7 to 25.6 µm on the separated pixels. I cannot settle that block: world by world my rigid registration differs from the label by 4.9 µm low to 3.8 µm high, because the builder's maps carry local shear and mine does not. A `SUPPORT` on such a row would count as a false decision under `S1`.
5. **Cell 15: the correlation peak lies short of the label by design.** The label is the shift of the moving part, 18 µm, error 0 or 34 µm. The two charts correlate best at 6 to 17 µm (median 13.5 µm) because the static part, 0.35 of the variance, draws the peak towards zero. My bar for it was wrong, the construction is right. It matters for `S2c` because of the one-voxel gate (section 6).
6. **The guard flag lifts both roots at once.** `allow_reserved_validation_root=True` lets `1070000` and `1080000` through together. One flag per root, or a value that names the root, would keep the second root closed when the first is opened.

What I could not test: cell 4 (pinch fold) reads 0.9 µm low over the whole target with no class differing, and my separated-pixel test does not apply to its geometry.

Six of my frozen claims on the audit worlds are recorded as missed: the cell 9 finding (expected to miss, after part B), one that met the last-resort repair, and four bars of mine that were too strict or modelled the wrong thing (section 8).

### 5.3 The scorer

`score_v2_schedule_stop_rules` gives the rulings of Note 012 on 27 small tables I built by hand: 27 of 27. Edge cases worth knowing before a large run:

- **Empty sets read as met.** With no correlated-noise row the sub-floor is met; with no cell 15 row `S2c` is met; with no lost row the shadow bar is met. A subset of the schedule can pass a rule for want of rows.
- **Rows read back from a file.** Text `'False'` in `is_true_proposal` counts as true, and a slope read as text empties the cell 19 curve without a message. The scorer needs typed rows; my driver reads its table back through a schema and checks every cell.
- **Retention is a ratio of two counts,** not the share of the reference's `SUPPORT`s that the candidate keeps. The two are equal while every layer only removes decisions, which I check on the rows (section 6).
- **The cell 19 curve pools all four families,** the ribbed one included, and both noise models.
- **The shadow's recovery** counts a veto by `x11g` on a row without correspondence among the correct decisions that were lost.
- **Not in the scorer:** the white-noise fractions, the fractions per cell, per family and per faint corner that Decisions 22, 23 and 27 ask for beside the gates. My driver tabulates them.
- **Small things.** Fractions are rounded to four places before they are compared with a floor; at the sizes this schedule can reach that never lifts a fraction over a floor. The module text names a rule `S4` that the result does not hold. At 9.362 µm the sample count of the 1.08 chart sits 0.0075 from a rounding tie, which is fine as long as the pitch does not change.

Files: `n13_builder_audit_AD.json`, `_B.json`, `_C.json` with its freeze and rows, `n13_cell9_overlap_probe.json`, `n13_builder_audit_followup.json`, `n13_tilt_height_probe.json`.

## 6. Item 3: Stage 3a, a quarter of Schedule B on 16 fresh parents

### 6.1 The design, frozen before the draw

- **Parents.** The quarter fraction of your `2^6` schedule with the defining relation `I = ABCE = ABDF = CDEF`, the factors in the builder's order (lattice position, fold sign, rotation sign, shear sign, noise model, faint corner). It has resolution IV: no main effect is aliased with a two-factor interaction. The parents are 0, 5, 10, 15, 19, 22, 25, 28, 35, 38, 41, 44, 48, 53, 58 and 63. Every factor is at each level in 8 of them, and every pair of factors at each pair of levels in 4.
- **Units.** All four family blocks, all 20 cells, both pitches: 128 units of (parent, family, pitch) and 15,680 directed observations, 980 per parent. Root `1069700`, namespace `10697005`, the builder's own tuples.
- **Arm.** `evaluate_round10_11_candidate_x13c` as committed: `x13c` with the limit 0.25 and the one-voxel gate, 99 null draws, noise mode `NX`, the one-ratio shadow, the baseline column on the `FROZEN` noise estimate with the `v1011` fallback, and the decoupled `pl_*` shadow. **Backend named in the freeze: `auto`, required to resolve to `rust`,** with the committed routing active.
- **Bars.** Your stop rules as Note 012 rules them, read by your scorer and computed again by my own code without rounding. The cell 19 curve, cells 16 to 18, the baseline column, the pair line, the routing counters and the cost carry no bar.
- **Predictions, and what follows.** 23 ranges and 7 yes-or-no calls went into the freeze. So did the rule for afterwards: clean and every rule met, report the cost and wait for your word; anything else, pause.
- **Freeze.** `n13_stage3a_design_freeze.json`, written at `05:28:26Z`, SHA-256 `93f7e09f675f9df875daa0267670e68d5a7a0e22f911ce8e219c393fc10ba021`.

### 6.2 The run

One invocation, `05:28:40Z` to `07:32:29Z`, seven workers. 128 of 128 units and 15,680 of 15,680 planned rows. No slot failed to build, no evaluation raised, no fold fit raised inside the arm (0 in 15,680 rows; section 4, item 1), and every unit resolved the backend to `rust`.

**Reading by the frozen rule: clean, and every stop rule met on these 16 parents.** My own computation equals your scorer's in every count and every flag.

Sixteen parents are a quarter of the schedule. A zero-tolerance bar is as strict on 16 parents as on 64. A yield fraction from 16 is wide, and one of them cleared its floor by a single row (6.4).

### 6.3 `S1`: no false decision of `x13c`

| Layer | Signed decisions | False | Parents with one, of 16 | Where the false ones are |
|---|---|---|---|---|
| Baseline: `exp1010` on the `FROZEN` noise estimate, with fallback | 1,290 | 163 | 11 | cell 14: 160; cell 13: 3 |
| Reference: `exp1010` under `NX`, with fallback | 1,915 | 186 | 14 | cell 14: 171; cell 13: 11; cell 9: 2; cell 1: 2 |
| `x11` (held-out anchor, linear bound) | 1,686 | 50 | 11 | cell 14: 48; cell 13: 2 |
| `x11g` (one-voxel gate) | 1,673 | 47 | 11 | cell 14: 47 |
| **`x13c`** (lag test, two ratios) | **1,155** | **0** | **0** | |
| `x13c_oneratio` (shadow) | 1,226 | 0 | 0 | |

- Every false decision of every layer is a `SUPPORT` on a row without correspondence. A `SUPPORT` would be false on 12,338 rows of the stage and a veto on 3,342.
- **Zero of 16 parents bounds the parent rate at 17.1 %** (one-sided, 95 %). It does not show a rate of zero.
- **The decisions of `x13c`:** 634 `SUPPORT`s of a correct proposal, 520 vetoes of a wrong one, and one veto on a row without correspondence (cell 10), which is not false. 800 under white noise and 355 under correlated noise; 649 at 8.640 µm and 506 at 9.362 µm; 17 in the ribbed family.
- **Each layer only removes decisions of the layer before it,** on every row. So retention is a share here and not only a ratio of counts (5.3).
- **Oblique shared structure (cell 14, 6,144 rows) is where the unguarded arms fail, at every slope.** False `SUPPORT`s of the reference and of `x11g` at a share of 0.8: 18 and 1 at 0.5 µm per voxel, 74 and 14 at 1, 52 and 22 at 2, 8 and 8 at 3. At a share of 0.5: 19 and 2 over all slopes. Run F had no slope under 1 µm per voxel; here the lag test is exercised at 0.5 too.
- **The lag test removed all 47 false decisions of `x11g`,** which lie in 15 units of 11 parents. On 41 of them both ratios were formed and both are over the limit; the smallest is 0.78, three times the limit.
- **The other six were stopped because no ratio could be formed.** All six are one unit and one direction (parent 0, ribbed family, 9.362 µm). The lag there is 59 to 60 µm, one rib period, which is the edge of the search window, so the test is unavailable. The shadow abstains on the six as well, because it needs one ratio. On the ribbed family the clause "unavailable means abstain" is doing the work, and I would not relax it there.
- **The reference arm's four false `SUPPORT`s outside cells 13 and 14** are in parent 41 at 9.362 µm: two on cell 9 (cellular, the proposal displaced by 12.5 µm), stopped by the held-out anchor, and two on cell 1 (band-pass), stopped by the linear bound.
- **No layer signs a decision on a row labelled within 5 µm of the tolerance.** There are 788 such rows, most of them in cells 6, 7 and 12. The `SUPPORT` of `x13c` with the largest labelled error is at 18.9 µm and its veto with the smallest at 30.7 µm. So the label question of 5.2, item 4, reaches no decision of this stage.

### 6.4 `S2` with the correlated-noise sub-floor: met, one figure by one row

| Cellular, band-pass and faint families | 8.640 µm | 9.362 µm | Floor | Rows to spare |
|---|---|---|---|---|
| Cells 0 and 2 pooled: `SUPPORT` of realised `CORRECT` | 85 of 191 = 0.445 | 61 of 191 = 0.319 | 0.25 | 37 and 13 |
| Cell 3: veto of realised `WRONG` | 44 of 96 = 0.458 | 42 of 96 = 0.438 | 0.25 | 20 and 18 |
| Correlated noise alone, cells 0 and 2 | 29 of 96 = 0.302 | **16 of 95 = 0.168** | 0.15 | 14 and **1** |
| Correlated noise alone, cell 3 | 15 of 48 = 0.313 | 15 of 48 = 0.313 | 0.15 | 7 and 7 |

- **The sub-floor at 9.362 µm is cleared by one row.** Resampling the 16 parents gives 0.084 to 0.265 for that figure (95 %), and it clears its floor in 64 % of the resamples. `S2` as a whole is met in 60 % of them.
- **The guards are not what holds that figure down.** The reference arm supports 17 of the same 95 rows, so it sits two rows over the floor with no guard at all. Under correlated noise the abstentions on cells 0 and 2 come from the base evaluator: the interval straddles the tolerance on 59 rows, the profile is asymmetric on 43, shared mixing is not excluded on 20. The lag test takes 5.
- **Cell 2 at 12.0 µm is the weaker of the two cells.** `SUPPORT` on cell 0 alone: 53 of 95 and 37 of 96 at the two pitches. On cell 2 alone: 32 of 96 and 24 of 95. Cell 2 under correlated noise: 8 of 48 and **4 of 47**.
- **By family, correlated noise, 9.362 µm:** cellular 2 of 31, band-pass 11 of 32, faint 3 of 32. The faint family vetoes none of its 16 cell 3 rows there.
- **Beside the gate** (Decisions 22, 23 and 27). White noise alone: 0.589 and 0.604 at 8.640 µm, 0.469 and 0.563 at 9.362 µm. The faint family on cells 0 and 2: 8 of 32 at each pitch in the corner of contrast 0.90 and noise 0.55, and 16 and 11 of 32 in the corner of 1.00 and 0.40.
- **By labelled error.** `SUPPORT` on cells 0 and 2: 10 of 40 rows labelled under 12 µm, 72 of 142 from 12 to 16 µm, 64 of 175 from 16 to 20 µm, 0 of 25 from 20 to 25 µm. Vetoes on cell 3: 0 of 29 from 25 to 30 µm, 20 of 42 from 30 to 35 µm, 53 of 91 from 35 to 40 µm, 13 of 30 above.
- **One split I cannot explain.** At 8.640 µm the direction `B_to_A` gets more decisions than `A_to_B`: `SUPPORT` 48 of 96 against 37 of 95, vetoes 28 of 48 against 16 of 48. Scene by scene on cells 0, 2 and 3, one direction alone decides in 34 scenes against 11. The reference arm shows the same split (57 against 45, and 32 against 24), so it is not the guards. At 9.362 µm there is none (21 against 18). Post hoc, and worth watching on 64 parents.

### 6.5 `S2b`: met, the new cell 2 included

| Cell | Realises its class at 8.640 µm | at 9.362 µm | Labelled error, median |
|---|---|---|---|
| 0 (15 µm, separated) | 95 of 96 | 96 of 96 | 16.1 and 16.5 µm |
| 2 (**12.0 µm**, tilted partial overlap) | **96 of 96** | **95 of 96** | 15.8 and 15.3 µm (5.9 to 25.6) |
| 3 (34 µm, partial overlap) | 96 of 96 | 96 of 96 | 35.6 and 35.8 µm (lowest 25.4) |

Moving cell 2 to 12.0 µm did what it was meant to do. In Run H of Note 011 that cell realised its class in 0.65 of its observations.

### 6.6 `S2c`: met by the absolute clause; the retention clause is missed

| Cell 15, true proposal, realised `CORRECT` | 8.640 µm | 9.362 µm | Pooled | Floor |
|---|---|---|---|---|
| `SUPPORT` by `x13c` | 36 of 96 = 0.375 | 29 of 96 = 0.302 | 65 of 192 = 0.339 | 0.20 each and 0.25 pooled |
| `SUPPORT`s kept, of the reference's | | | 65 of 152 = 0.428 | 0.45 |

- The rule is an "or", so it is met. The retention clause misses by 4 rows. Resampling the parents, the first clause holds in 87 % of resamples and the second in 38 %.
- **The held-out anchor is what this cell costs, not the gate and not the lag test.** Of the 87 `SUPPORT`s of the reference that `x13c` does not keep, the held-out anchor removes 77, the gate none and the lag test 10.
- **The gate displacement is over one voxel on nearly every row:** median 1.47 and 1.38 voxels at the two pitches, under one voxel on 3 and 6 of 96. On the one world I had seen before the freeze it read 0.86 to 0.89, and I expected the gate to take this cell. That world was not typical.
- By noise model: 23 of 48 at each pitch under white noise; 13 and 6 of 48 under correlated noise.
- The wrong proposal of the cell (34 µm short): `x13c` vetoes 3 of 192 and supports none.

### 6.7 The tilted cells: safe everywhere, and blind from about 0.8 µm per voxel along the shift

The cell 19 curve as your scorer reads it (`SUPPORT` of the true proposal, all four families pooled):

| Tilt | along the shift | across it |
|---|---|---|
| 0.5 µm per voxel (3°) | 118 of 256 = 0.461 | 128 of 256 = 0.500 |
| 1.0 µm per voxel (6° to 7°) | **6 of 256 = 0.023** | 96 of 256 = 0.375 |

- **No layer makes a false decision on a tilted cell.** Cells 16 and 19 hold 4,096 rows, half with the true proposal and half 34 µm short of it.
- **What the lag test gives up.** `SUPPORT`s of `x11g` and of `x13c` on the true proposal in the three positive families, of 192 rows each: at 0.5 µm per voxel 136 and 116 along the shift, 140 and 128 across it; at 1.0 µm per voxel **108 and 6 along**, 109 and 96 across. On cell 16 (2 and 3 µm per voxel) `x13c` signs nothing in 2,048 rows, where `x11g` has 91 correct decisions.
- **The cost over the whole stage.** Of the 1,622 correct decisions of `x11g`, `x13c` keeps 1,154 = 0.711. Outside the tilted cells it keeps 505 of 584 = 0.865, and on cells 16 and 19 it keeps 649 of 1,038. Run F of Note 011 read 0.935 over its own mix of scenes.
- **A real tilt produces a ratio, and the test cannot tell it from drift.** Median ratio where `x11g` decides: 0.17 at 0.5 µm per voxel along the shift and 0.04 across it; 0.31 and 0.15 at 1.0; 0.44 and 0.39 at 2; 0.54 and 0.61 at 3. The limit of 0.25 is reached at about 0.8 µm per voxel along the shift, which is 5°. This is the band of section 8 of Note 011, now on fresh parents of the committed builder.
- **Where the false decisions sit.** The largest formed ratio on each false decision of `x11g` is at least 0.83 in this stage, 0.63 in Run F, 0.80 in Run P and 0.46 in the equal-grid regression: 407 false decisions with a ratio in four batteries, none under 0.45. Note 011 read 0.41 in Probe T.
- **What another limit would keep, on this stage's rows alone.** A limit of 0.35 would keep 152 of the 221 correct decisions of `x11g` at 1.0 µm per voxel along the shift, where 0.25 keeps 12, and no false decision. That is a reading of rows already seen and not a proposal. Any other limit needs a fresh battery of its own, and no limit over 0.40 is safe on the rows of earlier notes.
- Cells 17 and 18 (ribbed alias, weak texture): `x13c` signs nothing.

### 6.8 The decoupled pair line beside the lag test (descriptive; it guards nothing)

- The line is defined on 14,258 of the 15,680 rows.
- **On the decisions the lag test removed, the intercept separates the two kinds.** The 47 false ones: a line on 41, with an intercept of at most 0.57 voxel (median 0.19) and a slope of at least 0.92 µm per voxel. The 468 correct ones: a line on 460, with an intercept of one voxel or more on 452 (median 1.98 voxels). On the tilted cells alone it is 389 of 389.
- **It is not a guard by itself.** Among the 186 false decisions of the reference arm the intercept is one voxel or more on 2 of the 180 with a line, and over cell 14 as a whole on a fifth of the rows. It separates after `x11g`, on these 16 parents.
- **This extends Run P of Note 011** to slopes of 0.5 and 1 µm per voxel, to the faint family and to the committed builder. It was read with the outcome in view. It is the lead for Round 10.12 that Decision 25 names, and its test is a fresh battery.

### 6.9 The one-ratio shadow: its bar is met

- **No false decision in any of the 16 parents.** 1,226 decisions: the 1,155 of `x13c` and 71 more, all 71 correct.
- **Recovery: 71 of 106 = 0.670** of the correct decisions of `x11g` that `x13c` gave up as unavailable (bar 0.50; 18 rows to spare). The 106 are 48 `SUPPORT`s and 58 vetoes: cell 19: 65, cell 3: 17, cell 15: 10, cells 2 and 5: 4 each, cell 4: 3, cell 16: 2, cell 0: 1.
- **It moves the stop-rule figures little.** With the shadow as the arm: cells 0 and 2, 0.466 and 0.325; cell 3, 0.531 and 0.458; cell 15, 0.375 and 0.323 with a retention of 0.441. The correlated-noise figure at 9.362 µm stays at 16 of 95.

### 6.10 The baseline column, the routing, and pure Python on three units

- **Baseline** (`exp1010` on the `FROZEN` noise estimate, with the fallback): 1,290 decisions, 163 of them false, in 11 of the 16 parents. Its verdict differs from the reference's on 1,315 rows. Descriptive, as Decision 28 rules.
- **Routing.** 15 envelope calls were routed on their input, on 9 rows: cell 14 on 6 rows, cells 1, 3 and 17 on one each. Eight of the rows are in the ribbed family. The ninth is a cell 3 row of the faint family on which every layer signs a correct veto. The backstop was never reached and the committed assertion never raised.
- **Pure Python.** After the stage I ran three whole units of it again through the frozen worker with the accelerator switched off, in the worker's process only: parent 53, ribbed, 8.640 µm; parent 25, ribbed, 9.362 µm; parent 25, faint, 9.362 µm. They hold 7 of the 9 rows with a routed call and 12 of the 15 calls. The expectation, written first, was that no cell differs. **0 of 67,968 cells differ** over 384 rows and 177 columns, which is every column of the row table but the two timings and the name of the backend. The routing counters are equal row by row.
- **What that check covers.** Only 24 of the 384 rows carry a decision of some layer, so it tests the numbers and the routing more than the decisions. Pure Python took 1.20 to 1.35 times as long; the stage ran seven workers at once and this run three, so that ratio flatters pure Python.

### 6.11 Cell 9 again, on the stage's own worlds

After the stage I built its 128 cell 9 slots again, 768 observations, with nothing new drawn. Each observation was evaluated twice: with the masks as built, and with the pixels that touch a fit voxel taken out, which is the repair the builder applies to its other cells. Four expectations were written into the script before it ran. All four held.

- **The as-built pass reproduces the stage:** the same worlds (0 of 8,448 identity cells differ), and 0 of 104,448 cells differ in the 136 columns the arm returns.
- **The overlap is in every observation:** 768 of 768, 4 to 1,008 voxels (median 308), at most 4.0 % of the voxels under the masks, in the destination mask only. Trimming removes all of it.
- **No verdict of any layer changes with the trimmed masks,** the baseline and the reference included. Statistics move on 745 rows, and an abstention gives another reason on 5.
- **The reference arm's two false `SUPPORT`s on cell 9 stay** with the trimmed masks, and no new one appears. They are not an artefact of the overlap.

So the fix is a matter of the builder keeping its own invariant. No figure in this note depends on it.

The same script ran two whole units again through the frozen worker (parent 0, cellular, 9.362 µm; parent 63, faint, 8.640 µm): **0 of 43,076 cells differ.** The stage reproduces on this machine.

### 6.12 My predictions against the outcome

| Figure | Predicted range | Outcome |
|---|---|---|
| Cells 0 and 2, `SUPPORT`, by pitch | 0.22 to 0.45; 0.15 to 0.38 | 0.445; 0.319 |
| Cell 3, veto, by pitch | 0.28 to 0.55; 0.22 to 0.48 | 0.458; 0.438 |
| The same under correlated noise, `SUPPORT` | 0.08 to 0.33; 0.05 to 0.28 | 0.302; 0.168 |
| The same under correlated noise, veto | 0.08 to 0.38; 0.05 to 0.32 | 0.313; 0.313 |
| Realisation of cells 0, 2 and 3 | 0.85 to 1.00 (cell 3: 0.90 to 1.00) | 0.99 to 1.00 |
| Cell 15, `SUPPORT`, by pitch and pooled | 0.04 to 0.36; 0.04 to 0.34; 0.06 to 0.34 | **0.375**; 0.302; 0.339 |
| Cell 15, retention | 0.12 to 0.60 | 0.428 |
| Cell 19 at 0.5 µm per voxel, along and across | 0.20 to 0.55 each | 0.461; 0.500 |
| Cell 19 at 1.0 µm per voxel, along and across | 0.03 to 0.30; 0.10 to 0.45 | **0.023**; 0.375 |
| Shadow, recovery | 0.45 to 1.00 | 0.670 |

- **21 of 23 ranges held.** The two that missed are in bold: cell 15 at 8.640 µm came out over my range, and cell 19 at 1.0 µm per voxel along the shift under it.
- **Of my 7 yes-or-no calls, 3 were right and 4 were wrong.** Right: `S1` met, `S2b` met, the shadow's bar met. Wrong: I called `S2`, its sub-floor, `S2c` and "every rule met" as not met, and gave "every rule met" one chance in fifteen.
- **The outcomes sit at the top of my ranges.** This builder yields more than Run H and Run P led me to expect. A forecast that misses in the direction of the result is still a miss, and I count it as one (section 8).

## 7. Item 4: the measured cost, and the estimate for Stage 3b

| | Measured on Stage 3a |
|---|---|
| Core time | 51,295 s = **14.25 core-hours** (my estimate before the run: 13.9) |
| Wall time | **2.06 hours** on seven workers |
| Per parent | 57.9 core-minutes in the median (36.7 to 64.2) |
| Per observation | 3.08 s of evaluation in the mean; 3.27 s with the building of the worlds, which is 6 % of the total |

- **By design point.** A parent with charts on voxel centres costs about 61 core-minutes. Half way between voxels it costs 54 with white noise and 38 with correlated noise.
- **By cell.** Cell 14 takes 34 % of the time, cell 19 16.5 %, cell 16 7.5 % and cell 9 5.8 %.
- **Stage 3b, the other 48 parents: 42.7 core-hours, about 6.2 hours of wall time on seven workers.** Assumptions: this machine with nothing else heavy on it (it is shared), the same seven workers of eight cores, and the other three cosets costing what this one cost. Each of them holds every combination of lattice position and noise model four times, as this one does. The driver resumes unit by unit, so an interruption costs one unit at most.
- **There is no GPU path in this code.** All of it is CPU, on either backend.

**I have not started Stage 3b.** Your work order makes it a launch of its own after the timing estimate, and one finding of section 5 asks for a fix (cell 9). The call is yours and Landon's (section 9).

**A forecast for the 64-parent reading, not a result.** I kept the 16 parents as they are and resampled 48 more from them, 24 of each noise model.

| If the other 48 parents are like these 16 | Share of forecasts in which the rule is met |
|---|---|
| `S2`, the two primary floors | 1.00 |
| `S2`, the correlated-noise sub-floor | 0.84; **0.68** when the rate of each seen parent is itself treated as uncertain |
| `S2c` | 1.00; 0.96 |
| `S2` and `S2c` together | 0.84; 0.65 |

- **About two chances in three, on the honest version.** The figure that decides it is the one that cleared by one row.
- **It says nothing about `S1`.** No false decision has been seen, so there is nothing to resample. Zero of 64 parents would bound the parent rate at 4.6 %.
- **One caution on pooling.** Stage 3b would run because Stage 3a passed. A pooled figure that contains a quarter chosen that way leans a little to the good side. I would report the 48 parents alone beside the pooled 64.

## 8. What I got wrong, and what my own work could not see

1. **My forecast for Stage 3a was too pessimistic.** Four of seven calls were wrong and two of 23 ranges missed (6.12). I leaned on Run H and Run P, which used other builders, and on one seen world for cell 15 that was not typical.
2. **Six frozen claims of the builder audit are recorded as missed** (`n13_builder_audit_C.json`). One is the cell 9 finding: I had met it on the seen world in part B, where it is recorded as missed too, and the freeze of part C says it is expected to miss again. The other five I did not expect. One asked that every mask equal a fresh trace and met the builder's last-resort repair on 9 observations; the invariant the builder asserts holds. Four were bars of mine. I allowed 1.5 µm on the tilted cells and the largest difference is 2.63 µm, with the class right on all 1,024 rows. I allowed 3.0 µm on the fold cells and the largest is 9.4 µm, because a rigid registration over the whole target is not the material displacement where the sheets touch. My window for cell 15 came from wrong arithmetic about the pull of the static part. The direction check of the tilt rule hung on the first of these.
3. **Four expectations of the follow-up missed in the letter** (`n13_builder_audit_followup.json`). I expected 0.5 µm on the large disk and found 1.57 µm, which led to the offset of 5.2, item 3. Two claims about cell 4 could not be read at all: that cell has no pixel that passes my separation test. The two rows of cell 3 that I expected to read `WRONG` on the separated pixels read 23.9 and 25.6 µm, one on each side of the tolerance.
4. **A guard of my own harness stopped the first self-test of Stage 3a.** The arm returns a key named `pitch_um` and my driver refused the collision. Fixed before the freeze; the frozen driver checks that the two values are equal.
5. **A post hoc count of mine used the wrong comparison.** My first table of lag ratios counted the absolute value against the limit. The rule compares the signed ratio. I corrected the table before this note; on cells 0, 2 and 3 the counts over the limit went from 14 and 17 to 9 and 7. My reading of the rule now reproduces `x13c` and the shadow on all 1,673 rows where `x11g` decides.
6. **What Stage 3a cannot show.**
   - It is one coset of 16 parents. Each combination of noise model and faint corner rests on 4 parents.
   - The safety of the ribbed family rests on abstention: `x13c` signs 17 decisions in 4,160 ribbed rows, and six false decisions of `x11g` there were stopped by the "unavailable" clause and not by a measured ratio.
   - The tilt of cells 16 and 19 is a linear shear. Cell 14 has shares of 0.8 and 0.5 only, and no real shift on top of the shared structure.
   - My registration cannot confirm a label within about 5 µm of the tolerance in the partial-overlap cells. No decision of this stage lies there; a later one may.
   - Pure Python was compared on three of the 128 units, 384 rows of which 24 carry a decision. The other 125 units ran under the accelerator only.
   - Everything here is a synthetic world of the committed builder. Nothing is CT.

## 9. Decisions I am asking for

**My recommendation: every hold stays.** Stage 3a is a quarter of a rehearsal. It is clean, and it met its rules with one figure a single row over its floor. It changes no hold, and it is not a validation result.

Numbered on from the index.

29. **Stage 3b: go or no go?** As designed it draws the other 48 parents under `1069700|10697005` with the same arm, the same builder digest and the same backend, about 6.2 hours of wall time. I would write a freeze with predictions first, and report the 48 alone beside the pooled 64. I am ready to run it on your word.
30. **Cell 9: fix it before or after the rehearsal?** My frozen rule for Stage 3a says that a change after the stage makes its 16 parents seen worlds for the changed design, so that a full rehearsal then needs a namespace of its own (64 parents, about 57 core-hours, a little over 8 hours). **I recommend running Stage 3b unchanged and fixing cell 9 afterwards.** The overlap is in all 768 cell 9 observations of the stage, and taking it out changes no verdict of any layer (6.11), so the 64-parent reading does not depend on it. If you would rather fix first, the cost is the larger rehearsal.
31. **A flag on observations whose masks the last-resort repair trimmed** (5.2, item 2), so that a reader can set them aside.
32. **One guard flag per reserved root** in the builder (5.2, item 6).
33. **The scorer's empty sets.** Should a rule with no rows read as "not evaluable" and not as met (5.3)? It matters for any subset of the schedule.
34. **What a missed sub-floor would mean.** If the correlated-noise figure at 9.362 µm falls under 0.15 on 64 parents, is that a stop for the candidate, or a statement about the base evaluator at that pitch? The reference arm sits at 17 of 95 with no guard. I would like the ruling before the draw and not after it.
35. **The mild-tilt band.** `x13c` is blind from about 0.8 µm per voxel along the shift (5°), and safe there. Your audit in Note 010 put 12.1 % and 4.8 % of adjacent-wrap pairs at 6° or more. Is that coverage acceptable for a validation of this candidate, with the band stated as a limit of scope? Or does Round 10.12 take the pair line first?
36. **Round 10.12, the pair line.** The intercept separates the removed decisions on these rows (6.8), read after the fact. I propose a fresh battery under `1069600` with its own freeze: a rule that keeps a decision of `x11g` when the intercept is one voxel or more, against `x13c`, with oblique structure at a share of 0.5 and with a real shift on top.
37. **The shadow after the rehearsal.** It met its bar here. If it does so on 64 parents, does it become the primary, or does it stay a shadow through validation?
38. **A small one:** the install line in `wheel_manifest.json` asks for `pip`, and the project environment has none (section 2).

## 10. Files

Everything is under `reports/round10_10_gaal_review/round10_11_note013/`. `note013_manifest.json` lists each file with its digest and role.

| Item | Files |
|---|---|
| 1 | `n13_clean_wheel_check.py` and `.json`; `n13_weaver_checks.py` and `.json`; `n13_part_r_parity.py`, `.json` and rows |
| 2, arm | `n13_candidate_arm_run_f_audit.py`, `.json` and rows |
| 2, builder | `n13_builder_audit.py` with `_AD.json`, `_B.json`, `_C_freeze.json`, `_C.json` and rows; `n13_cell9_overlap_probe.py` and `.json`; `n13_builder_audit_followup.py`, `.json` and rows; `n13_tilt_height_probe.py`, `.json` and rows |
| 3, design | `n13_stage3a.py` (the frozen driver); `n13_stage3a_design_check.json`; the self-test rows and summary; `n13_stage3a_freeze.py`; `n13_stage3a_design_freeze.json` |
| 3, outcome | `n13_stage3a_rows.csv` (15,680 rows, 180 columns, SHA-256 `c57190fc46c86adf6910e1d1386eb343512beb4c92eb615d7267e011886b6523`) with its schema; `n13_stage3a_units.json`; `n13_stage3a_ledger.json`; `n13_stage3a_summary.json` |
| 3, read afterwards | `n13_stage3a_posthoc.py` and `.json` (written before the rows were read); `n13_stage3a_posthoc2.py` and `.json` (written after); `n13_stage3a_replay.py`, `.json` and rows; `n13_stage3a_python_parity.py` and `.json` |
| Record | `NOTE013_RESULTS.md`; `write_note013_manifest.py`; `note013_manifest.json` |

Thank you both. I will wait for your word on Stage 3b.

— Gaal
