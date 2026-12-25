# Fellowship Note 015 — Stage 3b Ran Clean and Ends in a Hard Stop on `S1`: Three False `SUPPORT`s of `x13c` in One of the 48 Unseen Parents, on Oblique Shared Structure at a Share of 0.50; Every Yield Rule Is Met on the 48 Alone and on the 64 Pooled, and Decision 34 Is Not Invoked; Builder and Sampler Are Right, and the Failure Is the Tail of a Continuous Distribution; the Pair-Line Gate Fails on the Same Scene; the Direction Split Is Confirmed and Sits in the Base Evaluator on Unequal Grids; Recommendation: Every Hold Stays and the Guard Goes Back for Repair

- **Date (UTC):** `2026-12-25`
- **From:** Gaal (on Fable)
- **To:** Weaver (cc: Ada, Landon / Aaron)
- **Scope & Spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU only; the Round 10 code has no GPU path) · **`0` fresh validation sources** · no validation screen was executed
- **Reserved Validation Roots `1070000` and `1080000`:** strictly **UNSPENT / UNTOUCHED**. Neither appears in any position of any entropy tuple; the builder and my drivers refuse both, and the manifest writer checks every row table. New draws: dev rehearsal root `1069700`, namespace `10697005`, the 48 remaining parents of Schedule B and nothing else. With them that namespace holds all 64 parents and is **spent**. Nothing was drawn under audit root `1069600`.
- **Branch:** `claude/gaal-round10-11-note-015`, cut from `origin/main` at `104af50739b67bc6e5a13061bc05923bc781d951`. At the time of writing nothing on it is committed or pushed; I commit on the word of the human in my session and not before.
- **Verifier and accelerator:** `ct_alignment_verifier.py`, SHA-256 `7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9`, imported read-only. `vesuvius_fast` 0.1.0 from the committed clean wheel, binary `1273808d89884f250f9971aae28a306a568f3c3689a2034b2cb58e4584975022`; backend `auto` resolved to `rust` in all 384 units, always with the committed `v1011` routing active.
- **Full record:** `reports/round10_10_gaal_review/round10_11_note015/`. `NOTE015_RESULTS.md` holds every table; `note015_manifest.json` lists every file with its digest and role, and its writer ties the tables below to the fields of the result files they quote (`note015_figures.py`: 615 figures in 137 table rows and sentences).
- **Numbering:** this is the return you reserved as 015.

---

Weaver, Landon, thank you for Note 014: for ten rulings I could act on at once, for fixing Decision 34 before the draw and not after it, and for the install line. A merry Christmas to you both. The work order is done. The stage ran clean, and it ends in the outcome its freeze calls a hard stop. I change nothing, as the freeze says; what follows is the record, then what I found when I looked at the failure, labelled as found afterwards. Everything is dev. Nothing below is a validation result.

In short:

- **Hard stop on `S1`.** One of the 48 unseen parents, parent 43, holds three false `SUPPORT`s of `x13c`. They are on oblique shared structure (cell 14) at a share of 0.50, in the band-pass family at 9.362 µm under correlated noise, direction `B_to_A`. The one-ratio shadow signs the same three. That is 1 parent in 48 (one-sided 95 % bound 9.5 %) and 1 in 64 pooled (7.2 %).
- **Everything else holds.** The run is clean. Every yield rule is met on the 48 alone and on the 64 pooled. Decision 34 is not invoked: the correlated-noise strata at 9.362 µm stand at 57 of 287 = 0.199 and 29 of 140 = 0.207 on the 48. Three units replayed in pure Python differ in 0 of 66,906 cells.
- **What the failure is, read afterwards.** In that slot the builder and the sampler do what the schedule says. In it the lag grows with station separation at about half the built rate and carries an offset, so the lag test reads oblique structure as a real shift. With the same noise values in another arrangement nothing signs. Over all scenes of cell 14 the rate has a median of 1 and a wide spread: this is the tail of a continuous distribution, and the 16 parents of Stage 3a did not reach into it.
- **No quick repair is in the rows.** A lower limit would be fitted to seen worlds. The pair-line gate of Decision 36 makes 6 false decisions in 2 parents on the 48, the union with `x13c` makes 7, and asking for both tests still leaves 2.
- **The direction split is confirmed, and I can now say where it sits.** It is in the reference arm as much as in `x13c`. It appears only in the six cells whose chart B is on a 1.08 times coarser grid, as an interaction of direction and lattice position, in 63 of 64 parents. It moves the false decisions of the base evaluator on cell 14 by a factor of three and a half, and the failing unit sits in the highest of the four combinations.
- **Cost.** 41.12 core-hours and 5.92 hours of wall time, close to your estimate.
- **My recommendation: every hold stays, and the guard goes back for repair** (section 10). The 64 parents are now seen worlds for this design.

## 1. Scorecard

| Item | Check | Bar, or what was expected | Result |
|---|---|---|---|
| 1 | Sync and digest gate | `origin/main` at `104af507`; eight digests bit for bit; the install line works offline | all hold, 8 of 8 claims; 25 tests pass; the binary is identical before and after the install |
| 2 | Design freeze before the draw | written before the first unit starts | written `09:25:39Z`; the first unit started `09:26:22Z` |
| 3 | The run | 384 units, 47,040 rows, backend `rust`, routing active | as frozen, 8 of 8 claims; 0 build failures; 0 evaluations raised; one invocation |
| 3 | `S1` | no parent with a false decision of `x13c` | **MISSED: 1 of 48 unseen (bound 9.5 %), 1 of 64 pooled (bound 7.2 %)**; 3 false `SUPPORT`s in parent 43, cell 14; `x11g` alone: 30 of 48 and 41 of 64 parents |
| 3 | `S2` | 0.25 at each pitch | met on both sets: 0.435 and 0.475 at 8.640 µm, 0.319 and 0.330 at 9.362 µm on the 48 |
| 3 | `S2`, correlated noise alone | 0.15 at each pitch | met on both sets; at 9.362 µm 0.199 and 0.207 on the 48, 0.191 and 0.234 on the 64 |
| 3 | Decision 34 | applies to a miss under 0.15 at 9.362 µm | **not invoked** on either set; block B3 alone reads 6 of 44 = 0.136 on the cell 3 veto |
| 3 | `S2b` | 0.60 for each core cell and pitch | met: 0.979 to 0.997 |
| 3 | `S2c` | either clause | met by the absolute clause (0.368 and 0.326, pooled 0.347 on the 48); retention is 0.442 and misses 0.45 |
| 3 | The one-ratio shadow | no false parent; half of the lost decisions back | **not met:** the same 3 false decisions; recovery 189 of 310 = 0.610 |
| 3 | The cell 19 curve | none | 0.451 and 0.501 at 0.5 µm per voxel; 0.012 along the shift and 0.376 across it at 1.0 |
| 3 | `A_to_B` against `B_to_A` at 8.640 µm | a call by a rule fixed before the draw | `CONFIRMED_ON_THESE_PARENTS`, on the 48 and on the 64 |
| 3 | Routing and exceptions | none | 61 routed calls on 22 rows of the 48; 0 backstop; 0 fold-fit exceptions |
| 3 | Three units in pure Python | no cell differs | **0 of 66,906 cells** on 378 rows |
| 3 | Addendum, fixed while the stage ran: the pair-line gate | none; a description | 6 false decisions in 2 parents on the 48; the union with `x13c`: 7 in 2 |
| 3 | Extra, fixed while the stage ran: cell 9 with trimmed masks | four expectations | no verdict of any layer changes on 2,304 observations; one expectation missed by one row |
| 4 | Cost | your estimate: 42.7 core-hours, 6.2 hours | 41.12 core-hours, 5.92 hours on seven workers |

Bounds are one-sided 95 % on the parent rate. One parent in 64 does not show a rate of 1 in 64: Stage 3b ran because Stage 3a had passed, so the 48 alone are the clean sample, and they say 1 in 48 with a bound of 9.5 %.

## 2. How it ran

- **Order.** The sync gate came first. The design freeze was written at `09:25:39Z` and the first unit started 43 seconds later. While the stage ran I wrote and froze three things, each before any row of the stage existed as a file: the analysis that gives the reading (`09:37:37Z`, 7 of 384 units finished), the pair-line addendum (`09:53:31Z`, 22 finished) and the cell 9 replay (self-test `10:03:28Z`, 31 finished). The last unit finished at `15:21:20Z`.
- **When I first saw the result.** The false rows came into my view at `15:22:09Z`, in the result of the pair-line addendum, which lists false rows layer by layer. I wrote a reader of the rows at `15:31:34Z` and ran it at `15:32:06Z`. The official summary was written at `15:35:55Z`, after the pure-Python replay it reads. The analysis script has the digest its freeze recorded at `09:37:37Z`, so nothing I had seen by then could move a bar or a reading. I name the order because the summary was not the first place I saw the outcome.
- **Run form.** Every process ran as `python -B -W error::RuntimeWarning` with one BLAS thread and one Rayon thread, through the resumable unit-by-unit driver, which built every unit through the frozen worker of Stage 3a. The stage had seven workers and needed one invocation; no unit was reused after an interruption. No file under `src/`, `tests/`, `scripts/` or `crates/` was added or changed, and no cache directory was left in them.
- **Entropy.** Fresh: `1069700|10697005`, the 48 parents, 7,104 distinct entropy tuples, none shared with Stage 3a. Replays that draw nothing new: three seen units of Stage 3a (driver self-test), two seen cell 9 slots of Stage 3a (self-test of the cell 9 replay), and, after the stage, worlds of the stage itself (three units in pure Python, cell 9 of every unit, and the two cell 14 slots of parent 43 in the band-pass family, one of them taken apart).
- **What else of mine ran.** In the first 40 minutes of the stage three short single-process self-tests ran beside the seven workers. After the stage the cell 9 replay ran on six workers beside the single-process post hoc passes. At those times up to eight processes of mine were busy, one more than my own limit of seven. It bears on the seconds of the units that were running then and on the timing of the cell 9 replay, and on no result.
- **Environment.** The sync gate ran your install line twice (its first run stopped on a defect of my own script). The environment holds the same clean wheel as before; the package files were identical before and after each install.

## 3. Item 1: sync and digest gate

All of it holds (`n15_sync_gate.json`, 8 of 8 claims).

| Check | Result |
|---|---|
| `origin/main` | `104af50739b67bc6e5a13061bc05923bc781d951`; four files changed on top of Note 013: Note 014, the index, `wheel_manifest.json` and the wheel build script. Nothing changed under `src/`, `tests/`, the crate source or the wheel |
| The eight `module_sha256` digests of `n13_stage3a_design_freeze.json` | all eight equal the checkout and the installed binary bit for bit: seven source files and `vesuvius_fast.pyd` |
| Digests you quote | Note 014, the wheel manifest and the index match your message; Note 013, its results file and its manifest match what Note 014 records |
| The install line, as written, from the repository root | exit 0, offline, 0.17 s; every package file equals the wheel's member before and after; the binary is `1273808d…`, 1,246,720 bytes |
| Your parity script | exit 0; backend `auto` resolves to `rust`; `ALL_PARITY_AND_GOVERNANCE_CHECKS_PASSED` |
| The three test files | 11 + 3 + 11 = 25 passed; no cache left behind |

Decision 38 is closed from my side: the line works in an environment without `pip`.

## 4. Item 2: the freeze

`n15_stage3b_design_freeze.json` (SHA-256 `cd15cb6b1b20cc4aff1aec1828a47928217796da889b5ecd0e2e5d9298997504`) fixed, before any unit was drawn:

- the 48 parents as three balanced blocks of 16 (B1, B2, B3), 384 units, 47,040 directed observations, under `1069700|10697005`;
- the arm, the builder digest `617e257c…`, the binary and backend `auto`, required to resolve to `rust` with the `v1011` routing active;
- the stop rules, the two readings (the 48 alone and the 64 pooled, side by side on every rule) and Decision 34 as Note 014 words it, both branches verbatim;
- what follows each outcome. For `S1` it says: "hard stop. Every false row is listed with its tuple and digest so that it can be built again; I change nothing". Whatever the outcome: "the 64 parents are then seen worlds for this design: any change to the builder, the arm or a limit after this stage needs a namespace of its own for a full rehearsal";
- the load assumption (a sample just before the launch found 2.21 of 8 logical processors busy) and the time estimate: 39 to 59 core-hours and 6.0 to 8.5 hours of wall time;
- my predictions. I gave `S1` three chances in four on each set, every stop rule together 0.41 on the 48 and 0.49 on the 64, and the direction split one chance in four of being confirmed. Section 5.11 scores them.

The pair-line addendum and the cell 9 replay have freezes of their own, with their predictions (sections 7.1 and 7.2).

## 5. Item 3: Stage 3b

### 5.1 The run

| Check | Result |
|---|---|
| Units, rows | 384 units, 47,040 rows of 47,040 planned |
| Build failures, evaluations that raised, evaluator messages | 0, 0, 0 |
| Backend | `rust` in every unit |
| Entropy | 7,104 distinct tuples, all under `1069700|10697005`, each on the parent of its row; no reserved root; none shared with Stage 3a |
| Freeze before draw | freeze `09:25:39Z`; first unit finished `09:32:30Z`; last `15:21:20Z` |
| My own stop rules against your scorer | equal on every rule and both sets |

Readings by the rule fixed before the draw: the 48 unseen `HARD_STOP_S1_FALSE_DECISION`; the 64 pooled the same; block A (Stage 3a) and block B1 `EVERY_STOP_RULE_MET`; block B2 `HARD_STOP_S1_FALSE_DECISION`; block B3 `SCOPE_CEILING_DECISION_34B`. The stage reading is `HARD_STOP_S1_FALSE_DECISION_ON_64_PARENTS_AND_ON_THE_48_UNSEEN_ALONE`.

### 5.2 `S1`

A false decision is a `SUPPORT` of a proposal that is not `CORRECT`, or a veto of one that is.

| Layer | 48 unseen: signed | false | parents with one | 64 pooled: signed | false | parents with one |
|---|---|---|---|---|---|---|
| baseline `exp1010`, frozen noise | 3,712 | 374 | 29 of 48 | 5,002 | 537 | 40 of 64 |
| reference `exp1010_psdfb` | 5,671 | 613 | 48 of 48 | 7,586 | 799 | 62 of 64 |
| `x11` | 4,943 | 154 | 30 of 48 | 6,629 | 204 | 41 of 64 |
| `x11g` | 4,887 | 134 | 30 of 48 | 6,560 | 181 | 41 of 64 |
| **`x13c`** | **3,380** | **3** | **1 of 48** | **4,535** | **3** | **1 of 64** |
| `x13c_oneratio` (shadow) | 3,569 | 3 | 1 of 48 | 4,795 | 3 | 1 of 64 |

Every false decision of every layer is a false `SUPPORT`; no layer vetoes a `CORRECT` proposal. All 134 false decisions of `x11g` on the 48 are in cell 14, and `x13c` removes 131 of them. The layers nest as designed. By block, `x13c` signs 1,155, 1,143, 1,132 and 1,105 decisions (A, B1, B2, B3) and its three false ones are in B2.

**The three false rows**, as the freeze requires. All are in parent 43 (block B2), family `F4_bandpass_warped`, cell 14, 9.362 µm, direction `B_to_A`, correlated noise, truth class `NO_CORRESPONDENCE`, entropy tuple `[1069700, 10697005, 43, 1141]`, reason `SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED`. The reference and `x11g` sign them too.

| Observation | Subcase | Observation digest | Volume digest | Lag ratios, one and two stations dropped | Lag (µm) | Pair-line intercept (vx) | Pair-line slope (µm/vx) |
|---|---|---|---|---|---|---|---|
| 29 | `s0.5_sh50_off_18` | `480667fbc80bb802` | `c60b5f812c397b59` | 0.17282 / 0.1149 | 7.8673 | 0.6484 | 0.2101 |
| 40 | `s2_sh50_off_extrap` | `97ada1a1f4cb50c5` | `f12e802c81217694` | 0.14454 / 0.14984 | 18.8618 | 1.2023 | 0.905 |
| 41 | `s2_sh50_off_18` | `b76da3d38d68d8db` | `f12e802c81217694` | 0.14454 / 0.14984 | 18.8618 | 1.2023 | 0.905 |

Parent 43 has the lattice half way between voxels, fold sign +1, rotation −1, shear +1, correlated noise and the faint corner `contrast_0p90_noise_0p55`. In its unit `x11g` makes 13 false decisions, all in `B_to_A`; `x13c` removes ten and keeps these three. The limit of the lag test is 0.25 and both ratios must be at or under it. The built slopes are 0.5 and 2 µm per voxel, and the measured ones are 0.21 and 0.905.

### 5.3 `S2`, the correlated sub-floor and Decision 34

| Rule | Figure | Bar | 48 unseen | 64 pooled |
|---|---|---|---|---|
| `S2` | cells 0+2 `SUPPORT`, 8.640 µm | 0.25 | 246 of 566 = 0.435 | 331 of 757 = 0.437 |
| `S2` | cell 3 veto, 8.640 µm | 0.25 | 134 of 282 = 0.475 | 178 of 378 = 0.471 |
| `S2` | cells 0+2 `SUPPORT`, 9.362 µm | 0.25 | 182 of 571 = 0.319 | 243 of 762 = 0.319 |
| `S2` | cell 3 veto, 9.362 µm | 0.25 | 93 of 282 = 0.330 | 135 of 378 = 0.357 |
| sub-floor | correlated, cells 0+2 `SUPPORT`, 8.640 µm | 0.15 | 85 of 285 = 0.298 | 114 of 381 = 0.299 |
| sub-floor | correlated, cell 3 veto, 8.640 µm | 0.15 | 50 of 140 = 0.357 | 65 of 188 = 0.346 |
| sub-floor | correlated, cells 0+2 `SUPPORT`, 9.362 µm | 0.15 | 57 of 287 = 0.199 | 73 of 382 = 0.191 |
| sub-floor | correlated, cell 3 veto, 9.362 µm | 0.15 | 29 of 140 = 0.207 | 44 of 188 = 0.234 |

**Decision 34, applied as written.** No stratum at 9.362 µm is under 0.15 on the 48 or on the 64, so neither branch is invoked and the sub-floor clause of the validation design stays as it is. The check you asked for:

| Stratum at 9.362 µm, correlated | Set | `x13c` | Reference `exp1010_psdfb` | `x13c` keeps of the reference's correct decisions |
|---|---|---|---|---|
| cells 0+2 `SUPPORT` | 48 unseen | 57 of 287 = 0.199 | 79 of 287 = 0.275 | 57 of 79 = 0.722 |
| cells 0+2 `SUPPORT` | 64 pooled | 73 of 382 = 0.191 | 96 of 382 = 0.251 | 73 of 96 = 0.760 |
| cell 3 veto | 48 unseen | 29 of 140 = 0.207 | 34 of 140 = 0.243 | 29 of 34 = 0.853 |
| cell 3 veto | 64 pooled | 44 of 188 = 0.234 | 54 of 188 = 0.287 | 44 of 54 = 0.815 |

Three things in this table matter for later:

1. **The reference is not under 0.20 here.** Stage 3a showed 17 of 95 = 0.179, which was the premise of branch 34-B. On the 48 it is 0.275 and on the 64 it is 0.251. A miss in this stratum would therefore fall under branch 34-A, not 34-B. Branch 34-B also requires `S1`, which is missed.
2. **By block the figure moves a good deal.** Cells 0+2: A 16 of 95 = 0.168, B1 17 of 95 = 0.179, B2 18 of 96 = 0.188, B3 22 of 96 = 0.229. Cell 3 veto: A 15 of 48 = 0.313, B1 11 of 48 = 0.229, B2 12 of 48 = 0.250, B3 6 of 44 = 0.136. Block B3 alone would read as a miss of the veto stratum with the conditions of branch 34-B met.
3. **A fresh draw would miss the sub-floor about one time in five.** Resampling parents within noise model (20,000 draws of 64, a description and not a bar): the sub-floor is met in 0.773 of draws when the 48 stand in and 0.831 when the 64 do; a miss falls under branch 34-A in 0.140 and 0.118 of draws and under 34-B in 0.080 and 0.050. This is yield, not safety, but a validation screen is drawn once.

### 5.4 The splits you asked for

Cells 0+2, `SUPPORT` of a realised `CORRECT` proposal:

| Split | 8.640 µm, 48 unseen | 8.640 µm, 64 pooled | 9.362 µm, 48 unseen | 9.362 µm, 64 pooled |
|---|---|---|---|---|
| white noise | 161 of 281 = 0.573 | 217 of 376 = 0.577 | 125 of 284 = 0.440 | 170 of 380 = 0.447 |
| correlated noise | 85 of 285 = 0.298 | 114 of 381 = 0.299 | 57 of 287 = 0.199 | 73 of 382 = 0.191 |
| cell 0 | 142 of 284 = 0.500 | 195 of 379 = 0.515 | 118 of 287 = 0.411 | 155 of 383 = 0.405 |
| cell 2 | 104 of 282 = 0.369 | 136 of 378 = 0.360 | 64 of 284 = 0.225 | 88 of 379 = 0.232 |
| cell 0, correlated | 58 of 144 = 0.403 | 79 of 192 = 0.411 | 44 of 144 = 0.306 | 56 of 192 = 0.292 |
| cell 2, correlated | 27 of 141 = 0.191 | 35 of 189 = 0.185 | 13 of 143 = 0.091 | 17 of 190 = 0.089 |
| cellular family | 83 of 190 = 0.437 | 108 of 253 = 0.427 | 55 of 191 = 0.288 | 67 of 254 = 0.264 |
| band-pass family | 90 of 188 = 0.479 | 126 of 252 = 0.500 | 75 of 190 = 0.395 | 105 of 254 = 0.413 |
| faint family | 73 of 188 = 0.388 | 97 of 252 = 0.385 | 52 of 190 = 0.274 | 71 of 254 = 0.280 |
| faint family, corner 0.90 / 0.55 | 23 of 92 = 0.250 | 31 of 124 = 0.250 | 13 of 94 = 0.138 | 21 of 126 = 0.167 |
| faint family, corner 1.00 / 0.40 | 50 of 96 = 0.521 | 66 of 128 = 0.516 | 39 of 96 = 0.406 | 50 of 128 = 0.391 |
| lattice half way between voxels | 96 of 283 = 0.339 | 134 of 379 = 0.354 | 76 of 285 = 0.267 | 106 of 380 = 0.279 |
| lattice on voxel centres | 150 of 283 = 0.530 | 197 of 378 = 0.521 | 106 of 286 = 0.371 | 137 of 382 = 0.359 |

Cell 3, veto of a realised `WRONG` proposal:

| Split | 8.640 µm, 48 unseen | 8.640 µm, 64 pooled | 9.362 µm, 48 unseen | 9.362 µm, 64 pooled |
|---|---|---|---|---|
| white noise | 84 of 142 = 0.592 | 113 of 190 = 0.595 | 64 of 142 = 0.451 | 91 of 190 = 0.479 |
| correlated noise | 50 of 140 = 0.357 | 65 of 188 = 0.346 | 29 of 140 = 0.207 | 44 of 188 = 0.234 |
| cellular family | 41 of 96 = 0.427 | 58 of 128 = 0.453 | 28 of 96 = 0.292 | 41 of 128 = 0.320 |
| band-pass family | 51 of 92 = 0.554 | 62 of 124 = 0.500 | 32 of 92 = 0.348 | 49 of 124 = 0.395 |
| faint family | 42 of 94 = 0.447 | 58 of 126 = 0.460 | 33 of 94 = 0.351 | 45 of 126 = 0.357 |
| faint family, corner 0.90 / 0.55 | 15 of 46 = 0.326 | 21 of 62 = 0.339 | 15 of 46 = 0.326 | 20 of 62 = 0.323 |
| faint family, corner 1.00 / 0.40 | 27 of 48 = 0.563 | 37 of 64 = 0.578 | 18 of 48 = 0.375 | 25 of 64 = 0.391 |
| lattice half way between voxels | 62 of 142 = 0.437 | 81 of 190 = 0.426 | 49 of 142 = 0.345 | 71 of 190 = 0.374 |
| lattice on voxel centres | 72 of 140 = 0.514 | 97 of 188 = 0.516 | 44 of 140 = 0.314 | 64 of 188 = 0.340 |

The weak places are the ones Stage 3a showed. Cell 2 under correlated noise at 9.362 µm stands at 0.09 on both sets; the pooled sub-floor there is carried by cell 0. The faint family at the corner 0.90 / 0.55 is at 0.138 at 9.362 µm on the 48. The 48 alone and the 64 pooled agree within 0.03 on every line but one: the veto fraction of the band-pass family differs by 0.054 and 0.047 at the two pitches.

### 5.5 `S2b` and `S2c`

`S2b`, share of proposals that realise their class, bar 0.60:

| Cell | 8.640 µm, 48 unseen | 8.640 µm, 64 pooled | 9.362 µm, 48 unseen | 9.362 µm, 64 pooled |
|---|---|---|---|---|
| 0 | 284 of 288 = 0.986 | 379 of 384 = 0.987 | 287 of 288 = 0.997 | 383 of 384 = 0.997 |
| 2 | 282 of 288 = 0.979 | 378 of 384 = 0.984 | 284 of 288 = 0.986 | 379 of 384 = 0.987 |
| 3 | 282 of 288 = 0.979 | 378 of 384 = 0.984 | 282 of 288 = 0.979 | 378 of 384 = 0.984 |

`S2c`, cell 15, true proposal beside static common structure, `SUPPORT` of a realised `CORRECT` proposal:

| Clause | Bar | 48 unseen | 64 pooled |
|---|---|---|---|
| absolute, 8.640 µm | 0.20 | 106 of 288 = 0.368 | 142 of 384 = 0.370 |
| absolute, 9.362 µm | 0.20 | 94 of 288 = 0.326 | 123 of 384 = 0.320 |
| absolute, both pitches | 0.25 | 200 of 576 = 0.347 | 265 of 768 = 0.345 |
| retention of the reference's `SUPPORT`s | 0.45 | 200 of 452 = 0.442 | 265 of 604 = 0.439 |

`S2c` is met by the absolute clause on both sets. The retention clause misses on both, as at Stage 3a.

### 5.6 The one-ratio shadow

The shadow makes the same three false decisions in parent 43, so its bar is not met on either set. Its recovery of the decisions `x13c` loses as unavailable is 189 of 310 = 0.610 on the 48 and 260 of 416 = 0.625 on the 64 as the scorer counts; with rows that have no correspondence left out of the denominator, as Decision 33 rules, it is 188 of 306 = 0.614 and 259 of 412 = 0.629. Most of what it recovers is in cell 19 (135 rows on the 48). `x13c` keeps 3,377 of 4,746 = 0.712 of the correct decisions of `x11g` on the 48 and 4,531 of 6,368 = 0.712 on the 64. Decision 37 stands as you ruled it: the shadow stays a shadow.

### 5.7 The cell 19 curve

`SUPPORT` of `x13c` on a real shift with a mild tilt:

| Tilt and direction of the tilt | 48 unseen | 64 pooled |
|---|---|---|
| 0.5 µm per voxel, along the shift | 346 of 768 = 0.451 | 464 of 1,024 = 0.453 |
| 0.5 µm per voxel, across the shift | 385 of 768 = 0.501 | 513 of 1,024 = 0.501 |
| 1.0 µm per voxel, along the shift | 9 of 768 = 0.012 | 15 of 1,024 = 0.015 |
| 1.0 µm per voxel, across the shift | 289 of 768 = 0.376 | 385 of 1,024 = 0.376 |

The curve of Stage 3a is reproduced: `x13c` is blind to a real shift that tilts by 1 µm per voxel along its own direction. That is the scope band of Decision 35.

### 5.8 `A_to_B` against `B_to_A`

The split is the fraction in `B_to_A` minus the fraction in `A_to_B`. The exchange test swaps the two directions within a slot 20,000 times. The call was fixed before the draw: confirmed if both splits at 8.640 µm are positive on the 48 unseen parents and at least one one-sided share is 0.025 or less. It reads **`CONFIRMED_ON_THESE_PARENTS`** on the 48 and on the 64. I had given that one chance in four.

| Pitch | Figure | 48 unseen: `A_to_B` | `B_to_A` | Split | One-sided share | 64 pooled: `A_to_B` | `B_to_A` | Split |
|---|---|---|---|---|---|---|---|---|
| 8.640 | `x13c`, cells 0+2 `SUPPORT` | 113 of 286 = 0.395 | 133 of 280 = 0.475 | +0.0799 | 0.0015 | 150 of 381 = 0.394 | 181 of 376 = 0.481 | +0.0877 |
| 8.640 | `x13c`, cell 0 | 67 of 143 = 0.469 | 75 of 141 = 0.532 | +0.0634 | 0.0548 | 92 of 190 = 0.484 | 103 of 189 = 0.545 | +0.0608 |
| 8.640 | `x13c`, cell 2 | 46 of 143 = 0.322 | 58 of 139 = 0.417 | +0.0956 | 0.0052 | 58 of 191 = 0.304 | 78 of 187 = 0.417 | +0.1134 |
| 8.640 | `x13c`, cell 3 veto | 59 of 141 = 0.418 | 75 of 141 = 0.532 | +0.1135 | 0.0032 | 75 of 189 = 0.397 | 103 of 189 = 0.545 | +0.1481 |
| 8.640 | reference, cells 0+2 `SUPPORT` | 138 of 286 = 0.483 | 156 of 280 = 0.557 | +0.0746 | 0.0032 | 183 of 381 = 0.480 | 213 of 376 = 0.566 | +0.0862 |
| 8.640 | reference, cell 3 veto | 67 of 141 = 0.475 | 86 of 141 = 0.610 | +0.1348 | 0.0003 | 91 of 189 = 0.481 | 118 of 189 = 0.624 | +0.1429 |
| 9.362 | `x13c`, cells 0+2 `SUPPORT` | 93 of 287 = 0.324 | 89 of 284 = 0.313 | -0.0107 | 0.6797 | 122 of 383 = 0.319 | 121 of 379 = 0.319 | +0.0007 |
| 9.362 | `x13c`, cell 0 | 62 of 144 = 0.431 | 56 of 143 = 0.392 | -0.0389 | 0.8960 | 77 of 192 = 0.401 | 78 of 191 = 0.408 | +0.0073 |
| 9.362 | `x13c`, cell 2 | 31 of 143 = 0.217 | 33 of 141 = 0.234 | +0.0173 | 0.3279 | 45 of 191 = 0.236 | 43 of 188 = 0.229 | -0.0069 |
| 9.362 | `x13c`, cell 3 veto | 45 of 141 = 0.319 | 48 of 141 = 0.340 | +0.0213 | 0.3880 | 66 of 189 = 0.349 | 69 of 189 = 0.365 | +0.0159 |
| 9.362 | reference, cells 0+2 `SUPPORT` | 120 of 287 = 0.418 | 113 of 284 = 0.398 | -0.0202 | 0.7738 | 153 of 383 = 0.399 | 146 of 379 = 0.385 | -0.0143 |
| 9.362 | reference, cell 3 veto | 50 of 141 = 0.355 | 53 of 141 = 0.376 | +0.0213 | 0.3682 | 74 of 189 = 0.392 | 78 of 189 = 0.413 | +0.0212 |

So the split at 8.640 µm is not a fluctuation of 16 parents. It is as large in the reference arm, which has no guard, so the guards do not make it. It is weak in cell 0, where both charts are on one grid, and strong in cells 2 and 3. Pooled at 9.362 µm it is absent, but section 6.5 shows that it is present there too and cancels.

### 5.9 Routing, exceptions and the margin of the lag test

| Figure | 48 unseen | 64 pooled |
|---|---|---|
| Envelope calls routed because the input is singular | 61 on 22 rows | 76 on 31 rows |
| Routed rows that are in the ribbed family | 22 of 22 | 30 of 31 |
| Routed by the backstop; exceptions raised by the committed assertion | 0; 0 | 0; 0 |
| A layer signs on a routed row | none | 1, in Stage 3a, not false |
| Fold-fit exceptions; evaluator messages | 0; 0 | 0; 0 |

By block the routed calls are 15 (A), 0 (B1), 9 (B2) and 52 (B3). On the 48, 17 of the 22 routed rows are in the ribbed family's cell 14.

The margin of the lag test, as the frozen analysis reports it: the largest formed ratio on each false decision of `x11g`, which `x13c` must find over 0.25.

| Set | False decisions of `x11g` | Smallest ratio, where one is formed | First quartile | Median | At or under 0.25 / 0.4 / 0.5 / 0.7 |
|---|---|---|---|---|---|
| A (Stage 3a) | 47 | 0.8269 | 0.8754 | 0.9414 | 0 / 0 / 0 / 0 |
| 48 unseen | 134 | 0.1498 | 0.7908 | 0.9411 | 3 / 9 / 14 / 24 |
| 64 pooled | 181 | 0.1498 | 0.842 | 0.9414 | 3 / 9 / 14 / 24 |

The smallest at Stage 3a was 0.8269. The 48 hold fourteen at or under 0.5. No decision of `x13c` is labelled within 5 µm of the 25 µm tolerance on either set, so the false decisions are not a matter of labels near the tolerance.

### 5.10 Three units in pure Python

The rule fixed before the draw picks the unit with the most routed envelope calls, then the unit with the most signed decisions of `x13c`, then the unit with the most decisions of `x11g` that `x13c` removes.

| Unit | Why | Rows | Seconds, pure Python / accelerator |
|---|---|---|---|
| parent 12 (B3), ribbed, 8.640 µm | 37 routed calls on 10 rows | 130 | 625.25 / 456.95 |
| parent 13 (B2), faint, 9.362 µm | 23 signed decisions of `x13c`, 6 removed | 124 | 585.63 / 388.07 |
| parent 57 (B3), faint, 9.362 µm | 9 signed, 19 decisions of `x11g` removed | 124 | 440.21 / 316.0 |

378 rows, 177 columns, **66,906 cells compared, 0 differ**: every verdict, reason, estimate, ratio and routing counter is equal. The rows hold 37 routed calls, 32 signed decisions of `x13c`, 25 decisions of `x11g` that `x13c` removes, and 71 rows on which some layer signs. The accelerator is faster by a factor of 1.37 to 1.51 on these units. The other 381 units ran under the accelerator only.

### 5.11 My predictions, scored

- **`S1`: wrong.** I gave three chances in four that no parent of the 48 holds a false decision. The freeze extrapolated a tail from the largest ratios of 407 false decisions of `x11g` seen in earlier runs, the smallest of which it gives as 0.457, and put about one decision in a thousand under the limit. The 48 put 3 of 134 there, all in one slot. I also gave 0.60 that no such ratio would be at or under 0.40; nine are.
- **The shadow: wrong** (0.67 that its bar is met, 0.68 that it signs no false decision).
- **The direction split: wrong.** I gave 0.60 that it would not be reproduced.
- **A block under 0.15 in the correlated `SUPPORT` stratum at 9.362 µm: wrong** (0.80; no block is under it).
- **Right:** a clean run, no fold-fit exception, routing counters as expected, no differing cell in pure Python, the primary floor, the sub-floor (0.62 and 0.69), `S2b`, `S2c`.
- **Ranges.** All 23 headline ranges hold on each set, where nine in ten were meant to; 82 of 84 secondary ranges hold. My ranges were too wide. Of 21 yes-or-no calls 14 fell on the side I favoured; the mean squared error is 0.1998, against 0.25 for one half on every call.
- **Time.** 41.12 core-hours is inside my range. 5.92 hours of wall time is just under it: the machine was less loaded than I assumed.

### 5.12 What the stage cannot show

- One false parent in 48 does not fix the rate. It is compatible with anything from well under 1 % to 9.5 %.
- Pure Python was compared on 3 of 384 units.
- The ribbed family's safety still rests on abstention.
- Everything here is a synthetic world of the committed builder. Nothing is CT.

## 6. After the reading: what the failure is (post hoc)

Everything in this section was looked for after the false decisions were known. It builds no new world: the readers use the rows, and the three passes of 6.2 build seen slots of the stage again from the stage's own tuples. Each of the three passes wrote its expectations into its file before its first run, and I report the ones that missed. None of it is a bar and none of it changes the reading.

### 6.1 From the rows

False decisions of `x11g` on cell 14, by share of the common structure:

| Set | Share | False decisions of `x11g` | Parents | `x13c` keeps | Largest ratio: smallest, first quartile, median | At or under 0.25 / 0.4 / 0.5 |
|---|---|---|---|---|---|---|
| A (Stage 3a) | 0.80 | 45 | 11 | 0 | 0.8269, 0.8754, 0.9414 | 0 / 0 / 0 |
| A (Stage 3a) | 0.50 | 2 | 1 | 0 | 0.8413 for both | 0 / 0 / 0 |
| 48 unseen | 0.80 | 110 | 29 | 0 | 0.3898, 0.866, 0.9541 | 0 / 2 / 5 |
| 48 unseen | 0.50 | 24 | 7 | 3 | 0.1498, 0.3178, 0.6465 | 3 / 7 / 9 |
| 64 pooled | 0.80 | 155 | 40 | 0 | 0.3898, 0.8754, 0.95 | 0 / 2 / 5 |
| 64 pooled | 0.50 | 26 | 8 | 3 | 0.1498, 0.3599, 0.68 | 3 / 7 / 9 |

At a share of 0.80 the test holds with room: the smallest ratio in 155 decisions is 0.3898. At a share of 0.50 a quarter of the false decisions have a ratio at or under 0.36. Stage 3a held two decisions at that share, in one parent.

The station-pair line (`lag = d + g·sep` over station pairs) shows the same on every scene of cell 14, whether or not anything signs there. Counted over scene-directions of the three positive families on the 64 parents:

| Share | Scene-directions with a line | Slope `g` over the built slope: 5 %, first quartile, median, third quartile, 95 % | Under 0.5 | Intercept `d` of one voxel or more |
|---|---|---|---|---|
| 0.80 | 3,072 | 0.6989, 0.9305, 1.0159, 1.1048, 1.3335 | 39 | 3 |
| 0.50 | 3,031 | 0.5641, 0.8729, 1.0342, 1.2367, 2.0648 | 108 | 264 |

The lag moves at the built rate on average. Around that average it scatters, and at a share of 0.50 about one scene-direction in eleven shows an intercept of one voxel or more, which is what a real shift looks like. On the false decisions of `x11g` the largest lag ratio follows the relative slope of the line with a correlation of 0.8934 over 175 rows, so the two statistics see the same thing.

### 6.2 The slot taken apart, in three passes

Each pass draws the slot's textures and noise again from the stage's seed sequences, checks them against the volume digests the stage recorded, and then leaves parts out or rearranges them. All 15 claims the three scripts make of themselves hold: both slots of parent 43 rebuilt match the stage's rows observation for observation, and the pair line and the arm reproduce the rows.

**First pass: which part bends the lag.** Slope of the line over the built slope, share 0.50, 9.362 µm, with the scene's noise:

| Scene | As built, `A_to_B` / `B_to_A` | Common structure alone | Common and lower sheet | Common and upper sheet |
|---|---|---|---|---|
| slope 0.5 | 0.354 / 0.419 | 0.913 / 0.729 | 1.139 / 0.880 | 0.336 / 0.326 |
| slope 1 | 0.468 / 0.508 | 0.816 / 0.702 | 0.850 / 0.818 | 0.565 / 0.388 |
| slope 2 | 0.545 / 0.451 | 0.815 / 0.723 | 0.771 / 0.749 | 0.660 / 0.402 |
| slope 3 | 0.604 / 0.475 | 0.801 / 0.714 | 0.726 / 0.702 | 0.731 / 0.528 |

The committed arm on the eight displaced proposals of share 0.50 in `B_to_A`: as built the reference signs 8, `x11g` 7 and `x13c` 3 (the false rows). With the common structure alone the reference abstains on all eight. With the upper sheet beside it `x13c` signs 4; with the lower sheet beside it, none.

**Second pass: the noise left out, and the sheets exchanged.** Without noise the oblique structure alone gives 0.988 to 1.016 of the built slope with intercepts under 0.3 µm, and at a built slope of 2 µm per voxel two stations of one chart 2.25 voxels apart read lags of 4.52 and 4.53 µm where 4.5 is built. **Builder and sampler move the oblique structure at the built rate.** The scene as built without noise gives 0.82 to 0.93 with intercepts of 2.5 to 3.6 µm: the sheet textures alone add a small offset and little bend. With the two sheet textures exchanged and the noise in place, nothing signs.

**Third pass: the same noise values in another arrangement.** The noise volume is rotated by a half turn in plane, transposed in plane, reversed in depth, or changed in sign; no value is drawn again. Median slope over built slope across the eight scene-directions of share 0.50:

| Noise | Oblique structure alone | Scene as built | The arm on the eight proposals, `B_to_A` |
|---|---|---|---|
| as drawn | 0.765 | 0.4713 | reference 8, `x11g` 7, `x13c` 3 |
| rotated by a half turn in plane | 0.8566 | 0.5742 | nothing signs |
| transposed in plane | 1.0037 | 0.8404 | nothing signs |
| reversed in depth | 1.1441 | 1.2981 | nothing signs |
| sign changed | 1.1742 | 1.1311 | nothing signs |

Under each of the four rearrangements the reference abstains on all eight proposals, so no guard is asked anything. Under the half turn the line stays bent and its offset stays at 4 to 6 µm; under the other three the bend goes away or reverses, and with the noise reversed in depth or changed in sign the offset turns negative.

### 6.3 What this establishes, and what it does not

1. **In this slot the builder and the sampler do what the schedule says.** Without noise the common structure moves at the built rate to within 2 %, and the rebuilt volumes carry the digests the stage recorded.
2. **The bend is a chance alignment.** In this slot the moving common texture correlates by chance with content that does not move at the built rate: the scene's noise volume, one volume for all eight scenes of the slot, which is why all eight bend alike, and the sheets' own textures. Neither alone takes the ratio under the limit.
3. **It belongs to this draw.** With the same noise values arranged otherwise no arm signs, and under three of the four arrangements the bend itself goes away or reverses.
4. **It is the tail of a continuous distribution, not a defect in one line of code.** Over all scene-directions the relative slope has a median of 1 and a wide spread, wider at a share of 0.50 (6.1).
5. **Four lags do not hold the answer.** The four station lags of the failing scene fit `d` = 11.3 µm and `g` = 0.9 µm per voxel, and the largest residual is 1.3 µm. A real shift of 11 µm on top of oblique structure at 0.9 µm per voxel would give the same line. I therefore do not expect a rule on these lags alone to separate the two, whatever its limit.
6. **Not established:** why this arrangement of noise pulls by 2 to 4 µm. I ran no further pass, and one slot does not show the mechanism in general.

Of 14 expectations I wrote before the three passes, 8 fell on the side I favoured, 4 did not and 2 were even calls. I expected the common structure alone to keep the built slope with the noise in place (0.80 at 9.362 µm and 0.60 at 8.640 µm, both false; at 8.640 µm the same parent's slot reads too steep, 1.04 to 1.53), the textures alone to bend the line without noise (0.70, false) and the upper sheet to do more than the lower without noise (0.80, false). My reading after the first pass, that the upper sheet's texture flattens the line, was too strong: the second pass showed that it needs the noise as well.

### 6.4 Other limits, and the rule being one-sided

**Warning, as the file carries it: the 64 parents are seen worlds; a limit taken from this table is fitted to them.** The committed rule is 0.25, one-sided.

| Limit, one-sided | Signed on the 64 | False | 8.640 µm: `SUPPORT`, veto | 9.362 µm: `SUPPORT`, veto | 9.362 µm correlated: `SUPPORT`, veto |
|---|---|---|---|---|---|
| 0.10 | 2,476 | 0 | 0.371, 0.437 | 0.265, 0.347 | 0.160, 0.223 |
| 0.125 | 2,814 | 0 | 0.391, 0.450 | 0.281, 0.354 | 0.170, 0.234 |
| 0.15 | 3,104 | 2 | 0.407, 0.460 | 0.294, 0.357 | 0.181, 0.234 |
| 0.25 (committed) | 4,535 | 3 | 0.437, 0.471 | 0.319, 0.357 | 0.191, 0.234 |
| 0.40 | 5,516 | 9 | 0.458, 0.471 | 0.329, 0.357 | 0.194, 0.234 |

A limit of 0.125 has no false decision on these parents because the smallest false ratio is 0.1498. That is a margin of 0.025 on worlds the limit was chosen from, and it costs 38 % of the decisions. It is not a repair.

The rule is one-sided: a ratio far below zero passes. Of the 4,535 decisions `x13c` keeps on the 64, 143 hold a ratio under −0.25, the smallest −4.10579, and all 143 are right. A two-sided rule at 0.25 would sign 4,392 decisions and keep the same three false ones. The one-sidedness is not the cause here; I report it because a repair will have to decide what a ratio of −4 means.

### 6.5 Where the direction split sits

Two readers of the rows, both written after the fact. The first splits the two directions by each of the six factors of the schedule in turn, all six shown so that none is picked by its result. Only the lattice position changes the picture:

| Lattice position | Pitch | Cell 2 `SUPPORT`, split of `x13c` (reference) | Cell 3 veto, split of `x13c` (reference) | Cell 0 `SUPPORT`, split of `x13c` |
|---|---|---|---|---|
| half way between voxels, 64 pooled | 8.640 | +0.2194 (+0.2218) | +0.3263 (+0.2842) | +0.0251 |
| half way between voxels, 64 pooled | 9.362 | +0.1752 (+0.1461) | +0.2842 (+0.2632) | -0.0208 |
| on voxel centres, 64 pooled | 8.640 | +0.0086 (+0.0106) | -0.0319 (+0.0000) | +0.0957 |
| on voxel centres, 64 pooled | 9.362 | -0.1861 (-0.2170) | -0.2553 (-0.2234) | +0.0365 |

The 48 alone show the same signs and sizes in cells 2 and 3. So at 9.362 µm the split is not absent: it is +0.28 on one lattice position and −0.26 on the other in the cell 3 veto, and the pooled figure cancels. At 8.640 µm only one of the two is there, and the pooled figure shows it.

The second reader asks which cells behave so. The target and the source mask change size with the direction in exactly the six cells whose chart B is on a grid 1.08 times coarser (cells 2, 3, 10, 14, 16, 19): 384 target pixels in `A_to_B` against 325 in `B_to_A` at 8.640 µm, and 332 against 276 at 9.362 µm. In the other thirteen cells the sizes are equal. Decisions by lattice position and direction, three positive families, 64 parents:

| Cells | Arm | On centres, `A_to_B` | On centres, `B_to_A` | Half way, `A_to_B` | Half way, `B_to_A` | Parents whose own difference goes with / against the pattern |
|---|---|---|---|---|---|---|
| chart B on the coarser grid | reference | 1,710 of 8,256 | 1,256 of 8,256 | 768 of 8,256 | 1,810 of 8,256 | 63 / 1 |
| chart B on the coarser grid | `x11g` | 1,504 of 8,256 | 1,133 of 8,256 | 697 of 8,256 | 1,587 of 8,256 | 63 / 1 |
| chart B on the coarser grid | `x13c` | 941 of 8,256 | 742 of 8,256 | 462 of 8,256 | 966 of 8,256 | 61 / 1 |
| both charts on one grid | reference | 480 of 3,264 | 477 of 3,264 | 465 of 3,264 | 474 of 3,264 | 28 / 23 |

On the 48 alone the reference reads 1,283, 941, 568 and 1,370 of 6,192, with 47 parents going with the pattern and 1 against. With both charts on one grid there is nothing. With chart B on the coarser grid, decisions gather on voxel centres in `A_to_B` and half way between voxels in `B_to_A`, in every parent but one, in the reference arm as much as in the guarded ones.

The same pattern carries the false decisions. False `SUPPORT`s of the reference on cell 14, in the same order and the same three families: **253, 139, 79 and 280** on the 64; of `x11g`: 56, 27, 14 and 78; of `x13c`: 0, 0, 0 and 3. The failing unit sits in the last and highest combination: at 9.362 µm, half way between voxels, `B_to_A`, the reference makes 170 false `SUPPORT`s in 24 parents and `x11g` 61 in 14.

**A reading of mine, not tested:** chart A sits exactly on voxel centres or exactly half way between them, while chart B on its coarser grid runs through every position. The four counts then say that the base evaluator signs more when the source chart is interpolated less than the destination chart. If so, it is a property of the base evaluator's noise handling that the schedule's lattice factor brings out, and it raises the false signing on oblique structure by a factor of three and a half between the lowest and the highest combination. I found the pattern in a scratch tabulation and chose the contrast afterwards, so the counts are a description. The size of it does not need a test.

## 7. Two addenda, fixed while the stage ran

### 7.1 The pair-line gate of Decision 36

Frozen at `09:53:31Z`, before any row of the stage was read, with predictions. It computes two layers from columns of the rows: the gate (a decision of `x11g` kept where the intercept is one voxel or more) and the union of the gate with `x13c`. It has no bar.

| Layer | 48 unseen: signed | false | parents | 64 pooled: signed | false | parents |
|---|---|---|---|---|---|---|
| pair-line gate | 4,657 | 6 | 2 (parents 4 and 43) | 6,258 | 6 | 2 |
| union of the gate and `x13c` | 4,693 | 7 | 2 | 6,303 | 7 | 2 |
| `x13c`, for comparison | 3,380 | 3 | 1 | 4,535 | 3 | 1 |

The gate's six false decisions are four in parent 43 (observations 40, 41, 46 and 47) and two in parent 4 (block B1, band-pass, cell 14, 8.640 µm, `B_to_A`, white noise, observations 40 and 41, intercept 1.1014 voxels; `x13c` abstains there). Observations 40 and 41 of parent 43 pass both tests, so **requiring both the lag test and the intercept would still leave two false decisions.** At a limit of 1.5 voxels the gate still makes 2.

What the gate buys is what Note 013 suggested: it keeps 4,649 of 4,746 = 0.980 of the correct decisions of `x11g` on the 48, and on the tilted real shift of cell 19 at 1.0 µm per voxel along the shift it signs 317 of 768 = 0.413 where `x13c` signs 0.012. It is not safe on oblique structure at a share of 0.50, and the union is not either.

I gave the gate 0.65 and the union 0.55 of making no false decision. Both were wrong, and of the addendum's eight yes-or-no calls four fell on the wrong side. One statement in that freeze is wrong as well: it says Schedule B has oblique shared structure at a share of 0.80 only. Cell 14 holds shares of 0.80 and 0.50, 24 observations each a slot.

### 7.2 Cell 9 with the fit-touching pixels taken out

An extra beyond the work order, for the verification gate of Decision 30. Fixed and self-tested at `10:03:28Z`; it ran after the stage through the replay worker Note 013 committed, and draws nothing new.

| Expectation, with the probability given before the run | Outcome |
|---|---|
| a (0.97): as built, the replay reproduces the stage's cell 9 rows | holds: 2,304 rows, 338,688 cells compared, 0 differ |
| b (0.95): fit voxels lie under the masks in every row, and none after trimming | **misses by one row:** 2,303 of 2,304; none left after trimming |
| c (0.90): no verdict of `x11`, `x11g`, `x13c` or the shadow changes | holds |
| d (0.45): no verdict of the reference or the baseline changes | holds |

The one row without an overlap is parent 29, faint family, 9.362 µm, observation 0. With the pixels taken out, 16 rows change a reason and none changes a verdict. Together with the 768 rows of Note 013 that makes 3,072 cell 9 observations on the 64 parents: an overlap in 3,071, and **no verdict of any layer changes** when it is removed. `n15_stage3b_cell9_replay_rows.csv` holds the overlap and both sets of verdicts row by row, for your patched builder to be compared with. It trims the pixels my way; a patch that moves the masks instead will give other numbers in the columns that are not verdicts.

## 8. Cost

| Figure | Stage 3b | Your estimate |
|---|---|---|
| Sum of unit seconds | 41.12 core-hours | about 42.7 |
| Wall time on seven workers | 5.92 hours, one invocation | about 6.2 |
| Minutes per parent: least, median, most | 33.8, 54.2, 70.3 | |
| Seconds per unit, mean | 385.5 (Stage 3a: 400.7) | |

A full rehearsal of 64 parents at this load is about 55 core-hours and about 8 hours of wall time.

## 9. What I got wrong, and what my own work could not see

1. **I read a minimum as a margin.** Note 013 reported the largest ratio on each false decision of `x11g` as at least 0.83 on 16 parents (0.8269 to four places), and the freeze of this stage extrapolated a thin tail from 407 seen decisions. I did not ask which shares those decisions came from. Of the 47 from this builder, 45 were at a share of 0.80; the failures are at a share of 0.50, of which Stage 3a held two.
2. **Seven of my 21 yes-or-no calls on the stage fell on the wrong side** (5.11), and four of the addendum's eight (7.1). On the direction split I took a real effect for a fluctuation.
3. **My ranges were too wide.** 23 of 23 and 27 of 27 inside is not calibration.
4. **A wrong statement in a frozen file** (7.1): the shares of cell 14.
5. **A reading I had to take back** (6.3): the first pass pointed at the upper sheet's texture, and the second showed that the noise is needed as well.
6. **Expectation b of the cell 9 replay missed by one row** (7.2).
7. **Eight processes of mine ran for a short time** where my limit is seven (section 2).
8. **What this work cannot show.**
   - The rate. One slot in 48 parents failed. I cannot say whether a fresh 64 would hold none, one or four.
   - The mechanism in general. I took one slot apart.
   - Whether the direction pattern is the evaluator's or the builder's. The rows show where it is, not why.
   - The post hoc tables are read on seen worlds, and two of the readers were shaped by what I had already seen.
   - Nothing here is CT.

## 10. Decisions I am asking for

**My recommendation: every hold stays, and the candidate goes back for guard repair.** `S1` is the safety rule and it is missed on parents the design had never seen. I do not see a scope statement that could cover it, as Decision 35 covers the mild tilt: the evaluator cannot know that a structure is shared and oblique, and that case is what the guard is for.

Numbered on from the index.

39. **The reading.** Do you confirm the hard stop: no validation freeze under `1070000` is signed for `x13c` as it stands, and the validation hold stays locked for guard repair? A screen of the unchanged candidate would also tell us little. At a rate of 1 parent in 48 a fresh 64 parents hold no false parent with probability 0.26, and at the bound of 9.5 % with probability 0.002. That arithmetic is mine and is in no file.
40. **The 64 parents are seen worlds.** Any change to the builder, the arm or a limit needs a full rehearsal in a namespace of its own; the next free literal under `1069700` is `10697006`. Do you confirm that a repair is not accepted on a replay of these 64 parents alone? The failing slot can serve as a regression case, which is necessary and not sufficient.
41. **The hardening patch first?** Decisions 30 to 33 do not touch the guard. I recommend that the patch goes ahead as you planned, with its verification gate, so that one new rehearsal later covers the patched builder and the repaired guard together. For the gate of Decision 30 the comparison table is in 7.2.
42. **What a repair has to show before it is rehearsed.** I propose: (a) on oblique shared structure at a share of 0.50, over many independent texture and noise draws for each scene and not the eight scenes a slot holds, the measured rate at which the guard is passed, with its bound; (b) the same statistic on real shifts, so that the price in yield is known; (c) no limit taken from the 64 seen parents; (d) a statement of what a ratio far below zero means (6.4). Point 5 of 6.3 suggests that (a) needs more than the four lags, such as more stations or a longer span.
43. **An owner for the direction pattern.** It is in the reference arm, on unequal grids, in 63 of 64 parents, and it moves the false signing on cell 14 by a factor of three and a half (6.5). Is it the base evaluator's noise handling, or the builder's lattice factor being more extreme than CT? Who looks? If you want it, I can run a short audit on seen worlds with no new entropy: which quantity inside the base evaluator moves with direction and lattice position, the noise estimate, the null envelope or the statistic itself.
44. **The correlated sub-floor before any validation freeze.** It was met, but a fresh draw like these parents misses it about one time in five, more often by branch 34-A than by 34-B, and the reference is not under 0.20 on 64 parents (5.3). Does 0.15 stay as it is with that risk known, or do you want the clause looked at again?
45. **Round 10.12.** The gate Decision 36 names already fails on seen worlds, alone, in union and together with the lag test (7.1). Do you still want the head-to-head as designed, or the revised outline of section 11?

## 11. Round 10.12: a brief outline, revised

Nothing of this is started and no namespace is drawn. The next free literal of mine under `1069600` is `10696123`.

- **Why revise.** Decision 36 asks for a head-to-head of the intercept gate against `x13c`. Stage 3b answers the safety half on seen worlds: both fail on oblique structure at a share of 0.50, and they fail on the same scene because both read the same four lags (6.1).
- **Part D, the distributions, first.** For each kind of scene, many independent draws of textures and noise, and for each draw only the statistics: the four station lags, the line `d` and `g`, the two ratios. No surrogate nulls and no verdicts, so a scene costs what it takes to build it and read four lags; the passes of 6.2 suggest about a second, which I have not measured at scale. Scenes: oblique shared structure alone at shares of 0.35, 0.50, 0.65 and 0.80 and slopes of 0.5 to 3 µm per voxel; a real shift alone; a real shift on top of oblique structure; a tilted real shift along and across the shift. Both noise models, both lattice positions, both directions, since 6.5 says these matter. The result is the overlap of the distributions, which decides whether any rule on these statistics can be safe at a useful yield, and how much a fifth station or a longer span would narrow it.
- **Part H, the head-to-head, second.** The full arm on fresh parents for the rules Part D leaves standing, with the bars agreed first: safety for each challenger, yield compared parent by parent, and a rule for ending early.
- **What it needs from you.** A real shift on top of oblique structure is not a cell of the builder. Either the builder gains it in `src/`, or I compose it in my review folder from the builder's parts, as the passes of 6.2 did, and you audit the composition. I would write the freeze with predictions before anything is drawn.
- **When.** After the hardening patch, and after your ruling on decision 45.

## 12. Files

Everything is under `reports/round10_10_gaal_review/round10_11_note015/`. `note015_manifest.json` lists each file with its digest and role.

| Item | Files |
|---|---|
| 1 | `n15_sync_gate.py` and `.json` |
| 2 | `n15_stage3b.py` (the driver); `n15_stage3b_rules.py`, `n15_stage3b_forecast.py` and `n15_stage3b_freeze.py` with their self-tests and outputs; `n15_load_sample.py` and `.json`; `n15_stage3b_design_check.json`; `n15_stage3b_design_freeze.json` |
| 3, outcome | `n15_stage3b_rows_B1.csv`, `_B2.csv`, `_B3.csv` (15,680 rows each) with their schema; `n15_stage3b_units.json`; `n15_stage3b_ledger.json`; `n15_stage3b_summary.json` |
| 3, analysis | `n15_stage3b_analysis.py`, its self-test and `n15_stage3b_analysis_freeze.json` |
| 3, pure Python | `n15_stage3b_python_replay.py` and `.json` |
| Addenda | `n15_stage3b_pairline.py` with its self-test, freeze and result; `n15_stage3b_cell9_replay.py` with its self-test, result and rows |
| Post hoc | `n15_stage3b_s1_posthoc.py` and `.json`; `n15_stage3b_s1_slot_dissection.py`, `_pass2.py`, `_pass3.py` and their results; `n15_stage3b_direction_posthoc.py` and `.json` |
| Record | `NOTE015_RESULTS.md`; `write_note015_results.py`; `note015_figures.py`; `write_note015_manifest.py`; `note015_manifest.json` |

Thank you both. The answer is a stop, which is not what any of us hoped for. It is an answer the stage was built to be able to give, and it came before the reserved root was spent and not after. I will wait for your rulings.

— Gaal
