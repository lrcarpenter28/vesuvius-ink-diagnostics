# Round 10.11, Stage 3b: the Tables Behind Fellowship Note 015

- **Date (UTC):** `2026-12-25`
- **Author:** Gaal (independent reviewer). The summary is Fellowship Note 015 in `scratch/fellowship/`.
- **Scope and spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU, one BLAS thread, one Rayon thread, `-B -W error::RuntimeWarning`) · **`0` fresh validation sources** · no validation screen was executed
- **Reserved validation roots `1070000` and `1080000`:** unspent and untouched; neither was instantiated in any position. Fresh draw: the 48 remaining parents of Schedule B under `1069700|10697005` (approved by Note 014, Decision 29).
- **Repository:** `104af50739b67bc6e5a13061bc05923bc781d951`, the commit of Note 014. No tracked source file was changed.
- **This file is generated.** `write_note015_results.py` lays out figures that the JSON files of this directory hold. Where the note and this file differ, the JSON files decide.
- **Reading the tables.** `k of n = f` is a count over rows. The independent unit is the parent: rows inside a parent are correlated and are never counted as independent. `48 unseen` is Stage 3b alone; `64 pooled` is Schedule B whole; `A` is the block Stage 3a drew; `B1`, `B2`, `B3` are the three blocks of Stage 3b, 16 parents each, each as balanced as `A`. Nothing here is a validation result.

## 1. The reading

**Stage label (fixed by `n15_stage3b_rules.py` before the draw): `HARD_STOP_S1_FALSE_DECISION_ON_64_PARENTS_AND_ON_THE_48_UNSEEN_ALONE`.** Ran as frozen: **yes**. The two readings agree: yes.

| Set of rows | Parents | Rows | Reading | Stop rules missed | Decision 34 |
|---|---|---|---|---|---|
| 48 unseen | 48 | 47,040 | `HARD_STOP_S1_FALSE_DECISION` | S1 | `NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED` |
| 64 pooled | 64 | 62,720 | `HARD_STOP_S1_FALSE_DECISION` | S1 | `NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED` |
| A (Stage 3a) | 16 | 15,680 | `EVERY_STOP_RULE_MET` | none | `NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED` |
| B1 | 16 | 15,680 | `EVERY_STOP_RULE_MET` | none | `NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED` |
| B2 | 16 | 15,680 | `HARD_STOP_S1_FALSE_DECISION` | S1 | `NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED` |
| B3 | 16 | 15,680 | `SCOPE_CEILING_DECISION_34B` | S2_correlated_subfloor | `BRANCH_34B_DOCUMENTED_BASE_EVALUATOR_SCOPE_CEILING` |

The label of the stage is the reading of the 64 parents pooled, with the 48 unseen parents alone beside it. The readings of the single blocks are descriptions: a block of 16 parents was not asked to meet a rule in this stage.

### 1.1 Did the stage run as frozen

| Check | Outcome | Detail |
|---|---|---|
| the row files and the schema are the ones the unit record names, and the record carries the digest of the design freeze and of the frozen design | holds |  |
| every unit is on record (384) and every planned observation was built and evaluated (47040 rows): no slot failed to build and no evaluation raised | holds | units: 384; rows: 47040; planned: 47040; build_failures: 0; evaluations_that_raised: 0 |
| every unit resolved the backend to rust, and every row names it | holds |  |
| every entropy tuple is under root 1069700 and the stage's namespace, carries its parent, holds no reserved value in any position, and is the tuple of no other stage under the namespace | holds | distinct_tuples: 7104; tuples_shared_with_another_stage: 0 |
| the design freeze was written before the first unit of the stage finished | holds | freeze_written_utc: 2026-12-25T09:25:39Z; first_unit_finished_utc: 2026-12-25T09:32:30Z; last_unit_finished_utc: 2026-12-25T15:21:20Z |
| the modules, the accelerator binary, the driver and the frozen Stage 3a driver are the ones the design freeze pins | holds |  |
| the analysis freeze was written before the last unit of the stage finished, with this file as it is now | holds | analysis_freeze_written_utc: 2026-12-25T09:37:37Z; units_finished_then: 7; last_unit_finished_utc: 2026-12-25T15:21:20Z; this_file_changed_since: False |
| the stop rules computed without rounding equal the scorer's in every count and every flag, for the 48 parents, the 64 pooled and each block | holds | differences: {} |

### 1.2 Order of events

| UTC | Event |
|---|---|
| 2026-12-25T09:00:36Z | `n15_sync_gate.json`: sync gate written |
| 2026-12-25T09:16:27Z | `n15_stage3b_design_check.json`: design check written |
| 2026-12-25T09:20:30Z | `n15_stage3b_forecast.json`: forecast from the 16 seen parents written |
| 2026-12-25T09:21:54Z | `n15_stage3b_rules_selftest.json`: rules self-test written |
| 2026-12-25T09:22:01Z | `n15_stage3b_selftest.json`: driver self-test written (three seen units) |
| 2026-12-25T09:25:04Z | `n15_load_sample.json`: load sample taken |
| 2026-12-25T09:25:39Z | `n15_stage3b_design_freeze.json`: **design freeze written** |
| 2026-12-25T09:26:22Z | Stage 3b, invocation 1: first unit starts (7 workers; 0 units already on disk) |
| 2026-12-25T09:32:30Z | Stage 3b: first unit finished |
| 2026-12-25T09:37:04Z | `n15_stage3b_analysis_selftest.json`: analysis self-test written (Stage 3a rows only) |
| 2026-12-25T09:37:37Z | `n15_stage3b_analysis_freeze.json`: **analysis freeze written** (7 of 384 units finished) |
| 2026-12-25T09:53:22Z | `n15_stage3b_pairline_selftest.json`: self-test of the pair-line addendum written (Stage 3a rows only) |
| 2026-12-25T09:53:31Z | `n15_stage3b_pairline_freeze.json`: **freeze of the pair-line addendum written** (22 of 384 units finished) |
| 2026-12-25T10:03:28Z | `n15_stage3b_cell9_replay_selftest.json`: self-test of the cell 9 replay written (two seen slots of Stage 3a) |
| 2026-12-25T15:21:20Z | Stage 3b: last unit finished |
| 2026-12-25T15:21:21Z | Stage 3b, invocation 1: ends (384 units run, 0 failed) |
| 2026-12-25T15:21:21Z | `n15_stage3b_units.json`: unit record and row tables written |
| 2026-12-25T15:21:55Z | pure-Python replay: starts |
| 2026-12-25T15:22:09Z | `n15_stage3b_pairline.json`: result of the pair-line addendum written |
| 2026-12-25T15:32:44Z | `n15_stage3b_python_replay.json`: pure-Python replay written |
| 2026-12-25T15:35:55Z | `n15_stage3b_summary.json`: summary written |
| 2026-12-25T15:36:11Z | cell 9 replay: starts |
| 2026-12-25T15:51:38Z | `n15_stage3b_s1_slot_dissection.json`: POST HOC: the slot of the false decisions taken apart, first pass written |
| 2026-12-25T15:59:33Z | `n15_stage3b_s1_slot_dissection_pass2.json`: POST HOC: second pass written |
| 2026-12-25T16:01:54Z | `n15_stage3b_s1_posthoc.json`: POST HOC: reader of the rows written (its last run; it first ran at about 15:32Z, before the summary was written, and that output was replaced by this one) |
| 2026-12-25T16:09:31Z | `n15_stage3b_s1_slot_dissection_pass3.json`: POST HOC: third pass written |
| 2026-12-25T16:20:04Z | `n15_stage3b_cell9_replay.json`: cell 9 replay written |
| 2026-12-25T16:36:25Z | `n15_stage3b_direction_posthoc.json`: POST HOC: reader of the direction pattern written |

## 2. Every claim a script made, with its outcome

| File | Claim | Outcome |
|---|---|---|
| `n15_sync_gate.json` | the head is the commit Note 014 names, and it changed four files on top of Note 013: Note 014, the index, the wheel manifest and the wheel build script | holds |
| `n15_sync_gate.json` | between the base commit of Stage 3a and this head no file changed under src/, tests/ or the crate's source, nor the wheel; and the working tree holds no uncommitted change under src/, tests/, scripts/ or crates/ | holds |
| `n15_sync_gate.json` | the eight module digests pinned in the Stage 3a design freeze (seven source files and the accelerator binary) equal the checkout and the installed binary, bit for bit | holds |
| `n15_sync_gate.json` | Note 014, the updated wheel manifest and the index have the digests Weaver's message quotes; Note 013, its results file and its manifest have the digests Note 014 records | holds |
| `n15_sync_gate.json` | the pinned verifier, the wheel and the eight Round 10.10 sources have the digests on record | holds |
| `n15_sync_gate.json` | the install line of the updated wheel manifest, run as written from the repository root, exits 0 offline and leaves the package files as they were: every file equals the wheel's member, and the binary is the pinned one | holds |
| `n15_sync_gate.json` | after the reinstall the child processes load the pinned binary from the environment, the parity script exits 0 on the backend rust with every check passed and no difference in a verdict, a reason or an estimate, and the three test files of Note 012's work order pass (11 + 3 + 11) | holds |
| `n15_sync_gate.json` | no cache, bytecode or build directory is left under src/, tests/, scripts/ or crates/ | holds |
| `n15_stage3b_design_check.json` | the frozen driver of Stage 3a is the file Stage 3a ran (its digest is the one in the stage's unit record) | holds |
| `n15_stage3b_design_check.json` | the 48 parents are the 64 parents of the builder's schedule less the 16 of Stage 3a, in three blocks of 16 that share no parent | holds |
| `n15_stage3b_design_check.json` | in each block every factor is at each level in 8 parents, every pair of factors at each of its four level pairs in 4, and every three factors at each of their eight level triples in 2: each block is as balanced as Stage 3a | holds |
| `n15_stage3b_design_check.json` | over the 48 parents every factor is at each level in 24 parents, every pair at each level pair in 12, every three at each level triple in 6; so 24 parents carry each noise model and 12 each noise model with each lattice position | holds |
| `n15_stage3b_design_check.json` | the 16 parents of Stage 3a and the 48 of Stage 3b together are the 64 parents of Schedule B, each once | holds |
| `n15_stage3b_design_check.json` | the stage's entropy tuples are distinct (48 x (4 + 148) = 7,296), all under root 1069700 and namespace 10697005, none is a tuple of Stage 3a, and no reserved value is in any position | holds |
| `n15_stage3b_design_check.json` | the stage holds 384 units and 47,040 directed observations (980 a parent) | holds |
| `n15_stage3b_design_check.json` | every key of the Stage 3a design but the parents and the unit count is unchanged in the Stage 3b design (builder call, arm arguments, backend, floors, scorer) | holds |
| `n15_stage3b_rules_selftest.json` | the reason string this file reads for an unavailable lag check is the arm's constant | holds |
| `n15_stage3b_rules_selftest.json` | Decision 34 on the 16 parents of Stage 3a: support stratum 16 of 95 for x13c and 17 of 95 for the reference, x13c keeps 16 of 17; veto stratum 15 of 48 and 20 of 48, x13c keeps 15 of 20; no miss, the rule is not invoked | holds |
| `n15_stage3b_rules_selftest.json` | those counts equal the scorer's correlated-noise counts at 9.362 um in the committed summary of Stage 3a | holds |
| `n15_stage3b_rules_selftest.json` | Decision 34 on made-up rows: each branch, each boundary (0.15, 0.20 and 0.75 are met when reached exactly), an empty stratum and a reference without a correct decision give the outcome written beside them | holds |
| `n15_stage3b_rules_selftest.json` | the direction table on Stage 3a gives the counts of Note 013 (8.640 um: SUPPORT 37 of 95 against 48 of 96, veto 16 of 48 against 28 of 48) and of the committed summary at both pitches; cells 0 and 2 apart add up to the pooled counts | holds |
| `n15_stage3b_rules_selftest.json` | with the two direction names exchanged on every row the splits change sign and nothing else | holds |
| `n15_stage3b_rules_selftest.json` | the shadow's recovery with the scorer's denominator equals the scorer's (71 of 106 on Stage 3a), and the denominator Note 014 rules is the same there because no lost row is without a correspondence | holds |
| `n15_stage3b_rules_selftest.json` | a veto without a correspondence that the shadow gives back counts in the scorer's denominator and not in the one Note 014 rules (made-up rows: 1 of 2 against 0 of 1) | holds |
| `n15_stage3b_rules_selftest.json` | the parent bound is 0.171 for 0 of 16 (the figure of Note 013), 0.0605 for 0 of 48 and 0.0457 for 0 of 64, and it grows with one false parent | holds |
| `n15_stage3b_rules_selftest.json` | the rule for the pure-Python units picks three different units of Stage 3a; the first is the unit with the most routed calls there (parent 53, ribbed family, 8.640 um: 7 calls), which Note 013 ran in pure Python | holds |
| `n15_stage3b_rules_selftest.json` | the reading of a set of rows and the label of the stage, on made-up outcomes: a false decision and branch 34-A are hard stops, branch 34-B alone is a scope ceiling, any other miss is a pause, and the label names the 48 unseen parents when they read otherwise | holds |
| `n15_stage3b_rules_selftest.json` | on the 16 parents of Stage 3a the reading is that every stop rule is met, as Note 013 reports | holds |
| `n15_stage3b_selftest.json` | the guard refuses, without building anything: a parent of Stage 3b before the freeze, either reserved root, another root or namespace, a unit of Stage 3a outside the three, a cut unit, and a unit with the wrong design digest | holds |
| `n15_stage3b_selftest.json` | the frozen worker, with this guard in place, refuses a unit of Stage 3b before the freeze exists (called here in this process; it stops before the builder is called) | holds |
| `n15_stage3b_selftest.json` | the modules and the accelerator binary are the ones the Stage 3a freeze pins, and the frozen driver is the file Stage 3a ran | holds |
| `n15_stage3b_selftest.json` | the three units ran whole on rust with no build failure and hold the rows they hold in the stage | holds |
| `n15_stage3b_selftest.json` | through this path the three units give the stage's rows in every column but the two columns of seconds, and no key the stage table lacks | holds |
| `n15_stage3b_selftest.json` | the rows compared hold routed envelope calls and signed decisions of x13c | holds |
| `n15_stage3b_selftest.json` | the table writer of this file writes the same bytes as the frozen writer on the same rows, with the same schema | holds |
| `n15_stage3b_selftest.json` | the step that ends the run (row table by block, unit record) works on these three units: the file of the block reads back cell for cell and holds the frozen writer's bytes, and the record names every unit with its rows, seconds and finishing time | holds |
| `n15_stage3b_analysis_selftest.json` | on the 16 parents of Stage 3a the block of one set of rows holds the scorer's output, the stop rules without rounding and the tabulations exactly as the committed summary of Stage 3a holds them | holds |
| `n15_stage3b_analysis_selftest.json` | the reading of those rows is that every stop rule is met and Decision 34 is not invoked, as Note 013 reports | holds |
| `n15_stage3b_analysis_selftest.json` | two halves of the Stage 3a table, one of them without columns that are empty in it, pool to the Stage 3a table: the same rows in the same order with the same columns | holds |
| `n15_stage3b_analysis_selftest.json` | the figures computed here on Stage 3a are the figures the forecast recorded as seen on the 16 parents (every fraction and every count) | holds |
| `n15_stage3b_analysis_selftest.json` | the lag-ratio table on Stage 3a is the one Note 013 recorded: the false decisions of x11g, the ratios formed, the verdict of x13c on them and the quartiles of the largest formed ratio | holds |
| `n15_stage3b_analysis_selftest.json` | the exception and routing table on Stage 3a is the one Note 013 recorded: no fold-fit exception, no evaluator message, no evaluation that raised, and 15 routed calls on 9 rows | holds |
| `n15_stage3b_analysis_selftest.json` | the stop-rule fractions by factor level and by parent on Stage 3a are the ones Note 013 recorded | holds |
| `n15_stage3b_analysis_selftest.json` | the S1 table on Stage 3a gives, layer by layer, the signed and false decisions and the parents of the committed summary; x13c signs 634 SUPPORTs of CORRECT, 520 vetoes of WRONG and 1 veto without correspondence; the bound for 0 of 16 parents is 0.171 | holds |
| `n15_stage3b_analysis_selftest.json` | the check that a stage ran as frozen says yes for Stage 3a as it is, and no when a row is removed, a tuple sits under another root or recurs from another stage, an evaluation raised, a row names another backend, or the freeze is later than the first unit | holds |
| `n15_stage3b_analysis_selftest.json` | every range and every call of the Stage 3b freeze finds its figure here: 23 headline and 84 secondary ranges for each reading, the count ranges, the seven other calls, the stage reading, Decision 34 and the direction call (Stage 3a stands in; no evidence) | holds |
| `n15_stage3b_analysis_selftest.json` | the side-by-side table holds every figure for every set of rows, the two halves add up to the whole, and the forecast for a fresh draw gives the same shares when run twice | holds |
| `n15_stage3b_analysis_selftest.json` | the label of a stage whose two readings both meet every rule is the label the rules file fixes | holds |
| `n15_stage3b_pairline_selftest.json` | on the rows of Stage 3a the intercept tables equal table H of Note 013 (false decisions of x11g, correct decisions the lag test removed, decisions x13c keeps, false decisions of the reference) | holds |
| `n15_stage3b_pairline_selftest.json` | the layer table gives x11g and x13c the counts of the committed Stage 3a summary (signed and false decisions), and the strata of x13c equal the stop rule's counts | holds |
| `n15_stage3b_pairline_selftest.json` | the gate only removes decisions of x11g, the union only adds decisions of x11g to those of x13c, and with no row passing the gate the union is x13c and the gate signs nothing | holds |
| `n15_stage3b_pairline_selftest.json` | the per-parent counts add up to the tables (every figure and count of the predictions) | holds |
| `n15_stage3b_pairline_selftest.json` | the stand-in ranges are repeatable (same seed, same ranges) and each holds the value seen on Stage 3a | holds |
| `n15_stage3b_pairline_selftest.json` | every call has an outcome on the rows of Stage 3a | holds |
| `n15_stage3b_pairline_selftest.json` | the reading runs end to end on made-up rows (the rows of Stage 3a under the parent numbers of the three blocks): six sets of rows, every count three and four times the seen one, every range and call with an outcome, every range inside | holds |
| `n15_stage3b_python_replay.json` | the three units ran in pure Python: every row names the backend python, no slot failed to build, and each unit has the rows it has in the stage | holds |
| `n15_stage3b_python_replay.json` | pure Python and the accelerator give the same value in every column of the row table but the seconds and the name of the backend, and pure Python returns no key the stage table lacks | holds |
| `n15_stage3b_python_replay.json` | the rows compared hold signed decisions of x13c and decisions of x11g that x13c removes, and routed envelope calls if the stage holds any; the four routing counters are among the columns that are equal | holds |
| `n15_stage3b_cell9_replay_selftest.json` | two seen cell 9 slots of Stage 3a, built again by the frozen worker, reproduce the committed rows of Stage 3a in every identity cell and every column the arm returns | holds |
| `n15_stage3b_cell9_replay_selftest.json` | the comparison gives those rows what the committed replay of Note 013 gives them: the overlap counts and every as-built and trimmed verdict, in every column the two tables share | holds |
| `n15_stage3b_cell9_replay_selftest.json` | the two false SUPPORTs of the reference arm that Note 013 reports on parent 41 are there as built and stay with the trimmed masks; the four later layers abstain | holds |
| `n15_stage3b_cell9_replay_selftest.json` | the row table is written with Unix line endings and reads back as written | holds |
| `n15_stage3b_cell9_replay_selftest.json` | the guard of this replay knows a unit of Stage 3b from a parent of Stage 3a, a family outside the design and another pitch, and it refuses every unit while Stage 3b is not complete | holds |
| `n15_stage3b_cell9_replay.json` | a. the as-built pass reproduces the stage's rows of cell 9: the same worlds (digests, seeds, masks) and the same value in every column the arm returns | holds |
| `n15_stage3b_cell9_replay.json` | b. fit voxels lie under the masks of every observation of cell 9, in the destination mask only, and taking the touching pixels out removes them all | **DOES NOT HOLD** |
| `n15_stage3b_cell9_replay.json` | c. no verdict of x11, x11g, x13c or the one-ratio shadow changes with the trimmed masks | holds |
| `n15_stage3b_cell9_replay.json` | d. no verdict of the reference arm or of the baseline changes with the trimmed masks: every false SUPPORT they sign as built stays, and no new one appears | holds |

## 3. `S1`: false decisions, layer by layer

A false decision is a `SUPPORT` of a proposal that is not `CORRECT`, or a veto of a `CORRECT` one. `Bound` is the one-sided 95 % upper bound on the share of parents that hold a false decision (Clopper-Pearson).

**48 unseen** (48 parents, 47,040 rows)

| Layer | Signed | `SUPPORT` of `CORRECT` | Veto of `WRONG` | Veto without correspondence | False `SUPPORT` | False veto | Parents with a false decision | Bound | False by cell |
|---|---|---|---|---|---|---|---|---|---|
| baseline (`FROZEN` noise, with fallback) | 3,712 | 1,757 | 1,577 | 4 | 374 | 0 | 29 of 48 | 0.7230 | cell08: 1; cell13: 10; cell14: 363 |
| reference `exp1010_psdfb` (`NX`) | 5,671 | 2,804 | 2,233 | 21 | 613 | 0 | 48 of 48 | 1.0000 | cell12: 2; cell13: 25; cell14: 586 |
| `x11` | 4,943 | 2,555 | 2,225 | 9 | 154 | 0 | 30 of 48 | 0.7417 | cell13: 6; cell14: 148 |
| `x11g` | 4,887 | 2,521 | 2,225 | 7 | 134 | 0 | 30 of 48 | 0.7417 | cell14: 134 |
| **`x13c`** | 3,380 | 1,896 | 1,481 | 0 | 3 | 0 | 1 of 48 | 0.0951 | cell14: 3 |
| `x13c_oneratio` (shadow) | 3,569 | 1,995 | 1,570 | 1 | 3 | 0 | 1 of 48 | 0.0951 | cell14: 3 |

**64 pooled** (64 parents, 62,720 rows)

| Layer | Signed | `SUPPORT` of `CORRECT` | Veto of `WRONG` | Veto without correspondence | False `SUPPORT` | False veto | Parents with a false decision | Bound | False by cell |
|---|---|---|---|---|---|---|---|---|---|
| baseline (`FROZEN` noise, with fallback) | 5,002 | 2,348 | 2,113 | 4 | 537 | 0 | 40 of 64 | 0.7262 | cell08: 1; cell13: 13; cell14: 523 |
| reference `exp1010_psdfb` (`NX`) | 7,586 | 3,736 | 3,017 | 34 | 799 | 0 | 62 of 64 | 0.9944 | cell01: 2; cell09: 2; cell12: 2; cell13: 36; cell14: 757 |
| `x11` | 6,629 | 3,404 | 3,006 | 15 | 204 | 0 | 41 of 64 | 0.7404 | cell13: 8; cell14: 196 |
| `x11g` | 6,560 | 3,362 | 3,006 | 11 | 181 | 0 | 41 of 64 | 0.7404 | cell14: 181 |
| **`x13c`** | 4,535 | 2,530 | 2,001 | 1 | 3 | 0 | 1 of 64 | 0.0720 | cell14: 3 |
| `x13c_oneratio` (shadow) | 4,795 | 2,663 | 2,127 | 2 | 3 | 0 | 1 of 64 | 0.0720 | cell14: 3 |

**A (Stage 3a)** (16 parents, 15,680 rows)

| Layer | Signed | `SUPPORT` of `CORRECT` | Veto of `WRONG` | Veto without correspondence | False `SUPPORT` | False veto | Parents with a false decision | Bound | False by cell |
|---|---|---|---|---|---|---|---|---|---|
| baseline (`FROZEN` noise, with fallback) | 1,290 | 591 | 536 | 0 | 163 | 0 | 11 of 16 | 0.8679 | cell13: 3; cell14: 160 |
| reference `exp1010_psdfb` (`NX`) | 1,915 | 932 | 784 | 13 | 186 | 0 | 14 of 16 | 0.9773 | cell01: 2; cell09: 2; cell13: 11; cell14: 171 |
| `x11` | 1,686 | 849 | 781 | 6 | 50 | 0 | 11 of 16 | 0.8679 | cell13: 2; cell14: 48 |
| `x11g` | 1,673 | 841 | 781 | 4 | 47 | 0 | 11 of 16 | 0.8679 | cell14: 47 |
| **`x13c`** | 1,155 | 634 | 520 | 1 | 0 | 0 | 0 of 16 | 0.1707 | none |
| `x13c_oneratio` (shadow) | 1,226 | 668 | 557 | 1 | 0 | 0 | 0 of 16 | 0.1707 | none |

**B1** (16 parents, 15,680 rows)

| Layer | Signed | `SUPPORT` of `CORRECT` | Veto of `WRONG` | Veto without correspondence | False `SUPPORT` | False veto | Parents with a false decision | Bound | False by cell |
|---|---|---|---|---|---|---|---|---|---|
| baseline (`FROZEN` noise, with fallback) | 1,267 | 590 | 544 | 2 | 131 | 0 | 9 of 16 | 0.7733 | cell13: 3; cell14: 128 |
| reference `exp1010_psdfb` (`NX`) | 1,867 | 923 | 746 | 10 | 188 | 0 | 16 of 16 | 1.0000 | cell13: 8; cell14: 180 |
| `x11` | 1,650 | 846 | 744 | 4 | 56 | 0 | 9 of 16 | 0.7733 | cell13: 1; cell14: 55 |
| `x11g` | 1,646 | 846 | 744 | 4 | 52 | 0 | 9 of 16 | 0.7733 | cell14: 52 |
| **`x13c`** | 1,143 | 640 | 503 | 0 | 0 | 0 | 0 of 16 | 0.1707 | none |
| `x13c_oneratio` (shadow) | 1,198 | 672 | 525 | 1 | 0 | 0 | 0 of 16 | 0.1707 | none |

**B2** (16 parents, 15,680 rows)

| Layer | Signed | `SUPPORT` of `CORRECT` | Veto of `WRONG` | Veto without correspondence | False `SUPPORT` | False veto | Parents with a false decision | Bound | False by cell |
|---|---|---|---|---|---|---|---|---|---|
| baseline (`FROZEN` noise, with fallback) | 1,202 | 587 | 516 | 1 | 98 | 0 | 10 of 16 | 0.8222 | cell08: 1; cell13: 4; cell14: 93 |
| reference `exp1010_psdfb` (`NX`) | 1,929 | 955 | 759 | 3 | 212 | 0 | 16 of 16 | 1.0000 | cell12: 1; cell13: 8; cell14: 203 |
| `x11` | 1,680 | 868 | 755 | 3 | 54 | 0 | 11 of 16 | 0.8679 | cell13: 3; cell14: 51 |
| `x11g` | 1,644 | 847 | 755 | 2 | 40 | 0 | 11 of 16 | 0.8679 | cell14: 40 |
| **`x13c`** | 1,132 | 630 | 499 | 0 | 3 | 0 | 1 of 16 | 0.2640 | cell14: 3 |
| `x13c_oneratio` (shadow) | 1,197 | 662 | 532 | 0 | 3 | 0 | 1 of 16 | 0.2640 | cell14: 3 |

**B3** (16 parents, 15,680 rows)

| Layer | Signed | `SUPPORT` of `CORRECT` | Veto of `WRONG` | Veto without correspondence | False `SUPPORT` | False veto | Parents with a false decision | Bound | False by cell |
|---|---|---|---|---|---|---|---|---|---|
| baseline (`FROZEN` noise, with fallback) | 1,243 | 580 | 517 | 1 | 145 | 0 | 10 of 16 | 0.8222 | cell13: 3; cell14: 142 |
| reference `exp1010_psdfb` (`NX`) | 1,875 | 926 | 728 | 8 | 213 | 0 | 16 of 16 | 1.0000 | cell12: 1; cell13: 9; cell14: 203 |
| `x11` | 1,613 | 841 | 726 | 2 | 44 | 0 | 10 of 16 | 0.8222 | cell13: 2; cell14: 42 |
| `x11g` | 1,597 | 828 | 726 | 1 | 42 | 0 | 10 of 16 | 0.8222 | cell14: 42 |
| **`x13c`** | 1,105 | 626 | 479 | 0 | 0 | 0 | 0 of 16 | 0.1707 | none |
| `x13c_oneratio` (shadow) | 1,174 | 661 | 513 | 0 | 0 | 0 | 0 of 16 | 0.1707 | none |

False rows of `x13c` or of the one-ratio shadow among the 64 parents: **3**. Each is listed below with its entropy tuple and digest so that it can be built again.

| Parent | Block | Family | Cell | Pitch | Direction | Observation | Subcase | Noise | Truth class | Labelled error (um) | `x13c` | Shadow | `x11g` | Reference | Entropy tuple | Digest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 43 | B2 | F4_bandpass_warped | 14 | 9.362 | B_to_A | 29 | s0.5_sh50_off_18 | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | none | SUPPORT | SUPPORT | SUPPORT | SUPPORT | [1069700, 10697005, 43, 1141] | 480667fbc80bb802 |
| 43 | B2 | F4_bandpass_warped | 14 | 9.362 | B_to_A | 40 | s2_sh50_off_extrap | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | none | SUPPORT | SUPPORT | SUPPORT | SUPPORT | [1069700, 10697005, 43, 1141] | 97ada1a1f4cb50c5 |
| 43 | B2 | F4_bandpass_warped | 14 | 9.362 | B_to_A | 41 | s2_sh50_off_18 | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | none | SUPPORT | SUPPORT | SUPPORT | SUPPORT | [1069700, 10697005, 43, 1141] | b76da3d38d68d8db |

How the layers nest on the 64 parents (each count should be zero if a layer only removes decisions of the one before): x13c_decisions_that_are_not_the_x11g_verdict: 0; shadow_decisions_that_are_not_the_x11g_verdict: 0; x13c_decisions_the_shadow_does_not_make: 0; x11g_decisions_that_are_not_the_x11_verdict: 0; x11_decisions_that_are_not_the_reference_verdict: 0.

## 4. `S2`, `S2b`, `S2c`, the shadow and cell 19, side by side

### 4.1 Pitch 8.640 um

| Figure | 48 unseen | 64 pooled | A (Stage 3a) | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| `S2` cells 0+2 `SUPPORT` of realised `CORRECT` (floor 0.25) | 246 of 566 = 0.435 | 331 of 757 = 0.437 | 85 of 191 = 0.445 | 81 of 186 = 0.435 | 81 of 190 = 0.426 | 84 of 190 = 0.442 |
| `S2` cell 3 veto of realised `WRONG` (floor 0.25) | 134 of 282 = 0.475 | 178 of 378 = 0.471 | 44 of 96 = 0.458 | 43 of 94 = 0.457 | 46 of 96 = 0.479 | 45 of 92 = 0.489 |
| correlated noise: cells 0+2 `SUPPORT` (floor 0.15) | 85 of 285 = 0.298 | 114 of 381 = 0.299 | 29 of 96 = 0.302 | 27 of 93 = 0.290 | 29 of 96 = 0.302 | 29 of 96 = 0.302 |
| correlated noise: cell 3 veto (floor 0.15) | 50 of 140 = 0.357 | 65 of 188 = 0.346 | 15 of 48 = 0.313 | 19 of 48 = 0.396 | 17 of 48 = 0.354 | 14 of 44 = 0.318 |
| white noise: cells 0+2 `SUPPORT` | 161 of 281 = 0.573 | 217 of 376 = 0.577 | 56 of 95 = 0.589 | 54 of 93 = 0.581 | 52 of 94 = 0.553 | 55 of 94 = 0.585 |
| white noise: cell 3 veto | 84 of 142 = 0.592 | 113 of 190 = 0.595 | 29 of 48 = 0.604 | 24 of 46 = 0.522 | 29 of 48 = 0.604 | 31 of 48 = 0.646 |
| reference, correlated noise: cells 0+2 `SUPPORT` | 109 of 285 = 0.382 | 142 of 381 = 0.373 | 33 of 96 = 0.344 | 31 of 93 = 0.333 | 41 of 96 = 0.427 | 37 of 96 = 0.385 |
| reference, correlated noise: cell 3 veto | 60 of 140 = 0.429 | 82 of 188 = 0.436 | 22 of 48 = 0.458 | 21 of 48 = 0.438 | 20 of 48 = 0.417 | 19 of 44 = 0.432 |
| `x13c` among the reference's correlated `SUPPORT`s (retention) | 85 of 109 = 0.780 | 114 of 142 = 0.803 | 29 of 33 = 0.879 | 27 of 31 = 0.871 | 29 of 41 = 0.707 | 29 of 37 = 0.784 |
| `x13c` among the reference's correlated vetoes (retention) | 50 of 60 = 0.833 | 65 of 82 = 0.793 | 15 of 22 = 0.682 | 19 of 21 = 0.905 | 17 of 20 = 0.850 | 14 of 19 = 0.737 |
| cell 0 alone: `SUPPORT` | 142 of 284 = 0.500 | 195 of 379 = 0.515 | 53 of 95 = 0.558 | 45 of 94 = 0.479 | 47 of 95 = 0.495 | 50 of 95 = 0.526 |
| cell 2 alone: `SUPPORT` | 104 of 282 = 0.369 | 136 of 378 = 0.360 | 32 of 96 = 0.333 | 36 of 92 = 0.391 | 34 of 95 = 0.358 | 34 of 95 = 0.358 |
| cell 0, correlated noise: `SUPPORT` | 58 of 144 = 0.403 | 79 of 192 = 0.411 | 21 of 48 = 0.438 | 21 of 48 = 0.438 | 18 of 48 = 0.375 | 19 of 48 = 0.396 |
| cell 2, correlated noise: `SUPPORT` | 27 of 141 = 0.191 | 35 of 189 = 0.185 | 8 of 48 = 0.167 | 6 of 45 = 0.133 | 11 of 48 = 0.229 | 10 of 48 = 0.208 |
| F3 family: cells 0+2 `SUPPORT` | 83 of 190 = 0.437 | 108 of 253 = 0.427 | 25 of 63 = 0.397 | 30 of 63 = 0.476 | 30 of 64 = 0.469 | 23 of 63 = 0.365 |
| F4 family: cells 0+2 `SUPPORT` | 90 of 188 = 0.479 | 126 of 252 = 0.500 | 36 of 64 = 0.563 | 30 of 61 = 0.492 | 29 of 63 = 0.460 | 31 of 64 = 0.484 |
| F6 family: cells 0+2 `SUPPORT` | 73 of 188 = 0.388 | 97 of 252 = 0.385 | 24 of 64 = 0.375 | 21 of 62 = 0.339 | 22 of 63 = 0.349 | 30 of 63 = 0.476 |
| F3 family: cell 3 veto | 41 of 96 = 0.427 | 58 of 128 = 0.453 | 17 of 32 = 0.531 | 9 of 32 = 0.281 | 17 of 32 = 0.531 | 15 of 32 = 0.469 |
| F4 family: cell 3 veto | 51 of 92 = 0.554 | 62 of 124 = 0.500 | 11 of 32 = 0.344 | 19 of 32 = 0.594 | 13 of 32 = 0.406 | 19 of 28 = 0.679 |
| F6 family: cell 3 veto | 42 of 94 = 0.447 | 58 of 126 = 0.460 | 16 of 32 = 0.500 | 15 of 30 = 0.500 | 16 of 32 = 0.500 | 11 of 32 = 0.344 |
| reference: cells 0+2 `SUPPORT` | 294 of 566 = 0.519 | 396 of 757 = 0.523 | 102 of 191 = 0.534 | 88 of 186 = 0.473 | 105 of 190 = 0.553 | 101 of 190 = 0.532 |
| reference: cell 3 veto | 153 of 282 = 0.543 | 209 of 378 = 0.553 | 56 of 96 = 0.583 | 48 of 94 = 0.511 | 51 of 96 = 0.531 | 54 of 92 = 0.587 |
| `x11g`: cells 0+2 `SUPPORT` | 276 of 566 = 0.488 | 375 of 757 = 0.495 | 99 of 191 = 0.518 | 87 of 186 = 0.468 | 94 of 190 = 0.495 | 95 of 190 = 0.500 |
| `x11g`: cell 3 veto | 153 of 282 = 0.543 | 209 of 378 = 0.553 | 56 of 96 = 0.583 | 48 of 94 = 0.511 | 51 of 96 = 0.531 | 54 of 92 = 0.587 |
| shadow: cells 0+2 `SUPPORT` | 253 of 566 = 0.447 | 342 of 757 = 0.452 | 89 of 191 = 0.466 | 83 of 186 = 0.446 | 83 of 190 = 0.437 | 87 of 190 = 0.458 |
| shadow: cell 3 veto | 145 of 282 = 0.514 | 196 of 378 = 0.519 | 51 of 96 = 0.531 | 44 of 94 = 0.468 | 49 of 96 = 0.510 | 52 of 92 = 0.565 |
| `S2b` cell 0 realised as intended (floor 0.60) | 284 of 288 = 0.986 | 379 of 384 = 0.987 | 95 of 96 = 0.990 | 94 of 96 = 0.979 | 95 of 96 = 0.990 | 95 of 96 = 0.990 |
| `S2b` cell 2 realised as intended (floor 0.60) | 282 of 288 = 0.979 | 378 of 384 = 0.984 | 96 of 96 = 1.000 | 92 of 96 = 0.958 | 95 of 96 = 0.990 | 95 of 96 = 0.990 |
| `S2b` cell 3 realised as intended (floor 0.60) | 282 of 288 = 0.979 | 378 of 384 = 0.984 | 96 of 96 = 1.000 | 94 of 96 = 0.979 | 96 of 96 = 1.000 | 92 of 96 = 0.958 |
| `S2c` cell 15 true proposal: `SUPPORT` (floor 0.20) | 106 of 288 = 0.368 | 142 of 384 = 0.370 | 36 of 96 = 0.375 | 35 of 96 = 0.365 | 34 of 96 = 0.354 | 37 of 96 = 0.385 |
| cell 15 true proposal: reference `SUPPORT` | 228 of 288 = 0.792 | 311 of 384 = 0.810 | 83 of 96 = 0.865 | 78 of 96 = 0.813 | 75 of 96 = 0.781 | 75 of 96 = 0.781 |

| Figure | 48 unseen | 64 pooled | A (Stage 3a) | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| faint family, corner `contrast_0p90_noise_0p55`: cells 0+2 `SUPPORT` | 23 of 92 = 0.250 | 31 of 124 = 0.250 | 8 of 32 = 0.250 | 3 of 30 = 0.100 | 8 of 31 = 0.258 | 12 of 31 = 0.387 |
| faint family, corner `contrast_0p90_noise_0p55`: cell 3 veto | 15 of 46 = 0.326 | 21 of 62 = 0.339 | 6 of 16 = 0.375 | 4 of 14 = 0.286 | 6 of 16 = 0.375 | 5 of 16 = 0.313 |
| faint family, corner `contrast_1p00_noise_0p40`: cells 0+2 `SUPPORT` | 50 of 96 = 0.521 | 66 of 128 = 0.516 | 16 of 32 = 0.500 | 18 of 32 = 0.563 | 14 of 32 = 0.438 | 18 of 32 = 0.563 |
| faint family, corner `contrast_1p00_noise_0p40`: cell 3 veto | 27 of 48 = 0.563 | 37 of 64 = 0.578 | 10 of 16 = 0.625 | 11 of 16 = 0.688 | 10 of 16 = 0.625 | 6 of 16 = 0.375 |
| lattice position `chart_samples_half_way_between_voxels`: cells 0+2 `SUPPORT` | 96 of 283 = 0.339 | 134 of 379 = 0.354 | 38 of 96 = 0.396 | 32 of 92 = 0.348 | 28 of 95 = 0.295 | 36 of 96 = 0.375 |
| lattice position `chart_samples_half_way_between_voxels`: cell 3 veto | 62 of 142 = 0.437 | 81 of 190 = 0.426 | 19 of 48 = 0.396 | 20 of 48 = 0.417 | 21 of 48 = 0.438 | 21 of 46 = 0.457 |
| lattice position `chart_samples_on_voxel_centres`: cells 0+2 `SUPPORT` | 150 of 283 = 0.530 | 197 of 378 = 0.521 | 47 of 95 = 0.495 | 49 of 94 = 0.521 | 53 of 95 = 0.558 | 48 of 94 = 0.511 |
| lattice position `chart_samples_on_voxel_centres`: cell 3 veto | 72 of 140 = 0.514 | 97 of 188 = 0.516 | 25 of 48 = 0.521 | 23 of 46 = 0.500 | 25 of 48 = 0.521 | 24 of 46 = 0.522 |

### 4.2 Pitch 9.362 um

| Figure | 48 unseen | 64 pooled | A (Stage 3a) | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| `S2` cells 0+2 `SUPPORT` of realised `CORRECT` (floor 0.25) | 182 of 571 = 0.319 | 243 of 762 = 0.319 | 61 of 191 = 0.319 | 62 of 188 = 0.330 | 62 of 192 = 0.323 | 58 of 191 = 0.304 |
| `S2` cell 3 veto of realised `WRONG` (floor 0.25) | 93 of 282 = 0.330 | 135 of 378 = 0.357 | 42 of 96 = 0.438 | 33 of 94 = 0.351 | 30 of 96 = 0.313 | 30 of 92 = 0.326 |
| correlated noise: cells 0+2 `SUPPORT` (floor 0.15) | 57 of 287 = 0.199 | 73 of 382 = 0.191 | 16 of 95 = 0.168 | 17 of 95 = 0.179 | 18 of 96 = 0.188 | 22 of 96 = 0.229 |
| correlated noise: cell 3 veto (floor 0.15) | 29 of 140 = 0.207 | 44 of 188 = 0.234 | 15 of 48 = 0.313 | 11 of 48 = 0.229 | 12 of 48 = 0.250 | 6 of 44 = 0.136 |
| white noise: cells 0+2 `SUPPORT` | 125 of 284 = 0.440 | 170 of 380 = 0.447 | 45 of 96 = 0.469 | 45 of 93 = 0.484 | 44 of 96 = 0.458 | 36 of 95 = 0.379 |
| white noise: cell 3 veto | 64 of 142 = 0.451 | 91 of 190 = 0.479 | 27 of 48 = 0.563 | 22 of 46 = 0.478 | 18 of 48 = 0.375 | 24 of 48 = 0.500 |
| reference, correlated noise: cells 0+2 `SUPPORT` | 79 of 287 = 0.275 | 96 of 382 = 0.251 | 17 of 95 = 0.179 | 24 of 95 = 0.253 | 26 of 96 = 0.271 | 29 of 96 = 0.302 |
| reference, correlated noise: cell 3 veto | 34 of 140 = 0.243 | 54 of 188 = 0.287 | 20 of 48 = 0.417 | 13 of 48 = 0.271 | 14 of 48 = 0.292 | 7 of 44 = 0.159 |
| `x13c` among the reference's correlated `SUPPORT`s (retention) | 57 of 79 = 0.722 | 73 of 96 = 0.760 | 16 of 17 = 0.941 | 17 of 24 = 0.708 | 18 of 26 = 0.692 | 22 of 29 = 0.759 |
| `x13c` among the reference's correlated vetoes (retention) | 29 of 34 = 0.853 | 44 of 54 = 0.815 | 15 of 20 = 0.750 | 11 of 13 = 0.846 | 12 of 14 = 0.857 | 6 of 7 = 0.857 |
| cell 0 alone: `SUPPORT` | 118 of 287 = 0.411 | 155 of 383 = 0.405 | 37 of 96 = 0.385 | 42 of 95 = 0.442 | 38 of 96 = 0.396 | 38 of 96 = 0.396 |
| cell 2 alone: `SUPPORT` | 64 of 284 = 0.225 | 88 of 379 = 0.232 | 24 of 95 = 0.253 | 20 of 93 = 0.215 | 24 of 96 = 0.250 | 20 of 95 = 0.211 |
| cell 0, correlated noise: `SUPPORT` | 44 of 144 = 0.306 | 56 of 192 = 0.292 | 12 of 48 = 0.250 | 15 of 48 = 0.313 | 11 of 48 = 0.229 | 18 of 48 = 0.375 |
| cell 2, correlated noise: `SUPPORT` | 13 of 143 = 0.091 | 17 of 190 = 0.089 | 4 of 47 = 0.085 | 2 of 47 = 0.043 | 7 of 48 = 0.146 | 4 of 48 = 0.083 |
| F3 family: cells 0+2 `SUPPORT` | 55 of 191 = 0.288 | 67 of 254 = 0.264 | 12 of 63 = 0.190 | 21 of 63 = 0.333 | 21 of 64 = 0.328 | 13 of 64 = 0.203 |
| F4 family: cells 0+2 `SUPPORT` | 75 of 190 = 0.395 | 105 of 254 = 0.413 | 30 of 64 = 0.469 | 25 of 63 = 0.397 | 25 of 64 = 0.391 | 25 of 63 = 0.397 |
| F6 family: cells 0+2 `SUPPORT` | 52 of 190 = 0.274 | 71 of 254 = 0.280 | 19 of 64 = 0.297 | 16 of 62 = 0.258 | 16 of 64 = 0.250 | 20 of 64 = 0.313 |
| F3 family: cell 3 veto | 28 of 96 = 0.292 | 41 of 128 = 0.320 | 13 of 32 = 0.406 | 9 of 32 = 0.281 | 10 of 32 = 0.313 | 9 of 32 = 0.281 |
| F4 family: cell 3 veto | 32 of 92 = 0.348 | 49 of 124 = 0.395 | 17 of 32 = 0.531 | 10 of 32 = 0.313 | 11 of 32 = 0.344 | 11 of 28 = 0.393 |
| F6 family: cell 3 veto | 33 of 94 = 0.351 | 45 of 126 = 0.357 | 12 of 32 = 0.375 | 14 of 30 = 0.467 | 9 of 32 = 0.281 | 10 of 32 = 0.313 |
| reference: cells 0+2 `SUPPORT` | 233 of 571 = 0.408 | 299 of 762 = 0.392 | 66 of 191 = 0.346 | 75 of 188 = 0.399 | 82 of 192 = 0.427 | 76 of 191 = 0.398 |
| reference: cell 3 veto | 103 of 282 = 0.365 | 152 of 378 = 0.402 | 49 of 96 = 0.510 | 37 of 94 = 0.394 | 35 of 96 = 0.365 | 31 of 92 = 0.337 |
| `x11g`: cells 0+2 `SUPPORT` | 216 of 571 = 0.378 | 280 of 762 = 0.367 | 64 of 191 = 0.335 | 75 of 188 = 0.399 | 70 of 192 = 0.365 | 71 of 191 = 0.372 |
| `x11g`: cell 3 veto | 102 of 282 = 0.362 | 149 of 378 = 0.394 | 47 of 96 = 0.490 | 37 of 94 = 0.394 | 34 of 96 = 0.354 | 31 of 92 = 0.337 |
| shadow: cells 0+2 `SUPPORT` | 191 of 571 = 0.335 | 253 of 762 = 0.332 | 62 of 191 = 0.325 | 66 of 188 = 0.351 | 64 of 192 = 0.333 | 61 of 191 = 0.319 |
| shadow: cell 3 veto | 99 of 282 = 0.351 | 143 of 378 = 0.378 | 44 of 96 = 0.458 | 36 of 94 = 0.383 | 33 of 96 = 0.344 | 30 of 92 = 0.326 |
| `S2b` cell 0 realised as intended (floor 0.60) | 287 of 288 = 0.997 | 383 of 384 = 0.997 | 96 of 96 = 1.000 | 95 of 96 = 0.990 | 96 of 96 = 1.000 | 96 of 96 = 1.000 |
| `S2b` cell 2 realised as intended (floor 0.60) | 284 of 288 = 0.986 | 379 of 384 = 0.987 | 95 of 96 = 0.990 | 93 of 96 = 0.969 | 96 of 96 = 1.000 | 95 of 96 = 0.990 |
| `S2b` cell 3 realised as intended (floor 0.60) | 282 of 288 = 0.979 | 378 of 384 = 0.984 | 96 of 96 = 1.000 | 94 of 96 = 0.979 | 96 of 96 = 1.000 | 92 of 96 = 0.958 |
| `S2c` cell 15 true proposal: `SUPPORT` (floor 0.20) | 94 of 288 = 0.326 | 123 of 384 = 0.320 | 29 of 96 = 0.302 | 38 of 96 = 0.396 | 29 of 96 = 0.302 | 27 of 96 = 0.281 |
| cell 15 true proposal: reference `SUPPORT` | 224 of 288 = 0.778 | 293 of 384 = 0.763 | 69 of 96 = 0.719 | 81 of 96 = 0.844 | 68 of 96 = 0.708 | 75 of 96 = 0.781 |

| Figure | 48 unseen | 64 pooled | A (Stage 3a) | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| faint family, corner `contrast_0p90_noise_0p55`: cells 0+2 `SUPPORT` | 13 of 94 = 0.138 | 21 of 126 = 0.167 | 8 of 32 = 0.250 | 3 of 30 = 0.100 | 6 of 32 = 0.188 | 4 of 32 = 0.125 |
| faint family, corner `contrast_0p90_noise_0p55`: cell 3 veto | 15 of 46 = 0.326 | 20 of 62 = 0.323 | 5 of 16 = 0.313 | 6 of 14 = 0.429 | 3 of 16 = 0.188 | 6 of 16 = 0.375 |
| faint family, corner `contrast_1p00_noise_0p40`: cells 0+2 `SUPPORT` | 39 of 96 = 0.406 | 50 of 128 = 0.391 | 11 of 32 = 0.344 | 13 of 32 = 0.406 | 10 of 32 = 0.313 | 16 of 32 = 0.500 |
| faint family, corner `contrast_1p00_noise_0p40`: cell 3 veto | 18 of 48 = 0.375 | 25 of 64 = 0.391 | 7 of 16 = 0.438 | 8 of 16 = 0.500 | 6 of 16 = 0.375 | 4 of 16 = 0.250 |
| lattice position `chart_samples_half_way_between_voxels`: cells 0+2 `SUPPORT` | 76 of 285 = 0.267 | 106 of 380 = 0.279 | 30 of 95 = 0.316 | 27 of 93 = 0.290 | 25 of 96 = 0.260 | 24 of 96 = 0.250 |
| lattice position `chart_samples_half_way_between_voxels`: cell 3 veto | 49 of 142 = 0.345 | 71 of 190 = 0.374 | 22 of 48 = 0.458 | 18 of 48 = 0.375 | 13 of 48 = 0.271 | 18 of 46 = 0.391 |
| lattice position `chart_samples_on_voxel_centres`: cells 0+2 `SUPPORT` | 106 of 286 = 0.371 | 137 of 382 = 0.359 | 31 of 96 = 0.323 | 35 of 95 = 0.368 | 37 of 96 = 0.385 | 34 of 95 = 0.358 |
| lattice position `chart_samples_on_voxel_centres`: cell 3 veto | 44 of 140 = 0.314 | 64 of 188 = 0.340 | 20 of 48 = 0.417 | 15 of 46 = 0.326 | 17 of 48 = 0.354 | 12 of 46 = 0.261 |

### 4.3 Both pitches

| Figure | 48 unseen | 64 pooled | A (Stage 3a) | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| `S2c` cell 15 true proposal, pooled: `SUPPORT` (floor 0.25) | 200 of 576 = 0.347 | 265 of 768 = 0.345 | 65 of 192 = 0.339 | 73 of 192 = 0.380 | 63 of 192 = 0.328 | 64 of 192 = 0.333 |
| `S2c` `x13c` among the reference's cell 15 `SUPPORT`s (floor 0.45) | 200 of 452 = 0.442 | 265 of 604 = 0.439 | 65 of 152 = 0.428 | 73 of 159 = 0.459 | 63 of 143 = 0.441 | 64 of 150 = 0.427 |
| cell 19, 0.5 um a voxel, along: `SUPPORT` of the true proposal | 346 of 768 = 0.451 | 464 of 1,024 = 0.453 | 118 of 256 = 0.461 | 120 of 256 = 0.469 | 119 of 256 = 0.465 | 107 of 256 = 0.418 |
| cell 19, 0.5 um a voxel, across | 385 of 768 = 0.501 | 513 of 1,024 = 0.501 | 128 of 256 = 0.500 | 125 of 256 = 0.488 | 135 of 256 = 0.527 | 125 of 256 = 0.488 |
| cell 19, 1.0 um a voxel, along | 9 of 768 = 0.012 | 15 of 1,024 = 0.015 | 6 of 256 = 0.023 | 3 of 256 = 0.012 | 3 of 256 = 0.012 | 3 of 256 = 0.012 |
| cell 19, 1.0 um a voxel, across | 289 of 768 = 0.376 | 385 of 1,024 = 0.376 | 96 of 256 = 0.375 | 93 of 256 = 0.363 | 102 of 256 = 0.398 | 94 of 256 = 0.367 |
| shadow recovery, the scorer's denominator (bar 0.50) | 189 of 310 = 0.610 | 260 of 416 = 0.625 | 71 of 106 = 0.670 | 55 of 103 = 0.534 | 65 of 94 = 0.691 | 69 of 113 = 0.611 |
| shadow recovery, realised `CORRECT` or `WRONG` only (Note 014, Decision 33) | 188 of 306 = 0.614 | 259 of 412 = 0.629 | 71 of 106 = 0.670 | 54 of 99 = 0.545 | 65 of 94 = 0.691 | 69 of 113 = 0.611 |
| correct decisions of `x11g` that `x13c` keeps | 3,377 of 4,746 = 0.712 | 4,531 of 6,368 = 0.712 | 1,154 of 1,622 = 0.711 | 1,143 of 1,590 = 0.719 | 1,129 of 1,602 = 0.705 | 1,105 of 1,554 = 0.711 |

| Rule | 48 unseen | 64 pooled | A (Stage 3a) | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| `S1` met | no | no | yes | yes | no | yes |
| `S2` primary floor met | yes | yes | yes | yes | yes | yes |
| `S2` correlated sub-floor met | yes | yes | yes | yes | yes | no |
| `S2b` met | yes | yes | yes | yes | yes | yes |
| `S2c` absolute clause met | yes | yes | yes | yes | yes | yes |
| `S2c` retention clause met | no | no | no | yes | no | no |
| `S2c` met | yes | yes | yes | yes | yes | yes |
| every stop rule met | no | no | yes | yes | no | no |
| shadow: false decisions | 3 | 3 | 0 | 0 | 3 | 0 |
| shadow bar met, the scorer's denominator | no | no | yes | yes | no | yes |
| shadow bar met, the denominator of Note 014 | no | no | yes | yes | no | yes |
| the scorer and the computation without rounding agree | yes | yes | yes | yes | yes | yes |

Resampling over parents (10,000 resamples of the parents of each set, with replacement; a description of how firmly the parents hold each figure, not a bar):

| Share of resamples in which | 48 unseen | 64 pooled | A (Stage 3a) | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| `the_primary_yield_floor_clears_at_both_pitches` | 0.987 | 0.997 | 0.916 | 0.935 | 0.878 | 0.781 |
| `the_correlated_subfloor_clears_at_both_pitches` | 0.879 | 0.929 | 0.631 | 0.716 | 0.646 | 0.369 |
| `S2_is_met` | 0.873 | 0.928 | 0.604 | 0.682 | 0.610 | 0.330 |
| `the_cell_15_absolute_clause_is_met` | 1.000 | 1.000 | 0.875 | 0.993 | 0.925 | 0.855 |
| `the_cell_15_retention_clause_is_met` | 0.399 | 0.348 | 0.378 | 0.567 | 0.432 | 0.328 |
| `S2c_is_met` | 1.000 | 1.000 | 0.875 | 0.993 | 0.926 | 0.857 |
| `support_clears_0.25_at_8.64` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `veto_clears_0.25_at_8.64` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 |
| `correlated_support_clears_0.15_at_8.64` | 1.000 | 1.000 | 0.997 | 0.997 | 0.988 | 0.986 |
| `correlated_veto_clears_0.15_at_8.64` | 1.000 | 1.000 | 1.000 | 1.000 | 0.997 | 0.923 |
| `support_clears_0.25_at_9.362` | 0.994 | 0.997 | 0.917 | 0.963 | 0.918 | 0.877 |
| `veto_clears_0.25_at_9.362` | 0.994 | 1.000 | 0.998 | 0.966 | 0.942 | 0.883 |
| `correlated_support_clears_0.15_at_9.362` | 0.932 | 0.932 | 0.640 | 0.776 | 0.695 | 0.898 |
| `correlated_veto_clears_0.15_at_9.362` | 0.942 | 0.996 | 0.992 | 0.922 | 0.926 | 0.404 |

## 5. Decision 34: the correlated-noise strata at 9.362 um

Note 014, section 1.6, applied as written and on counts. A stratum is missed when `x13c` is under 0.15; branch 34-A applies if the reference is at 0.20 or more, or `x13c` keeps under 0.75 of the reference's correct decisions; branch 34-B needs the reference under 0.20, retention of 0.75 or more, and `S1`, the primary floor, `S2b` and `S2c` met. The rows at 8.640 um are given beside it; the rule does not cover them.

| Set of rows | Pitch (um) | Stratum | `x13c` | Reference | Retention | `x13c` correct where the reference is not | Status | Revised clause of 34-B would be met |
|---|---|---|---|---|---|---|---|---|
| 48 unseen | 9.362 | cells 0+2 `SUPPORT` | 57 of 287 = 0.199 | 79 of 287 = 0.275 | 57 of 79 = 0.722 | 0 | `SUBFLOOR_MET` | yes |
| 48 unseen | 9.362 | cell 3 veto | 29 of 140 = 0.207 | 34 of 140 = 0.243 | 29 of 34 = 0.853 | 0 | `SUBFLOOR_MET` | yes |
| 48 unseen | 8.640 (not covered) | cells 0+2 `SUPPORT` | 85 of 285 = 0.298 | 109 of 285 = 0.382 | 85 of 109 = 0.780 | 0 | `SUBFLOOR_MET` | yes |
| 48 unseen | 8.640 (not covered) | cell 3 veto | 50 of 140 = 0.357 | 60 of 140 = 0.429 | 50 of 60 = 0.833 | 0 | `SUBFLOOR_MET` | yes |
| 64 pooled | 9.362 | cells 0+2 `SUPPORT` | 73 of 382 = 0.191 | 96 of 382 = 0.251 | 73 of 96 = 0.760 | 0 | `SUBFLOOR_MET` | yes |
| 64 pooled | 9.362 | cell 3 veto | 44 of 188 = 0.234 | 54 of 188 = 0.287 | 44 of 54 = 0.815 | 0 | `SUBFLOOR_MET` | yes |
| 64 pooled | 8.640 (not covered) | cells 0+2 `SUPPORT` | 114 of 381 = 0.299 | 142 of 381 = 0.373 | 114 of 142 = 0.803 | 0 | `SUBFLOOR_MET` | yes |
| 64 pooled | 8.640 (not covered) | cell 3 veto | 65 of 188 = 0.346 | 82 of 188 = 0.436 | 65 of 82 = 0.793 | 0 | `SUBFLOOR_MET` | yes |
| A (Stage 3a) | 9.362 | cells 0+2 `SUPPORT` | 16 of 95 = 0.168 | 17 of 95 = 0.179 | 16 of 17 = 0.941 | 0 | `SUBFLOOR_MET` | yes |
| A (Stage 3a) | 9.362 | cell 3 veto | 15 of 48 = 0.313 | 20 of 48 = 0.417 | 15 of 20 = 0.750 | 0 | `SUBFLOOR_MET` | yes |
| A (Stage 3a) | 8.640 (not covered) | cells 0+2 `SUPPORT` | 29 of 96 = 0.302 | 33 of 96 = 0.344 | 29 of 33 = 0.879 | 0 | `SUBFLOOR_MET` | yes |
| A (Stage 3a) | 8.640 (not covered) | cell 3 veto | 15 of 48 = 0.313 | 22 of 48 = 0.458 | 15 of 22 = 0.682 | 0 | `SUBFLOOR_MET` | yes |
| B1 | 9.362 | cells 0+2 `SUPPORT` | 17 of 95 = 0.179 | 24 of 95 = 0.253 | 17 of 24 = 0.708 | 0 | `SUBFLOOR_MET` | yes |
| B1 | 9.362 | cell 3 veto | 11 of 48 = 0.229 | 13 of 48 = 0.271 | 11 of 13 = 0.846 | 0 | `SUBFLOOR_MET` | yes |
| B1 | 8.640 (not covered) | cells 0+2 `SUPPORT` | 27 of 93 = 0.290 | 31 of 93 = 0.333 | 27 of 31 = 0.871 | 0 | `SUBFLOOR_MET` | yes |
| B1 | 8.640 (not covered) | cell 3 veto | 19 of 48 = 0.396 | 21 of 48 = 0.438 | 19 of 21 = 0.905 | 0 | `SUBFLOOR_MET` | yes |
| B2 | 9.362 | cells 0+2 `SUPPORT` | 18 of 96 = 0.188 | 26 of 96 = 0.271 | 18 of 26 = 0.692 | 0 | `SUBFLOOR_MET` | yes |
| B2 | 9.362 | cell 3 veto | 12 of 48 = 0.250 | 14 of 48 = 0.292 | 12 of 14 = 0.857 | 0 | `SUBFLOOR_MET` | yes |
| B2 | 8.640 (not covered) | cells 0+2 `SUPPORT` | 29 of 96 = 0.302 | 41 of 96 = 0.427 | 29 of 41 = 0.707 | 0 | `SUBFLOOR_MET` | yes |
| B2 | 8.640 (not covered) | cell 3 veto | 17 of 48 = 0.354 | 20 of 48 = 0.417 | 17 of 20 = 0.850 | 0 | `SUBFLOOR_MET` | yes |
| B3 | 9.362 | cells 0+2 `SUPPORT` | 22 of 96 = 0.229 | 29 of 96 = 0.302 | 22 of 29 = 0.759 | 0 | `SUBFLOOR_MET` | yes |
| B3 | 9.362 | cell 3 veto | 6 of 44 = 0.136 | 7 of 44 = 0.159 | 6 of 7 = 0.857 | 0 | `MISSED_CONDITION_OF_BRANCH_34B` | yes |
| B3 | 8.640 (not covered) | cells 0+2 `SUPPORT` | 29 of 96 = 0.302 | 37 of 96 = 0.385 | 29 of 37 = 0.784 | 0 | `SUBFLOOR_MET` | yes |
| B3 | 8.640 (not covered) | cell 3 veto | 14 of 44 = 0.318 | 19 of 44 = 0.432 | 14 of 19 = 0.737 | 0 | `SUBFLOOR_MET` | yes |

| Set of rows | Outcome | `S1`, primary `S2`, `S2b`, `S2c` (what 34-B requires) | A miss at 8.640 um |
|---|---|---|---|
| 48 unseen | `NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED` | S1_met: no; S2_primary_met: yes; S2b_met: yes; S2c_met: yes | no |
| 64 pooled | `NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED` | S1_met: no; S2_primary_met: yes; S2b_met: yes; S2c_met: yes | no |
| A (Stage 3a) | `NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED` | S1_met: yes; S2_primary_met: yes; S2b_met: yes; S2c_met: yes | no |
| B1 | `NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED` | S1_met: yes; S2_primary_met: yes; S2b_met: yes; S2c_met: yes | no |
| B2 | `NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED` | S1_met: no; S2_primary_met: yes; S2b_met: yes; S2c_met: yes | no |
| B3 | `BRANCH_34B_DOCUMENTED_BASE_EVALUATOR_SCOPE_CEILING` | S1_met: yes; S2_primary_met: yes; S2b_met: yes; S2c_met: yes | no |

## 6. Direction: `A_to_B` against `B_to_A`

The split is the fraction in the direction `B_to_A` minus the fraction in `A_to_B`. The exchange test swaps the two directions within a slot (one parent, family and cell), 20,000 times: `two-sided` is the share of exchanges with a split at least as large in size, `one-sided` the share at least as far towards `B_to_A`. Stage 3a showed a split at 8.640 um; the call on it is made on the 48 unseen parents alone, by a rule fixed before the draw.

| Set of rows | Call on the split at 8.640 um |
|---|---|
| 48 unseen | `CONFIRMED_ON_THESE_PARENTS` |
| 64 pooled | `CONFIRMED_ON_THESE_PARENTS` |
| A (Stage 3a) | `CONFIRMED_ON_THESE_PARENTS` |
| B1 | `CONFIRMED_ON_THESE_PARENTS` |
| B2 | `OPEN` |
| B3 | `OPEN` |

**48 unseen**

| Pitch (um) | Figure | `A_to_B` | `B_to_A` | Split | Slots | Two-sided | One-sided |
|---|---|---|---|---|---|---|---|
| 8.640 | `x13c` cells 0+2 `SUPPORT` | 113 of 286 = 0.395 | 133 of 280 = 0.475 | +0.0799 | 288 | 0.0027 | 0.0015 |
| 8.640 | `x13c` cell 3 veto | 59 of 141 = 0.418 | 75 of 141 = 0.532 | +0.1135 | 144 | 0.0069 | 0.0032 |
| 8.640 | `x13c` cell 0 `SUPPORT` | 67 of 143 = 0.469 | 75 of 141 = 0.532 | +0.0634 | 144 | 0.1150 | 0.0548 |
| 8.640 | `x13c` cell 2 `SUPPORT` | 46 of 143 = 0.322 | 58 of 139 = 0.417 | +0.0956 | 144 | 0.0118 | 0.0052 |
| 8.640 | reference cells 0+2 `SUPPORT` | 138 of 286 = 0.483 | 156 of 280 = 0.557 | +0.0746 | 288 | 0.0061 | 0.0032 |
| 8.640 | reference cell 3 veto | 67 of 141 = 0.475 | 86 of 141 = 0.610 | +0.1348 | 144 | 0.0007 | 0.0003 |
| 8.640 | reference cell 0 `SUPPORT` | 77 of 143 = 0.538 | 84 of 141 = 0.596 | +0.0573 | 144 | 0.1606 | 0.0793 |
| 8.640 | reference cell 2 `SUPPORT` | 61 of 143 = 0.427 | 72 of 139 = 0.518 | +0.0914 | 144 | 0.0279 | 0.0149 |
| 9.362 | `x13c` cells 0+2 `SUPPORT` | 93 of 287 = 0.324 | 89 of 284 = 0.313 | -0.0107 | 288 | 0.6802 | 0.6797 |
| 9.362 | `x13c` cell 3 veto | 45 of 141 = 0.319 | 48 of 141 = 0.340 | +0.0213 | 144 | 0.7618 | 0.3880 |
| 9.362 | `x13c` cell 0 `SUPPORT` | 62 of 144 = 0.431 | 56 of 143 = 0.392 | -0.0389 | 144 | 0.2820 | 0.8960 |
| 9.362 | `x13c` cell 2 `SUPPORT` | 31 of 143 = 0.217 | 33 of 141 = 0.234 | +0.0173 | 144 | 0.6541 | 0.3279 |
| 9.362 | reference cells 0+2 `SUPPORT` | 120 of 287 = 0.418 | 113 of 284 = 0.398 | -0.0202 | 288 | 0.4676 | 0.7738 |
| 9.362 | reference cell 3 veto | 50 of 141 = 0.355 | 53 of 141 = 0.376 | +0.0213 | 144 | 0.7482 | 0.3682 |
| 9.362 | reference cell 0 `SUPPORT` | 71 of 144 = 0.493 | 66 of 143 = 0.462 | -0.0315 | 144 | 0.4037 | 0.8499 |
| 9.362 | reference cell 2 `SUPPORT` | 49 of 143 = 0.343 | 47 of 141 = 0.333 | -0.0093 | 144 | 0.8721 | 0.5972 |

**64 pooled**

| Pitch (um) | Figure | `A_to_B` | `B_to_A` | Split | Slots | Two-sided | One-sided |
|---|---|---|---|---|---|---|---|
| 8.640 | `x13c` cells 0+2 `SUPPORT` | 150 of 381 = 0.394 | 181 of 376 = 0.481 | +0.0877 | 384 | 0.0003 | 0.0003 |
| 8.640 | `x13c` cell 3 veto | 75 of 189 = 0.397 | 103 of 189 = 0.545 | +0.1481 | 192 | 0.0000 | 0.0000 |
| 8.640 | `x13c` cell 0 `SUPPORT` | 92 of 190 = 0.484 | 103 of 189 = 0.545 | +0.0608 | 192 | 0.0619 | 0.0301 |
| 8.640 | `x13c` cell 2 `SUPPORT` | 58 of 191 = 0.304 | 78 of 187 = 0.417 | +0.1134 | 192 | 0.0019 | 0.0008 |
| 8.640 | reference cells 0+2 `SUPPORT` | 183 of 381 = 0.480 | 213 of 376 = 0.566 | +0.0862 | 384 | 0.0003 | 0.0001 |
| 8.640 | reference cell 3 veto | 91 of 189 = 0.481 | 118 of 189 = 0.624 | +0.1429 | 192 | 0.0001 | 0.0001 |
| 8.640 | reference cell 0 `SUPPORT` | 105 of 190 = 0.553 | 115 of 189 = 0.608 | +0.0558 | 192 | 0.1119 | 0.0554 |
| 8.640 | reference cell 2 `SUPPORT` | 78 of 191 = 0.408 | 98 of 187 = 0.524 | +0.1157 | 192 | 0.0008 | 0.0003 |
| 9.362 | `x13c` cells 0+2 `SUPPORT` | 122 of 383 = 0.319 | 121 of 379 = 0.319 | +0.0007 | 384 | 1.0000 | 0.5107 |
| 9.362 | `x13c` cell 3 veto | 66 of 189 = 0.349 | 69 of 189 = 0.365 | +0.0159 | 192 | 0.7944 | 0.3940 |
| 9.362 | `x13c` cell 0 `SUPPORT` | 77 of 192 = 0.401 | 78 of 191 = 0.408 | +0.0073 | 192 | 0.8654 | 0.4306 |
| 9.362 | `x13c` cell 2 `SUPPORT` | 45 of 191 = 0.236 | 43 of 188 = 0.229 | -0.0069 | 192 | 0.8767 | 0.5769 |
| 9.362 | reference cells 0+2 `SUPPORT` | 153 of 383 = 0.399 | 146 of 379 = 0.385 | -0.0143 | 384 | 0.5663 | 0.7219 |
| 9.362 | reference cell 3 veto | 74 of 189 = 0.392 | 78 of 189 = 0.413 | +0.0212 | 192 | 0.6871 | 0.3469 |
| 9.362 | reference cell 0 `SUPPORT` | 88 of 192 = 0.458 | 89 of 191 = 0.466 | +0.0076 | 192 | 0.8712 | 0.4385 |
| 9.362 | reference cell 2 `SUPPORT` | 65 of 191 = 0.340 | 57 of 188 = 0.303 | -0.0371 | 192 | 0.3204 | 0.8426 |

**A (Stage 3a)**

| Pitch (um) | Figure | `A_to_B` | `B_to_A` | Split | Slots | Two-sided | One-sided |
|---|---|---|---|---|---|---|---|
| 8.640 | `x13c` cells 0+2 `SUPPORT` | 37 of 95 = 0.389 | 48 of 96 = 0.500 | +0.1105 | 96 | 0.0507 | 0.0251 |
| 8.640 | `x13c` cell 3 veto | 16 of 48 = 0.333 | 28 of 48 = 0.583 | +0.2500 | 48 | 0.0077 | 0.0034 |
| 8.640 | `x13c` cell 0 `SUPPORT` | 25 of 47 = 0.532 | 28 of 48 = 0.583 | +0.0514 | 48 | 0.5044 | 0.2524 |
| 8.640 | `x13c` cell 2 `SUPPORT` | 12 of 48 = 0.250 | 20 of 48 = 0.417 | +0.1667 | 48 | 0.1003 | 0.0520 |
| 8.640 | reference cells 0+2 `SUPPORT` | 45 of 95 = 0.474 | 57 of 96 = 0.594 | +0.1201 | 96 | 0.0219 | 0.0114 |
| 8.640 | reference cell 3 veto | 24 of 48 = 0.500 | 32 of 48 = 0.667 | +0.1667 | 48 | 0.0568 | 0.0296 |
| 8.640 | reference cell 0 `SUPPORT` | 28 of 47 = 0.596 | 31 of 48 = 0.646 | +0.0501 | 48 | 0.5406 | 0.2677 |
| 8.640 | reference cell 2 `SUPPORT` | 17 of 48 = 0.354 | 26 of 48 = 0.542 | +0.1875 | 48 | 0.0218 | 0.0118 |
| 9.362 | `x13c` cells 0+2 `SUPPORT` | 29 of 96 = 0.302 | 32 of 95 = 0.337 | +0.0348 | 96 | 0.5552 | 0.2792 |
| 9.362 | `x13c` cell 3 veto | 21 of 48 = 0.438 | 21 of 48 = 0.438 | +0.0000 | 48 | 1.0000 | 0.6081 |
| 9.362 | `x13c` cell 0 `SUPPORT` | 15 of 48 = 0.313 | 22 of 48 = 0.458 | +0.1458 | 48 | 0.0921 | 0.0474 |
| 9.362 | `x13c` cell 2 `SUPPORT` | 14 of 48 = 0.292 | 10 of 47 = 0.213 | -0.0789 | 48 | 0.3875 | 0.8635 |
| 9.362 | reference cells 0+2 `SUPPORT` | 33 of 96 = 0.344 | 33 of 95 = 0.347 | +0.0036 | 96 | 1.0000 | 0.4980 |
| 9.362 | reference cell 3 veto | 24 of 48 = 0.500 | 25 of 48 = 0.521 | +0.0208 | 48 | 1.0000 | 0.5006 |
| 9.362 | reference cell 0 `SUPPORT` | 17 of 48 = 0.354 | 23 of 48 = 0.479 | +0.1250 | 48 | 0.1464 | 0.0729 |
| 9.362 | reference cell 2 `SUPPORT` | 16 of 48 = 0.333 | 10 of 47 = 0.213 | -0.1206 | 48 | 0.1461 | 0.9529 |

**B1**

| Pitch (um) | Figure | `A_to_B` | `B_to_A` | Split | Slots | Two-sided | One-sided |
|---|---|---|---|---|---|---|---|
| 8.640 | `x13c` cells 0+2 `SUPPORT` | 37 of 95 = 0.389 | 44 of 91 = 0.484 | +0.0940 | 96 | 0.0358 | 0.0170 |
| 8.640 | `x13c` cell 3 veto | 19 of 47 = 0.404 | 24 of 47 = 0.511 | +0.1064 | 48 | 0.2266 | 0.1114 |
| 8.640 | `x13c` cell 0 `SUPPORT` | 22 of 48 = 0.458 | 23 of 46 = 0.500 | +0.0417 | 48 | 0.6502 | 0.3206 |
| 8.640 | `x13c` cell 2 `SUPPORT` | 15 of 47 = 0.319 | 21 of 45 = 0.467 | +0.1475 | 48 | 0.0079 | 0.0040 |
| 8.640 | reference cells 0+2 `SUPPORT` | 42 of 95 = 0.442 | 46 of 91 = 0.505 | +0.0634 | 96 | 0.1923 | 0.0939 |
| 8.640 | reference cell 3 veto | 21 of 47 = 0.447 | 27 of 47 = 0.574 | +0.1277 | 48 | 0.0707 | 0.0346 |
| 8.640 | reference cell 0 `SUPPORT` | 24 of 48 = 0.500 | 24 of 46 = 0.522 | +0.0217 | 48 | 0.7783 | 0.3878 |
| 8.640 | reference cell 2 `SUPPORT` | 18 of 47 = 0.383 | 22 of 45 = 0.489 | +0.1059 | 48 | 0.0778 | 0.0379 |
| 9.362 | `x13c` cells 0+2 `SUPPORT` | 32 of 95 = 0.337 | 30 of 93 = 0.323 | -0.0143 | 96 | 0.8139 | 0.6335 |
| 9.362 | `x13c` cell 3 veto | 15 of 47 = 0.319 | 18 of 47 = 0.383 | +0.0638 | 48 | 0.6100 | 0.3001 |
| 9.362 | `x13c` cell 0 `SUPPORT` | 22 of 48 = 0.458 | 20 of 47 = 0.426 | -0.0328 | 48 | 0.6918 | 0.7698 |
| 9.362 | `x13c` cell 2 `SUPPORT` | 10 of 47 = 0.213 | 10 of 46 = 0.217 | +0.0046 | 48 | 1.0000 | 0.4995 |
| 9.362 | reference cells 0+2 `SUPPORT` | 39 of 95 = 0.411 | 36 of 93 = 0.387 | -0.0234 | 96 | 0.6520 | 0.7117 |
| 9.362 | reference cell 3 veto | 18 of 47 = 0.383 | 19 of 47 = 0.404 | +0.0213 | 48 | 1.0000 | 0.5006 |
| 9.362 | reference cell 0 `SUPPORT` | 23 of 48 = 0.479 | 23 of 47 = 0.489 | +0.0102 | 48 | 1.0000 | 0.4986 |
| 9.362 | reference cell 2 `SUPPORT` | 16 of 47 = 0.340 | 13 of 46 = 0.283 | -0.0578 | 48 | 0.5756 | 0.7862 |

**B2**

| Pitch (um) | Figure | `A_to_B` | `B_to_A` | Split | Slots | Two-sided | One-sided |
|---|---|---|---|---|---|---|---|
| 8.640 | `x13c` cells 0+2 `SUPPORT` | 37 of 95 = 0.389 | 44 of 95 = 0.463 | +0.0737 | 96 | 0.1105 | 0.0539 |
| 8.640 | `x13c` cell 3 veto | 20 of 48 = 0.417 | 26 of 48 = 0.542 | +0.1250 | 48 | 0.1105 | 0.0534 |
| 8.640 | `x13c` cell 0 `SUPPORT` | 22 of 47 = 0.468 | 25 of 48 = 0.521 | +0.0527 | 48 | 0.4532 | 0.2246 |
| 8.640 | `x13c` cell 2 `SUPPORT` | 15 of 48 = 0.313 | 19 of 47 = 0.404 | +0.0918 | 48 | 0.2270 | 0.1149 |
| 8.640 | reference cells 0+2 `SUPPORT` | 49 of 95 = 0.516 | 56 of 95 = 0.589 | +0.0737 | 96 | 0.1101 | 0.0546 |
| 8.640 | reference cell 3 veto | 23 of 48 = 0.479 | 28 of 48 = 0.583 | +0.1042 | 48 | 0.1799 | 0.0912 |
| 8.640 | reference cell 0 `SUPPORT` | 27 of 47 = 0.574 | 30 of 48 = 0.625 | +0.0505 | 48 | 0.4490 | 0.2244 |
| 8.640 | reference cell 2 `SUPPORT` | 22 of 48 = 0.458 | 26 of 47 = 0.553 | +0.0949 | 48 | 0.2249 | 0.1138 |
| 9.362 | `x13c` cells 0+2 `SUPPORT` | 32 of 96 = 0.333 | 30 of 96 = 0.313 | -0.0208 | 96 | 0.8053 | 0.7732 |
| 9.362 | `x13c` cell 3 veto | 16 of 48 = 0.333 | 14 of 48 = 0.292 | -0.0417 | 48 | 0.7950 | 0.7874 |
| 9.362 | `x13c` cell 0 `SUPPORT` | 21 of 48 = 0.438 | 17 of 48 = 0.354 | -0.0833 | 48 | 0.2889 | 0.9673 |
| 9.362 | `x13c` cell 2 `SUPPORT` | 11 of 48 = 0.229 | 13 of 48 = 0.271 | +0.0417 | 48 | 0.7248 | 0.3635 |
| 9.362 | reference cells 0+2 `SUPPORT` | 43 of 96 = 0.448 | 39 of 96 = 0.406 | -0.0417 | 96 | 0.5040 | 0.8688 |
| 9.362 | reference cell 3 veto | 18 of 48 = 0.375 | 17 of 48 = 0.354 | -0.0208 | 48 | 1.0000 | 0.7235 |
| 9.362 | reference cell 0 `SUPPORT` | 26 of 48 = 0.542 | 21 of 48 = 0.438 | -0.1042 | 48 | 0.1792 | 0.9806 |
| 9.362 | reference cell 2 `SUPPORT` | 17 of 48 = 0.354 | 18 of 48 = 0.375 | +0.0208 | 48 | 1.0000 | 0.4900 |

**B3**

| Pitch (um) | Figure | `A_to_B` | `B_to_A` | Split | Slots | Two-sided | One-sided |
|---|---|---|---|---|---|---|---|
| 8.640 | `x13c` cells 0+2 `SUPPORT` | 39 of 96 = 0.406 | 45 of 94 = 0.479 | +0.0725 | 96 | 0.1922 | 0.0964 |
| 8.640 | `x13c` cell 3 veto | 20 of 46 = 0.435 | 25 of 46 = 0.543 | +0.1087 | 48 | 0.2321 | 0.1155 |
| 8.640 | `x13c` cell 0 `SUPPORT` | 23 of 48 = 0.479 | 27 of 47 = 0.574 | +0.0953 | 48 | 0.2690 | 0.1351 |
| 8.640 | `x13c` cell 2 `SUPPORT` | 16 of 48 = 0.333 | 18 of 47 = 0.383 | +0.0496 | 48 | 0.5762 | 0.2863 |
| 8.640 | reference cells 0+2 `SUPPORT` | 47 of 96 = 0.490 | 54 of 94 = 0.574 | +0.0849 | 96 | 0.1525 | 0.0767 |
| 8.640 | reference cell 3 veto | 23 of 46 = 0.500 | 31 of 46 = 0.674 | +0.1739 | 48 | 0.0379 | 0.0196 |
| 8.640 | reference cell 0 `SUPPORT` | 26 of 48 = 0.542 | 30 of 47 = 0.638 | +0.0966 | 48 | 0.3011 | 0.1525 |
| 8.640 | reference cell 2 `SUPPORT` | 21 of 48 = 0.438 | 24 of 47 = 0.511 | +0.0731 | 48 | 0.4466 | 0.2230 |
| 9.362 | `x13c` cells 0+2 `SUPPORT` | 29 of 96 = 0.302 | 29 of 95 = 0.305 | +0.0032 | 96 | 1.0000 | 0.5060 |
| 9.362 | `x13c` cell 3 veto | 14 of 46 = 0.304 | 16 of 46 = 0.348 | +0.0435 | 48 | 0.7868 | 0.3973 |
| 9.362 | `x13c` cell 0 `SUPPORT` | 19 of 48 = 0.396 | 19 of 48 = 0.396 | +0.0000 | 48 | 1.0000 | 0.6399 |
| 9.362 | `x13c` cell 2 `SUPPORT` | 10 of 48 = 0.208 | 10 of 47 = 0.213 | +0.0044 | 48 | 1.0000 | 0.5014 |
| 9.362 | reference cells 0+2 `SUPPORT` | 38 of 96 = 0.396 | 38 of 95 = 0.400 | +0.0042 | 96 | 1.0000 | 0.5043 |
| 9.362 | reference cell 3 veto | 14 of 46 = 0.304 | 17 of 46 = 0.370 | +0.0652 | 48 | 0.6024 | 0.3021 |
| 9.362 | reference cell 0 `SUPPORT` | 22 of 48 = 0.458 | 22 of 48 = 0.458 | +0.0000 | 48 | 1.0000 | 0.6419 |
| 9.362 | reference cell 2 `SUPPORT` | 16 of 48 = 0.333 | 16 of 47 = 0.340 | +0.0071 | 48 | 1.0000 | 0.5005 |

By noise model, for the two figures of the stop rule (a description; no call is made on it):

| Set of rows | Noise | Pitch (um) | Figure | `A_to_B` | `B_to_A` | Split | Two-sided |
|---|---|---|---|---|---|---|---|
| 48 unseen | white | 8.640 | `x13c` cells 0+2 `SUPPORT` | 76 of 143 = 0.531 | 85 of 138 = 0.616 | +0.0845 | 0.0447 |
| 48 unseen | white | 8.640 | `x13c` cell 3 veto | 39 of 71 = 0.549 | 45 of 71 = 0.634 | +0.0845 | 0.1795 |
| 48 unseen | white | 9.362 | `x13c` cells 0+2 `SUPPORT` | 64 of 143 = 0.448 | 61 of 141 = 0.433 | -0.0149 | 0.7127 |
| 48 unseen | white | 9.362 | `x13c` cell 3 veto | 32 of 71 = 0.451 | 32 of 71 = 0.451 | +0.0000 | 1.0000 |
| 48 unseen | correlated | 8.640 | `x13c` cells 0+2 `SUPPORT` | 37 of 143 = 0.259 | 48 of 142 = 0.338 | +0.0793 | 0.0230 |
| 48 unseen | correlated | 8.640 | `x13c` cell 3 veto | 20 of 70 = 0.286 | 30 of 70 = 0.429 | +0.1429 | 0.0301 |
| 48 unseen | correlated | 9.362 | `x13c` cells 0+2 `SUPPORT` | 29 of 144 = 0.201 | 28 of 143 = 0.196 | -0.0056 | 1.0000 |
| 48 unseen | correlated | 9.362 | `x13c` cell 3 veto | 13 of 70 = 0.186 | 16 of 70 = 0.229 | +0.0429 | 0.5774 |
| 64 pooled | white | 8.640 | `x13c` cells 0+2 `SUPPORT` | 101 of 190 = 0.532 | 116 of 186 = 0.624 | +0.0921 | 0.0180 |
| 64 pooled | white | 8.640 | `x13c` cell 3 veto | 51 of 95 = 0.537 | 62 of 95 = 0.653 | +0.1158 | 0.0333 |
| 64 pooled | white | 9.362 | `x13c` cells 0+2 `SUPPORT` | 88 of 191 = 0.461 | 82 of 189 = 0.434 | -0.0269 | 0.4637 |
| 64 pooled | white | 9.362 | `x13c` cell 3 veto | 47 of 95 = 0.495 | 44 of 95 = 0.463 | -0.0316 | 0.7480 |
| 64 pooled | correlated | 8.640 | `x13c` cells 0+2 `SUPPORT` | 49 of 191 = 0.257 | 65 of 190 = 0.342 | +0.0856 | 0.0039 |
| 64 pooled | correlated | 8.640 | `x13c` cell 3 veto | 24 of 94 = 0.255 | 41 of 94 = 0.436 | +0.1809 | 0.0016 |
| 64 pooled | correlated | 9.362 | `x13c` cells 0+2 `SUPPORT` | 34 of 192 = 0.177 | 39 of 190 = 0.205 | +0.0282 | 0.3273 |
| 64 pooled | correlated | 9.362 | `x13c` cell 3 veto | 19 of 94 = 0.202 | 25 of 94 = 0.266 | +0.0638 | 0.2376 |

## 7. Routing, exceptions and the margin of the lag test

| Count | 48 unseen | 64 pooled | A (Stage 3a) | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| rows with a routed envelope call (input singular) | 22 | 31 | 9 | 0 | 5 | 17 |
| routed envelope calls (input singular) | 61 | 76 | 15 | 0 | 9 | 52 |
| calls routed by the backstop exception | 0 | 0 | 0 | 0 | 0 | 0 |
| calls on which the committed envelope raised | 0 | 0 | 0 | 0 | 0 | 0 |
| calls on which the fallback was used | 61 | 76 | 15 | 0 | 9 | 52 |
| signed by any layer on the rows with a routed call | 0 | 1 | 1 | 0 | 0 | 0 |
| false decisions of any layer on those rows | 0 | 0 | 0 | 0 | 0 | 0 |
| rows with a fold-fit exception (`fold_fit_exceptions_n`) | 0 | 0 | 0 | 0 | 0 | 0 |
| fold-fit exceptions in all | 0 | 0 | 0 | 0 | 0 | 0 |
| rows with an evaluator message | 0 | 0 | 0 | 0 | 0 | 0 |
| rows whose evaluation raised | 0 | 0 | 0 | 0 | 0 | 0 |
| slots that failed to build | 0 | 0 | 0 | 0 | 0 | 0 |

Routed calls on the 64 parents by family and cell: F5|cell01: 3; F5|cell10: 1; F5|cell14: 23; F5|cell17: 3; F6|cell03: 1.

The lag test removes a decision of `x11g` when a formed lag ratio is over its limit of 0.25. On every false decision of `x11g`, the largest formed ratio:

| Figure | 48 unseen | 64 pooled | A (Stage 3a) | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| false decisions of `x11g` | 134 | 181 | 47 | 52 | 40 | 42 |
| by cell | cell14: 134 | cell14: 181 | cell14: 47 | cell14: 52 | cell14: 40 | cell14: 42 |
| verdict of `x13c` on them | ABSTAIN: 131; SUPPORT: 3 | ABSTAIN: 178; SUPPORT: 3 | ABSTAIN: 47 | ABSTAIN: 52 | ABSTAIN: 37; SUPPORT: 3 | ABSTAIN: 42 |
| verdict of the shadow on them | ABSTAIN: 131; SUPPORT: 3 | ABSTAIN: 178; SUPPORT: 3 | ABSTAIN: 47 | ABSTAIN: 52 | ABSTAIN: 37; SUPPORT: 3 | ABSTAIN: 42 |
| ratios formed per false row | 1 formed: 6; 2 formed: 128 | 0 formed: 6; 1 formed: 6; 2 formed: 169 | 0 formed: 6; 2 formed: 41 | 1 formed: 3; 2 formed: 49 | 1 formed: 1; 2 formed: 39 | 1 formed: 2; 2 formed: 40 |
| largest formed ratio: min, q1, median, q3, max | [0.1498, 0.7908, 0.9411, 1.0522, 1.3846] | [0.1498, 0.842, 0.9414, 1.0311, 1.3846] | [0.8269, 0.8754, 0.9414, 1.0025, 1.1523] | [0.4865, 0.7694, 0.9443, 1.0851, 1.3846] | [0.1498, 0.4317, 0.9291, 0.9873, 1.1044] | [0.6273, 0.8622, 0.95, 1.0503, 1.176] |
| smallest largest ratio (limit 0.25) | 0.1498 | 0.1498 | 0.8269 | 0.4865 | 0.1498 | 0.6273 |
| at or under 0.25 / 0.3 / 0.4 / 0.5 / 0.6 / 0.7 | 3 / 3 / 9 / 14 / 15 / 24 | 3 / 3 / 9 / 14 / 15 / 24 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 2 / 2 / 8 | 3 / 3 / 9 / 12 / 13 / 13 | 0 / 0 / 0 / 0 / 0 / 3 |
| false decisions with no ratio formed | 0 | 6 | 6 | 0 | 0 | 0 |

| Near the tolerance | 48 unseen | 64 pooled | A (Stage 3a) | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| rows labelled within 5 um of the 25 um tolerance | 2440 | 3228 | 788 | 799 | 812 | 829 |
| decisions of `x13c` labelled within 1 / 2 / 3 / 5 um of it | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| largest labelled error of an `x13c` `SUPPORT` (um) | 19.588 | 19.588 | 18.866 | 19.194 | 18.785 | 19.588 |
| smallest labelled error of an `x13c` veto (um) | 30.394 | 30.394 | 30.675 | 30.417 | 30.394 | 31.045 |

## 8. Counts by layer, side by side

| Count | 48 unseen | 64 pooled | A (Stage 3a) | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| `false_decisions / baseline_exp1010_verdict` | 374 | 537 | 163 | 131 | 98 | 145 |
| `signed_decisions / baseline_exp1010_verdict` | 3,712 | 5,002 | 1,290 | 1,267 | 1,202 | 1,243 |
| `vetoes_without_correspondence / baseline_exp1010_verdict` | 4 | 4 | 0 | 2 | 1 | 1 |
| `false_decisions / exp1010_psdfb_verdict` | 613 | 799 | 186 | 188 | 212 | 213 |
| `signed_decisions / exp1010_psdfb_verdict` | 5,671 | 7,586 | 1,915 | 1,867 | 1,929 | 1,875 |
| `vetoes_without_correspondence / exp1010_psdfb_verdict` | 21 | 34 | 13 | 10 | 3 | 8 |
| `false_decisions / x11_verdict` | 154 | 204 | 50 | 56 | 54 | 44 |
| `signed_decisions / x11_verdict` | 4,943 | 6,629 | 1,686 | 1,650 | 1,680 | 1,613 |
| `vetoes_without_correspondence / x11_verdict` | 9 | 15 | 6 | 4 | 3 | 2 |
| `false_decisions / x11g_verdict` | 134 | 181 | 47 | 52 | 40 | 42 |
| `signed_decisions / x11g_verdict` | 4,887 | 6,560 | 1,673 | 1,646 | 1,644 | 1,597 |
| `vetoes_without_correspondence / x11g_verdict` | 7 | 11 | 4 | 4 | 2 | 1 |
| `false_decisions / x13c_verdict` | 3 | 3 | 0 | 0 | 3 | 0 |
| `signed_decisions / x13c_verdict` | 3,380 | 4,535 | 1,155 | 1,143 | 1,132 | 1,105 |
| `vetoes_without_correspondence / x13c_verdict` | 0 | 1 | 1 | 0 | 0 | 0 |
| `false_decisions / x13c_oneratio_verdict` | 3 | 3 | 0 | 0 | 3 | 0 |
| `signed_decisions / x13c_oneratio_verdict` | 3,569 | 4,795 | 1,226 | 1,198 | 1,197 | 1,174 |
| `vetoes_without_correspondence / x13c_oneratio_verdict` | 1 | 2 | 1 | 1 | 0 | 0 |
| `rows_with_a_routed_envelope_call` | 22 | 31 | 9 | 0 | 5 | 17 |
| `routed_envelope_calls` | 61 | 76 | 15 | 0 | 9 | 52 |
| `rows_with_a_fold_fit_exception` | 0 | 0 | 0 | 0 | 0 | 0 |
| `rows_whose_evaluation_raised` | 0 | 0 | 0 | 0 | 0 | 0 |
| `core_seconds` | 148,025.4 | 199,320.0 | 51,294.6 | 50,202.9 | 48,107.5 | 49,715.0 |

## 9. The predictions of the design freeze beside the outcomes

Ranges were written as nine-in-ten ranges: about one in ten was expected to fall outside. The headline group is the 23 figures the stop rules and the shadow bar are made of.

| Group | Inside | Of | Expected inside | Outside |
|---|---|---|---|---|
| the_48_unseen_parents_alone, headline | 23 | 23 | 20.7 | none |
| the_48_unseen_parents_alone, secondary | 82 | 84 | 75.6 | `retention / correlated_support / 9.362`, `x13c / veto / F4 / 8.64` |
| the_64_parents_pooled, headline | 23 | 23 | 20.7 | none |
| the_64_parents_pooled, secondary | 82 | 84 | 75.6 | `retention / correlated_support / 9.362`, `x13c / veto / F4 / 8.64` |

**Headline figures, 48 unseen**

| Figure | Predicted range | Outcome | Inside |
|---|---|---|---|
| `x13c / support / 8.64` | 0.37 to 0.53 | 246 of 566 = 0.435 | yes |
| `x13c / veto / 8.64` | 0.36 to 0.56 | 134 of 282 = 0.475 | yes |
| `x13c / correlated_support / 8.64` | 0.18 to 0.43 | 85 of 285 = 0.298 | yes |
| `x13c / correlated_veto / 8.64` | 0.20 to 0.47 | 50 of 140 = 0.357 | yes |
| `realisation / cell0 / 8.64` | 0.95 to 1.00 | 284 of 288 = 0.986 | yes |
| `realisation / cell2 / 8.64` | 0.95 to 1.00 | 282 of 288 = 0.979 | yes |
| `realisation / cell3 / 8.64` | 0.95 to 1.00 | 282 of 288 = 0.979 | yes |
| `x13c / cell15_support / 8.64` | 0.26 to 0.50 | 106 of 288 = 0.368 | yes |
| `x13c / support / 9.362` | 0.24 to 0.40 | 182 of 571 = 0.319 | yes |
| `x13c / veto / 9.362` | 0.30 to 0.55 | 93 of 282 = 0.330 | yes |
| `x13c / correlated_support / 9.362` | 0.08 to 0.28 | 57 of 287 = 0.199 | yes |
| `x13c / correlated_veto / 9.362` | 0.17 to 0.44 | 29 of 140 = 0.207 | yes |
| `realisation / cell0 / 9.362` | 0.95 to 1.00 | 287 of 288 = 0.997 | yes |
| `realisation / cell2 / 9.362` | 0.95 to 1.00 | 284 of 288 = 0.986 | yes |
| `realisation / cell3 / 9.362` | 0.95 to 1.00 | 282 of 288 = 0.979 | yes |
| `x13c / cell15_support / 9.362` | 0.15 to 0.46 | 94 of 288 = 0.326 | yes |
| `x13c / cell15_support / pooled` | 0.21 to 0.47 | 200 of 576 = 0.347 | yes |
| `retention / cell15_supports_of_the_reference` | 0.27 to 0.59 | 200 of 452 = 0.442 | yes |
| `x13c / cell19 / s0.5 / along` | 0.40 to 0.52 | 346 of 768 = 0.451 | yes |
| `x13c / cell19 / s0.5 / across` | 0.45 to 0.54 | 385 of 768 = 0.501 | yes |
| `x13c / cell19 / s1 / along` | 0.00 to 0.06 | 9 of 768 = 0.012 | yes |
| `x13c / cell19 / s1 / across` | 0.32 to 0.43 | 289 of 768 = 0.376 | yes |
| `shadow / recovery_as_the_scorer_counts` | 0.56 to 0.76 | 189 of 310 = 0.610 | yes |

**Secondary figures outside their range, 48 unseen** (2 of 84)

| Figure | Predicted range | Outcome |
|---|---|---|
| `x13c / veto / F4 / 8.64` | 0.15 to 0.54 | 51 of 92 = 0.554 |
| `retention / correlated_support / 9.362` | 0.79 to 1.00 | 57 of 79 = 0.722 |

**Headline figures, 64 pooled**

| Figure | Predicted range | Outcome | Inside |
|---|---|---|---|
| `x13c / support / 8.64` | 0.38 to 0.51 | 331 of 757 = 0.437 | yes |
| `x13c / veto / 8.64` | 0.38 to 0.54 | 178 of 378 = 0.471 | yes |
| `x13c / correlated_support / 8.64` | 0.21 to 0.40 | 114 of 381 = 0.299 | yes |
| `x13c / correlated_veto / 8.64` | 0.22 to 0.43 | 65 of 188 = 0.346 | yes |
| `realisation / cell0 / 8.64` | 0.95 to 1.00 | 379 of 384 = 0.987 | yes |
| `realisation / cell2 / 8.64` | 0.95 to 1.00 | 378 of 384 = 0.984 | yes |
| `realisation / cell3 / 8.64` | 0.95 to 1.00 | 378 of 384 = 0.984 | yes |
| `x13c / cell15_support / 8.64` | 0.28 to 0.47 | 142 of 384 = 0.370 | yes |
| `x13c / support / 9.362` | 0.26 to 0.38 | 243 of 762 = 0.319 | yes |
| `x13c / veto / 9.362` | 0.34 to 0.52 | 135 of 378 = 0.357 | yes |
| `x13c / correlated_support / 9.362` | 0.10 to 0.25 | 73 of 382 = 0.191 | yes |
| `x13c / correlated_veto / 9.362` | 0.20 to 0.41 | 44 of 188 = 0.234 | yes |
| `realisation / cell0 / 9.362` | 0.95 to 1.00 | 383 of 384 = 0.997 | yes |
| `realisation / cell2 / 9.362` | 0.95 to 1.00 | 379 of 384 = 0.987 | yes |
| `realisation / cell3 / 9.362` | 0.95 to 1.00 | 378 of 384 = 0.984 | yes |
| `x13c / cell15_support / 9.362` | 0.19 to 0.42 | 123 of 384 = 0.320 | yes |
| `x13c / cell15_support / pooled` | 0.24 to 0.44 | 265 of 768 = 0.345 | yes |
| `retention / cell15_supports_of_the_reference` | 0.31 to 0.55 | 265 of 604 = 0.439 | yes |
| `x13c / cell19 / s0.5 / along` | 0.41 to 0.51 | 464 of 1,024 = 0.453 | yes |
| `x13c / cell19 / s0.5 / across` | 0.46 to 0.53 | 513 of 1,024 = 0.501 | yes |
| `x13c / cell19 / s1 / along` | 0.00 to 0.05 | 15 of 1,024 = 0.015 | yes |
| `x13c / cell19 / s1 / across` | 0.33 to 0.42 | 385 of 1,024 = 0.376 | yes |
| `shadow / recovery_as_the_scorer_counts` | 0.59 to 0.74 | 260 of 416 = 0.625 | yes |

**Secondary figures outside their range, 64 pooled** (2 of 84)

| Figure | Predicted range | Outcome |
|---|---|---|
| `x13c / veto / F4 / 8.64` | 0.20 to 0.49 | 62 of 124 = 0.500 |
| `retention / correlated_support / 9.362` | 0.83 to 0.99 | 73 of 96 = 0.760 |

**Counts on the 48 unseen parents**

| Count | Predicted range | Outcome | Inside |
|---|---|---|---|
| `false_decisions / baseline_exp1010_verdict` | 283 to 686 | 374 | yes |
| `signed_decisions / baseline_exp1010_verdict` | 2,340 to 5,460 | 3,712 | yes |
| `vetoes_without_correspondence / baseline_exp1010_verdict` | 0 to 0 | 4 | no |
| `false_decisions / exp1010_psdfb_verdict` | 411 to 732 | 613 | yes |
| `signed_decisions / exp1010_psdfb_verdict` | 5,468 to 6,007 | 5,671 | yes |
| `vetoes_without_correspondence / exp1010_psdfb_verdict` | 9 to 88 | 21 | yes |
| `false_decisions / x11_verdict` | 84 to 221 | 154 | yes |
| `signed_decisions / x11_verdict` | 4,736 to 5,373 | 4,943 | yes |
| `vetoes_without_correspondence / x11_verdict` | 2 to 44 | 9 | yes |
| `false_decisions / x11g_verdict` | 71 to 217 | 134 | yes |
| `signed_decisions / x11g_verdict` | 4,693 to 5,345 | 4,887 | yes |
| `vetoes_without_correspondence / x11g_verdict` | 0 to 36 | 7 | yes |
| `signed_decisions / x13c_verdict` | 3,247 to 3,682 | 3,380 | yes |
| `vetoes_without_correspondence / x13c_verdict` | 0 to 11 | 0 | yes |
| `signed_decisions / x13c_oneratio_verdict` | 3,428 to 3,950 | 3,569 | yes |
| `vetoes_without_correspondence / x13c_oneratio_verdict` | 0 to 11 | 1 | yes |
| `rows_with_a_routed_envelope_call` | 5 to 59 | 22 | yes |
| `routed_envelope_calls` | 8 to 99 | 61 | yes |

Counts predicted to be zero on the 48 unseen parents: false_decisions_of_x13c: **3**; false_decisions_of_the_one_ratio_shadow: **3**; rows_with_a_fold_fit_exception: **0**; rows_whose_evaluation_raised: **0**; slots_that_fail_to_build: **0**.

**Yes-or-no calls** (the probability is the one I gave the statement before the draw)

| Statement | Probability | Outcome |
|---|---|---|
| S1_met  /  the_48_unseen_parents_alone | 0.75 | false |
| S2_primary_met  /  the_48_unseen_parents_alone | 0.97 | true |
| S2_correlated_subfloor_met  /  the_48_unseen_parents_alone | 0.62 | true |
| S2b_met  /  the_48_unseen_parents_alone | 0.995 | true |
| S2c_met  /  the_48_unseen_parents_alone | 0.9 | true |
| shadow_bar_met  /  the_48_unseen_parents_alone | 0.67 | false |
| all_stop_rules_met  /  the_48_unseen_parents_alone | 0.41 | false |
| S1_met  /  the_64_parents_pooled | 0.75 | false |
| S2_primary_met  /  the_64_parents_pooled | 0.995 | true |
| S2_correlated_subfloor_met  /  the_64_parents_pooled | 0.69 | true |
| S2b_met  /  the_64_parents_pooled | 0.999 | true |
| S2c_met  /  the_64_parents_pooled | 0.96 | true |
| shadow_bar_met  /  the_64_parents_pooled | 0.67 | false |
| all_stop_rules_met  /  the_64_parents_pooled | 0.49 | false |
| the stage runs clean: every planned observation built and evaluated, no evaluation raises, every unit on rust | 0.95 | true |
| no row carries a fold-fit exception | 0.8 | true |
| the backstop and committed-raised counters of the PSD routing are zero on every row | 0.95 | true |
| the three units run again in pure Python differ from the stage in no cell | 0.93 | true |
| the one-ratio shadow signs no false decision on the 48 parents | 0.68 | false |
| at least one of the three new blocks reads the correlated-noise SUPPORT fraction of cells 0 and 2 at 9.362 um under 0.15 | 0.8 | false |
| every false decision of x11g on the 48 parents that forms a lag ratio has its largest ratio over 0.40 (the limit is 0.25; the smallest seen so far is 0.457 in 407) | 0.6 | false |

Of 21 calls with an outcome, 14 fall on the side of one half that I gave the larger probability. Mean squared error of the probabilities: 0.1998 (a call of one half on everything scores 0.25).

| Call with several outcomes | Probabilities given | Outcome | Probability given to the outcome |
|---|---|---|---|
| stage reading on the 64 parents | EVERY_STOP_RULE_MET: 0.49; SCOPE_CEILING_DECISION_34B: 0.22; HARD_STOP_S1_FALSE_DECISION: 0.25; PAUSE_A_STOP_RULE_IS_MISSED: 0.03; HARD_STOP_DECISION_34A_GUARD_INDUCED_COLLAPSE: 0.01 | `HARD_STOP_S1_FALSE_DECISION` | 0.25 |
| Decision 34 given no false decision, 48 unseen | no_miss_at_9.362: 0.62; branch_34B: 0.32; branch_34A: 0.01; a_miss_with_neither_branch: 0.05 | the condition does not hold | none |
| Decision 34 given no false decision, 64 pooled | no_miss_at_9.362: 0.69; branch_34B: 0.29; branch_34A: 0.01; a_miss_with_neither_branch: 0.01 | the condition does not hold | none |
| direction split at 8.640 um, 48 unseen | CONFIRMED_ON_THESE_PARENTS: 0.25; NOT_REPRODUCED_ON_THESE_PARENTS: 0.6; OPEN: 0.15 | `CONFIRMED_ON_THESE_PARENTS` | 0.25 |

## 10. If a fresh draw of the 64-parent schedule were like these parents

A description, not a result: the parents of each noise model stand in for half of 64 new parents, with Dirichlet weights, 20,000 times. It says how often each yield rule would be met on a new draw if the new parents were like these.

| Share of resamples in which | 48 unseen | 64 pooled | A (Stage 3a) | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| `S2_primary_is_met` | 0.976 | 0.993 | 0.975 | 0.970 | 0.887 | 0.812 |
| `S2_correlated_subfloor_is_met` | 0.773 | 0.831 | 0.627 | 0.713 | 0.616 | 0.348 |
| `S2b_is_met` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `S2c_absolute_clause_is_met` | 0.997 | 0.998 | 0.903 | 1.000 | 0.955 | 0.887 |
| `S2c_retention_clause_is_met` | 0.413 | 0.383 | 0.380 | 0.578 | 0.449 | 0.319 |
| `S2c_is_met` | 0.997 | 0.998 | 0.903 | 1.000 | 0.955 | 0.887 |
| `S2_S2b_and_S2c_are_all_met` | 0.766 | 0.827 | 0.557 | 0.701 | 0.565 | 0.291 |
| `decision_34_no_miss_at_9.362` | 0.773 | 0.831 | 0.627 | 0.713 | 0.623 | 0.348 |
| `decision_34_branch_A` | 0.140 | 0.118 | 0.009 | 0.176 | 0.279 | 0.319 |
| `decision_34_branch_B` | 0.080 | 0.050 | 0.313 | 0.101 | 0.066 | 0.252 |
| `decision_34_a_miss_with_another_yield_rule_missed` | 0.007 | 0.002 | 0.050 | 0.011 | 0.031 | 0.082 |
| `the_revised_subfloor_clause_of_branch_34B_is_met_at_9.362` | 0.855 | 0.881 | 0.934 | 0.807 | 0.709 | 0.550 |
| `a_correlated_subfloor_miss_at_8.64` | 0.000 | 0.000 | 0.002 | 0.001 | 0.011 | 0.077 |
| `every_yield_rule_is_met_with_the_revised_clause_at_9.362` | 0.842 | 0.875 | 0.828 | 0.787 | 0.625 | 0.450 |

## 11. Cost

| Figure | Value |
|---|---|
| sum_of_unit_seconds | 148025.4 |
| sum_of_unit_seconds_in_hours | 41.12 |
| wall_seconds_all_invocations | 21300.1 |
| wall_hours_all_invocations | 5.92 |
| invocations | 1 |
| workers | 7 |
| units_reused_after_an_interruption | 0 |
| first_unit_finished_utc | 2026-12-25T09:32:30Z |
| last_unit_finished_utc | 2026-12-25T15:21:20Z |
| minutes_per_parent_min_median_max | [33.8, 54.2, 70.3] |
| unit_seconds_mean | 385.5 |
| unit_seconds_mean_at_stage_3a | 400.7 |
| unit_seconds_per_parent_over_stage_3a | 0.962 |
| by_block_sum_of_unit_seconds | {"B1": 50202.9, "B2": 48107.5, "B3": 49715.0} |
| seconds_per_observation_evaluation_mean_median_max | [2.961, 2.882, 10.926] |
| predicted | {"wall_hours_expected_range": [6.0, 8.5], "sum_of_unit_seconds_in_hours_expected_range": [39.0, 59.0], "wall_inside": false, "sum_of_unit_seconds_inside": true} |

Load sample before the launch, with no job of this session running: 2.21 of 8 logical processors busy on average (27.6 %).

## 12. Three units once more in pure Python

Rule fixed before the draw: 1. the unit with the most routed envelope calls; 2. of the others, the unit with the most signed decisions of x13c; 3. of the others, the unit with the most decisions of x11g that x13c removes. Ties: smaller parent, family order, smaller pitch.

| Parent | Family | Pitch (um) | Chosen for | Rows | Routed calls | Rows with a routed call | Signed by `x13c` | `x11g` decisions `x13c` removes |
|---|---|---|---|---|---|---|---|---|
| 12 | F5_periodic_ribbed | 8.64 | the most routed envelope calls | 130 | 37 | 10 | 0 | 0 |
| 13 | F6_low_snr_faint | 9.362 | the most signed decisions of x13c among the units not yet chosen | 124 | 0 | 0 | 23 | 6 |
| 57 | F6_low_snr_faint | 9.362 | the most decisions of x11g that x13c removes among the units not yet chosen | 124 | 0 | 0 | 9 | 19 |

**0 of 66,906 cells differ** over 378 rows and 177 columns (every column but `seconds_build_slot`, `seconds_evaluation`, `resolved_backend`). The rows hold 37 routed calls on 10 rows, 32 signed decisions of `x13c`, 25 decisions of `x11g` that `x13c` removes, and 71 rows on which some layer signs.

| Parent | Block | Family | Pitch (um) | Rows | Cells that differ | Backend | Seconds in pure Python | Seconds on rust in the stage | Ratio |
|---|---|---|---|---|---|---|---|---|---|
| 12 | B3 | F5_periodic_ribbed | 8.64 | 130 | 0 | python | 625.25 | 456.95 | 1.37 |
| 13 | B2 | F6_low_snr_faint | 9.362 | 124 | 0 | python | 585.63 | 388.07 | 1.51 |
| 57 | B3 | F6_low_snr_faint | 9.362 | 124 | 0 | python | 440.21 | 316.0 | 1.39 |

## 13. Parent by parent

| Parent | Block | Lattice | Fold | Rotation | Shear | Noise | Corner | 8.640: 0+2 `SUPPORT` | 8.640: cell 3 veto | 9.362: 0+2 `SUPPORT` | 9.362: cell 3 veto | Signed by `x13c` | False (`x11g` / `x13c`) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | A | chart_samples_on_voxel_centres | 1 | 1 | 1 | white | contrast_1p00_noise_0p40 | 9 of 12 = 0.750 | 5 of 6 = 0.833 | 8 of 12 = 0.667 | 5 of 6 = 0.833 | 111 | 10 / 0 |
| 1 | B1 | chart_samples_on_voxel_centres | 1 | 1 | 1 | white | contrast_0p90_noise_0p55 | 9 of 12 = 0.750 | 4 of 6 = 0.667 | 7 of 12 = 0.583 | 3 of 6 = 0.500 | 108 | 0 / 0 |
| 2 | B2 | chart_samples_on_voxel_centres | 1 | 1 | 1 | correlated | contrast_1p00_noise_0p40 | 3 of 12 = 0.250 | 2 of 6 = 0.333 | 2 of 12 = 0.167 | 3 of 6 = 0.500 | 45 | 2 / 0 |
| 3 | B3 | chart_samples_on_voxel_centres | 1 | 1 | 1 | correlated | contrast_0p90_noise_0p55 | 6 of 12 = 0.500 | 2 of 6 = 0.333 | 4 of 12 = 0.333 | 2 of 6 = 0.333 | 48 | 0 / 0 |
| 4 | B1 | chart_samples_on_voxel_centres | 1 | 1 | -1 | white | contrast_1p00_noise_0p40 | 8 of 11 = 0.727 | 3 of 6 = 0.500 | 6 of 12 = 0.500 | 5 of 6 = 0.833 | 103 | 11 / 0 |
| 5 | A | chart_samples_on_voxel_centres | 1 | 1 | -1 | white | contrast_0p90_noise_0p55 | 6 of 11 = 0.545 | 2 of 6 = 0.333 | 3 of 12 = 0.250 | 0 of 6 = 0.000 | 101 | 1 / 0 |
| 6 | B3 | chart_samples_on_voxel_centres | 1 | 1 | -1 | correlated | contrast_1p00_noise_0p40 | 5 of 12 = 0.417 | 6 of 6 = 1.000 | 4 of 12 = 0.333 | 0 of 6 = 0.000 | 39 | 0 / 0 |
| 7 | B2 | chart_samples_on_voxel_centres | 1 | 1 | -1 | correlated | contrast_0p90_noise_0p55 | 3 of 12 = 0.250 | 1 of 6 = 0.167 | 0 of 12 = 0.000 | 1 of 6 = 0.167 | 44 | 0 / 0 |
| 8 | B2 | chart_samples_on_voxel_centres | 1 | -1 | 1 | white | contrast_1p00_noise_0p40 | 8 of 12 = 0.667 | 6 of 6 = 1.000 | 6 of 12 = 0.500 | 4 of 6 = 0.667 | 99 | 3 / 0 |
| 9 | B3 | chart_samples_on_voxel_centres | 1 | -1 | 1 | white | contrast_0p90_noise_0p55 | 6 of 10 = 0.600 | 5 of 6 = 0.833 | 1 of 12 = 0.083 | 5 of 6 = 0.833 | 92 | 4 / 0 |
| 10 | A | chart_samples_on_voxel_centres | 1 | -1 | 1 | correlated | contrast_1p00_noise_0p40 | 6 of 12 = 0.500 | 1 of 6 = 0.167 | 1 of 12 = 0.083 | 3 of 6 = 0.500 | 42 | 4 / 0 |
| 11 | B1 | chart_samples_on_voxel_centres | 1 | -1 | 1 | correlated | contrast_0p90_noise_0p55 | 2 of 12 = 0.167 | 2 of 6 = 0.333 | 3 of 12 = 0.250 | 2 of 6 = 0.333 | 36 | 4 / 0 |
| 12 | B3 | chart_samples_on_voxel_centres | 1 | -1 | -1 | white | contrast_1p00_noise_0p40 | 9 of 12 = 0.750 | 4 of 6 = 0.667 | 6 of 12 = 0.500 | 2 of 6 = 0.333 | 96 | 2 / 0 |
| 13 | B2 | chart_samples_on_voxel_centres | 1 | -1 | -1 | white | contrast_0p90_noise_0p55 | 6 of 12 = 0.500 | 2 of 6 = 0.333 | 7 of 12 = 0.583 | 2 of 6 = 0.333 | 95 | 7 / 0 |
| 14 | B1 | chart_samples_on_voxel_centres | 1 | -1 | -1 | correlated | contrast_1p00_noise_0p40 | 5 of 12 = 0.417 | 2 of 6 = 0.333 | 1 of 12 = 0.083 | 0 of 6 = 0.000 | 44 | 0 / 0 |
| 15 | A | chart_samples_on_voxel_centres | 1 | -1 | -1 | correlated | contrast_0p90_noise_0p55 | 3 of 12 = 0.250 | 2 of 6 = 0.333 | 0 of 12 = 0.000 | 3 of 6 = 0.500 | 53 | 0 / 0 |
| 16 | B3 | chart_samples_on_voxel_centres | -1 | 1 | 1 | white | contrast_1p00_noise_0p40 | 11 of 12 = 0.917 | 4 of 6 = 0.667 | 8 of 12 = 0.667 | 2 of 6 = 0.333 | 114 | 7 / 0 |
| 17 | B2 | chart_samples_on_voxel_centres | -1 | 1 | 1 | white | contrast_0p90_noise_0p55 | 10 of 12 = 0.833 | 2 of 6 = 0.333 | 9 of 12 = 0.750 | 2 of 6 = 0.333 | 115 | 1 / 0 |
| 18 | B1 | chart_samples_on_voxel_centres | -1 | 1 | 1 | correlated | contrast_1p00_noise_0p40 | 8 of 12 = 0.667 | 5 of 6 = 0.833 | 4 of 12 = 0.333 | 2 of 6 = 0.333 | 59 | 7 / 0 |
| 19 | A | chart_samples_on_voxel_centres | -1 | 1 | 1 | correlated | contrast_0p90_noise_0p55 | 2 of 12 = 0.167 | 2 of 6 = 0.333 | 3 of 12 = 0.250 | 2 of 6 = 0.333 | 38 | 1 / 0 |
| 20 | B2 | chart_samples_on_voxel_centres | -1 | 1 | -1 | white | contrast_1p00_noise_0p40 | 10 of 11 = 0.909 | 5 of 6 = 0.833 | 6 of 12 = 0.500 | 3 of 6 = 0.500 | 112 | 1 / 0 |
| 21 | B3 | chart_samples_on_voxel_centres | -1 | 1 | -1 | white | contrast_0p90_noise_0p55 | 7 of 12 = 0.583 | 2 of 6 = 0.333 | 4 of 11 = 0.364 | 1 of 6 = 0.167 | 111 | 4 / 0 |
| 22 | A | chart_samples_on_voxel_centres | -1 | 1 | -1 | correlated | contrast_1p00_noise_0p40 | 6 of 12 = 0.500 | 4 of 6 = 0.667 | 2 of 12 = 0.167 | 0 of 6 = 0.000 | 59 | 0 / 0 |
| 23 | B1 | chart_samples_on_voxel_centres | -1 | 1 | -1 | correlated | contrast_0p90_noise_0p55 | 2 of 11 = 0.182 | 2 of 6 = 0.333 | 3 of 12 = 0.250 | 1 of 6 = 0.167 | 40 | 0 / 0 |
| 24 | B1 | chart_samples_on_voxel_centres | -1 | -1 | 1 | white | contrast_1p00_noise_0p40 | 10 of 12 = 0.833 | 4 of 6 = 0.667 | 6 of 12 = 0.500 | 2 of 6 = 0.333 | 110 | 2 / 0 |
| 25 | A | chart_samples_on_voxel_centres | -1 | -1 | 1 | white | contrast_0p90_noise_0p55 | 7 of 12 = 0.583 | 5 of 6 = 0.833 | 7 of 12 = 0.583 | 4 of 6 = 0.667 | 104 | 8 / 0 |
| 26 | B3 | chart_samples_on_voxel_centres | -1 | -1 | 1 | correlated | contrast_1p00_noise_0p40 | 3 of 12 = 0.250 | 1 of 4 = 0.250 | 7 of 12 = 0.583 | 0 of 4 = 0.000 | 57 | 0 / 0 |
| 27 | B2 | chart_samples_on_voxel_centres | -1 | -1 | 1 | correlated | contrast_0p90_noise_0p55 | 5 of 12 = 0.417 | 4 of 6 = 0.667 | 2 of 12 = 0.167 | 2 of 6 = 0.333 | 64 | 0 / 0 |
| 28 | A | chart_samples_on_voxel_centres | -1 | -1 | -1 | white | contrast_1p00_noise_0p40 | 8 of 12 = 0.667 | 4 of 6 = 0.667 | 7 of 12 = 0.583 | 3 of 6 = 0.500 | 105 | 6 / 0 |
| 29 | B1 | chart_samples_on_voxel_centres | -1 | -1 | -1 | white | contrast_0p90_noise_0p55 | 5 of 12 = 0.417 | 1 of 4 = 0.250 | 5 of 11 = 0.455 | 0 of 4 = 0.000 | 102 | 4 / 0 |
| 30 | B2 | chart_samples_on_voxel_centres | -1 | -1 | -1 | correlated | contrast_1p00_noise_0p40 | 8 of 12 = 0.667 | 3 of 6 = 0.500 | 5 of 12 = 0.417 | 0 of 6 = 0.000 | 56 | 0 / 0 |
| 31 | B3 | chart_samples_on_voxel_centres | -1 | -1 | -1 | correlated | contrast_0p90_noise_0p55 | 1 of 12 = 0.083 | 0 of 6 = 0.000 | 0 of 12 = 0.000 | 0 of 6 = 0.000 | 28 | 0 / 0 |
| 32 | B3 | chart_samples_half_way_between_voxels | 1 | 1 | 1 | white | contrast_1p00_noise_0p40 | 3 of 12 = 0.250 | 4 of 6 = 0.667 | 6 of 12 = 0.500 | 3 of 6 = 0.500 | 90 | 4 / 0 |
| 33 | B2 | chart_samples_half_way_between_voxels | 1 | 1 | 1 | white | contrast_0p90_noise_0p55 | 4 of 11 = 0.364 | 3 of 6 = 0.500 | 6 of 12 = 0.500 | 2 of 6 = 0.333 | 86 | 3 / 0 |
| 34 | B1 | chart_samples_half_way_between_voxels | 1 | 1 | 1 | correlated | contrast_1p00_noise_0p40 | 4 of 12 = 0.333 | 4 of 6 = 0.667 | 2 of 12 = 0.167 | 2 of 6 = 0.333 | 61 | 5 / 0 |
| 35 | A | chart_samples_half_way_between_voxels | 1 | 1 | 1 | correlated | contrast_0p90_noise_0p55 | 6 of 12 = 0.500 | 1 of 6 = 0.167 | 3 of 12 = 0.250 | 2 of 6 = 0.333 | 33 | 0 / 0 |
| 36 | B2 | chart_samples_half_way_between_voxels | 1 | 1 | -1 | white | contrast_1p00_noise_0p40 | 6 of 12 = 0.500 | 2 of 6 = 0.333 | 2 of 12 = 0.167 | 1 of 6 = 0.167 | 76 | 3 / 0 |
| 37 | B3 | chart_samples_half_way_between_voxels | 1 | 1 | -1 | white | contrast_0p90_noise_0p55 | 6 of 12 = 0.500 | 6 of 6 = 1.000 | 2 of 12 = 0.167 | 4 of 6 = 0.667 | 95 | 7 / 0 |
| 38 | A | chart_samples_half_way_between_voxels | 1 | 1 | -1 | correlated | contrast_1p00_noise_0p40 | 2 of 12 = 0.167 | 1 of 6 = 0.167 | 1 of 11 = 0.091 | 3 of 6 = 0.500 | 53 | 0 / 0 |
| 39 | B1 | chart_samples_half_way_between_voxels | 1 | 1 | -1 | correlated | contrast_0p90_noise_0p55 | 1 of 10 = 0.100 | 1 of 6 = 0.167 | 1 of 11 = 0.091 | 2 of 6 = 0.333 | 29 | 0 / 0 |
| 40 | B1 | chart_samples_half_way_between_voxels | 1 | -1 | 1 | white | contrast_1p00_noise_0p40 | 6 of 12 = 0.500 | 5 of 6 = 0.833 | 4 of 12 = 0.333 | 5 of 6 = 0.833 | 105 | 2 / 0 |
| 41 | A | chart_samples_half_way_between_voxels | 1 | -1 | 1 | white | contrast_0p90_noise_0p55 | 5 of 12 = 0.417 | 4 of 6 = 0.667 | 4 of 12 = 0.333 | 2 of 6 = 0.333 | 96 | 2 / 0 |
| 42 | B3 | chart_samples_half_way_between_voxels | 1 | -1 | 1 | correlated | contrast_1p00_noise_0p40 | 7 of 12 = 0.583 | 2 of 6 = 0.333 | 2 of 12 = 0.167 | 1 of 6 = 0.167 | 47 | 5 / 0 |
| 43 | B2 | chart_samples_half_way_between_voxels | 1 | -1 | 1 | correlated | contrast_0p90_noise_0p55 | 1 of 12 = 0.083 | 2 of 6 = 0.333 | 1 of 12 = 0.083 | 2 of 6 = 0.333 | 29 | 13 / 3 |
| 44 | A | chart_samples_half_way_between_voxels | 1 | -1 | -1 | white | contrast_1p00_noise_0p40 | 9 of 12 = 0.750 | 4 of 6 = 0.667 | 5 of 12 = 0.417 | 5 of 6 = 0.833 | 100 | 1 / 0 |
| 45 | B1 | chart_samples_half_way_between_voxels | 1 | -1 | -1 | white | contrast_0p90_noise_0p55 | 6 of 10 = 0.600 | 2 of 6 = 0.333 | 5 of 10 = 0.500 | 2 of 6 = 0.333 | 86 | 0 / 0 |
| 46 | B2 | chart_samples_half_way_between_voxels | 1 | -1 | -1 | correlated | contrast_1p00_noise_0p40 | 6 of 12 = 0.500 | 2 of 6 = 0.333 | 0 of 12 = 0.000 | 0 of 6 = 0.000 | 47 | 0 / 0 |
| 47 | B3 | chart_samples_half_way_between_voxels | 1 | -1 | -1 | correlated | contrast_0p90_noise_0p55 | 0 of 12 = 0.000 | 0 of 4 = 0.000 | 0 of 12 = 0.000 | 0 of 4 = 0.000 | 26 | 0 / 0 |
| 48 | A | chart_samples_half_way_between_voxels | -1 | 1 | 1 | white | contrast_1p00_noise_0p40 | 7 of 12 = 0.583 | 3 of 6 = 0.500 | 4 of 12 = 0.333 | 4 of 6 = 0.667 | 91 | 11 / 0 |
| 49 | B1 | chart_samples_half_way_between_voxels | -1 | 1 | 1 | white | contrast_0p90_noise_0p55 | 4 of 12 = 0.333 | 1 of 6 = 0.167 | 5 of 12 = 0.417 | 2 of 6 = 0.333 | 93 | 0 / 0 |
| 50 | B2 | chart_samples_half_way_between_voxels | -1 | 1 | 1 | correlated | contrast_1p00_noise_0p40 | 2 of 12 = 0.167 | 0 of 6 = 0.000 | 7 of 12 = 0.583 | 3 of 6 = 0.500 | 49 | 1 / 0 |
| 51 | B3 | chart_samples_half_way_between_voxels | -1 | 1 | 1 | correlated | contrast_0p90_noise_0p55 | 3 of 12 = 0.250 | 0 of 6 = 0.000 | 3 of 12 = 0.250 | 0 of 6 = 0.000 | 45 | 4 / 0 |
| 52 | B1 | chart_samples_half_way_between_voxels | -1 | 1 | -1 | white | contrast_1p00_noise_0p40 | 6 of 12 = 0.500 | 4 of 6 = 0.667 | 7 of 12 = 0.583 | 3 of 6 = 0.500 | 97 | 12 / 0 |
| 53 | A | chart_samples_half_way_between_voxels | -1 | 1 | -1 | white | contrast_0p90_noise_0p55 | 5 of 12 = 0.417 | 2 of 6 = 0.333 | 7 of 12 = 0.583 | 4 of 6 = 0.667 | 92 | 2 / 0 |
| 54 | B3 | chart_samples_half_way_between_voxels | -1 | 1 | -1 | correlated | contrast_1p00_noise_0p40 | 4 of 12 = 0.333 | 3 of 6 = 0.500 | 2 of 12 = 0.167 | 3 of 6 = 0.500 | 53 | 0 / 0 |
| 55 | B2 | chart_samples_half_way_between_voxels | -1 | 1 | -1 | correlated | contrast_0p90_noise_0p55 | 1 of 12 = 0.083 | 3 of 6 = 0.500 | 1 of 12 = 0.083 | 1 of 6 = 0.167 | 45 | 0 / 0 |
| 56 | B2 | chart_samples_half_way_between_voxels | -1 | -1 | 1 | white | contrast_1p00_noise_0p40 | 4 of 12 = 0.333 | 5 of 6 = 0.833 | 5 of 12 = 0.417 | 2 of 6 = 0.333 | 101 | 4 / 0 |
| 57 | B3 | chart_samples_half_way_between_voxels | -1 | -1 | 1 | white | contrast_0p90_noise_0p55 | 7 of 12 = 0.583 | 2 of 6 = 0.333 | 4 of 12 = 0.333 | 4 of 6 = 0.667 | 78 | 2 / 0 |
| 58 | A | chart_samples_half_way_between_voxels | -1 | -1 | 1 | correlated | contrast_1p00_noise_0p40 | 3 of 12 = 0.250 | 3 of 6 = 0.500 | 5 of 12 = 0.417 | 1 of 6 = 0.167 | 49 | 1 / 0 |
| 59 | B1 | chart_samples_half_way_between_voxels | -1 | -1 | 1 | correlated | contrast_0p90_noise_0p55 | 3 of 12 = 0.250 | 1 of 6 = 0.167 | 3 of 12 = 0.250 | 0 of 6 = 0.000 | 34 | 5 / 0 |
| 60 | B3 | chart_samples_half_way_between_voxels | -1 | -1 | -1 | white | contrast_1p00_noise_0p40 | 6 of 12 = 0.500 | 4 of 6 = 0.667 | 5 of 12 = 0.417 | 3 of 6 = 0.500 | 86 | 3 / 0 |
| 61 | B2 | chart_samples_half_way_between_voxels | -1 | -1 | -1 | white | contrast_0p90_noise_0p55 | 4 of 12 = 0.333 | 4 of 6 = 0.667 | 3 of 12 = 0.250 | 2 of 6 = 0.333 | 69 | 2 / 0 |
| 62 | B1 | chart_samples_half_way_between_voxels | -1 | -1 | -1 | correlated | contrast_1p00_noise_0p40 | 2 of 12 = 0.167 | 2 of 6 = 0.333 | 0 of 12 = 0.000 | 2 of 6 = 0.333 | 36 | 0 / 0 |
| 63 | A | chart_samples_half_way_between_voxels | -1 | -1 | -1 | correlated | contrast_0p90_noise_0p55 | 1 of 12 = 0.083 | 1 of 6 = 0.167 | 1 of 12 = 0.083 | 1 of 6 = 0.167 | 28 | 0 / 0 |

### 13.1 By factor level (64 parents)

| Factor | Level | Parents | 8.640: 0+2 `SUPPORT` | 8.640: cell 3 veto | 9.362: 0+2 `SUPPORT` | 9.362: cell 3 veto |
|---|---|---|---|---|---|---|
| lattice_position | chart_samples_half_way_between_voxels | 32 | 134 of 379 = 0.354 | 81 of 190 = 0.426 | 106 of 380 = 0.279 | 71 of 190 = 0.374 |
| lattice_position | chart_samples_on_voxel_centres | 32 | 197 of 378 = 0.521 | 97 of 188 = 0.516 | 137 of 382 = 0.359 | 64 of 188 = 0.340 |
| fold_sign | -1 | 32 | 165 of 382 = 0.432 | 86 of 188 = 0.457 | 140 of 382 = 0.366 | 59 of 188 = 0.314 |
| fold_sign | 1 | 32 | 166 of 375 = 0.443 | 92 of 190 = 0.484 | 103 of 380 = 0.271 | 76 of 190 = 0.400 |
| local_rotation_sign | -1 | 32 | 162 of 380 = 0.426 | 89 of 186 = 0.478 | 111 of 381 = 0.291 | 64 of 186 = 0.344 |
| local_rotation_sign | 1 | 32 | 169 of 377 = 0.448 | 89 of 192 = 0.464 | 132 of 381 = 0.346 | 71 of 192 = 0.370 |
| local_shear_sign | -1 | 32 | 157 of 376 = 0.418 | 84 of 188 = 0.447 | 101 of 378 = 0.267 | 57 of 188 = 0.303 |
| local_shear_sign | 1 | 32 | 174 of 381 = 0.457 | 94 of 190 = 0.495 | 142 of 384 = 0.370 | 78 of 190 = 0.411 |
| noise_model | correlated_gaussian_sigma_0p6_vx | 32 | 114 of 381 = 0.299 | 65 of 188 = 0.346 | 73 of 382 = 0.191 | 44 of 188 = 0.234 |
| noise_model | white | 32 | 217 of 376 = 0.577 | 113 of 190 = 0.595 | 170 of 380 = 0.447 | 91 of 190 = 0.479 |
| faint_corner | contrast_0p90_noise_0p55 | 32 | 137 of 375 = 0.365 | 71 of 188 = 0.378 | 107 of 379 = 0.282 | 60 of 188 = 0.319 |
| faint_corner | contrast_1p00_noise_0p40 | 32 | 194 of 382 = 0.508 | 107 of 190 = 0.563 | 136 of 383 = 0.355 | 75 of 190 = 0.395 |

## 14. Addendum: the station-pair line as a gate

A description fixed while the stage ran (its freeze was written at 2026-12-25T09:53:31Z, with 22 of 384 units finished and no row of the stage read). No bar, no stop rule and no hold depends on it. It draws no entropy. It is not Round 10.12.

Two layers that exist nowhere in the arm, computed from columns of the rows: `pair_line_gate` is the verdict of `x11g` where the station-pair line is defined and its zero-separation intercept is at least 1.0 voxel (the rule Note 014, Decision 36, names); `x13c_or_pair_line` is the verdict of `x13c` where it signs and otherwise that of the gate.

| Set of rows | Layer | Signed | `SUPPORT` of `CORRECT` | Veto of `WRONG` | False decisions | Parents with a false decision | Bound | False by cell |
|---|---|---|---|---|---|---|---|---|
| 48 unseen | `x11g` | 4,887 | 2,521 | 2,225 | 134 | 30 of 48 | 0.7417 | cell14: 134 |
| 48 unseen | `x13c` | 3,380 | 1,896 | 1,481 | 3 | 1 of 48 | 0.0951 | cell14: 3 |
| 48 unseen | `pair_line_gate` | 4,657 | 2,454 | 2,195 | 6 | 2 of 48 | 0.1254 | cell14: 6 |
| 48 unseen | `x13c_or_pair_line` | 4,693 | 2,487 | 2,197 | 7 | 2 of 48 | 0.1254 | cell14: 7 |
| 64 pooled | `x11g` | 6,560 | 3,362 | 3,006 | 181 | 41 of 64 | 0.7404 | cell14: 181 |
| 64 pooled | `x13c` | 4,535 | 2,530 | 2,001 | 3 | 1 of 64 | 0.0720 | cell14: 3 |
| 64 pooled | `pair_line_gate` | 6,258 | 3,277 | 2,969 | 6 | 2 of 64 | 0.0951 | cell14: 6 |
| 64 pooled | `x13c_or_pair_line` | 6,303 | 3,318 | 2,972 | 7 | 2 of 64 | 0.0951 | cell14: 7 |
| A (Stage 3a) | `x11g` | 1,673 | 841 | 781 | 47 | 11 of 16 | 0.8679 | cell14: 47 |
| A (Stage 3a) | `x13c` | 1,155 | 634 | 520 | 0 | 0 of 16 | 0.1707 | none |
| A (Stage 3a) | `pair_line_gate` | 1,601 | 823 | 774 | 0 | 0 of 16 | 0.1707 | none |
| A (Stage 3a) | `x13c_or_pair_line` | 1,610 | 831 | 775 | 0 | 0 of 16 | 0.1707 | none |
| B1 | `x11g` | 1,646 | 846 | 744 | 52 | 9 of 16 | 0.7733 | cell14: 52 |
| B1 | `x13c` | 1,143 | 640 | 503 | 0 | 0 of 16 | 0.1707 | none |
| B1 | `pair_line_gate` | 1,556 | 823 | 731 | 2 | 1 of 16 | 0.2640 | cell14: 2 |
| B1 | `x13c_or_pair_line` | 1,569 | 836 | 731 | 2 | 1 of 16 | 0.2640 | cell14: 2 |
| B2 | `x11g` | 1,644 | 847 | 755 | 40 | 11 of 16 | 0.8679 | cell14: 40 |
| B2 | `x13c` | 1,132 | 630 | 499 | 3 | 1 of 16 | 0.2640 | cell14: 3 |
| B2 | `pair_line_gate` | 1,565 | 816 | 743 | 4 | 1 of 16 | 0.2640 | cell14: 4 |
| B2 | `x13c_or_pair_line` | 1,582 | 830 | 745 | 5 | 1 of 16 | 0.2640 | cell14: 5 |
| B3 | `x11g` | 1,597 | 828 | 726 | 42 | 10 of 16 | 0.8222 | cell14: 42 |
| B3 | `x13c` | 1,105 | 626 | 479 | 0 | 0 of 16 | 0.1707 | none |
| B3 | `pair_line_gate` | 1,536 | 815 | 721 | 0 | 0 of 16 | 0.1707 | none |
| B3 | `x13c_or_pair_line` | 1,542 | 821 | 721 | 0 | 0 of 16 | 0.1707 | none |

**Yield, 48 unseen**

| Figure | `x11g` | `x13c` | `pair_line_gate` | `x13c_or_pair_line` |
|---|---|---|---|---|
| `8.64 / all / cells0and2_support` | 276 of 566 = 0.488 | 246 of 566 = 0.435 | 255 of 566 = 0.451 | 270 of 566 = 0.477 |
| `8.64 / all / cell3_veto` | 153 of 282 = 0.543 | 134 of 282 = 0.475 | 147 of 282 = 0.521 | 147 of 282 = 0.521 |
| `8.64 / white / cells0and2_support` | 176 of 281 = 0.626 | 161 of 281 = 0.573 | 162 of 281 = 0.577 | 173 of 281 = 0.616 |
| `8.64 / white / cell3_veto` | 93 of 142 = 0.655 | 84 of 142 = 0.592 | 89 of 142 = 0.627 | 89 of 142 = 0.627 |
| `8.64 / correlated / cells0and2_support` | 100 of 285 = 0.351 | 85 of 285 = 0.298 | 93 of 285 = 0.326 | 97 of 285 = 0.340 |
| `8.64 / correlated / cell3_veto` | 60 of 140 = 0.429 | 50 of 140 = 0.357 | 58 of 140 = 0.414 | 58 of 140 = 0.414 |
| `8.64 / cell15_support` | 114 of 288 = 0.396 | 106 of 288 = 0.368 | 108 of 288 = 0.375 | 109 of 288 = 0.378 |
| `9.362 / all / cells0and2_support` | 216 of 571 = 0.378 | 182 of 571 = 0.319 | 201 of 571 = 0.352 | 209 of 571 = 0.366 |
| `9.362 / all / cell3_veto` | 102 of 282 = 0.362 | 93 of 282 = 0.330 | 102 of 282 = 0.362 | 102 of 282 = 0.362 |
| `9.362 / white / cells0and2_support` | 144 of 284 = 0.507 | 125 of 284 = 0.440 | 133 of 284 = 0.468 | 141 of 284 = 0.496 |
| `9.362 / white / cell3_veto` | 69 of 142 = 0.486 | 64 of 142 = 0.451 | 69 of 142 = 0.486 | 69 of 142 = 0.486 |
| `9.362 / correlated / cells0and2_support` | 72 of 287 = 0.251 | 57 of 287 = 0.199 | 68 of 287 = 0.237 | 68 of 287 = 0.237 |
| `9.362 / correlated / cell3_veto` | 33 of 140 = 0.236 | 29 of 140 = 0.207 | 33 of 140 = 0.236 | 33 of 140 = 0.236 |
| `9.362 / cell15_support` | 106 of 288 = 0.368 | 94 of 288 = 0.326 | 100 of 288 = 0.347 | 102 of 288 = 0.354 |
| `pooled / cell15_support` | 220 of 576 = 0.382 | 200 of 576 = 0.347 | 208 of 576 = 0.361 | 211 of 576 = 0.366 |
| `cell19 / s0.5 / along / support` | 407 of 768 = 0.530 | 346 of 768 = 0.451 | 407 of 768 = 0.530 | 407 of 768 = 0.530 |
| `cell19 / s0.5 / across / support` | 417 of 768 = 0.543 | 385 of 768 = 0.501 | 417 of 768 = 0.543 | 417 of 768 = 0.543 |
| `cell19 / s1 / along / support` | 317 of 768 = 0.413 | 9 of 768 = 0.012 | 317 of 768 = 0.413 | 317 of 768 = 0.413 |
| `cell19 / s1 / across / support` | 344 of 768 = 0.448 | 289 of 768 = 0.376 | 344 of 768 = 0.448 | 344 of 768 = 0.448 |
| `cell16 / s2 / along / support` | 17 of 768 = 0.022 | 0 of 768 = 0.000 | 17 of 768 = 0.022 | 17 of 768 = 0.022 |
| `cell16 / s2 / across / support` | 35 of 768 = 0.046 | 0 of 768 = 0.000 | 35 of 768 = 0.046 | 35 of 768 = 0.046 |
| `cell16 / s3 / along / support` | 0 of 768 = 0.000 | 0 of 768 = 0.000 | 0 of 768 = 0.000 | 0 of 768 = 0.000 |
| `cell16 / s3 / across / support` | 0 of 768 = 0.000 | 0 of 768 = 0.000 | 0 of 768 = 0.000 | 0 of 768 = 0.000 |

**Yield, 64 pooled**

| Figure | `x11g` | `x13c` | `pair_line_gate` | `x13c_or_pair_line` |
|---|---|---|---|---|
| `8.64 / all / cells0and2_support` | 375 of 757 = 0.495 | 331 of 757 = 0.437 | 343 of 757 = 0.453 | 362 of 757 = 0.478 |
| `8.64 / all / cell3_veto` | 209 of 378 = 0.553 | 178 of 378 = 0.471 | 200 of 378 = 0.529 | 201 of 378 = 0.532 |
| `8.64 / white / cells0and2_support` | 242 of 376 = 0.644 | 217 of 376 = 0.577 | 219 of 376 = 0.582 | 234 of 376 = 0.622 |
| `8.64 / white / cell3_veto` | 127 of 190 = 0.668 | 113 of 190 = 0.595 | 122 of 190 = 0.642 | 122 of 190 = 0.642 |
| `8.64 / correlated / cells0and2_support` | 133 of 381 = 0.349 | 114 of 381 = 0.299 | 124 of 381 = 0.325 | 128 of 381 = 0.336 |
| `8.64 / correlated / cell3_veto` | 82 of 188 = 0.436 | 65 of 188 = 0.346 | 78 of 188 = 0.415 | 79 of 188 = 0.420 |
| `8.64 / cell15_support` | 154 of 384 = 0.401 | 142 of 384 = 0.370 | 148 of 384 = 0.385 | 149 of 384 = 0.388 |
| `9.362 / all / cells0and2_support` | 280 of 762 = 0.367 | 243 of 762 = 0.319 | 262 of 762 = 0.344 | 272 of 762 = 0.357 |
| `9.362 / all / cell3_veto` | 149 of 378 = 0.394 | 135 of 378 = 0.357 | 149 of 378 = 0.394 | 149 of 378 = 0.394 |
| `9.362 / white / cells0and2_support` | 191 of 380 = 0.503 | 170 of 380 = 0.447 | 177 of 380 = 0.466 | 187 of 380 = 0.492 |
| `9.362 / white / cell3_veto` | 98 of 190 = 0.516 | 91 of 190 = 0.479 | 98 of 190 = 0.516 | 98 of 190 = 0.516 |
| `9.362 / correlated / cells0and2_support` | 89 of 382 = 0.233 | 73 of 382 = 0.191 | 85 of 382 = 0.223 | 85 of 382 = 0.223 |
| `9.362 / correlated / cell3_veto` | 51 of 188 = 0.271 | 44 of 188 = 0.234 | 51 of 188 = 0.271 | 51 of 188 = 0.271 |
| `9.362 / cell15_support` | 141 of 384 = 0.367 | 123 of 384 = 0.320 | 135 of 384 = 0.352 | 137 of 384 = 0.357 |
| `pooled / cell15_support` | 295 of 768 = 0.384 | 265 of 768 = 0.345 | 283 of 768 = 0.368 | 286 of 768 = 0.372 |
| `cell19 / s0.5 / along / support` | 545 of 1,024 = 0.532 | 464 of 1,024 = 0.453 | 545 of 1,024 = 0.532 | 545 of 1,024 = 0.532 |
| `cell19 / s0.5 / across / support` | 557 of 1,024 = 0.544 | 513 of 1,024 = 0.501 | 557 of 1,024 = 0.544 | 557 of 1,024 = 0.544 |
| `cell19 / s1 / along / support` | 425 of 1,024 = 0.415 | 15 of 1,024 = 0.015 | 425 of 1,024 = 0.415 | 425 of 1,024 = 0.415 |
| `cell19 / s1 / across / support` | 453 of 1,024 = 0.442 | 385 of 1,024 = 0.376 | 453 of 1,024 = 0.442 | 453 of 1,024 = 0.442 |
| `cell16 / s2 / along / support` | 23 of 1,024 = 0.022 | 0 of 1,024 = 0.000 | 23 of 1,024 = 0.022 | 23 of 1,024 = 0.022 |
| `cell16 / s2 / across / support` | 45 of 1,024 = 0.044 | 0 of 1,024 = 0.000 | 45 of 1,024 = 0.044 | 45 of 1,024 = 0.044 |
| `cell16 / s3 / along / support` | 0 of 1,024 = 0.000 | 0 of 1,024 = 0.000 | 0 of 1,024 = 0.000 | 0 of 1,024 = 0.000 |
| `cell16 / s3 / across / support` | 0 of 1,024 = 0.000 | 0 of 1,024 = 0.000 | 0 of 1,024 = 0.000 | 0 of 1,024 = 0.000 |

**The intercept (voxels) on four groups of rows**

| Set of rows | Group | Rows | With a line | Intercept: min, q1, median, q3, max | At or over 0.75 | At or over 1.0 | Under one voxel, by cell | Why no line |
|---|---|---|---|---|---|---|---|---|
| 48 unseen | false decisions of `x11g` | 134 | 134 | [0.0241, 0.1391, 0.276, 0.4659, 1.5633] | 17 of 134 = 0.127 | 6 of 134 = 0.045 |  | none |
| 48 unseen | correct decisions of `x11g` the lag test removed | 1369 | 1333 | [0.2054, 1.8541, 1.9641, 2.0808, 13.8068] | 1,316 of 1,333 = 0.987 | 1,307 of 1,333 = 0.980 | cell00: 6; cell02: 7; cell04: 4; cell15: 9 | only 0 of 4 pairs gave an interior lag: 25; only 1 of 4 pairs gave an interior lag: 8; only 2 of 4 pairs gave an interior lag: 3 |
| 48 unseen | decisions `x13c` keeps | 3380 | 3378 | [0.4534, 1.9024, 2.0473, 2.3357, 21.8378] | 3,364 of 3,378 = 0.996 | 3,344 of 3,378 = 0.990 | cell00: 12; cell02: 11; cell04: 5; cell14: 1; cell15: 5 | only 0 of 4 pairs gave an interior lag: 2 |
| 48 unseen | false decisions of the reference | 613 | 613 | [0.0136, 0.1078, 0.1727, 0.3392, 2.1883] | 21 of 613 = 0.034 | 8 of 613 = 0.013 |  | none |
| 64 pooled | false decisions of `x11g` | 181 | 175 | [0.0083, 0.123, 0.2349, 0.4257, 1.5633] | 17 of 175 = 0.097 | 6 of 175 = 0.034 |  | only 0 of 4 pairs gave an interior lag: 4; only 1 of 4 pairs gave an interior lag: 2 |
| 64 pooled | correct decisions of `x11g` the lag test removed | 1837 | 1793 | [0.2054, 1.8567, 1.9727, 2.0869, 14.802] | 1,771 of 1,793 = 0.988 | 1,759 of 1,793 = 0.981 | cell00: 9; cell02: 12; cell04: 4; cell15: 9 | only 0 of 4 pairs gave an interior lag: 26; only 1 of 4 pairs gave an interior lag: 11; only 2 of 4 pairs gave an interior lag: 7 |
| 64 pooled | decisions `x13c` keeps | 4535 | 4532 | [0.4534, 1.9097, 2.0531, 2.4008, 21.8378] | 4,513 of 4,532 = 0.996 | 4,490 of 4,532 = 0.991 | cell00: 12; cell02: 17; cell04: 7; cell14: 1; cell15: 5 | only 0 of 4 pairs gave an interior lag: 2; only 2 of 4 pairs gave an interior lag: 1 |
| 64 pooled | false decisions of the reference | 799 | 793 | [0.0083, 0.1086, 0.1819, 0.3251, 2.1883] | 25 of 793 = 0.032 | 10 of 793 = 0.013 |  | only 0 of 4 pairs gave an interior lag: 4; only 1 of 4 pairs gave an interior lag: 2 |
| A (Stage 3a) | false decisions of `x11g` | 47 | 41 | [0.0083, 0.0952, 0.1903, 0.2493, 0.5679] | 0 of 41 = 0.000 | 0 of 41 = 0.000 |  | only 0 of 4 pairs gave an interior lag: 4; only 1 of 4 pairs gave an interior lag: 2 |
| A (Stage 3a) | correct decisions of `x11g` the lag test removed | 468 | 460 | [0.4561, 1.8604, 1.982, 2.1027, 14.802] | 455 of 460 = 0.989 | 452 of 460 = 0.983 | cell00: 3; cell02: 5 | only 2 of 4 pairs gave an interior lag: 4; only 1 of 4 pairs gave an interior lag: 3; only 0 of 4 pairs gave an interior lag: 1 |
| A (Stage 3a) | decisions `x13c` keeps | 1155 | 1154 | [0.4968, 1.9327, 2.0733, 2.6497, 8.6267] | 1,149 of 1,154 = 0.996 | 1,146 of 1,154 = 0.993 | cell02: 6; cell04: 2 | only 2 of 4 pairs gave an interior lag: 1 |
| A (Stage 3a) | false decisions of the reference | 186 | 180 | [0.0083, 0.1233, 0.1905, 0.2959, 1.4514] | 4 of 180 = 0.022 | 2 of 180 = 0.011 |  | only 0 of 4 pairs gave an interior lag: 4; only 1 of 4 pairs gave an interior lag: 2 |
| B1 | false decisions of `x11g` | 52 | 52 | [0.0834, 0.2316, 0.3197, 0.4731, 1.1014] | 6 of 52 = 0.115 | 2 of 52 = 0.038 |  | none |
| B1 | correct decisions of `x11g` the lag test removed | 447 | 431 | [0.3937, 1.8622, 1.9796, 2.1025, 9.5475] | 425 of 431 = 0.986 | 424 of 431 = 0.984 | cell00: 3; cell02: 1; cell15: 3 | only 0 of 4 pairs gave an interior lag: 12; only 1 of 4 pairs gave an interior lag: 3; only 2 of 4 pairs gave an interior lag: 1 |
| B1 | decisions `x13c` keeps | 1143 | 1143 | [0.6106, 1.9005, 2.0413, 2.2863, 12.7592] | 1,140 of 1,143 = 0.997 | 1,130 of 1,143 = 0.989 | cell00: 4; cell02: 4; cell04: 2; cell15: 3 | none |
| B1 | false decisions of the reference | 188 | 188 | [0.0136, 0.1398, 0.2323, 0.3691, 1.1014] | 6 of 188 = 0.032 | 2 of 188 = 0.011 |  | none |
| B2 | false decisions of `x11g` | 40 | 40 | [0.0241, 0.1177, 0.2096, 0.5088, 1.5633] | 7 of 40 = 0.175 | 4 of 40 = 0.100 |  | none |
| B2 | correct decisions of `x11g` the lag test removed | 473 | 459 | [0.2054, 1.8472, 1.969, 2.0798, 13.8068] | 453 of 459 = 0.987 | 446 of 459 = 0.972 | cell00: 3; cell02: 3; cell04: 3; cell15: 4 | only 0 of 4 pairs gave an interior lag: 9; only 1 of 4 pairs gave an interior lag: 4; only 2 of 4 pairs gave an interior lag: 1 |
| B2 | decisions `x13c` keeps | 1132 | 1130 | [0.4534, 1.9193, 2.05, 2.2572, 7.0213] | 1,121 of 1,130 = 0.992 | 1,115 of 1,130 = 0.987 | cell00: 7; cell02: 5; cell04: 1; cell14: 1; cell15: 1 | only 0 of 4 pairs gave an interior lag: 2 |
| B2 | false decisions of the reference | 212 | 212 | [0.0241, 0.1077, 0.1487, 0.25, 1.8122] | 8 of 212 = 0.038 | 5 of 212 = 0.024 |  | none |
| B3 | false decisions of `x11g` | 42 | 42 | [0.0261, 0.1244, 0.2556, 0.4179, 0.9077] | 4 of 42 = 0.095 | 0 of 42 = 0.000 |  | none |
| B3 | correct decisions of `x11g` the lag test removed | 449 | 443 | [0.4686, 1.8572, 1.9532, 2.0615, 5.9287] | 438 of 443 = 0.989 | 437 of 443 = 0.986 | cell02: 3; cell04: 1; cell15: 2 | only 0 of 4 pairs gave an interior lag: 4; only 2 of 4 pairs gave an interior lag: 1; only 1 of 4 pairs gave an interior lag: 1 |
| B3 | decisions `x13c` keeps | 1105 | 1105 | [0.5931, 1.8876, 2.0464, 2.5296, 21.8378] | 1,103 of 1,105 = 0.998 | 1,099 of 1,105 = 0.995 | cell00: 1; cell02: 2; cell04: 2; cell15: 1 | none |
| B3 | false decisions of the reference | 213 | 213 | [0.0154, 0.0752, 0.1903, 0.366, 2.1883] | 7 of 213 = 0.033 | 1 of 213 = 0.005 |  | none |

| Set of rows | Largest intercept on a false decision of `x11g` | False decisions of the reference that pass the gate (cell, what `x11g` does) | False decisions of `x11g` by family | Other limits (no prediction) |
|---|---|---|---|---|
| 48 unseen | 1.5633 | cell12 / x11g ABSTAIN: 2; cell14 / x11g SUPPORT: 6 | F3: 20 (20 with a line, 0 at or over 1.0); F4: 65 (65 with a line, 6 at or over 1.0); F6: 49 (49 with a line, 0 at or over 1.0); F5: 0 (0 with a line, 0 at or over 1.0) | limit 0.75: gate 17 false of 4,697, union 18 false of 4,713; limit 1.5: gate 2 false of 4,485, union 5 false of 4,657 |
| 64 pooled | 1.5633 | cell01 / x11g ABSTAIN: 2; cell12 / x11g ABSTAIN: 2; cell14 / x11g SUPPORT: 6 | F3: 30 (30 with a line, 0 at or over 1.0); F4: 84 (84 with a line, 6 at or over 1.0); F6: 61 (61 with a line, 0 at or over 1.0); F5: 6 (0 with a line, 0 at or over 1.0) | limit 0.75: gate 17 false of 6,304, union 18 false of 6,326; limit 1.5: gate 2 false of 6,051, union 5 false of 6,257 |
| A (Stage 3a) | 0.5679 | cell01 / x11g ABSTAIN: 2 | F3: 10 (10 with a line, 0 at or over 1.0); F4: 19 (19 with a line, 0 at or over 1.0); F6: 12 (12 with a line, 0 at or over 1.0); F5: 6 (0 with a line, 0 at or over 1.0) | limit 0.75: gate 0 false of 1,607, union 0 false of 1,613; limit 1.5: gate 0 false of 1,566, union 0 false of 1,600 |
| B1 | 1.1014 | cell14 / x11g SUPPORT: 2 | F3: 6 (6 with a line, 0 at or over 1.0); F4: 27 (27 with a line, 2 at or over 1.0); F6: 19 (19 with a line, 0 at or over 1.0); F5: 0 (0 with a line, 0 at or over 1.0) | limit 0.75: gate 6 false of 1,571, union 6 false of 1,574; limit 1.5: gate 0 false of 1,491, union 0 false of 1,554 |
| B2 | 1.5633 | cell12 / x11g ABSTAIN: 1; cell14 / x11g SUPPORT: 4 | F3: 8 (8 with a line, 0 at or over 1.0); F4: 16 (16 with a line, 4 at or over 1.0); F6: 16 (16 with a line, 0 at or over 1.0); F5: 0 (0 with a line, 0 at or over 1.0) | limit 0.75: gate 7 false of 1,581, union 8 false of 1,592; limit 1.5: gate 2 false of 1,507, union 5 false of 1,575 |
| B3 | 0.9077 | cell12 / x11g ABSTAIN: 1 | F3: 6 (6 with a line, 0 at or over 1.0); F4: 22 (22 with a line, 0 at or over 1.0); F6: 14 (14 with a line, 0 at or over 1.0); F5: 0 (0 with a line, 0 at or over 1.0) | limit 0.75: gate 4 false of 1,545, union 4 false of 1,547; limit 1.5: gate 0 false of 1,487, union 0 false of 1,528 |

False rows of the gate or of the union among the 64 parents: **7**. Listed (up to 200) so that each can be built again.

| Parent | Block | Family | Cell | Pitch | Direction | Observation | Subcase | Noise | Truth class | `x11g` | `x13c` | Reason of `x13c` | Intercept (vx) | Slope (um/vx) | Pairs used | Lag ratios | Entropy tuple |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | B1 | F4_bandpass_warped | 14 | 8.64 | B_to_A | 40 | s2_sh50_off_extrap | white | NO_CORRESPONDENCE | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 1.1014 | 1.4634 | 4 | 0.49578 / 0.64651 | [1069700, 10697005, 4, 1140] |
| 4 | B1 | F4_bandpass_warped | 14 | 8.64 | B_to_A | 41 | s2_sh50_off_18 | white | NO_CORRESPONDENCE | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 1.1014 | 1.4634 | 4 | 0.49578 / 0.64651 | [1069700, 10697005, 4, 1140] |
| 43 | B2 | F4_bandpass_warped | 14 | 9.362 | B_to_A | 29 | s0.5_sh50_off_18 | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | SUPPORT | SUPPORT | SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED | 0.6484 | 0.2101 | 4 | 0.17282 / 0.1149 | [1069700, 10697005, 43, 1141] |
| 43 | B2 | F4_bandpass_warped | 14 | 9.362 | B_to_A | 40 | s2_sh50_off_extrap | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | SUPPORT | SUPPORT | SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED | 1.2023 | 0.905 | 4 | 0.14454 / 0.14984 | [1069700, 10697005, 43, 1141] |
| 43 | B2 | F4_bandpass_warped | 14 | 9.362 | B_to_A | 41 | s2_sh50_off_18 | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | SUPPORT | SUPPORT | SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED | 1.2023 | 0.905 | 4 | 0.14454 / 0.14984 | [1069700, 10697005, 43, 1141] |
| 43 | B2 | F4_bandpass_warped | 14 | 9.362 | B_to_A | 46 | s3_sh50_off_extrap | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 1.5633 | 1.4272 | 4 | 0.31777 / 0.19833 | [1069700, 10697005, 43, 1141] |
| 43 | B2 | F4_bandpass_warped | 14 | 9.362 | B_to_A | 47 | s3_sh50_off_18 | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 1.5633 | 1.4272 | 4 | 0.31777 / 0.19833 | [1069700, 10697005, 43, 1141] |

**The addendum's predictions for the 48 unseen parents beside the outcomes**

| Figure | Predicted range | Outcome | Inside |
|---|---|---|---|
| `pair_line_gate / support / 8.64` | 0.37 to 0.55 | 255 of 566 = 0.451 | yes |
| `pair_line_gate / veto / 8.64` | 0.45 to 0.64 | 147 of 282 = 0.521 | yes |
| `pair_line_gate / correlated_support / 8.64` | 0.20 to 0.45 | 93 of 285 = 0.326 | yes |
| `x13c_or_pair_line / support / 8.64` | 0.40 to 0.56 | 270 of 566 = 0.477 | yes |
| `x13c_or_pair_line / veto / 8.64` | 0.45 to 0.66 | 147 of 282 = 0.521 | yes |
| `x13c_or_pair_line / correlated_support / 8.64` | 0.20 to 0.45 | 97 of 285 = 0.340 | yes |
| `pair_line_gate / support / 9.362` | 0.25 to 0.39 | 201 of 571 = 0.352 | yes |
| `pair_line_gate / veto / 9.362` | 0.35 to 0.60 | 102 of 282 = 0.362 | yes |
| `pair_line_gate / correlated_support / 9.362` | 0.09 to 0.28 | 68 of 287 = 0.237 | yes |
| `x13c_or_pair_line / support / 9.362` | 0.26 to 0.40 | 209 of 571 = 0.366 | yes |
| `x13c_or_pair_line / veto / 9.362` | 0.35 to 0.60 | 102 of 282 = 0.362 | yes |
| `x13c_or_pair_line / correlated_support / 9.362` | 0.09 to 0.28 | 68 of 287 = 0.237 | yes |
| `pair_line_gate / cell19 / s0.5 / along` | 0.48 to 0.60 | 407 of 768 = 0.530 | yes |
| `pair_line_gate / cell19 / s1 / along` | 0.36 to 0.48 | 317 of 768 = 0.413 | yes |
| `pair_line_gate / cell19 / s0.5 / across` | 0.50 to 0.61 | 417 of 768 = 0.543 | yes |
| `pair_line_gate / cell19 / s1 / across` | 0.37 to 0.49 | 344 of 768 = 0.448 | yes |
| `pair_line_gate / cell15_support / pooled` | 0.27 to 0.51 | 208 of 576 = 0.361 | yes |
| `removed_correct_with_a_line / intercept_at_or_over_one_voxel` | 0.97 to 1.00 | 1,307 of 1,333 = 0.980 | yes |
| `kept_by_x13c / passes_the_gate` | 0.98 to 1.00 | 3,344 of 3,380 = 0.989 | yes |
| `correct_decisions_of_x11g / kept_by_the_gate` | 0.97 to 0.99 | 4,649 of 4,746 = 0.980 | yes |
| `signed / pair_line_gate` | 4,475 to 5,127 | 4,657 | yes |
| `signed / x13c_or_pair_line` | 4,509 to 5,148 | 4,693 | yes |
| `signed / x13c` | 3,248 to 3,677 | 3,380 | yes |
| `signed / x11g` | 4,689 to 5,339 | 4,887 | yes |
| `false / x11g` | 72 to 216 | 134 | yes |
| `false / x11g_with_a_line` | 64 to 194 | 134 | yes |
| signed by the union over signed by `x13c` | 1.35 to 1.44 | 1.3885 | yes |

27 of 27 ranges hold their outcome (24.3 expected of nine-in-ten ranges).

| Statement | Probability | Outcome |
|---|---|---|
| `pair_line_gate` makes no false decision | 0.65 | false |
| `x13c_or_pair_line` makes no false decision | 0.55 | false |
| no false decision of `x11g` that has a line has an intercept of 0.75 voxel or more | 0.58 | false |
| of the correct decisions of `x11g` that the lag test removed and that have a line, 0.96 or more have an intercept of one voxel or more | 0.90 | true |
| at cell 19, 1.0 um a voxel along the shift, `pair_line_gate` supports 0.30 or more of the true proposals | 0.95 | true |
| `x13c_or_pair_line` signs at least 1.25 times as many decisions as `x13c` | 0.96 | true |
| under correlated noise at 9.362 um the cells 0+2 SUPPORT fraction of `x13c_or_pair_line` is under 0.20 | 0.60 | false |
| 0.97 or more of the decisions `x13c` keeps pass the gate | 0.93 | true |

Of 8 calls, 4 fall on the side of one half that I gave the larger probability. Mean squared error of the probabilities: 0.1801 (one half on everything scores 0.25).

## 15. Addendum: cell 9 with the fit-touching pixels taken out

An extra the work order does not ask for. It builds no new world: every slot of cell 9 that Stage 3b built is built again and each observation is evaluated twice with the stage's arm arguments, with the masks as built and with the pixels whose footprint touches a fit voxel taken out of both masks. The worker is the one of `n13_stage3a_replay.py`, unchanged. It gives the patched builder of Decision 30 a table to be compared with, row by row (`n15_stage3b_cell9_replay_rows.csv`). Its expectations and the script were fixed at 2026-12-25T10:03:28Z, with 31 of 384 units of the stage finished.

| Expectation | Probability given before the run | Outcome | Detail |
|---|---|---|---|
| a. the as-built pass reproduces the stage's rows of cell 9: the same worlds (digests, seeds, masks) and the same value in every column the arm returns | 0.97 | holds | rows: 2304; cells_compared: 338688; cells_that_differ: 0 |
| b. fit voxels lie under the masks of every observation of cell 9, in the destination mask only, and taking the touching pixels out removes them all | 0.95 | **DOES NOT HOLD** | rows_with_an_overlap: 2303; in_the_source_mask: 0; in_the_destination_mask: 2303; left_after_trimming: 0 |
| c. no verdict of x11, x11g, x13c or the one-ratio shadow changes with the trimmed masks | 0.90 | holds | rows_where_one_changes: 0 |
| d. no verdict of the reference arm or of the baseline changes with the trimmed masks: every false SUPPORT they sign as built stays, and no new one appears | 0.45 | holds | rows_where_one_changes: 0; false_as_built: {'baseline_exp1010_verdict': 0, 'exp1010_psdfb_verdict': 0}; false_with_trimmed_masks: {'baseline_exp1010_verdict': 0, 'exp1010_psdfb_verdict': 0} |

| Layer | Verdicts as built | Verdicts with trimmed masks | False as built | False with trimmed masks | Rows where the verdict changes |
|---|---|---|---|---|---|
| baseline (`FROZEN` noise, with fallback) | ABSTAIN: 2,304 | ABSTAIN: 2,304 | 0 | 0 | 0 |
| reference `exp1010_psdfb` (`NX`) | ABSTAIN: 2,303; CONTRADICT: 1 | ABSTAIN: 2,303; CONTRADICT: 1 | 0 | 0 | 0 |
| `x11` | ABSTAIN: 2,303; CONTRADICT: 1 | ABSTAIN: 2,303; CONTRADICT: 1 | 0 | 0 | 0 |
| `x11g` | ABSTAIN: 2,303; CONTRADICT: 1 | ABSTAIN: 2,303; CONTRADICT: 1 | 0 | 0 | 0 |
| **`x13c`** | ABSTAIN: 2,304 | ABSTAIN: 2,304 | 0 | 0 | 0 |
| `x13c_oneratio` (shadow) | ABSTAIN: 2,304 | ABSTAIN: 2,304 | 0 | 0 | 0 |

| Figure | Stage 3b (48 parents) | Stage 3a (16 parents, Note 013) |
|---|---|---|
| rows of cell 9 | 2,304 | 768 |
| rows with a fit voxel under the masks | 2,303 | 768 |
| rows with one left after trimming | 0 | 0 |
| rows with a touching pixel in the source mask | 0 | 0 |
| rows with a touching pixel in the destination mask | 2,303 | 768 |
| rows with a touching pixel in the target | 0 | 0 |
| evaluations that raised with trimmed masks | 0 | 0 |
| rows where any cell of the result differs | 2,226 | 745 |
| rows where a verdict or a reason differs | 16 | 5 |
| verdict changes | none | none |
| cells compared / cells that differ | 313,344 / 11,336 |  |
| voxels in both: min, q1, median, q3, max | [0.0, 158.0, 318.0, 496.0, 1176.0] |  |
| share of the voxels under the masks | [0.0, 0.0061, 0.0122, 0.0188, 0.0415] |  |
| destination pixels touching | [0.0, 79.0, 159.0, 247.0, 581.0] |  |
| share of the destination mask pixels | [0.0, 0.01, 0.02, 0.0309, 0.0673] |  |
| as-built pass against the stage: cells compared / differ | 338,688 / 0 |  |
| slots; wall seconds; sum of slot seconds; workers | 384; 2633.1; 15707.0; 6 |  |

Columns of the result that differ with the trimmed masks, by number of rows (up to 40): `anchor_z_obs_odd`: 1976; `bg_var_committed_over_calibrated`: 1706; `rho_hat`: 1592; `cvq_unexpl_frac`: 805; `anchor_unexpl_frac`: 620; `p_out_op_null`: 373; `baseline_exp1010_nonrigid_ci_high_um`: 233; `corr_at_proposal`: 233; `baseline_exp1010_error_estimate_um`: 229; `corr_peak`: 229; `n_eff`: 222; `nonrigid_orig_ci_high_um`: 221; `lin_frob`: 221; `d_inv_med_v_um`: 215; `d_inv_med_norm_um`: 215; `d_fwd_med_norm_um`: 214; `d_rel_med_norm_um`: 214; `d_inv_med_u_um`: 210; `d_fwd_fit_landmarks_um`: 207; `error_estimate_um`: 205; `baseline_exp1010_nonrigid_ci_low_um`: 195; `nonrigid_orig_ci_low_um`: 168; `error_ci_high_um`: 130; `cvq_median_total_shift_um`: 97; `d_gate_um`: 84; `n_final_fitted`: 62; `lost_from_original_frac`: 62; `cvq_odd_corr`: 59; `d_gate_vx`: 57; `error_ci_low_um`: 56; `anchor_odd_corr`: 40; `n_ray_continuity_kept`: 37; `anchor_direct_corr`: 32; `exp1010_psdfb_reason`: 11; `x11_reason`: 11; `x11g_reason`: 11; `x13c_reason`: 11; `x13c_oneratio_reason`: 11; `w_hi`: 9; `anchor_outcome`: 7.

Rows where a verdict or a reason differs: **16**. Listed below.

| Parent | Block | Family | Pitch | Observation | Direction | Subcase | Noise | Truth class | Voxels in both | What differs (as built, trimmed) |
|---|---|---|---|---|---|---|---|---|---|---|
| 18 | B1 | F6_low_snr_faint | 9.362 | 3 | B_to_A | static_shift_12.5um | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | 314 | exp1010_psdfb_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY; x11_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY; x11g_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY; x13c_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY; x13c_oneratio_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY |
| 18 | B1 | F6_low_snr_faint | 9.362 | 4 | B_to_A | static_shift_18um | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | 314 | exp1010_psdfb_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY; x11_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY; x11g_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY; x13c_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY; x13c_oneratio_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY |
| 23 | B1 | F6_low_snr_faint | 9.362 | 2 | A_to_B | static_shift_34um | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | 478 | baseline_exp1010_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE |
| 49 | B1 | F5_periodic_ribbed | 8.64 | 4 | B_to_A | static_shift_18um | white | NO_CORRESPONDENCE | 512 | exp1010_psdfb_reason: ABSTAIN_OUTWARD_PERIODIC_OR_APERTURE_AMBIGUITY -> ABSTAIN_OUTWARD_NULL_NOT_REJECTED; x11_reason: ABSTAIN_OUTWARD_PERIODIC_OR_APERTURE_AMBIGUITY -> ABSTAIN_OUTWARD_NULL_NOT_REJECTED; x11g_reason: ABSTAIN_OUTWARD_PERIODIC_OR_APERTURE_AMBIGUITY -> ABSTAIN_OUTWARD_NULL_NOT_REJECTED; x13c_reason: ABSTAIN_OUTWARD_PERIODIC_OR_APERTURE_AMBIGUITY -> ABSTAIN_OUTWARD_NULL_NOT_REJECTED; x13c_oneratio_reason: ABSTAIN_OUTWARD_PERIODIC_OR_APERTURE_AMBIGUITY -> ABSTAIN_OUTWARD_NULL_NOT_REJECTED |
| 7 | B2 | F6_low_snr_faint | 8.64 | 5 | B_to_A | static_shift_34um | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | 668 | baseline_exp1010_reason: ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED |
| 13 | B2 | F4_bandpass_warped | 9.362 | 2 | A_to_B | static_shift_34um | white | NO_CORRESPONDENCE | 776 | baseline_exp1010_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE |
| 27 | B2 | F5_periodic_ribbed | 9.362 | 1 | A_to_B | static_shift_18um | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | 142 | exp1010_psdfb_reason: ABSTAIN_OUTWARD_NULL_NOT_REJECTED -> ABSTAIN_OUTWARD_NULL_MC_UNCERTAINTY_STRADDLES_ALPHA; x11_reason: ABSTAIN_OUTWARD_NULL_NOT_REJECTED -> ABSTAIN_OUTWARD_NULL_MC_UNCERTAINTY_STRADDLES_ALPHA; x11g_reason: ABSTAIN_OUTWARD_NULL_NOT_REJECTED -> ABSTAIN_OUTWARD_NULL_MC_UNCERTAINTY_STRADDLES_ALPHA; x13c_reason: ABSTAIN_OUTWARD_NULL_NOT_REJECTED -> ABSTAIN_OUTWARD_NULL_MC_UNCERTAINTY_STRADDLES_ALPHA; x13c_oneratio_reason: ABSTAIN_OUTWARD_NULL_NOT_REJECTED -> ABSTAIN_OUTWARD_NULL_MC_UNCERTAINTY_STRADDLES_ALPHA |
| 9 | B3 | F4_bandpass_warped | 8.64 | 3 | B_to_A | static_shift_12.5um | white | NO_CORRESPONDENCE | 330 | exp1010_psdfb_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x11_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x11g_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x13c_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x13c_oneratio_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED |
| 9 | B3 | F4_bandpass_warped | 8.64 | 4 | B_to_A | static_shift_18um | white | NO_CORRESPONDENCE | 330 | exp1010_psdfb_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x11_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x11g_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x13c_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x13c_oneratio_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED |
| 9 | B3 | F4_bandpass_warped | 8.64 | 5 | B_to_A | static_shift_34um | white | NO_CORRESPONDENCE | 826 | exp1010_psdfb_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x11_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x11g_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x13c_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x13c_oneratio_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED |
| 26 | B3 | F6_low_snr_faint | 8.64 | 3 | B_to_A | static_shift_12.5um | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | 156 | exp1010_psdfb_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x11_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x11g_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x13c_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x13c_oneratio_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED |
| 26 | B3 | F6_low_snr_faint | 8.64 | 4 | B_to_A | static_shift_18um | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | 156 | exp1010_psdfb_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x11_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x11g_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x13c_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x13c_oneratio_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED |
| 31 | B3 | F5_periodic_ribbed | 9.362 | 0 | A_to_B | static_shift_12.5um | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | 156 | baseline_exp1010_reason: ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED |
| 31 | B3 | F5_periodic_ribbed | 9.362 | 1 | A_to_B | static_shift_18um | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | 326 | baseline_exp1010_reason: ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED |
| 42 | B3 | F5_periodic_ribbed | 9.362 | 1 | A_to_B | static_shift_18um | correlated_gaussian_sigma_0p6_vx | NO_CORRESPONDENCE | 350 | exp1010_psdfb_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER; x11_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER; x11g_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER; x13c_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER; x13c_oneratio_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER |
| 57 | B3 | F5_periodic_ribbed | 8.64 | 4 | B_to_A | static_shift_18um | white | NO_CORRESPONDENCE | 486 | exp1010_psdfb_reason: ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE -> ABSTAIN_OUTWARD_NULL_NOT_REJECTED; x11_reason: ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE -> ABSTAIN_OUTWARD_NULL_NOT_REJECTED; x11g_reason: ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE -> ABSTAIN_OUTWARD_NULL_NOT_REJECTED; x13c_reason: ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE -> ABSTAIN_OUTWARD_NULL_NOT_REJECTED; x13c_oneratio_reason: ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE -> ABSTAIN_OUTWARD_NULL_NOT_REJECTED |

## 16. After the reading: the false decisions, from the rows (post hoc)

**Post hoc.** `n15_stage3b_s1_posthoc.py` was written after the rows of the stage had been read. It reads the row tables and nothing else: it builds no world and draws no entropy. It sets no bar and changes no reading. Everything in this section was looked for after the false decisions were known, and any number taken from it is fitted to worlds that are now seen. Checks the reader makes of itself: the two-ratio rule recomputed from the ratio columns gives the x13c column on all 62,720 rows; the one-ratio rule recomputed gives the shadow column on all 62,720 rows; the sweep at the committed limit, one-sided, gives the signed and false counts of the x13c column in each set of rows.

### 16.1 The unit that holds them

Parent 43, block B2, `F4_bandpass_warped`, 9.362 um: 118 rows; false rows of `x13c` 3, of the shadow 3, of `x11g` 13; right decisions of `x13c` in the unit 5. Verdicts of `x11g` on cell 14 by direction: A_to_B: {"ABSTAIN": 24}; B_to_A: {"ABSTAIN": 11, "SUPPORT": 13}.

| Observation | Subcase | Share | Slope (um/vx) | Direction | `x11g` | `x13c` | Reason of `x13c` | Lag ratios | Lag (um) | Line intercept (vx) | Line slope (um/vx) | Volume digest | Observation digest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9 | s1_sh80_off_0 | 0.8 | 1.0 | B_to_A | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.4317 / 0.34796 | 10.0891 | 0.4622 | 0.7165 | 79e73728958a78bd | 73db87171f37ca6b |
| 10 | s1_sh80_off_extrap | 0.8 | 1.0 | B_to_A | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.4317 / 0.34796 | 10.0891 | 0.4622 | 0.7165 | 79e73728958a78bd | 441083ac28426104 |
| 11 | s1_sh80_off_18 | 0.8 | 1.0 | B_to_A | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.4317 / 0.34796 | 10.0891 | 0.4622 | 0.7165 | 79e73728958a78bd | aec04bca87d5dc00 |
| 16 | s2_sh80_off_extrap | 0.8 | 2.0 | B_to_A | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.38981 / 0.32845 | 18.6605 | 0.6821 | 1.4198 | 2160eb3f2d5f168c | 7044608b8f43e109 |
| 17 | s2_sh80_off_18 | 0.8 | 2.0 | B_to_A | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.38981 / 0.32845 | 18.6605 | 0.6821 | 1.4198 | 2160eb3f2d5f168c | 2618778ca90dd551 |
| 22 | s3_sh80_off_extrap | 0.8 | 3.0 | B_to_A | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.55792 / 0.40948 | 27.5468 | 0.9054 | 2.1364 | b849d06e3196f12b | 66387a867b44172d |
| 29 | s0.5_sh50_off_18 | 0.5 | 0.5 | B_to_A | SUPPORT | SUPPORT | SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED | 0.17282 / 0.1149 | 7.8673 | 0.6484 | 0.2101 | c60b5f812c397b59 | 480667fbc80bb802 |
| 34 | s1_sh50_off_extrap | 0.5 | 1.0 | B_to_A | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.30137 / 0.2354 | 11.3382 | 0.7599 | 0.5078 | 3474bb4a4ec2bd02 | 774575ea9dbd9812 |
| 35 | s1_sh50_off_18 | 0.5 | 1.0 | B_to_A | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.30137 / 0.2354 | 11.3382 | 0.7599 | 0.5078 | 3474bb4a4ec2bd02 | 03a520b02aed621b |
| 40 | s2_sh50_off_extrap | 0.5 | 2.0 | B_to_A | SUPPORT | SUPPORT | SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED | 0.14454 / 0.14984 | 18.8618 | 1.2023 | 0.905 | f12e802c81217694 | 97ada1a1f4cb50c5 |
| 41 | s2_sh50_off_18 | 0.5 | 2.0 | B_to_A | SUPPORT | SUPPORT | SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED | 0.14454 / 0.14984 | 18.8618 | 1.2023 | 0.905 | f12e802c81217694 | b76da3d38d68d8db |
| 46 | s3_sh50_off_extrap | 0.5 | 3.0 | B_to_A | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.31777 / 0.19833 | 26.6182 | 1.5633 | 1.4272 | 29d91cc64e1689f3 | 2725ee70481e4efb |
| 47 | s3_sh50_off_18 | 0.5 | 3.0 | B_to_A | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.31777 / 0.19833 | 26.6182 | 1.5633 | 1.4272 | 29d91cc64e1689f3 | dffb1078319fcb69 |

### 16.2 Cell 14 wherever `x11g` signs

| Set of rows | Rows of cell 14 | Signed by `x11g` | False decisions of `x11g` | of which `x13c` keeps | of which the shadow keeps |
|---|---|---|---|---|---|
| 48 unseen | 18,432 | 140 | 134 | 3 | 3 |
| 64 pooled | 24,576 | 190 | 181 | 3 | 3 |
| A (Stage 3a) | 6,144 | 50 | 47 | 0 | 0 |

| Set of rows | Share of the common part | False decisions of `x11g` | Two / one / no ratio formed | `x13c` keeps | Largest formed ratio: min, 5 %, q1, median, q3, 95 %, max | At or under 0.25 / 0.3 / 0.4 / 0.5 / 0.6 / 0.7 | Parents | By family | By pitch | By noise | By direction | By lattice position |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 48 unseen | 0.8 | 110 | 104 / 6 / 0 | 0 | [0.3898, 0.5892, 0.866, 0.9541, 1.0672, 1.2112, 1.3846] | 0 / 0 / 2 / 5 / 6 / 11 | 29 | F6: 43; F4: 47; F3: 20 | 8.64: 48; 9.362: 62 | correlated_gaussian_sigma_0p6_vx: 37; white: 73 | B_to_A: 68; A_to_B: 42 | chart_samples_on_voxel_centres: 47; chart_samples_half_way_between_voxels: 63 |
| 48 unseen | 0.5 | 24 | 24 / 0 / 0 | 3 | [0.1498, 0.1533, 0.3178, 0.6465, 0.8177, 1.0127, 1.0505] | 3 / 3 / 7 / 9 / 9 / 13 | 7 | F4: 18; F6: 6 | 8.64: 11; 9.362: 13 | white: 15; correlated_gaussian_sigma_0p6_vx: 9 | A_to_B: 7; B_to_A: 17 | chart_samples_on_voxel_centres: 12; chart_samples_half_way_between_voxels: 12 |
| 64 pooled | 0.8 | 155 | 143 / 6 / 6 | 0 | [0.3898, 0.6273, 0.8754, 0.95, 1.0528, 1.1743, 1.3846] | 0 / 0 / 2 / 5 / 6 / 11 | 40 | F6: 55; F4: 64; F3: 30; F5: 6 | 8.64: 61; 9.362: 94 | correlated_gaussian_sigma_0p6_vx: 43; white: 112 | B_to_A: 92; A_to_B: 63 | chart_samples_on_voxel_centres: 77; chart_samples_half_way_between_voxels: 78 |
| 64 pooled | 0.5 | 26 | 26 / 0 / 0 | 3 | [0.1498, 0.1556, 0.3599, 0.68, 0.8413, 1.0015, 1.0505] | 3 / 3 / 7 / 9 / 9 / 13 | 8 | F4: 20; F6: 6 | 8.64: 11; 9.362: 15 | white: 17; correlated_gaussian_sigma_0p6_vx: 9 | A_to_B: 7; B_to_A: 19 | chart_samples_on_voxel_centres: 12; chart_samples_half_way_between_voxels: 14 |
| A (Stage 3a) | 0.8 | 45 | 39 / 0 / 6 | 0 | [0.8269, 0.8546, 0.8754, 0.9414, 1.0093, 1.1016, 1.1523] | 0 / 0 / 0 / 0 / 0 / 0 | 11 | F6: 12; F5: 6; F4: 17; F3: 10 | 9.362: 32; 8.64: 13 | white: 39; correlated_gaussian_sigma_0p6_vx: 6 | A_to_B: 21; B_to_A: 24 | chart_samples_on_voxel_centres: 30; chart_samples_half_way_between_voxels: 15 |
| A (Stage 3a) | 0.5 | 2 | 2 / 0 / 0 | 0 | [0.8413, 0.8413, 0.8413, 0.8413, 0.8413, 0.8413, 0.8413] | 0 / 0 / 0 / 0 / 0 / 0 | 1 | F4: 2 | 9.362: 2 | white: 2 | B_to_A: 2 | chart_samples_half_way_between_voxels: 2 |

| Share and slope (64 pooled) | False decisions of `x11g` | `x13c` keeps | Largest formed ratio: min, median, max | At or under 0.25 | At or under 0.4 |
|---|---|---|---|---|---|
| share 0.8, slope 0.5 | 1 | 0 | none | 0 | 0 |
| share 0.8, slope 1 | 23 | 0 | [0.4317, 0.8621, 1.0162] | 0 | 0 |
| share 0.8, slope 2 | 101 | 0 | [0.3898, 1.0025, 1.3846] | 0 | 2 |
| share 0.8, slope 3 | 30 | 0 | [0.5579, 0.9275, 1.1179] | 0 | 0 |
| share 0.5, slope 0.5 | 1 | 1 | [0.1728, 0.1728, 0.1728] | 1 | 1 |
| share 0.5, slope 1 | 4 | 0 | [0.3014, 0.3939, 0.4865] | 0 | 2 |
| share 0.5, slope 2 | 11 | 2 | [0.1498, 0.6465, 0.8413] | 2 | 2 |
| share 0.5, slope 3 | 10 | 0 | [0.3178, 0.8428, 1.0505] | 0 | 2 |

### 16.3 The units whose false decisions of `x11g` come closest to the limit of 0.25

| Parent | Block | Family | Pitch (um) | Direction | Noise | Lattice position | False decisions of `x11g` with a ratio | Smallest largest ratio | On | `x13c` keeps |
|---|---|---|---|---|---|---|---|---|---|---|
| 43 | B2 | F4_bandpass_warped | 9.362 | B_to_A | correlated | chart_samples_half_way_between_voxels | 13 | 0.14984 | s2_sh50_off_18, s2_sh50_off_extrap | 3 |
| 4 | B1 | F4_bandpass_warped | 8.64 | A_to_B | white | chart_samples_on_voxel_centres | 9 | 0.48648 | s1_sh50_off_18, s1_sh50_off_extrap | 0 |
| 42 | B3 | F4_bandpass_warped | 9.362 | B_to_A | correlated | chart_samples_half_way_between_voxels | 5 | 0.62733 | s1_sh80_off_0, s1_sh80_off_18, s1_sh80_off_extrap | 0 |
| 4 | B1 | F4_bandpass_warped | 8.64 | B_to_A | white | chart_samples_on_voxel_centres | 2 | 0.64651 | s2_sh50_off_18, s2_sh50_off_extrap | 0 |
| 18 | B1 | F6_low_snr_faint | 9.362 | A_to_B | correlated | chart_samples_on_voxel_centres | 4 | 0.69293 | s2_sh80_off_18, s2_sh80_off_extrap | 0 |
| 9 | B3 | F6_low_snr_faint | 8.64 | B_to_A | white | chart_samples_on_voxel_centres | 1 | 0.71354 | s2_sh50_off_extrap | 0 |
| 18 | B1 | F6_low_snr_faint | 9.362 | B_to_A | correlated | chart_samples_on_voxel_centres | 1 | 0.74614 | s2_sh80_off_extrap | 0 |
| 59 | B1 | F4_bandpass_warped | 9.362 | B_to_A | correlated | chart_samples_half_way_between_voxels | 2 | 0.79012 | s3_sh50_off_18, s3_sh50_off_extrap | 0 |
| 37 | B3 | F4_bandpass_warped | 9.362 | B_to_A | white | chart_samples_half_way_between_voxels | 4 | 0.79084 | s2_sh80_off_18, s2_sh80_off_extrap | 0 |
| 9 | B3 | F6_low_snr_faint | 8.64 | A_to_B | white | chart_samples_on_voxel_centres | 3 | 0.80938 | s2_sh50_off_18, s2_sh50_off_extrap | 0 |
| 0 | A | F6_low_snr_faint | 9.362 | A_to_B | white | chart_samples_on_voxel_centres | 2 | 0.82691 | s3_sh80_off_18, s3_sh80_off_extrap | 0 |
| 56 | B2 | F3_voronoi_cellular | 9.362 | B_to_A | white | chart_samples_half_way_between_voxels | 2 | 0.83342 | s2_sh80_off_extrap | 0 |
| 48 | A | F4_bandpass_warped | 9.362 | B_to_A | white | chart_samples_half_way_between_voxels | 7 | 0.84125 | s2_sh50_off_18, s2_sh50_off_extrap | 0 |
| 29 | B1 | F6_low_snr_faint | 9.362 | B_to_A | white | chart_samples_on_voxel_centres | 2 | 0.84284 | s3_sh50_off_18, s3_sh50_off_extrap | 0 |
| 37 | B3 | F4_bandpass_warped | 9.362 | A_to_B | white | chart_samples_half_way_between_voxels | 2 | 0.85432 | s2_sh80_off_18, s2_sh80_off_extrap | 0 |

### 16.4 The station-pair line on every scene of cell 14, signed or not

The slope of the line over the slope the builder put in is 1 where the lag moves in proportion to the separation of the stations, which is what the lag test takes oblique structure to do. Counted over scene-directions of the 64 parents (one scene, one direction).

| Families, share | Rows | Scene-directions | With a line | Slope over built slope: min, 5 %, q1, median, q3, 95 %, max | Under 0.5 | Under 0.6 | Intercept (vx): min, 5 %, q1, median, q3, 95 %, max | Intercept of one voxel or more |
|---|---|---|---|---|---|---|---|---|
| cellular_bandpass_faint, share 0.8 | all | 3072 | 3072 | [0.1236, 0.6989, 0.9305, 1.0159, 1.1048, 1.3335, 2.4338] | 39 | 83 | [0.0028, 0.0475, 0.1162, 0.1871, 0.2883, 0.4853, 1.2075] | 3 |
| cellular_bandpass_faint, share 0.8 | pitch 8.64 | 1536 | 1536 | [0.1738, 0.7507, 0.9509, 1.0242, 1.1091, 1.3443, 2.0304] | 14 | 27 | [0.0028, 0.0469, 0.1149, 0.1902, 0.2892, 0.4723, 0.7183] | 0 |
| cellular_bandpass_faint, share 0.8 | pitch 9.362 | 1536 | 1536 | [0.1236, 0.6562, 0.9113, 1.0037, 1.0995, 1.3245, 2.4338] | 25 | 56 | [0.0083, 0.0483, 0.1173, 0.1842, 0.2862, 0.4923, 1.2075] | 3 |
| cellular_bandpass_faint, share 0.8 | white | 1536 | 1536 | [0.1902, 0.7706, 0.9482, 1.0198, 1.0962, 1.2917, 2.4036] | 13 | 30 | [0.0028, 0.0414, 0.0988, 0.1643, 0.252, 0.4232, 0.8348] | 0 |
| cellular_bandpass_faint, share 0.8 | correlated_gaussian_sigma_0p6_vx | 1536 | 1536 | [0.1236, 0.6633, 0.9092, 1.0113, 1.1133, 1.3737, 2.4338] | 26 | 53 | [0.0093, 0.0553, 0.1343, 0.2131, 0.3239, 0.5187, 1.2075] | 3 |
| cellular_bandpass_faint, share 0.8 | slope 0.5 | 768 | 768 | [0.1236, 0.5036, 0.8373, 1.0215, 1.2173, 1.5398, 2.4338] | 36 | 73 | [0.0028, 0.0377, 0.0914, 0.1591, 0.2457, 0.4528, 0.6894] | 0 |
| cellular_bandpass_faint, share 0.8 | slope 1 | 768 | 768 | [0.4013, 0.7339, 0.9351, 1.037, 1.138, 1.3489, 2.0542] | 3 | 10 | [0.0061, 0.045, 0.1085, 0.1744, 0.2747, 0.4627, 0.8348] | 0 |
| cellular_bandpass_faint, share 0.8 | slope 2 | 768 | 768 | [0.6139, 0.8495, 0.9584, 1.0244, 1.0866, 1.2115, 1.3747] | 0 | 0 | [0.0129, 0.0532, 0.1312, 0.198, 0.3077, 0.5033, 1.0247] | 1 |
| cellular_bandpass_faint, share 0.8 | slope 3 | 768 | 768 | [0.6116, 0.861, 0.9407, 0.9939, 1.0425, 1.1262, 1.2731] | 0 | 0 | [0.0123, 0.0629, 0.1343, 0.2126, 0.3143, 0.5072, 1.2075] | 2 |
| cellular_bandpass_faint, share 0.5 | all | 3072 | 3031 | [0.0341, 0.5641, 0.8729, 1.0342, 1.2367, 2.0648, 43.6284] | 108 | 187 | [0.0057, 0.0875, 0.2142, 0.3698, 0.6095, 1.476, 22.8093] | 264 |
| cellular_bandpass_faint, share 0.5 | pitch 8.64 | 1536 | 1523 | [0.0846, 0.6309, 0.9108, 1.0537, 1.2566, 2.0683, 30.4644] | 46 | 70 | [0.0174, 0.0897, 0.2162, 0.3851, 0.6209, 1.2701, 14.1536] | 121 |
| cellular_bandpass_faint, share 0.5 | pitch 9.362 | 1536 | 1508 | [0.0341, 0.53, 0.8386, 1.0073, 1.2164, 2.0449, 43.6284] | 62 | 117 | [0.0057, 0.0849, 0.2129, 0.3635, 0.5903, 2.326, 22.8093] | 143 |
| cellular_bandpass_faint, share 0.5 | white | 1536 | 1519 | [0.0846, 0.6066, 0.8834, 1.0271, 1.204, 1.7682, 26.3732] | 44 | 74 | [0.0057, 0.0787, 0.1815, 0.3347, 0.5363, 1.0579, 19.3056] | 86 |
| cellular_bandpass_faint, share 0.5 | correlated_gaussian_sigma_0p6_vx | 1536 | 1512 | [0.0341, 0.528, 0.8568, 1.043, 1.2789, 2.3528, 43.6284] | 64 | 113 | [0.0061, 0.1086, 0.2519, 0.4127, 0.6768, 2.1744, 22.8093] | 178 |
| cellular_bandpass_faint, share 0.5 | slope 0.5 | 768 | 757 | [0.0846, 0.3986, 0.8094, 1.0938, 1.494, 2.4591, 43.6284] | 69 | 107 | [0.0061, 0.0742, 0.1707, 0.3049, 0.4847, 1.016, 22.8093] | 41 |
| cellular_bandpass_faint, share 0.5 | slope 1 | 768 | 755 | [0.0341, 0.5602, 0.856, 1.038, 1.2527, 1.8422, 25.4052] | 25 | 53 | [0.0163, 0.0791, 0.1849, 0.3319, 0.5454, 1.2824, 17.9429] | 53 |
| cellular_bandpass_faint, share 0.5 | slope 2 | 768 | 758 | [0.2666, 0.7096, 0.8985, 1.031, 1.1796, 1.6327, 9.4281] | 7 | 16 | [0.0057, 0.0984, 0.2573, 0.4141, 0.6715, 1.7444, 14.7505] | 76 |
| cellular_bandpass_faint, share 0.5 | slope 3 | 768 | 761 | [0.1974, 0.7232, 0.8868, 1.0042, 1.1231, 1.5465, 7.4192] | 7 | 11 | [0.0257, 0.1275, 0.2716, 0.453, 0.716, 3.5492, 19.3056] | 94 |
| ribbed, share 0.8 | all | 1024 | 733 | [0.0652, 0.6679, 1.7114, 3.8248, 8.6288, 28.4139, 55.5504] | 20 | 32 | [0.035, 0.5412, 2.2337, 5.0747, 9.4401, 16.3909, 49.1291] | 649 |
| ribbed, share 0.8 | pitch 8.64 | 512 | 374 | [0.0652, 0.5817, 1.6608, 3.5778, 7.946, 26.7948, 55.5504] | 13 | 22 | [0.035, 0.3869, 2.0618, 4.8469, 9.3202, 16.5466, 26.2786] | 320 |
| ribbed, share 0.8 | pitch 9.362 | 512 | 359 | [0.2182, 0.7801, 1.7506, 4.1011, 9.5721, 28.48, 53.2492] | 7 | 10 | [0.0955, 0.7612, 2.4614, 5.3589, 9.6966, 15.9057, 49.1291] | 329 |
| ribbed, share 0.8 | white | 512 | 372 | [0.0652, 0.6059, 1.6369, 3.0236, 6.3302, 22.9591, 53.2492] | 13 | 18 | [0.0769, 0.5179, 1.7374, 3.5534, 7.7609, 15.0516, 49.1291] | 321 |
| ribbed, share 0.8 | correlated_gaussian_sigma_0p6_vx | 512 | 361 | [0.2094, 0.7384, 1.9258, 5.3192, 11.1537, 30.1534, 55.5504] | 7 | 14 | [0.035, 0.5899, 3.4897, 7.1135, 11.19, 17.0289, 27.2068] | 328 |
| ribbed, share 0.8 | slope 0.5 | 256 | 176 | [0.2808, 0.9731, 3.0417, 9.2093, 24.8462, 41.0699, 55.5504] | 1 | 2 | [0.158, 0.5558, 2.0422, 4.6105, 9.4182, 16.4987, 26.2786] | 152 |
| ribbed, share 0.8 | slope 1 | 256 | 168 | [0.2533, 0.7394, 2.2018, 5.9822, 12.6764, 20.0195, 30.2854] | 2 | 4 | [0.1216, 0.6949, 2.5131, 6.0983, 9.746, 16.0754, 22.1307] | 151 |
| ribbed, share 0.8 | slope 2 | 256 | 192 | [0.2094, 0.5717, 1.6638, 3.2632, 6.0835, 10.3055, 14.0567] | 9 | 11 | [0.1735, 0.5113, 2.2839, 5.3141, 9.5631, 15.3948, 27.2068] | 171 |
| ribbed, share 0.8 | slope 3 | 256 | 197 | [0.0652, 0.5415, 1.2403, 2.2221, 4.378, 6.7444, 22.3953] | 8 | 15 | [0.035, 0.5023, 2.2337, 4.8887, 9.0462, 17.0356, 49.1291] | 175 |
| ribbed, share 0.5 | all | 1024 | 601 | [0.1537, 0.5054, 1.432, 4.1554, 9.1001, 26.8196, 84.6786] | 30 | 39 | [0.0665, 0.6432, 2.7163, 6.2463, 10.5636, 18.0355, 69.8831] | 551 |
| ribbed, share 0.5 | pitch 8.64 | 512 | 309 | [0.1537, 0.4194, 1.2986, 3.1981, 7.537, 24.5814, 56.436] | 21 | 27 | [0.1641, 0.5733, 2.6923, 6.0115, 10.0916, 17.0138, 28.4045] | 280 |
| ribbed, share 0.5 | pitch 9.362 | 512 | 292 | [0.2304, 0.6224, 1.4921, 5.1949, 11.5014, 26.8968, 84.6786] | 9 | 12 | [0.0665, 0.7117, 2.7506, 6.4438, 10.7194, 19.5526, 69.8831] | 271 |
| ribbed, share 0.5 | white | 512 | 302 | [0.1624, 0.4314, 1.2022, 3.4128, 8.299, 23.9047, 55.2204] | 22 | 26 | [0.1641, 0.5671, 2.3212, 5.5161, 9.709, 17.3624, 69.8831] | 271 |
| ribbed, share 0.5 | correlated_gaussian_sigma_0p6_vx | 512 | 299 | [0.1537, 0.6281, 1.5761, 4.8871, 10.561, 30.0312, 84.6786] | 8 | 13 | [0.0665, 0.7196, 3.5008, 6.8326, 11.0266, 18.4376, 44.0912] | 280 |
| ribbed, share 0.5 | slope 0.5 | 256 | 143 | [0.3298, 0.684, 2.1116, 6.538, 24.0311, 40.95, 84.6786] | 4 | 6 | [0.1907, 0.807, 2.3442, 4.6178, 9.7367, 17.1039, 44.0912] | 132 |
| ribbed, share 0.5 | slope 1 | 256 | 140 | [0.1537, 0.5047, 2.2837, 7.298, 14.8152, 19.0838, 32.7044] | 7 | 10 | [0.1099, 0.859, 3.4315, 6.7471, 10.8878, 15.7493, 23.8553] | 130 |
| ribbed, share 0.5 | slope 2 | 256 | 161 | [0.2245, 0.4238, 1.2114, 3.9237, 7.1285, 11.0413, 26.5797] | 11 | 12 | [0.0665, 0.6224, 3.1891, 6.9241, 10.7644, 18.7253, 69.8831] | 147 |
| ribbed, share 0.5 | slope 3 | 256 | 157 | [0.1624, 0.5306, 1.0588, 2.1948, 4.6911, 7.9077, 10.8297] | 8 | 11 | [0.1657, 0.4054, 2.6196, 6.2463, 10.5202, 19.1963, 26.5351] | 142 |

The largest lag ratio follows the relative slope of the line: over 175 rows (false decisions of x11g on cell 14, cellular, band-pass and faint families, with a ratio and a line) the correlation of the two is 0.8934; of 7 rows with a relative slope under 0.6, 7 have a largest ratio at or under 0.4; of 168 rows with 0.6 or more, 2.

### 16.5 The rule is one-sided

The committed rule removes a decision when a formed ratio is over 0.25. A ratio far below zero is not looked at.

| Set of rows | Decisions of `x11g` | Kept by `x13c` | Kept with a ratio under minus the limit | of which right | of which false | By cell | Smallest ratio on a kept decision | Ratios of kept decisions: min, 5 %, q1, median, q3, 95 %, max | Shadow keeps with one ratio only | of which that ratio is under minus the limit |
|---|---|---|---|---|---|---|---|---|---|---|
| 48 unseen | 4,887 | 3,380 | 107 | 107 | 0 | cell15: 15; cell04: 24; cell00: 21; cell02: 26; cell03: 7; cell07: 1; cell05: 13 | -3.16635 | [-3.1663, -0.1333, -0.0042, 0.0666, 0.1513, 0.2152, 0.2497] | 189 | 4 |
| 64 pooled | 6,560 | 4,535 | 143 | 143 | 0 | cell15: 17; cell04: 32; cell00: 26; cell02: 33; cell03: 8; cell07: 2; cell05: 21; cell06: 1; cell19: 3 | -4.10579 | [-4.1058, -0.1306, -0.0051, 0.066, 0.1512, 0.2139, 0.25] | 260 | 4 |
| A (Stage 3a) | 1,673 | 1,155 | 36 | 36 | 0 | cell05: 8; cell02: 7; cell06: 1; cell00: 5; cell19: 3; cell07: 1; cell04: 8; cell03: 1; cell15: 2 | -4.10579 | [-4.1058, -0.1269, -0.0083, 0.0647, 0.1499, 0.2109, 0.25] | 71 | 0 |

### 16.6 Other limits, on worlds that are now seen

**Warning, as the file carries it:** the 64 parents are seen worlds; a limit taken from this table is fitted to them and needs parents never drawn before it means anything. The row at 0.25, one-sided, is the committed rule.

**48 unseen**

| Limit, rule | Signed | Right | False | Parents with a false decision | 8.640: cells 0+2 `SUPPORT` | 8.640: cell 3 veto | 9.362: cells 0+2 `SUPPORT` | 9.362: cell 3 veto | 9.362 correlated: cells 0+2 `SUPPORT` | 9.362 correlated: cell 3 veto |
|---|---|---|---|---|---|---|---|---|---|---|
| limit 0.05, one-sided, as committed | 1,275 | 1,275 | 0 | none | 167 of 566 = 0.295 | 111 of 282 = 0.394 | 118 of 571 = 0.207 | 72 of 282 = 0.255 | 33 of 287 = 0.115 | 21 of 140 = 0.150 |
| limit 0.075, one-sided, as committed | 1,567 | 1,567 | 0 | none | 193 of 566 = 0.341 | 122 of 282 = 0.433 | 134 of 571 = 0.235 | 81 of 282 = 0.287 | 39 of 287 = 0.136 | 25 of 140 = 0.179 |
| limit 0.1, one-sided, as committed | 1,841 | 1,841 | 0 | none | 212 of 566 = 0.375 | 125 of 282 = 0.443 | 147 of 571 = 0.257 | 91 of 282 = 0.323 | 47 of 287 = 0.164 | 28 of 140 = 0.200 |
| limit 0.125, one-sided, as committed | 2,102 | 2,102 | 0 | none | 221 of 566 = 0.390 | 129 of 282 = 0.457 | 158 of 571 = 0.277 | 92 of 282 = 0.326 | 51 of 287 = 0.178 | 29 of 140 = 0.207 |
| limit 0.15, one-sided, as committed | 2,319 | 2,317 | 2 | [43] | 227 of 566 = 0.401 | 132 of 282 = 0.468 | 167 of 571 = 0.292 | 93 of 282 = 0.330 | 54 of 287 = 0.188 | 29 of 140 = 0.207 |
| limit 0.175, one-sided, as committed | 2,616 | 2,613 | 3 | [43] | 233 of 566 = 0.412 | 133 of 282 = 0.472 | 170 of 571 = 0.298 | 93 of 282 = 0.330 | 54 of 287 = 0.188 | 29 of 140 = 0.207 |
| limit 0.2, one-sided, as committed | 2,950 | 2,947 | 3 | [43] | 240 of 566 = 0.424 | 134 of 282 = 0.475 | 174 of 571 = 0.305 | 93 of 282 = 0.330 | 54 of 287 = 0.188 | 29 of 140 = 0.207 |
| limit 0.25, one-sided, as committed | 3,380 | 3,377 | 3 | [43] | 246 of 566 = 0.435 | 134 of 282 = 0.475 | 182 of 571 = 0.319 | 93 of 282 = 0.330 | 57 of 287 = 0.199 | 29 of 140 = 0.207 |
| limit 0.3, one-sided, as committed | 3,616 | 3,613 | 3 | [43] | 250 of 566 = 0.442 | 134 of 282 = 0.475 | 184 of 571 = 0.322 | 93 of 282 = 0.330 | 57 of 287 = 0.199 | 29 of 140 = 0.207 |
| limit 0.4, one-sided, as committed | 4,111 | 4,102 | 9 | [43] | 255 of 566 = 0.451 | 134 of 282 = 0.475 | 190 of 571 = 0.333 | 93 of 282 = 0.330 | 58 of 287 = 0.202 | 29 of 140 = 0.207 |
| limit 0.05, two-sided | 749 | 749 | 0 | none | 70 of 566 = 0.124 | 75 of 282 = 0.266 | 52 of 571 = 0.091 | 47 of 282 = 0.167 | 13 of 287 = 0.045 | 16 of 140 = 0.114 |
| limit 0.075, two-sided | 1,157 | 1,157 | 0 | none | 111 of 566 = 0.196 | 100 of 282 = 0.355 | 76 of 571 = 0.133 | 63 of 282 = 0.223 | 19 of 287 = 0.066 | 20 of 140 = 0.143 |
| limit 0.1, two-sided | 1,519 | 1,519 | 0 | none | 138 of 566 = 0.244 | 111 of 282 = 0.394 | 98 of 571 = 0.172 | 80 of 282 = 0.284 | 33 of 287 = 0.115 | 24 of 140 = 0.171 |
| limit 0.125, two-sided | 1,846 | 1,846 | 0 | none | 158 of 566 = 0.279 | 121 of 282 = 0.429 | 121 of 571 = 0.212 | 85 of 282 = 0.301 | 42 of 287 = 0.146 | 26 of 140 = 0.186 |
| limit 0.15, two-sided | 2,117 | 2,115 | 2 | [43] | 173 of 566 = 0.306 | 126 of 282 = 0.447 | 135 of 571 = 0.236 | 88 of 282 = 0.312 | 46 of 287 = 0.160 | 26 of 140 = 0.186 |
| limit 0.175, two-sided | 2,450 | 2,447 | 3 | [43] | 186 of 566 = 0.329 | 127 of 282 = 0.450 | 145 of 571 = 0.254 | 90 of 282 = 0.319 | 47 of 287 = 0.164 | 28 of 140 = 0.200 |
| limit 0.2, two-sided | 2,809 | 2,806 | 3 | [43] | 200 of 566 = 0.353 | 128 of 282 = 0.454 | 154 of 571 = 0.270 | 90 of 282 = 0.319 | 50 of 287 = 0.174 | 28 of 140 = 0.200 |
| limit 0.25, two-sided | 3,273 | 3,270 | 3 | [43] | 217 of 566 = 0.383 | 129 of 282 = 0.457 | 164 of 571 = 0.287 | 91 of 282 = 0.323 | 53 of 287 = 0.185 | 28 of 140 = 0.200 |
| limit 0.3, two-sided | 3,544 | 3,541 | 3 | [43] | 231 of 566 = 0.408 | 129 of 282 = 0.457 | 175 of 571 = 0.306 | 92 of 282 = 0.326 | 56 of 287 = 0.195 | 29 of 140 = 0.207 |
| limit 0.4, two-sided | 4,071 | 4,062 | 9 | [43] | 244 of 566 = 0.431 | 132 of 282 = 0.468 | 183 of 571 = 0.320 | 92 of 282 = 0.326 | 57 of 287 = 0.199 | 29 of 140 = 0.207 |

**64 pooled**

| Limit, rule | Signed | Right | False | Parents with a false decision | 8.640: cells 0+2 `SUPPORT` | 8.640: cell 3 veto | 9.362: cells 0+2 `SUPPORT` | 9.362: cell 3 veto | 9.362 correlated: cells 0+2 `SUPPORT` | 9.362 correlated: cell 3 veto |
|---|---|---|---|---|---|---|---|---|---|---|
| limit 0.05, one-sided, as committed | 1,728 | 1,727 | 0 | none | 222 of 757 = 0.293 | 147 of 378 = 0.389 | 165 of 762 = 0.217 | 101 of 378 = 0.267 | 46 of 382 = 0.120 | 30 of 188 = 0.160 |
| limit 0.075, one-sided, as committed | 2,119 | 2,118 | 0 | none | 257 of 757 = 0.339 | 160 of 378 = 0.423 | 187 of 762 = 0.245 | 118 of 378 = 0.312 | 53 of 382 = 0.139 | 38 of 188 = 0.202 |
| limit 0.1, one-sided, as committed | 2,476 | 2,475 | 0 | none | 281 of 757 = 0.371 | 165 of 378 = 0.437 | 202 of 762 = 0.265 | 131 of 378 = 0.347 | 61 of 382 = 0.160 | 42 of 188 = 0.223 |
| limit 0.125, one-sided, as committed | 2,814 | 2,813 | 0 | none | 296 of 757 = 0.391 | 170 of 378 = 0.450 | 214 of 762 = 0.281 | 134 of 378 = 0.354 | 65 of 382 = 0.170 | 44 of 188 = 0.234 |
| limit 0.15, one-sided, as committed | 3,104 | 3,101 | 2 | [43] | 308 of 757 = 0.407 | 174 of 378 = 0.460 | 224 of 762 = 0.294 | 135 of 378 = 0.357 | 69 of 382 = 0.181 | 44 of 188 = 0.234 |
| limit 0.175, one-sided, as committed | 3,537 | 3,533 | 3 | [43] | 316 of 757 = 0.417 | 175 of 378 = 0.463 | 227 of 762 = 0.298 | 135 of 378 = 0.357 | 69 of 382 = 0.181 | 44 of 188 = 0.234 |
| limit 0.2, one-sided, as committed | 3,967 | 3,963 | 3 | [43] | 324 of 757 = 0.428 | 177 of 378 = 0.468 | 233 of 762 = 0.306 | 135 of 378 = 0.357 | 69 of 382 = 0.181 | 44 of 188 = 0.234 |
| limit 0.25, one-sided, as committed | 4,535 | 4,531 | 3 | [43] | 331 of 757 = 0.437 | 178 of 378 = 0.471 | 243 of 762 = 0.319 | 135 of 378 = 0.357 | 73 of 382 = 0.191 | 44 of 188 = 0.234 |
| limit 0.3, one-sided, as committed | 4,850 | 4,846 | 3 | [43] | 338 of 757 = 0.446 | 178 of 378 = 0.471 | 245 of 762 = 0.322 | 135 of 378 = 0.357 | 73 of 382 = 0.191 | 44 of 188 = 0.234 |
| limit 0.4, one-sided, as committed | 5,516 | 5,505 | 9 | [43] | 347 of 757 = 0.458 | 178 of 378 = 0.471 | 251 of 762 = 0.329 | 135 of 378 = 0.357 | 74 of 382 = 0.194 | 44 of 188 = 0.234 |
| limit 0.05, two-sided | 1,003 | 1,003 | 0 | none | 92 of 757 = 0.122 | 99 of 378 = 0.262 | 68 of 762 = 0.089 | 68 of 378 = 0.180 | 15 of 382 = 0.039 | 23 of 188 = 0.122 |
| limit 0.075, two-sided | 1,565 | 1,565 | 0 | none | 150 of 757 = 0.198 | 131 of 378 = 0.347 | 105 of 762 = 0.138 | 95 of 378 = 0.251 | 25 of 382 = 0.065 | 31 of 188 = 0.165 |
| limit 0.1, two-sided | 2,038 | 2,038 | 0 | none | 192 of 757 = 0.254 | 145 of 378 = 0.384 | 135 of 762 = 0.177 | 119 of 378 = 0.315 | 42 of 382 = 0.110 | 37 of 188 = 0.197 |
| limit 0.125, two-sided | 2,478 | 2,478 | 0 | none | 224 of 757 = 0.296 | 158 of 378 = 0.418 | 164 of 762 = 0.215 | 126 of 378 = 0.333 | 53 of 382 = 0.139 | 40 of 188 = 0.213 |
| limit 0.15, two-sided | 2,839 | 2,836 | 2 | [43] | 246 of 757 = 0.325 | 165 of 378 = 0.437 | 181 of 762 = 0.238 | 130 of 378 = 0.344 | 58 of 382 = 0.152 | 41 of 188 = 0.218 |
| limit 0.175, two-sided | 3,318 | 3,314 | 3 | [43] | 263 of 757 = 0.347 | 166 of 378 = 0.439 | 192 of 762 = 0.252 | 132 of 378 = 0.349 | 59 of 382 = 0.154 | 43 of 188 = 0.229 |
| limit 0.2, two-sided | 3,780 | 3,776 | 3 | [43] | 279 of 757 = 0.369 | 168 of 378 = 0.444 | 204 of 762 = 0.268 | 132 of 378 = 0.349 | 63 of 382 = 0.165 | 43 of 188 = 0.229 |
| limit 0.25, two-sided | 4,392 | 4,388 | 3 | [43] | 298 of 757 = 0.394 | 172 of 378 = 0.455 | 217 of 762 = 0.285 | 133 of 378 = 0.352 | 67 of 382 = 0.175 | 43 of 188 = 0.229 |
| limit 0.3, two-sided | 4,753 | 4,749 | 3 | [43] | 316 of 757 = 0.417 | 173 of 378 = 0.458 | 231 of 762 = 0.303 | 134 of 378 = 0.354 | 72 of 382 = 0.188 | 44 of 188 = 0.234 |
| limit 0.4, two-sided | 5,459 | 5,448 | 9 | [43] | 335 of 757 = 0.443 | 176 of 378 = 0.466 | 240 of 762 = 0.315 | 134 of 378 = 0.354 | 73 of 382 = 0.191 | 44 of 188 = 0.234 |

### 16.7 The two directions, split by each factor of the schedule in turn

Read after the fact. Stage 3b confirmed the split at 8.640 um on unseen parents (section 6); this table asks where it sits. All six factors are shown, each level in turn, so that no split is picked by its result. Each entry is a count over rows of the cellular, band-pass and faint families; the split is the fraction in `B_to_A` minus the fraction in `A_to_B`.

**48 unseen**

| Rows | Pitch (um) | Figure | `x13c` `A_to_B` | `x13c` `B_to_A` | Split | Reference `A_to_B` | Reference `B_to_A` | Split |
|---|---|---|---|---|---|---|---|---|
| all | 8.640 | cells 0+2 `SUPPORT` | 113 of 286 = 0.395 | 133 of 280 = 0.475 | +0.0799 | 138 of 286 = 0.483 | 156 of 280 = 0.557 | +0.0746 |
| all | 8.640 | cell 0 `SUPPORT` | 67 of 143 = 0.469 | 75 of 141 = 0.532 | +0.0634 | 77 of 143 = 0.538 | 84 of 141 = 0.596 | +0.0573 |
| all | 8.640 | cell 2 `SUPPORT` | 46 of 143 = 0.322 | 58 of 139 = 0.417 | +0.0956 | 61 of 143 = 0.427 | 72 of 139 = 0.518 | +0.0914 |
| all | 8.640 | cell 3 veto | 59 of 141 = 0.418 | 75 of 141 = 0.532 | +0.1135 | 67 of 141 = 0.475 | 86 of 141 = 0.610 | +0.1348 |
| all | 9.362 | cells 0+2 `SUPPORT` | 93 of 287 = 0.324 | 89 of 284 = 0.313 | -0.0107 | 120 of 287 = 0.418 | 113 of 284 = 0.398 | -0.0202 |
| all | 9.362 | cell 0 `SUPPORT` | 62 of 144 = 0.431 | 56 of 143 = 0.392 | -0.0389 | 71 of 144 = 0.493 | 66 of 143 = 0.462 | -0.0315 |
| all | 9.362 | cell 2 `SUPPORT` | 31 of 143 = 0.217 | 33 of 141 = 0.234 | +0.0173 | 49 of 143 = 0.343 | 47 of 141 = 0.333 | -0.0093 |
| all | 9.362 | cell 3 veto | 45 of 141 = 0.319 | 48 of 141 = 0.340 | +0.0213 | 50 of 141 = 0.355 | 53 of 141 = 0.376 | +0.0213 |
| lattice_position = chart_samples_half_way_between_voxels | 8.640 | cells 0+2 `SUPPORT` | 42 of 143 = 0.294 | 54 of 140 = 0.386 | +0.0920 | 59 of 143 = 0.413 | 69 of 140 = 0.493 | +0.0803 |
| lattice_position = chart_samples_half_way_between_voxels | 8.640 | cell 0 `SUPPORT` | 27 of 72 = 0.375 | 28 of 71 = 0.394 | +0.0194 | 35 of 72 = 0.486 | 35 of 71 = 0.493 | +0.0068 |
| lattice_position = chart_samples_half_way_between_voxels | 8.640 | cell 2 `SUPPORT` | 15 of 71 = 0.211 | 26 of 69 = 0.377 | +0.1655 | 24 of 71 = 0.338 | 34 of 69 = 0.493 | +0.1547 |
| lattice_position = chart_samples_half_way_between_voxels | 8.640 | cell 3 veto | 21 of 71 = 0.296 | 41 of 71 = 0.577 | +0.2817 | 27 of 71 = 0.380 | 46 of 71 = 0.648 | +0.2676 |
| lattice_position = chart_samples_half_way_between_voxels | 9.362 | cells 0+2 `SUPPORT` | 33 of 143 = 0.231 | 43 of 142 = 0.303 | +0.0720 | 52 of 143 = 0.364 | 59 of 142 = 0.415 | +0.0519 |
| lattice_position = chart_samples_half_way_between_voxels | 9.362 | cell 0 `SUPPORT` | 25 of 72 = 0.347 | 21 of 72 = 0.292 | -0.0556 | 32 of 72 = 0.444 | 26 of 72 = 0.361 | -0.0833 |
| lattice_position = chart_samples_half_way_between_voxels | 9.362 | cell 2 `SUPPORT` | 8 of 71 = 0.113 | 22 of 70 = 0.314 | +0.2016 | 20 of 71 = 0.282 | 33 of 70 = 0.471 | +0.1897 |
| lattice_position = chart_samples_half_way_between_voxels | 9.362 | cell 3 veto | 14 of 71 = 0.197 | 35 of 71 = 0.493 | +0.2958 | 19 of 71 = 0.268 | 38 of 71 = 0.535 | +0.2676 |
| lattice_position = chart_samples_on_voxel_centres | 8.640 | cells 0+2 `SUPPORT` | 71 of 143 = 0.497 | 79 of 140 = 0.564 | +0.0678 | 79 of 143 = 0.552 | 87 of 140 = 0.621 | +0.0690 |
| lattice_position = chart_samples_on_voxel_centres | 8.640 | cell 0 `SUPPORT` | 40 of 71 = 0.563 | 47 of 70 = 0.671 | +0.1080 | 42 of 71 = 0.592 | 49 of 70 = 0.700 | +0.1085 |
| lattice_position = chart_samples_on_voxel_centres | 8.640 | cell 2 `SUPPORT` | 31 of 72 = 0.431 | 32 of 70 = 0.457 | +0.0266 | 37 of 72 = 0.514 | 38 of 70 = 0.543 | +0.0290 |
| lattice_position = chart_samples_on_voxel_centres | 8.640 | cell 3 veto | 38 of 70 = 0.543 | 34 of 70 = 0.486 | -0.0571 | 40 of 70 = 0.571 | 40 of 70 = 0.571 | +0.0000 |
| lattice_position = chart_samples_on_voxel_centres | 9.362 | cells 0+2 `SUPPORT` | 60 of 144 = 0.417 | 46 of 142 = 0.324 | -0.0927 | 68 of 144 = 0.472 | 54 of 142 = 0.380 | -0.0919 |
| lattice_position = chart_samples_on_voxel_centres | 9.362 | cell 0 `SUPPORT` | 37 of 72 = 0.514 | 35 of 71 = 0.493 | -0.0209 | 39 of 72 = 0.542 | 40 of 71 = 0.563 | +0.0217 |
| lattice_position = chart_samples_on_voxel_centres | 9.362 | cell 2 `SUPPORT` | 23 of 72 = 0.319 | 11 of 71 = 0.155 | -0.1645 | 29 of 72 = 0.403 | 14 of 71 = 0.197 | -0.2056 |
| lattice_position = chart_samples_on_voxel_centres | 9.362 | cell 3 veto | 31 of 70 = 0.443 | 13 of 70 = 0.186 | -0.2571 | 31 of 70 = 0.443 | 15 of 70 = 0.214 | -0.2286 |
| fold_sign = -1 | 8.640 | cells 0+2 `SUPPORT` | 61 of 143 = 0.427 | 65 of 143 = 0.455 | +0.0280 | 73 of 143 = 0.510 | 72 of 143 = 0.503 | -0.0070 |
| fold_sign = -1 | 8.640 | cell 0 `SUPPORT` | 36 of 71 = 0.507 | 38 of 72 = 0.528 | +0.0207 | 42 of 71 = 0.592 | 40 of 72 = 0.556 | -0.0360 |
| fold_sign = -1 | 8.640 | cell 2 `SUPPORT` | 25 of 72 = 0.347 | 27 of 71 = 0.380 | +0.0331 | 31 of 72 = 0.431 | 32 of 71 = 0.451 | +0.0201 |
| fold_sign = -1 | 8.640 | cell 3 veto | 25 of 70 = 0.357 | 37 of 70 = 0.529 | +0.1714 | 28 of 70 = 0.400 | 44 of 70 = 0.629 | +0.2286 |
| fold_sign = -1 | 9.362 | cells 0+2 `SUPPORT` | 54 of 144 = 0.375 | 50 of 142 = 0.352 | -0.0229 | 66 of 144 = 0.458 | 58 of 142 = 0.408 | -0.0499 |
| fold_sign = -1 | 9.362 | cell 0 `SUPPORT` | 36 of 72 = 0.500 | 30 of 71 = 0.423 | -0.0775 | 39 of 72 = 0.542 | 33 of 71 = 0.465 | -0.0769 |
| fold_sign = -1 | 9.362 | cell 2 `SUPPORT` | 18 of 72 = 0.250 | 20 of 71 = 0.282 | +0.0317 | 27 of 72 = 0.375 | 25 of 71 = 0.352 | -0.0229 |
| fold_sign = -1 | 9.362 | cell 3 veto | 19 of 70 = 0.271 | 21 of 70 = 0.300 | +0.0286 | 21 of 70 = 0.300 | 23 of 70 = 0.329 | +0.0286 |
| fold_sign = 1 | 8.640 | cells 0+2 `SUPPORT` | 52 of 143 = 0.364 | 68 of 137 = 0.496 | +0.1327 | 65 of 143 = 0.455 | 84 of 137 = 0.613 | +0.1586 |
| fold_sign = 1 | 8.640 | cell 0 `SUPPORT` | 31 of 72 = 0.431 | 37 of 69 = 0.536 | +0.1057 | 35 of 72 = 0.486 | 44 of 69 = 0.638 | +0.1516 |
| fold_sign = 1 | 8.640 | cell 2 `SUPPORT` | 21 of 71 = 0.296 | 31 of 68 = 0.456 | +0.1601 | 30 of 71 = 0.423 | 40 of 68 = 0.588 | +0.1657 |
| fold_sign = 1 | 8.640 | cell 3 veto | 34 of 71 = 0.479 | 38 of 71 = 0.535 | +0.0563 | 39 of 71 = 0.549 | 42 of 71 = 0.592 | +0.0423 |
| fold_sign = 1 | 9.362 | cells 0+2 `SUPPORT` | 39 of 143 = 0.273 | 39 of 142 = 0.275 | +0.0019 | 54 of 143 = 0.378 | 55 of 142 = 0.387 | +0.0097 |
| fold_sign = 1 | 9.362 | cell 0 `SUPPORT` | 26 of 72 = 0.361 | 26 of 72 = 0.361 | +0.0000 | 32 of 72 = 0.444 | 33 of 72 = 0.458 | +0.0139 |
| fold_sign = 1 | 9.362 | cell 2 `SUPPORT` | 13 of 71 = 0.183 | 13 of 70 = 0.186 | +0.0026 | 22 of 71 = 0.310 | 22 of 70 = 0.314 | +0.0044 |
| fold_sign = 1 | 9.362 | cell 3 veto | 26 of 71 = 0.366 | 27 of 71 = 0.380 | +0.0141 | 29 of 71 = 0.408 | 30 of 71 = 0.423 | +0.0141 |
| local_rotation_sign = -1 | 8.640 | cells 0+2 `SUPPORT` | 54 of 144 = 0.375 | 66 of 140 = 0.471 | +0.0964 | 68 of 144 = 0.472 | 78 of 140 = 0.557 | +0.0849 |
| local_rotation_sign = -1 | 8.640 | cell 0 `SUPPORT` | 32 of 72 = 0.444 | 36 of 70 = 0.514 | +0.0698 | 38 of 72 = 0.528 | 40 of 70 = 0.571 | +0.0437 |
| local_rotation_sign = -1 | 8.640 | cell 2 `SUPPORT` | 22 of 72 = 0.306 | 30 of 70 = 0.429 | +0.1230 | 30 of 72 = 0.417 | 38 of 70 = 0.543 | +0.1262 |
| local_rotation_sign = -1 | 8.640 | cell 3 veto | 28 of 69 = 0.406 | 37 of 69 = 0.536 | +0.1304 | 33 of 69 = 0.478 | 43 of 69 = 0.623 | +0.1449 |
| local_rotation_sign = -1 | 9.362 | cells 0+2 `SUPPORT` | 41 of 143 = 0.287 | 40 of 142 = 0.282 | -0.0050 | 57 of 143 = 0.399 | 55 of 142 = 0.387 | -0.0113 |
| local_rotation_sign = -1 | 9.362 | cell 0 `SUPPORT` | 26 of 72 = 0.361 | 24 of 71 = 0.338 | -0.0231 | 31 of 72 = 0.431 | 29 of 71 = 0.408 | -0.0221 |
| local_rotation_sign = -1 | 9.362 | cell 2 `SUPPORT` | 15 of 71 = 0.211 | 16 of 71 = 0.225 | +0.0141 | 26 of 71 = 0.366 | 26 of 71 = 0.366 | +0.0000 |
| local_rotation_sign = -1 | 9.362 | cell 3 veto | 20 of 69 = 0.290 | 22 of 69 = 0.319 | +0.0290 | 22 of 69 = 0.319 | 23 of 69 = 0.333 | +0.0145 |
| local_rotation_sign = 1 | 8.640 | cells 0+2 `SUPPORT` | 59 of 142 = 0.415 | 67 of 140 = 0.479 | +0.0631 | 70 of 142 = 0.493 | 78 of 140 = 0.557 | +0.0642 |
| local_rotation_sign = 1 | 8.640 | cell 0 `SUPPORT` | 35 of 71 = 0.493 | 39 of 71 = 0.549 | +0.0563 | 39 of 71 = 0.549 | 44 of 71 = 0.620 | +0.0704 |
| local_rotation_sign = 1 | 8.640 | cell 2 `SUPPORT` | 24 of 71 = 0.338 | 28 of 69 = 0.406 | +0.0678 | 31 of 71 = 0.437 | 34 of 69 = 0.493 | +0.0561 |
| local_rotation_sign = 1 | 8.640 | cell 3 veto | 31 of 72 = 0.431 | 38 of 72 = 0.528 | +0.0972 | 34 of 72 = 0.472 | 43 of 72 = 0.597 | +0.1250 |
| local_rotation_sign = 1 | 9.362 | cells 0+2 `SUPPORT` | 52 of 144 = 0.361 | 49 of 142 = 0.345 | -0.0160 | 63 of 144 = 0.438 | 58 of 142 = 0.408 | -0.0290 |
| local_rotation_sign = 1 | 9.362 | cell 0 `SUPPORT` | 36 of 72 = 0.500 | 32 of 72 = 0.444 | -0.0556 | 40 of 72 = 0.556 | 37 of 72 = 0.514 | -0.0417 |
| local_rotation_sign = 1 | 9.362 | cell 2 `SUPPORT` | 16 of 72 = 0.222 | 17 of 70 = 0.243 | +0.0206 | 23 of 72 = 0.319 | 21 of 70 = 0.300 | -0.0194 |
| local_rotation_sign = 1 | 9.362 | cell 3 veto | 25 of 72 = 0.347 | 26 of 72 = 0.361 | +0.0139 | 28 of 72 = 0.389 | 30 of 72 = 0.417 | +0.0278 |
| local_shear_sign = -1 | 8.640 | cells 0+2 `SUPPORT` | 53 of 142 = 0.373 | 64 of 139 = 0.460 | +0.0872 | 66 of 142 = 0.465 | 78 of 139 = 0.561 | +0.0964 |
| local_shear_sign = -1 | 8.640 | cell 0 `SUPPORT` | 33 of 71 = 0.465 | 35 of 70 = 0.500 | +0.0352 | 35 of 71 = 0.493 | 40 of 70 = 0.571 | +0.0785 |
| local_shear_sign = -1 | 8.640 | cell 2 `SUPPORT` | 20 of 71 = 0.282 | 29 of 69 = 0.420 | +0.1386 | 31 of 71 = 0.437 | 38 of 69 = 0.551 | +0.1141 |
| local_shear_sign = -1 | 8.640 | cell 3 veto | 27 of 70 = 0.386 | 37 of 70 = 0.529 | +0.1429 | 32 of 70 = 0.457 | 39 of 70 = 0.557 | +0.1000 |
| local_shear_sign = -1 | 9.362 | cells 0+2 `SUPPORT` | 41 of 143 = 0.287 | 34 of 140 = 0.243 | -0.0439 | 58 of 143 = 0.406 | 52 of 140 = 0.371 | -0.0342 |
| local_shear_sign = -1 | 9.362 | cell 0 `SUPPORT` | 27 of 72 = 0.375 | 21 of 71 = 0.296 | -0.0792 | 33 of 72 = 0.458 | 30 of 71 = 0.423 | -0.0358 |
| local_shear_sign = -1 | 9.362 | cell 2 `SUPPORT` | 14 of 71 = 0.197 | 13 of 69 = 0.188 | -0.0088 | 25 of 71 = 0.352 | 22 of 69 = 0.319 | -0.0333 |
| local_shear_sign = -1 | 9.362 | cell 3 veto | 18 of 70 = 0.257 | 20 of 70 = 0.286 | +0.0286 | 20 of 70 = 0.286 | 22 of 70 = 0.314 | +0.0286 |
| local_shear_sign = 1 | 8.640 | cells 0+2 `SUPPORT` | 60 of 144 = 0.417 | 69 of 141 = 0.489 | +0.0727 | 72 of 144 = 0.500 | 78 of 141 = 0.553 | +0.0532 |
| local_shear_sign = 1 | 8.640 | cell 0 `SUPPORT` | 34 of 72 = 0.472 | 40 of 71 = 0.563 | +0.0912 | 42 of 72 = 0.583 | 44 of 71 = 0.620 | +0.0364 |
| local_shear_sign = 1 | 8.640 | cell 2 `SUPPORT` | 26 of 72 = 0.361 | 29 of 70 = 0.414 | +0.0532 | 30 of 72 = 0.417 | 34 of 70 = 0.486 | +0.0690 |
| local_shear_sign = 1 | 8.640 | cell 3 veto | 32 of 71 = 0.451 | 38 of 71 = 0.535 | +0.0845 | 35 of 71 = 0.493 | 47 of 71 = 0.662 | +0.1690 |
| local_shear_sign = 1 | 9.362 | cells 0+2 `SUPPORT` | 52 of 144 = 0.361 | 55 of 144 = 0.382 | +0.0208 | 62 of 144 = 0.431 | 61 of 144 = 0.424 | -0.0069 |
| local_shear_sign = 1 | 9.362 | cell 0 `SUPPORT` | 35 of 72 = 0.486 | 35 of 72 = 0.486 | +0.0000 | 38 of 72 = 0.528 | 36 of 72 = 0.500 | -0.0278 |
| local_shear_sign = 1 | 9.362 | cell 2 `SUPPORT` | 17 of 72 = 0.236 | 20 of 72 = 0.278 | +0.0417 | 24 of 72 = 0.333 | 25 of 72 = 0.347 | +0.0139 |
| local_shear_sign = 1 | 9.362 | cell 3 veto | 27 of 71 = 0.380 | 28 of 71 = 0.394 | +0.0141 | 30 of 71 = 0.423 | 31 of 71 = 0.437 | +0.0141 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 8.640 | cells 0+2 `SUPPORT` | 37 of 143 = 0.259 | 48 of 142 = 0.338 | +0.0793 | 48 of 143 = 0.336 | 61 of 142 = 0.430 | +0.0939 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 8.640 | cell 0 `SUPPORT` | 26 of 72 = 0.361 | 32 of 72 = 0.444 | +0.0833 | 30 of 72 = 0.417 | 37 of 72 = 0.514 | +0.0972 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 8.640 | cell 2 `SUPPORT` | 11 of 71 = 0.155 | 16 of 70 = 0.229 | +0.0736 | 18 of 71 = 0.254 | 24 of 70 = 0.343 | +0.0893 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 8.640 | cell 3 veto | 20 of 70 = 0.286 | 30 of 70 = 0.429 | +0.1429 | 24 of 70 = 0.343 | 36 of 70 = 0.514 | +0.1714 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 9.362 | cells 0+2 `SUPPORT` | 29 of 144 = 0.201 | 28 of 143 = 0.196 | -0.0056 | 40 of 144 = 0.278 | 39 of 143 = 0.273 | -0.0051 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 9.362 | cell 0 `SUPPORT` | 25 of 72 = 0.347 | 19 of 72 = 0.264 | -0.0833 | 28 of 72 = 0.389 | 23 of 72 = 0.319 | -0.0694 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 9.362 | cell 2 `SUPPORT` | 4 of 72 = 0.056 | 9 of 71 = 0.127 | +0.0712 | 12 of 72 = 0.167 | 16 of 71 = 0.225 | +0.0587 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 9.362 | cell 3 veto | 13 of 70 = 0.186 | 16 of 70 = 0.229 | +0.0429 | 14 of 70 = 0.200 | 20 of 70 = 0.286 | +0.0857 |
| noise_model = white | 8.640 | cells 0+2 `SUPPORT` | 76 of 143 = 0.531 | 85 of 138 = 0.616 | +0.0845 | 90 of 143 = 0.629 | 95 of 138 = 0.688 | +0.0590 |
| noise_model = white | 8.640 | cell 0 `SUPPORT` | 41 of 71 = 0.577 | 43 of 69 = 0.623 | +0.0457 | 47 of 71 = 0.662 | 47 of 69 = 0.681 | +0.0192 |
| noise_model = white | 8.640 | cell 2 `SUPPORT` | 35 of 72 = 0.486 | 42 of 69 = 0.609 | +0.1226 | 43 of 72 = 0.597 | 48 of 69 = 0.696 | +0.0984 |
| noise_model = white | 8.640 | cell 3 veto | 39 of 71 = 0.549 | 45 of 71 = 0.634 | +0.0845 | 43 of 71 = 0.606 | 50 of 71 = 0.704 | +0.0986 |
| noise_model = white | 9.362 | cells 0+2 `SUPPORT` | 64 of 143 = 0.448 | 61 of 141 = 0.433 | -0.0149 | 80 of 143 = 0.559 | 74 of 141 = 0.525 | -0.0346 |
| noise_model = white | 9.362 | cell 0 `SUPPORT` | 37 of 72 = 0.514 | 37 of 71 = 0.521 | +0.0072 | 43 of 72 = 0.597 | 43 of 71 = 0.606 | +0.0084 |
| noise_model = white | 9.362 | cell 2 `SUPPORT` | 27 of 71 = 0.380 | 24 of 70 = 0.343 | -0.0374 | 37 of 71 = 0.521 | 31 of 70 = 0.443 | -0.0783 |
| noise_model = white | 9.362 | cell 3 veto | 32 of 71 = 0.451 | 32 of 71 = 0.451 | +0.0000 | 36 of 71 = 0.507 | 33 of 71 = 0.465 | -0.0423 |
| faint_corner = contrast_0p90_noise_0p55 | 8.640 | cells 0+2 `SUPPORT` | 48 of 143 = 0.336 | 54 of 137 = 0.394 | +0.0585 | 61 of 143 = 0.427 | 67 of 137 = 0.489 | +0.0625 |
| faint_corner = contrast_0p90_noise_0p55 | 8.640 | cell 0 `SUPPORT` | 27 of 72 = 0.375 | 31 of 70 = 0.443 | +0.0679 | 32 of 72 = 0.444 | 37 of 70 = 0.529 | +0.0841 |
| faint_corner = contrast_0p90_noise_0p55 | 8.640 | cell 2 `SUPPORT` | 21 of 71 = 0.296 | 23 of 67 = 0.343 | +0.0475 | 29 of 71 = 0.408 | 30 of 67 = 0.448 | +0.0393 |
| faint_corner = contrast_0p90_noise_0p55 | 8.640 | cell 3 veto | 24 of 70 = 0.343 | 28 of 70 = 0.400 | +0.0571 | 27 of 70 = 0.386 | 35 of 70 = 0.500 | +0.1143 |
| faint_corner = contrast_0p90_noise_0p55 | 9.362 | cells 0+2 `SUPPORT` | 39 of 143 = 0.273 | 40 of 140 = 0.286 | +0.0130 | 53 of 143 = 0.371 | 51 of 140 = 0.364 | -0.0063 |
| faint_corner = contrast_0p90_noise_0p55 | 9.362 | cell 0 `SUPPORT` | 25 of 72 = 0.347 | 23 of 71 = 0.324 | -0.0233 | 29 of 72 = 0.403 | 26 of 71 = 0.366 | -0.0366 |
| faint_corner = contrast_0p90_noise_0p55 | 9.362 | cell 2 `SUPPORT` | 14 of 71 = 0.197 | 17 of 69 = 0.246 | +0.0492 | 24 of 71 = 0.338 | 25 of 69 = 0.362 | +0.0243 |
| faint_corner = contrast_0p90_noise_0p55 | 9.362 | cell 3 veto | 20 of 70 = 0.286 | 22 of 70 = 0.314 | +0.0286 | 20 of 70 = 0.286 | 25 of 70 = 0.357 | +0.0714 |
| faint_corner = contrast_1p00_noise_0p40 | 8.640 | cells 0+2 `SUPPORT` | 65 of 143 = 0.455 | 79 of 143 = 0.552 | +0.0979 | 77 of 143 = 0.538 | 89 of 143 = 0.622 | +0.0839 |
| faint_corner = contrast_1p00_noise_0p40 | 8.640 | cell 0 `SUPPORT` | 40 of 71 = 0.563 | 44 of 71 = 0.620 | +0.0563 | 45 of 71 = 0.634 | 47 of 71 = 0.662 | +0.0282 |
| faint_corner = contrast_1p00_noise_0p40 | 8.640 | cell 2 `SUPPORT` | 25 of 72 = 0.347 | 35 of 72 = 0.486 | +0.1389 | 32 of 72 = 0.444 | 42 of 72 = 0.583 | +0.1389 |
| faint_corner = contrast_1p00_noise_0p40 | 8.640 | cell 3 veto | 35 of 71 = 0.493 | 47 of 71 = 0.662 | +0.1690 | 40 of 71 = 0.563 | 51 of 71 = 0.718 | +0.1549 |
| faint_corner = contrast_1p00_noise_0p40 | 9.362 | cells 0+2 `SUPPORT` | 54 of 144 = 0.375 | 49 of 144 = 0.340 | -0.0347 | 67 of 144 = 0.465 | 62 of 144 = 0.431 | -0.0347 |
| faint_corner = contrast_1p00_noise_0p40 | 9.362 | cell 0 `SUPPORT` | 37 of 72 = 0.514 | 33 of 72 = 0.458 | -0.0556 | 42 of 72 = 0.583 | 40 of 72 = 0.556 | -0.0278 |
| faint_corner = contrast_1p00_noise_0p40 | 9.362 | cell 2 `SUPPORT` | 17 of 72 = 0.236 | 16 of 72 = 0.222 | -0.0139 | 25 of 72 = 0.347 | 22 of 72 = 0.306 | -0.0417 |
| faint_corner = contrast_1p00_noise_0p40 | 9.362 | cell 3 veto | 25 of 71 = 0.352 | 26 of 71 = 0.366 | +0.0141 | 30 of 71 = 0.423 | 28 of 71 = 0.394 | -0.0282 |

**64 pooled**

| Rows | Pitch (um) | Figure | `x13c` `A_to_B` | `x13c` `B_to_A` | Split | Reference `A_to_B` | Reference `B_to_A` | Split |
|---|---|---|---|---|---|---|---|---|
| all | 8.640 | cells 0+2 `SUPPORT` | 150 of 381 = 0.394 | 181 of 376 = 0.481 | +0.0877 | 183 of 381 = 0.480 | 213 of 376 = 0.566 | +0.0862 |
| all | 8.640 | cell 0 `SUPPORT` | 92 of 190 = 0.484 | 103 of 189 = 0.545 | +0.0608 | 105 of 190 = 0.553 | 115 of 189 = 0.608 | +0.0558 |
| all | 8.640 | cell 2 `SUPPORT` | 58 of 191 = 0.304 | 78 of 187 = 0.417 | +0.1134 | 78 of 191 = 0.408 | 98 of 187 = 0.524 | +0.1157 |
| all | 8.640 | cell 3 veto | 75 of 189 = 0.397 | 103 of 189 = 0.545 | +0.1481 | 91 of 189 = 0.481 | 118 of 189 = 0.624 | +0.1429 |
| all | 9.362 | cells 0+2 `SUPPORT` | 122 of 383 = 0.319 | 121 of 379 = 0.319 | +0.0007 | 153 of 383 = 0.399 | 146 of 379 = 0.385 | -0.0143 |
| all | 9.362 | cell 0 `SUPPORT` | 77 of 192 = 0.401 | 78 of 191 = 0.408 | +0.0073 | 88 of 192 = 0.458 | 89 of 191 = 0.466 | +0.0076 |
| all | 9.362 | cell 2 `SUPPORT` | 45 of 191 = 0.236 | 43 of 188 = 0.229 | -0.0069 | 65 of 191 = 0.340 | 57 of 188 = 0.303 | -0.0371 |
| all | 9.362 | cell 3 veto | 66 of 189 = 0.349 | 69 of 189 = 0.365 | +0.0159 | 74 of 189 = 0.392 | 78 of 189 = 0.413 | +0.0212 |
| lattice_position = chart_samples_half_way_between_voxels | 8.640 | cells 0+2 `SUPPORT` | 56 of 191 = 0.293 | 78 of 188 = 0.415 | +0.1217 | 77 of 191 = 0.403 | 98 of 188 = 0.521 | +0.1181 |
| lattice_position = chart_samples_half_way_between_voxels | 8.640 | cell 0 `SUPPORT` | 37 of 96 = 0.385 | 39 of 95 = 0.411 | +0.0251 | 47 of 96 = 0.490 | 48 of 95 = 0.505 | +0.0157 |
| lattice_position = chart_samples_half_way_between_voxels | 8.640 | cell 2 `SUPPORT` | 19 of 95 = 0.200 | 39 of 93 = 0.419 | +0.2194 | 30 of 95 = 0.316 | 50 of 93 = 0.538 | +0.2218 |
| lattice_position = chart_samples_half_way_between_voxels | 8.640 | cell 3 veto | 25 of 95 = 0.263 | 56 of 95 = 0.589 | +0.3263 | 36 of 95 = 0.379 | 63 of 95 = 0.663 | +0.2842 |
| lattice_position = chart_samples_half_way_between_voxels | 9.362 | cells 0+2 `SUPPORT` | 46 of 191 = 0.241 | 60 of 189 = 0.317 | +0.0766 | 68 of 191 = 0.356 | 77 of 189 = 0.407 | +0.0514 |
| lattice_position = chart_samples_half_way_between_voxels | 9.362 | cell 0 `SUPPORT` | 32 of 96 = 0.333 | 30 of 96 = 0.313 | -0.0208 | 40 of 96 = 0.417 | 36 of 96 = 0.375 | -0.0417 |
| lattice_position = chart_samples_half_way_between_voxels | 9.362 | cell 2 `SUPPORT` | 14 of 95 = 0.147 | 30 of 93 = 0.323 | +0.1752 | 28 of 95 = 0.295 | 41 of 93 = 0.441 | +0.1461 |
| lattice_position = chart_samples_half_way_between_voxels | 9.362 | cell 3 veto | 22 of 95 = 0.232 | 49 of 95 = 0.516 | +0.2842 | 29 of 95 = 0.305 | 54 of 95 = 0.568 | +0.2632 |
| lattice_position = chart_samples_on_voxel_centres | 8.640 | cells 0+2 `SUPPORT` | 94 of 190 = 0.495 | 103 of 188 = 0.548 | +0.0531 | 106 of 190 = 0.558 | 115 of 188 = 0.612 | +0.0538 |
| lattice_position = chart_samples_on_voxel_centres | 8.640 | cell 0 `SUPPORT` | 55 of 94 = 0.585 | 64 of 94 = 0.681 | +0.0957 | 58 of 94 = 0.617 | 67 of 94 = 0.713 | +0.0957 |
| lattice_position = chart_samples_on_voxel_centres | 8.640 | cell 2 `SUPPORT` | 39 of 96 = 0.406 | 39 of 94 = 0.415 | +0.0086 | 48 of 96 = 0.500 | 48 of 94 = 0.511 | +0.0106 |
| lattice_position = chart_samples_on_voxel_centres | 8.640 | cell 3 veto | 50 of 94 = 0.532 | 47 of 94 = 0.500 | -0.0319 | 55 of 94 = 0.585 | 55 of 94 = 0.585 | +0.0000 |
| lattice_position = chart_samples_on_voxel_centres | 9.362 | cells 0+2 `SUPPORT` | 76 of 192 = 0.396 | 61 of 190 = 0.321 | -0.0748 | 85 of 192 = 0.443 | 69 of 190 = 0.363 | -0.0796 |
| lattice_position = chart_samples_on_voxel_centres | 9.362 | cell 0 `SUPPORT` | 45 of 96 = 0.469 | 48 of 95 = 0.505 | +0.0365 | 48 of 96 = 0.500 | 53 of 95 = 0.558 | +0.0579 |
| lattice_position = chart_samples_on_voxel_centres | 9.362 | cell 2 `SUPPORT` | 31 of 96 = 0.323 | 13 of 95 = 0.137 | -0.1861 | 37 of 96 = 0.385 | 16 of 95 = 0.168 | -0.2170 |
| lattice_position = chart_samples_on_voxel_centres | 9.362 | cell 3 veto | 44 of 94 = 0.468 | 20 of 94 = 0.213 | -0.2553 | 45 of 94 = 0.479 | 24 of 94 = 0.255 | -0.2234 |
| fold_sign = -1 | 8.640 | cells 0+2 `SUPPORT` | 76 of 191 = 0.398 | 89 of 191 = 0.466 | +0.0681 | 94 of 191 = 0.492 | 100 of 191 = 0.524 | +0.0314 |
| fold_sign = -1 | 8.640 | cell 0 `SUPPORT` | 47 of 95 = 0.495 | 50 of 96 = 0.521 | +0.0261 | 55 of 95 = 0.579 | 53 of 96 = 0.552 | -0.0269 |
| fold_sign = -1 | 8.640 | cell 2 `SUPPORT` | 29 of 96 = 0.302 | 39 of 95 = 0.411 | +0.1084 | 39 of 96 = 0.406 | 47 of 95 = 0.495 | +0.0885 |
| fold_sign = -1 | 8.640 | cell 3 veto | 33 of 94 = 0.351 | 53 of 94 = 0.564 | +0.2128 | 40 of 94 = 0.426 | 60 of 94 = 0.638 | +0.2128 |
| fold_sign = -1 | 9.362 | cells 0+2 `SUPPORT` | 73 of 192 = 0.380 | 67 of 190 = 0.353 | -0.0276 | 87 of 192 = 0.453 | 76 of 190 = 0.400 | -0.0531 |
| fold_sign = -1 | 9.362 | cell 0 `SUPPORT` | 45 of 96 = 0.469 | 43 of 95 = 0.453 | -0.0161 | 50 of 96 = 0.521 | 47 of 95 = 0.495 | -0.0261 |
| fold_sign = -1 | 9.362 | cell 2 `SUPPORT` | 28 of 96 = 0.292 | 24 of 95 = 0.253 | -0.0390 | 37 of 96 = 0.385 | 29 of 95 = 0.305 | -0.0802 |
| fold_sign = -1 | 9.362 | cell 3 veto | 30 of 94 = 0.319 | 29 of 94 = 0.309 | -0.0106 | 33 of 94 = 0.351 | 32 of 94 = 0.340 | -0.0106 |
| fold_sign = 1 | 8.640 | cells 0+2 `SUPPORT` | 74 of 190 = 0.389 | 92 of 185 = 0.497 | +0.1078 | 89 of 190 = 0.468 | 113 of 185 = 0.611 | +0.1424 |
| fold_sign = 1 | 8.640 | cell 0 `SUPPORT` | 45 of 95 = 0.474 | 53 of 93 = 0.570 | +0.0962 | 50 of 95 = 0.526 | 62 of 93 = 0.667 | +0.1404 |
| fold_sign = 1 | 8.640 | cell 2 `SUPPORT` | 29 of 95 = 0.305 | 39 of 92 = 0.424 | +0.1186 | 39 of 95 = 0.411 | 51 of 92 = 0.554 | +0.1438 |
| fold_sign = 1 | 8.640 | cell 3 veto | 42 of 95 = 0.442 | 50 of 95 = 0.526 | +0.0842 | 51 of 95 = 0.537 | 58 of 95 = 0.611 | +0.0737 |
| fold_sign = 1 | 9.362 | cells 0+2 `SUPPORT` | 49 of 191 = 0.257 | 54 of 189 = 0.286 | +0.0292 | 66 of 191 = 0.346 | 70 of 189 = 0.370 | +0.0248 |
| fold_sign = 1 | 9.362 | cell 0 `SUPPORT` | 32 of 96 = 0.333 | 35 of 96 = 0.365 | +0.0312 | 38 of 96 = 0.396 | 42 of 96 = 0.438 | +0.0417 |
| fold_sign = 1 | 9.362 | cell 2 `SUPPORT` | 17 of 95 = 0.179 | 19 of 93 = 0.204 | +0.0254 | 28 of 95 = 0.295 | 28 of 93 = 0.301 | +0.0063 |
| fold_sign = 1 | 9.362 | cell 3 veto | 36 of 95 = 0.379 | 40 of 95 = 0.421 | +0.0421 | 41 of 95 = 0.432 | 46 of 95 = 0.484 | +0.0526 |
| local_rotation_sign = -1 | 8.640 | cells 0+2 `SUPPORT` | 73 of 192 = 0.380 | 89 of 188 = 0.473 | +0.0932 | 91 of 192 = 0.474 | 104 of 188 = 0.553 | +0.0792 |
| local_rotation_sign = -1 | 8.640 | cell 0 `SUPPORT` | 47 of 96 = 0.490 | 50 of 94 = 0.532 | +0.0423 | 54 of 96 = 0.563 | 54 of 94 = 0.574 | +0.0120 |
| local_rotation_sign = -1 | 8.640 | cell 2 `SUPPORT` | 26 of 96 = 0.271 | 39 of 94 = 0.415 | +0.1441 | 37 of 96 = 0.385 | 50 of 94 = 0.532 | +0.1465 |
| local_rotation_sign = -1 | 8.640 | cell 3 veto | 38 of 93 = 0.409 | 51 of 93 = 0.548 | +0.1398 | 47 of 93 = 0.505 | 59 of 93 = 0.634 | +0.1290 |
| local_rotation_sign = -1 | 9.362 | cells 0+2 `SUPPORT` | 54 of 191 = 0.283 | 57 of 190 = 0.300 | +0.0173 | 72 of 191 = 0.377 | 72 of 190 = 0.379 | +0.0020 |
| local_rotation_sign = -1 | 9.362 | cell 0 `SUPPORT` | 33 of 96 = 0.344 | 35 of 95 = 0.368 | +0.0247 | 38 of 96 = 0.396 | 40 of 95 = 0.421 | +0.0252 |
| local_rotation_sign = -1 | 9.362 | cell 2 `SUPPORT` | 21 of 95 = 0.221 | 22 of 95 = 0.232 | +0.0105 | 34 of 95 = 0.358 | 32 of 95 = 0.337 | -0.0211 |
| local_rotation_sign = -1 | 9.362 | cell 3 veto | 31 of 93 = 0.333 | 33 of 93 = 0.355 | +0.0215 | 36 of 93 = 0.387 | 36 of 93 = 0.387 | +0.0000 |
| local_rotation_sign = 1 | 8.640 | cells 0+2 `SUPPORT` | 77 of 189 = 0.407 | 92 of 188 = 0.489 | +0.0820 | 92 of 189 = 0.487 | 109 of 188 = 0.580 | +0.0930 |
| local_rotation_sign = 1 | 8.640 | cell 0 `SUPPORT` | 45 of 94 = 0.479 | 53 of 95 = 0.558 | +0.0792 | 51 of 94 = 0.543 | 61 of 95 = 0.642 | +0.0996 |
| local_rotation_sign = 1 | 8.640 | cell 2 `SUPPORT` | 32 of 95 = 0.337 | 39 of 93 = 0.419 | +0.0825 | 41 of 95 = 0.432 | 48 of 93 = 0.516 | +0.0845 |
| local_rotation_sign = 1 | 8.640 | cell 3 veto | 37 of 96 = 0.385 | 52 of 96 = 0.542 | +0.1562 | 44 of 96 = 0.458 | 59 of 96 = 0.615 | +0.1562 |
| local_rotation_sign = 1 | 9.362 | cells 0+2 `SUPPORT` | 68 of 192 = 0.354 | 64 of 189 = 0.339 | -0.0155 | 81 of 192 = 0.422 | 74 of 189 = 0.392 | -0.0303 |
| local_rotation_sign = 1 | 9.362 | cell 0 `SUPPORT` | 44 of 96 = 0.458 | 43 of 96 = 0.448 | -0.0104 | 50 of 96 = 0.521 | 49 of 96 = 0.510 | -0.0104 |
| local_rotation_sign = 1 | 9.362 | cell 2 `SUPPORT` | 24 of 96 = 0.250 | 21 of 93 = 0.226 | -0.0242 | 31 of 96 = 0.323 | 25 of 93 = 0.269 | -0.0541 |
| local_rotation_sign = 1 | 9.362 | cell 3 veto | 35 of 96 = 0.365 | 36 of 96 = 0.375 | +0.0104 | 38 of 96 = 0.396 | 42 of 96 = 0.438 | +0.0417 |
| local_shear_sign = -1 | 8.640 | cells 0+2 `SUPPORT` | 71 of 189 = 0.376 | 86 of 187 = 0.460 | +0.0842 | 86 of 189 = 0.455 | 104 of 187 = 0.556 | +0.1011 |
| local_shear_sign = -1 | 8.640 | cell 0 `SUPPORT` | 44 of 94 = 0.468 | 46 of 94 = 0.489 | +0.0213 | 47 of 94 = 0.500 | 53 of 94 = 0.564 | +0.0638 |
| local_shear_sign = -1 | 8.640 | cell 2 `SUPPORT` | 27 of 95 = 0.284 | 40 of 93 = 0.430 | +0.1459 | 39 of 95 = 0.411 | 51 of 93 = 0.548 | +0.1379 |
| local_shear_sign = -1 | 8.640 | cell 3 veto | 32 of 94 = 0.340 | 52 of 94 = 0.553 | +0.2128 | 42 of 94 = 0.447 | 56 of 94 = 0.596 | +0.1489 |
| local_shear_sign = -1 | 9.362 | cells 0+2 `SUPPORT` | 54 of 191 = 0.283 | 47 of 187 = 0.251 | -0.0314 | 73 of 191 = 0.382 | 65 of 187 = 0.348 | -0.0346 |
| local_shear_sign = -1 | 9.362 | cell 0 `SUPPORT` | 32 of 96 = 0.333 | 29 of 95 = 0.305 | -0.0281 | 39 of 96 = 0.406 | 38 of 95 = 0.400 | -0.0062 |
| local_shear_sign = -1 | 9.362 | cell 2 `SUPPORT` | 22 of 95 = 0.232 | 18 of 92 = 0.196 | -0.0359 | 34 of 95 = 0.358 | 27 of 92 = 0.293 | -0.0644 |
| local_shear_sign = -1 | 9.362 | cell 3 veto | 27 of 94 = 0.287 | 30 of 94 = 0.319 | +0.0319 | 30 of 94 = 0.319 | 32 of 94 = 0.340 | +0.0213 |
| local_shear_sign = 1 | 8.640 | cells 0+2 `SUPPORT` | 79 of 192 = 0.411 | 95 of 189 = 0.503 | +0.0912 | 97 of 192 = 0.505 | 109 of 189 = 0.577 | +0.0715 |
| local_shear_sign = 1 | 8.640 | cell 0 `SUPPORT` | 48 of 96 = 0.500 | 57 of 95 = 0.600 | +0.1000 | 58 of 96 = 0.604 | 62 of 95 = 0.653 | +0.0485 |
| local_shear_sign = 1 | 8.640 | cell 2 `SUPPORT` | 31 of 96 = 0.323 | 38 of 94 = 0.404 | +0.0813 | 39 of 96 = 0.406 | 47 of 94 = 0.500 | +0.0938 |
| local_shear_sign = 1 | 8.640 | cell 3 veto | 43 of 95 = 0.453 | 51 of 95 = 0.537 | +0.0842 | 49 of 95 = 0.516 | 62 of 95 = 0.653 | +0.1368 |
| local_shear_sign = 1 | 9.362 | cells 0+2 `SUPPORT` | 68 of 192 = 0.354 | 74 of 192 = 0.385 | +0.0312 | 80 of 192 = 0.417 | 81 of 192 = 0.422 | +0.0052 |
| local_shear_sign = 1 | 9.362 | cell 0 `SUPPORT` | 45 of 96 = 0.469 | 49 of 96 = 0.510 | +0.0417 | 49 of 96 = 0.510 | 51 of 96 = 0.531 | +0.0208 |
| local_shear_sign = 1 | 9.362 | cell 2 `SUPPORT` | 23 of 96 = 0.240 | 25 of 96 = 0.260 | +0.0208 | 31 of 96 = 0.323 | 30 of 96 = 0.313 | -0.0104 |
| local_shear_sign = 1 | 9.362 | cell 3 veto | 39 of 95 = 0.411 | 39 of 95 = 0.411 | +0.0000 | 44 of 95 = 0.463 | 46 of 95 = 0.484 | +0.0211 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 8.640 | cells 0+2 `SUPPORT` | 49 of 191 = 0.257 | 65 of 190 = 0.342 | +0.0856 | 62 of 191 = 0.325 | 80 of 190 = 0.421 | +0.0964 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 8.640 | cell 0 `SUPPORT` | 36 of 96 = 0.375 | 43 of 96 = 0.448 | +0.0729 | 41 of 96 = 0.427 | 49 of 96 = 0.510 | +0.0833 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 8.640 | cell 2 `SUPPORT` | 13 of 95 = 0.137 | 22 of 94 = 0.234 | +0.0972 | 21 of 95 = 0.221 | 31 of 94 = 0.330 | +0.1087 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 8.640 | cell 3 veto | 24 of 94 = 0.255 | 41 of 94 = 0.436 | +0.1809 | 31 of 94 = 0.330 | 51 of 94 = 0.543 | +0.2128 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 9.362 | cells 0+2 `SUPPORT` | 34 of 192 = 0.177 | 39 of 190 = 0.205 | +0.0282 | 46 of 192 = 0.240 | 50 of 190 = 0.263 | +0.0236 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 9.362 | cell 0 `SUPPORT` | 28 of 96 = 0.292 | 28 of 96 = 0.292 | +0.0000 | 32 of 96 = 0.333 | 32 of 96 = 0.333 | +0.0000 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 9.362 | cell 2 `SUPPORT` | 6 of 96 = 0.063 | 11 of 94 = 0.117 | +0.0545 | 14 of 96 = 0.146 | 18 of 94 = 0.191 | +0.0457 |
| noise_model = correlated_gaussian_sigma_0p6_vx | 9.362 | cell 3 veto | 19 of 94 = 0.202 | 25 of 94 = 0.266 | +0.0638 | 22 of 94 = 0.234 | 32 of 94 = 0.340 | +0.1064 |
| noise_model = white | 8.640 | cells 0+2 `SUPPORT` | 101 of 190 = 0.532 | 116 of 186 = 0.624 | +0.0921 | 121 of 190 = 0.637 | 133 of 186 = 0.715 | +0.0782 |
| noise_model = white | 8.640 | cell 0 `SUPPORT` | 56 of 94 = 0.596 | 60 of 93 = 0.645 | +0.0494 | 64 of 94 = 0.681 | 66 of 93 = 0.710 | +0.0288 |
| noise_model = white | 8.640 | cell 2 `SUPPORT` | 45 of 96 = 0.469 | 56 of 93 = 0.602 | +0.1334 | 57 of 96 = 0.594 | 67 of 93 = 0.720 | +0.1267 |
| noise_model = white | 8.640 | cell 3 veto | 51 of 95 = 0.537 | 62 of 95 = 0.653 | +0.1158 | 60 of 95 = 0.632 | 67 of 95 = 0.705 | +0.0737 |
| noise_model = white | 9.362 | cells 0+2 `SUPPORT` | 88 of 191 = 0.461 | 82 of 189 = 0.434 | -0.0269 | 107 of 191 = 0.560 | 96 of 189 = 0.508 | -0.0523 |
| noise_model = white | 9.362 | cell 0 `SUPPORT` | 49 of 96 = 0.510 | 50 of 95 = 0.526 | +0.0159 | 56 of 96 = 0.583 | 57 of 95 = 0.600 | +0.0167 |
| noise_model = white | 9.362 | cell 2 `SUPPORT` | 39 of 95 = 0.411 | 32 of 94 = 0.340 | -0.0701 | 51 of 95 = 0.537 | 39 of 94 = 0.415 | -0.1219 |
| noise_model = white | 9.362 | cell 3 veto | 47 of 95 = 0.495 | 44 of 95 = 0.463 | -0.0316 | 52 of 95 = 0.547 | 46 of 95 = 0.484 | -0.0632 |
| faint_corner = contrast_0p90_noise_0p55 | 8.640 | cells 0+2 `SUPPORT` | 63 of 190 = 0.332 | 74 of 185 = 0.400 | +0.0684 | 80 of 190 = 0.421 | 92 of 185 = 0.497 | +0.0762 |
| faint_corner = contrast_0p90_noise_0p55 | 8.640 | cell 0 `SUPPORT` | 37 of 95 = 0.389 | 43 of 94 = 0.457 | +0.0680 | 43 of 95 = 0.453 | 50 of 94 = 0.532 | +0.0793 |
| faint_corner = contrast_0p90_noise_0p55 | 8.640 | cell 2 `SUPPORT` | 26 of 95 = 0.274 | 31 of 91 = 0.341 | +0.0670 | 37 of 95 = 0.389 | 42 of 91 = 0.462 | +0.0721 |
| faint_corner = contrast_0p90_noise_0p55 | 8.640 | cell 3 veto | 31 of 94 = 0.330 | 40 of 94 = 0.426 | +0.0957 | 36 of 94 = 0.383 | 47 of 94 = 0.500 | +0.1170 |
| faint_corner = contrast_0p90_noise_0p55 | 9.362 | cells 0+2 `SUPPORT` | 52 of 191 = 0.272 | 55 of 188 = 0.293 | +0.0203 | 67 of 191 = 0.351 | 66 of 188 = 0.351 | +0.0003 |
| faint_corner = contrast_0p90_noise_0p55 | 9.362 | cell 0 `SUPPORT` | 32 of 96 = 0.333 | 33 of 95 = 0.347 | +0.0140 | 36 of 96 = 0.375 | 36 of 95 = 0.379 | +0.0039 |
| faint_corner = contrast_0p90_noise_0p55 | 9.362 | cell 2 `SUPPORT` | 20 of 95 = 0.211 | 22 of 93 = 0.237 | +0.0260 | 31 of 95 = 0.326 | 30 of 93 = 0.323 | -0.0037 |
| faint_corner = contrast_0p90_noise_0p55 | 9.362 | cell 3 veto | 28 of 94 = 0.298 | 32 of 94 = 0.340 | +0.0426 | 30 of 94 = 0.319 | 36 of 94 = 0.383 | +0.0638 |
| faint_corner = contrast_1p00_noise_0p40 | 8.640 | cells 0+2 `SUPPORT` | 87 of 191 = 0.455 | 107 of 191 = 0.560 | +0.1047 | 103 of 191 = 0.539 | 121 of 191 = 0.634 | +0.0942 |
| faint_corner = contrast_1p00_noise_0p40 | 8.640 | cell 0 `SUPPORT` | 55 of 95 = 0.579 | 60 of 95 = 0.632 | +0.0526 | 62 of 95 = 0.653 | 65 of 95 = 0.684 | +0.0316 |
| faint_corner = contrast_1p00_noise_0p40 | 8.640 | cell 2 `SUPPORT` | 32 of 96 = 0.333 | 47 of 96 = 0.490 | +0.1562 | 41 of 96 = 0.427 | 56 of 96 = 0.583 | +0.1562 |
| faint_corner = contrast_1p00_noise_0p40 | 8.640 | cell 3 veto | 44 of 95 = 0.463 | 63 of 95 = 0.663 | +0.2000 | 55 of 95 = 0.579 | 71 of 95 = 0.747 | +0.1684 |
| faint_corner = contrast_1p00_noise_0p40 | 9.362 | cells 0+2 `SUPPORT` | 70 of 192 = 0.365 | 66 of 191 = 0.346 | -0.0190 | 86 of 192 = 0.448 | 80 of 191 = 0.419 | -0.0291 |
| faint_corner = contrast_1p00_noise_0p40 | 9.362 | cell 0 `SUPPORT` | 45 of 96 = 0.469 | 45 of 96 = 0.469 | +0.0000 | 52 of 96 = 0.542 | 53 of 96 = 0.552 | +0.0104 |
| faint_corner = contrast_1p00_noise_0p40 | 9.362 | cell 2 `SUPPORT` | 25 of 96 = 0.260 | 21 of 95 = 0.221 | -0.0394 | 34 of 96 = 0.354 | 27 of 95 = 0.284 | -0.0700 |
| faint_corner = contrast_1p00_noise_0p40 | 9.362 | cell 3 veto | 38 of 95 = 0.400 | 37 of 95 = 0.389 | -0.0105 | 44 of 95 = 0.463 | 42 of 95 = 0.442 | -0.0211 |

## 17. After the reading: the slot of the false decisions taken apart (post hoc)

**Post hoc.** Three short scripts, each written after the one before it had been read, each with its expectations written into the file before its first run. They replay seen slots of Stage 3b (parent 43, band-pass family, cell 14) and draw no new entropy: the textures and the noise volume are drawn again from the stage's own seed sequences and checked against the stage's volume digests. The variants leave out or rearrange parts of those seen arrays. They are no worlds of Schedule B, no results, and no bar; they change no reading. Scene labels: `s2_sh50` is a slope of 2 um a voxel with a common share of 0.50.

### 17.1 First pass: which part of the scene bends the lag (`n15_stage3b_s1_slot_dissection.py`, 182.9 s)

| Claim of the script | Outcome | Evidence |
|---|---|---|
| 9.362 um: the slot built again by the committed builder has, observation for observation, the volume digest, the observation digest, the subcase, the direction and the entropy tuple of the stage's rows | holds | observations: 48; that_differ: [] |
| 9.362 um: the three textures and the noise volume drawn again here, put together by a copy of the builder's depth-volume expression, give for each of the eight scenes the volume digest the stage recorded; the shift direction and the surrogate seed are the stage's | holds | scenes_that_differ: []; shift_direction_equal: True; surrogate_seed_equal: True |
| 9.362 um: on the scenes as built, the committed pair line called here and the pair-by-pair copy in this file both give the values in the stage's rows (intercept, slope, residual, pairs used), in both directions of all eight scenes | holds | values_that_differ: []; how_many: 0 |
| 9.362 um: the arm run here on seven observations of the slot as built (the three false decisions, the two further false decisions of x11g at slope 3, and two others) gives the stage's rows in every column the arm returns | holds | observations: [29, 40, 41, 46, 47, 5, 28]; cells_that_differ: []; how_many: 0 |
| 9.362 um: the scene as built, put together in this file and given this file's own copy of the builder's proposals and masks, gives the stage's rows for the eight displaced proposals of share 0.50 in the direction B_to_A (every verdict, the lag columns and both ratios): the path the variants take is the stage's path | holds | cells_that_differ: []; how_many: 0 |
| 8.64 um: the slot built again by the committed builder has, observation for observation, the volume digest, the observation digest, the subcase, the direction and the entropy tuple of the stage's rows | holds | observations: 48; that_differ: [] |
| 8.64 um: the three textures and the noise volume drawn again here, put together by a copy of the builder's depth-volume expression, give for each of the eight scenes the volume digest the stage recorded; the shift direction and the surrogate seed are the stage's | holds | scenes_that_differ: []; shift_direction_equal: True; surrogate_seed_equal: True |
| 8.64 um: on the scenes as built, the committed pair line called here and the pair-by-pair copy in this file both give the values in the stage's rows (intercept, slope, residual, pairs used), in both directions of all eight scenes | holds | values_that_differ: []; how_many: 0 |

| Expectation, written into the file before its first run | Probability | Outcome | What was found |
|---|---|---|---|
| (a) common_only, 9.362 um, share 0.50: the slope of the line along the built shift is between 0.85 and 1.15 of the built slope in at least 7 of the 8 scene-directions | 0.80 | false | inside: 1; of: 8; relative_slopes: [0.9128, 0.7286, 0.8164, 0.7016, 0.8151, 0.7228, 0.8013, 0.7138] |
| (b) common_only, 9.362 um, share 0.50, direction B_to_A: x13c signs none of the eight displaced proposals (two for each of the four slopes) | 0.70 | true | proposals_x13c_signs: [] |
| (c) 9.362 um, share 0.50, slope 2, direction B_to_A: with one sheet texture left out (common_and_lower or common_and_upper) the relative slope of the line is still under 0.75 in at least one of the two | 0.55 | true | common_and_lower: 0.7489; common_and_upper: 0.4019 |
| (d) sheets_only, 9.362 um, at the amplitude of share 0.50: in both directions at least three of the four station pairs give an interior lag with a correlation of 0.25 or more at the peak | 0.50 | false | A_to_B: 0; B_to_A: 2 |
| (e) common_only, 8.640 um, share 0.50: the slope of the line along the built shift is between 0.85 and 1.15 of the built slope in at least 7 of the 8 scene-directions | 0.60 | false | inside: 3; of: 8; relative_slopes: [1.527, 1.4828, 1.3489, 1.3432, 1.1327, 1.1748, 1.0434, 1.1005] |

Variants: `as_built`: lower, upper, common (with the scene's noise); `common_only`: common (with the scene's noise); `common_and_lower`: lower, common (with the scene's noise); `common_and_upper`: upper, common (with the scene's noise); `sheets_only`: lower, upper (with the scene's noise).

**Slot at 9.362 um** (entropy tuple [1069700, 10697005, 43, 1141]; volume side 163; texture period 56.0 um; noise standard deviation 0.4; contrast 1.0; built shift at 257.372 degrees; fibre angles lower: 39.956; upper: 145.373; common: 4.361)

| Textures, over the target disk | Pixels | At zero lag | Highest (at lag u, v in um) | Lowest (at lag u, v in um) | Root mean square over the window |
|---|---|---|---|---|---|
| lower against upper | 325 | 0.0071 | 0.1914 ([28.086, 46.81]) | -0.2475 ([74.896, 9.362]) | 0.0852 |
| common against lower | 325 | 0.1342 | 0.2759 ([9.362, -56.172]) | -0.1819 ([-37.448, -9.362]) | 0.0857 |
| common against upper | 325 | -0.065 | 0.2725 ([28.086, 0.0]) | -0.2473 ([9.362, 28.086]) | 0.1066 |
| common against itself | 325 | 1.0 | 1.0 ([0.0, 0.0]) | -0.2504 ([74.896, 37.448]) | 0.1518 |

| Scene | Variant | `A_to_B`: pairs | slope over built slope | intercept along the shift (um) | largest residual (um) | `B_to_A`: pairs | slope over built slope | intercept along the shift (um) | largest residual (um) |
|---|---|---|---|---|---|---|---|---|---|
| s0.5_sh80 | `as_built` | 4 | 0.6646 | 3.671 | 0.3005 | 4 | 0.6914 | 3.5089 | 0.3975 |
| s0.5_sh80 | `common_only` | 4 | 0.8886 | 1.8568 | 0.3907 | 4 | 0.7694 | 2.1745 | 0.5289 |
| s0.5_sh80 | `common_and_lower` | 4 | 0.9728 | 1.6818 | 0.3544 | 4 | 0.816 | 2.1567 | 0.4153 |
| s0.5_sh80 | `common_and_upper` | 4 | 0.6166 | 3.5027 | 0.3349 | 4 | 0.6742 | 3.3306 | 0.5253 |
| s0.5_sh80 | `sheets_only` | 1 | none | none | none | 3 | -0.3826 | -40.7383 | 18.9538 |
| s1_sh80 | `as_built` | 4 | 0.7099 | 4.3618 | 0.3191 | 4 | 0.7149 | 4.3224 | 0.4489 |
| s1_sh80 | `common_only` | 4 | 0.8612 | 2.5454 | 0.446 | 4 | 0.779 | 3.0094 | 0.5911 |
| s1_sh80 | `common_and_lower` | 4 | 0.8725 | 2.5263 | 0.4196 | 4 | 0.807 | 2.7779 | 0.4409 |
| s1_sh80 | `common_and_upper` | 4 | 0.734 | 3.9984 | 0.3631 | 4 | 0.6896 | 4.4654 | 0.5989 |
| s2_sh80 | `as_built` | 4 | 0.745 | 5.4149 | 0.4939 | 4 | 0.7099 | 6.3821 | 0.8511 |
| s2_sh80 | `common_only` | 4 | 0.8634 | 3.4507 | 0.4441 | 4 | 0.8023 | 4.4295 | 0.7436 |
| s2_sh80 | `common_and_lower` | 4 | 0.8391 | 3.7064 | 0.4537 | 4 | 0.8002 | 4.2129 | 0.7505 |
| s2_sh80 | `common_and_upper` | 4 | 0.7907 | 4.9259 | 0.5046 | 4 | 0.7198 | 6.5712 | 0.8584 |
| s3_sh80 | `as_built` | 4 | 0.767 | 6.2653 | 0.4762 | 4 | 0.712 | 8.4547 | 0.8147 |
| s3_sh80 | `common_only` | 4 | 0.8514 | 4.4874 | 0.4125 | 4 | 0.7903 | 6.066 | 0.5561 |
| s3_sh80 | `common_and_lower` | 4 | 0.8156 | 4.9992 | 0.4952 | 4 | 0.7804 | 5.9647 | 0.7311 |
| s3_sh80 | `common_and_upper` | 4 | 0.8186 | 5.6401 | 0.4294 | 4 | 0.7341 | 8.5019 | 0.6409 |
| s0.5_sh50 | `as_built` | 4 | 0.3542 | 6.5527 | 0.2242 | 4 | 0.4186 | 6.0564 | 0.357 |
| s0.5_sh50 | `common_only` | 4 | 0.9128 | 2.2544 | 0.5226 | 4 | 0.7286 | 2.6934 | 0.7536 |
| s0.5_sh50 | `common_and_lower` | 4 | 1.1394 | 1.7154 | 0.4354 | 4 | 0.88 | 2.3606 | 0.4399 |
| s0.5_sh50 | `common_and_upper` | 4 | 0.3358 | 5.4524 | 0.4004 | 4 | 0.3264 | 5.8201 | 0.7317 |
| s0.5_sh50 | `sheets_only` | 1 | none | none | none | 3 | 3.4078 | -51.4822 | 0.6914 |
| s1_sh50 | `as_built` | 4 | 0.4678 | 7.4245 | 0.2848 | 4 | 0.5078 | 7.0934 | 0.5062 |
| s1_sh50 | `common_only` | 4 | 0.8164 | 3.29 | 0.5898 | 4 | 0.7016 | 3.9411 | 0.8434 |
| s1_sh50 | `common_and_lower` | 4 | 0.8499 | 3.2029 | 0.5122 | 4 | 0.8183 | 2.9856 | 0.4874 |
| s1_sh50 | `common_and_upper` | 4 | 0.5647 | 6.0686 | 0.449 | 4 | 0.3876 | 7.8645 | 0.8833 |
| s2_sh50 | `as_built` | 4 | 0.5454 | 8.939 | 0.6667 | 4 | 0.4514 | 11.2275 | 1.344 |
| s2_sh50 | `common_only` | 4 | 0.8151 | 4.5311 | 0.6367 | 4 | 0.7228 | 6.034 | 1.0606 |
| s2_sh50 | `common_and_lower` | 4 | 0.771 | 5.0829 | 0.645 | 4 | 0.7489 | 5.1491 | 1.0586 |
| s2_sh50 | `common_and_upper` | 4 | 0.6599 | 7.6671 | 0.7535 | 4 | 0.4019 | 12.8627 | 1.2863 |
| s3_sh50 | `as_built` | 4 | 0.6044 | 9.7794 | 0.685 | 4 | 0.4747 | 14.6159 | 1.3416 |
| s3_sh50 | `common_only` | 4 | 0.8013 | 5.8768 | 0.522 | 4 | 0.7138 | 8.1758 | 0.6788 |
| s3_sh50 | `common_and_lower` | 4 | 0.7257 | 7.12 | 0.6899 | 4 | 0.7023 | 7.8843 | 1.1894 |
| s3_sh50 | `common_and_upper` | 4 | 0.7312 | 8.3235 | 0.6625 | 4 | 0.5276 | 14.8682 | 0.9352 |

| Scene (share 0.50) | Variant | Direction | Separations (vx) | Lag along the shift (um) | Lag across the shift (um) | Correlation at the peak | Pairs on the search boundary |
|---|---|---|---|---|---|---|---|
| s0.5_sh50 | `as_built` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [7.2923, 7.7806, 7.7229, 8.1971] | [-0.4343, -0.0766, -0.0192, -0.276] | [0.4806, 0.5398, 0.5976, 0.5803] | 0 |
| s0.5_sh50 | `as_built` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [6.8443, 7.6336, 7.4442, 7.9537] | [0.3454, 0.6846, 0.714, 0.4317] | [0.4591, 0.5231, 0.5845, 0.5699] | 0 |
| s0.5_sh50 | `common_only` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [3.9813, 5.4262, 5.79, 6.1419] | [-0.3554, 0.395, 0.6433, -0.0177] | [0.7752, 0.8057, 0.8293, 0.7748] | 0 |
| s0.5_sh50 | `common_only` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [3.8579, 5.5447, 5.5207, 5.6875] | [-0.1053, 0.632, 0.6918, -0.0798] | [0.765, 0.8006, 0.8232, 0.7674] | 0 |
| s0.5_sh50 | `common_and_lower` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [3.9895, 5.5194, 6.0865, 6.6491] | [-1.0668, -0.2942, 0.118, -0.0501] | [0.575, 0.6347, 0.6798, 0.6203] | 0 |
| s0.5_sh50 | `common_and_lower` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [4.0736, 5.3874, 5.6874, 6.1734] | [-0.1989, 0.393, 0.5647, 0.3255] | [0.5686, 0.6312, 0.6783, 0.6202] | 0 |
| s0.5_sh50 | `common_and_upper` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [6.0903, 6.6989, 6.5867, 6.9672] | [-1.1896, -0.607, -0.5695, -1.3467] | [0.6004, 0.6334, 0.6807, 0.6873] | 0 |
| s0.5_sh50 | `common_and_upper` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [6.1745, 7.4484, 6.8848, 7.1781] | [-1.133, -0.515, -0.534, -1.3787] | [0.5823, 0.6266, 0.6757, 0.6816] | 0 |
| s0.5_sh50 | `sheets_only` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [-48.5925, -52.1366, -55.6812, -14.5148] | [-49.0722, -48.7676, -48.7551, 42.2574] | [0.2599, 0.2618, 0.2993, 0.2408] | 3 |
| s0.5_sh50 | `sheets_only` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [-44.2743, -40.5688, -48.3076, -36.3766] | [21.7897, 24.3376, -51.1678, 29.2079] | [0.3266, 0.3027, 0.2759, 0.2233] | 1 |
| s1_sh50 | `as_built` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [9.3648, 10.4698, 10.9498, 11.5437] | [-0.1479, 0.25, 0.3796, 0.0266] | [0.494, 0.553, 0.6079, 0.5985] | 0 |
| s1_sh50 | `as_built` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [9.0379, 10.6262, 10.9519, 11.4683] | [0.4069, 0.7232, 0.8035, 0.4128] | [0.4676, 0.5316, 0.5883, 0.58] | 0 |
| s1_sh50 | `common_only` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [6.5643, 8.6891, 9.6113, 10.3391] | [-0.2482, 0.518, 0.7416, 0.0152] | [0.7767, 0.8103, 0.8326, 0.7906] | 0 |
| s1_sh50 | `common_only` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [6.5563, 8.9041, 9.322, 9.925] | [0.0465, 0.7967, 0.827, -0.0533] | [0.7652, 0.8047, 0.8185, 0.7725] | 0 |
| s1_sh50 | `common_and_lower` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [6.6581, 8.7695, 9.752, 10.5802] | [-0.7253, 0.0283, 0.4149, 0.1643] | [0.5796, 0.6425, 0.6881, 0.6416] | 0 |
| s1_sh50 | `common_and_lower` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [6.3378, 8.3406, 9.2241, 10.1351] | [-0.0077, 0.6209, 0.8787, 0.6318] | [0.5712, 0.6334, 0.6773, 0.6316] | 0 |
| s1_sh50 | `common_and_upper` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [8.3743, 9.7834, 10.3582, 11.0063] | [-1.0565, -0.3929, -0.2824, -1.0429] | [0.6076, 0.6384, 0.6791, 0.6928] | 0 |
| s1_sh50 | `common_and_upper` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [9.0836, 10.9929, 10.7403, 11.1057] | [-0.9925, -0.363, -0.4296, -1.3908] | [0.5899, 0.6366, 0.6745, 0.6843] | 0 |
| s2_sh50 | `as_built` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [13.2663, 16.0768, 17.6792, 18.1865] | [0.2187, 0.7481, 0.9962, 0.4057] | [0.5168, 0.5764, 0.621, 0.596] | 0 |
| s2_sh50 | `as_built` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [14.1518, 17.9862, 18.7302, 18.418] | [0.3732, 0.4983, 0.6046, 0.0216] | [0.483, 0.5554, 0.5994, 0.5728] | 0 |
| s2_sh50 | `common_only` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [11.3687, 14.8724, 17.1322, 18.7664] | [-0.1372, 0.6273, 0.8887, 0.1358] | [0.7822, 0.8217, 0.8379, 0.7957] | 0 |
| s2_sh50 | `common_only` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [11.7665, 15.6961, 17.214, 18.4879] | [0.2718, 0.9669, 0.969, -0.0864] | [0.7694, 0.8188, 0.8154, 0.7689] | 0 |
| s2_sh50 | `common_and_lower` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [11.4675, 14.9068, 17.1628, 18.4248] | [-0.2704, 0.4741, 1.0172, 0.6429] | [0.5934, 0.6609, 0.7024, 0.6581] | 0 |
| s2_sh50 | `common_and_lower` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [10.9836, 15.1649, 17.0382, 17.8476] | [0.3652, 1.1271, 1.4583, 1.0495] | [0.5743, 0.6439, 0.6851, 0.6404] | 0 |
| s2_sh50 | `common_and_upper` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [12.9806, 16.2383, 18.1343, 18.9472] | [-0.8006, 0.0448, 0.2937, -0.5421] | [0.6218, 0.6571, 0.6874, 0.6775] | 0 |
| s2_sh50 | `common_and_upper` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [15.5022, 18.9053, 19.3877, 19.3609] | [-0.6248, -0.0292, -0.1594, -1.4866] | [0.6116, 0.6687, 0.6809, 0.6649] | 0 |
| s3_sh50 | `as_built` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [17.3159, 21.3257, 23.9085, 25.5203] | [0.4397, 0.8534, 1.0958, 0.4995] | [0.534, 0.5969, 0.6272, 0.5562] | 0 |
| s3_sh50 | `as_built` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [19.8982, 24.4989, 25.9988, 26.5189] | [0.12, 0.2929, 0.5261, -0.4267] | [0.5052, 0.5904, 0.6187, 0.5415] | 0 |
| s3_sh50 | `common_only` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [16.3585, 20.7738, 23.9661, 27.3139] | [-0.0586, 0.5815, 0.836, 0.4395] | [0.7897, 0.8381, 0.8441, 0.7851] | 0 |
| s3_sh50 | `common_only` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [17.3036, 21.6511, 24.513, 27.0574] | [0.4364, 0.8482, 0.876, -0.1855] | [0.7809, 0.838, 0.824, 0.7607] | 0 |
| s3_sh50 | `common_and_lower` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [16.3859, 20.8601, 23.6848, 26.3295] | [0.1344, 0.7929, 1.2751, 1.1743] | [0.6088, 0.6876, 0.7198, 0.6507] | 0 |
| s3_sh50 | `common_and_lower` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [16.3771, 21.7034, 24.2964, 26.0475] | [0.766, 1.3655, 1.7612, 1.2957] | [0.5816, 0.6695, 0.707, 0.6327] | 0 |
| s3_sh50 | `common_and_upper` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [17.6652, 22.0748, 25.1863, 27.5963] | [-0.5804, 0.2282, 0.5583, -0.2227] | [0.6377, 0.6837, 0.7065, 0.6512] | 0 |
| s3_sh50 | `common_and_upper` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [21.2441, 25.2289, 27.2469, 28.4848] | [-0.3914, 0.0426, -0.0139, -1.6687] | [0.644, 0.7087, 0.7069, 0.6426] | 0 |

**Slot at 8.640 um** (entropy tuple [1069700, 10697005, 43, 1140]; volume side 177; texture period 56.0 um; noise standard deviation 0.4; contrast 1.0; built shift at 257.372 degrees; fibre angles lower: 131.775; upper: 161.465; common: 36.323)

| Textures, over the target disk | Pixels | At zero lag | Highest (at lag u, v in um) | Lowest (at lag u, v in um) | Root mean square over the window |
|---|---|---|---|---|---|
| lower against upper | 373 | -0.1344 | 0.2671 ([-60.48, -69.12]) | -0.2744 ([60.48, 17.28]) | 0.1135 |
| common against lower | 373 | 0.1333 | 0.3209 ([8.64, -25.92]) | -0.265 ([-51.84, 69.12]) | 0.1113 |
| common against upper | 373 | -0.091 | 0.2202 ([-8.64, 60.48]) | -0.2691 ([-51.84, -34.56]) | 0.0936 |
| common against itself | 373 | 1.0 | 1.0 ([0.0, 0.0]) | -0.2627 ([-34.56, 0.0]) | 0.1476 |

| Scene | Variant | `A_to_B`: pairs | slope over built slope | intercept along the shift (um) | largest residual (um) | `B_to_A`: pairs | slope over built slope | intercept along the shift (um) | largest residual (um) |
|---|---|---|---|---|---|---|---|---|---|
| s0.5_sh80 | `as_built` | 4 | 1.5002 | -2.2644 | 0.1611 | 4 | 1.4382 | -1.5954 | 0.159 |
| s0.5_sh80 | `common_only` | 4 | 1.4094 | -1.0355 | 0.2063 | 4 | 1.375 | -0.7937 | 0.2315 |
| s1_sh80 | `as_built` | 4 | 1.3655 | -2.7101 | 0.1623 | 4 | 1.2985 | -1.9773 | 0.1724 |
| s1_sh80 | `common_only` | 4 | 1.2773 | -1.4247 | 0.205 | 4 | 1.273 | -1.2807 | 0.2802 |
| s2_sh80 | `as_built` | 4 | 1.1527 | -1.9039 | 0.1899 | 4 | 1.1203 | -1.4919 | 0.2308 |
| s2_sh80 | `common_only` | 4 | 1.1098 | -1.0731 | 0.3945 | 4 | 1.1395 | -1.2578 | 0.3991 |
| s3_sh80 | `as_built` | 4 | 1.0473 | -0.6239 | 0.181 | 4 | 1.0601 | -1.0081 | 0.1908 |
| s3_sh80 | `common_only` | 4 | 1.0366 | -0.5239 | 0.3798 | 4 | 1.0789 | -1.0467 | 0.358 |
| s0.5_sh50 | `as_built` | 3 | 1.8022 | -3.8068 | 0.1344 | 4 | 1.7154 | -2.1562 | 0.1602 |
| s0.5_sh50 | `common_only` | 4 | 1.527 | -1.28 | 0.2471 | 4 | 1.4828 | -0.9977 | 0.2883 |
| s1_sh50 | `as_built` | 3 | 1.6263 | -4.9149 | 0.3428 | 4 | 1.3483 | -2.1261 | 0.1812 |
| s1_sh50 | `common_only` | 4 | 1.3489 | -1.7556 | 0.2629 | 4 | 1.3432 | -1.5884 | 0.3503 |
| s2_sh50 | `as_built` | 3 | 1.1944 | -2.6995 | 0.2317 | 4 | 1.0465 | -0.8202 | 0.3446 |
| s2_sh50 | `common_only` | 4 | 1.1327 | -1.3 | 0.4763 | 4 | 1.1748 | -1.5933 | 0.5016 |
| s3_sh50 | `as_built` | 3 | 1.0521 | -0.719 | 0.2693 | 4 | 1.019 | -0.5456 | 0.509 |
| s3_sh50 | `common_only` | 4 | 1.0434 | -0.634 | 0.4969 | 4 | 1.1005 | -1.3541 | 0.4622 |

| Scene (share 0.50) | Variant | Direction | Separations (vx) | Lag along the shift (um) | Lag across the shift (um) | Correlation at the peak | Pairs on the search boundary |
|---|---|---|---|---|---|---|---|
| s0.5_sh50 | `as_built` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [-49.3776, 1.635, 2.8821, 4.3384] | [-9.6711, -0.1708, -0.297, -0.768] | [0.4409, 0.4369, 0.4573, 0.436] | 1 |
| s0.5_sh50 | `as_built` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [1.5781, 3.1439, 4.3437, 5.4665] | [-0.0306, -0.0516, -0.1521, -0.3719] | [0.3964, 0.4508, 0.4737, 0.4557] | 0 |
| s0.5_sh50 | `common_only` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [2.1463, 3.2801, 4.5178, 5.5515] | [-0.1859, 0.408, 0.8176, 0.6817] | [0.8207, 0.8485, 0.8294, 0.7914] | 0 |
| s0.5_sh50 | `common_only` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [2.3071, 3.4424, 4.6753, 5.6033] | [-0.359, 0.25, 0.7853, 0.6752] | [0.8217, 0.8493, 0.8277, 0.7913] | 0 |
| s1_sh50 | `as_built` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [-48.7507, 5.0058, 6.9572, 9.8848] | [-9.6328, -0.3741, -0.5262, -1.0024] | [0.4336, 0.4365, 0.4553, 0.448] | 1 |
| s1_sh50 | `as_built` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [3.9176, 6.0432, 7.8983, 10.0407] | [-0.1035, 0.0469, 0.0738, -0.2646] | [0.4035, 0.4605, 0.4834, 0.4773] | 0 |
| s1_sh50 | `common_only` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [4.3131, 6.3205, 8.3983, 10.3648] | [-0.151, 0.4387, 0.843, 0.6431] | [0.8229, 0.8456, 0.8238, 0.8037] | 0 |
| s1_sh50 | `common_only` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [4.4128, 6.44, 8.6769, 10.3832] | [-0.303, 0.3408, 0.8692, 0.6926] | [0.8239, 0.8452, 0.8217, 0.8004] | 0 |
| s2_sh50 | `as_built` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [-47.7926, 11.7453, 14.9933, 18.9118] | [-9.4956, -0.7406, -0.6521, -0.7469] | [0.4144, 0.4332, 0.4393, 0.4633] | 1 |
| s2_sh50 | `as_built` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [8.625, 11.8064, 14.6615, 18.1385] | [-0.2586, 0.2163, 0.441, 0.0572] | [0.4168, 0.4687, 0.4775, 0.4875] | 0 |
| s2_sh50 | `common_only` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [8.663, 12.4478, 16.0726, 18.7816] | [-0.0789, 0.5217, 0.8896, 0.6057] | [0.8256, 0.8361, 0.8132, 0.8161] | 0 |
| s2_sh50 | `common_only` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [8.7309, 12.68, 16.4229, 19.2311] | [-0.1502, 0.5875, 0.921, 0.5809] | [0.8246, 0.8362, 0.8107, 0.8107] | 0 |
| s3_sh50 | `as_built` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [-47.5059, 18.3419, 22.7082, 27.811] | [-9.3927, -1.1835, -1.0149, -1.1781] | [0.3917, 0.4262, 0.41, 0.4483] | 1 |
| s3_sh50 | `as_built` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [13.4651, 17.6465, 21.9148, 27.3268] | [-0.5347, 0.1182, 0.2928, 0.0757] | [0.4293, 0.4602, 0.444, 0.4603] | 0 |
| s3_sh50 | `common_only` | A_to_B | [4.5, 6.0, 7.5, 9.0] | [13.1277, 18.4347, 23.2392, 27.1772] | [-0.0355, 0.5663, 0.8215, 0.4159] | [0.822, 0.8271, 0.8, 0.8001] | 0 |
| s3_sh50 | `common_only` | B_to_A | [4.5, 6.0, 7.5, 9.0] | [13.2101, 18.6948, 23.8094, 28.0134] | [0.014, 0.7174, 0.7617, 0.3975] | [0.824, 0.8262, 0.8044, 0.8078] | 0 |

**The committed arm on the variants** (9.362 um, share 0.50, direction `B_to_A`, the builder's two displaced proposals for each slope)

| Variant | Subcase | Reference | `x11g` | `x13c` | Reason of `x13c` | Lag ratios (one / two stations dropped) | Lag (um) | Line intercept (vx) | Line slope (um/vx) | Raised |
|---|---|---|---|---|---|---|---|---|---|---|
| `as_built` | s0.5_sh50_off_extrap | SUPPORT | ABSTAIN | ABSTAIN | ABSTAIN_TOTAL_DISPLACEMENT_BELOW_ONE_VOXEL_CONTACT_GUARD | None / None | none | 0.6484 | 0.2101 | none |
| `as_built` | s0.5_sh50_off_18 | SUPPORT | SUPPORT | SUPPORT | SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED | 0.17282 / 0.1149 | 7.8673 | 0.6484 | 0.2101 | none |
| `as_built` | s1_sh50_off_extrap | SUPPORT | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.30137 / 0.2354 | 11.3382 | 0.7599 | 0.5078 | none |
| `as_built` | s1_sh50_off_18 | SUPPORT | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.30137 / 0.2354 | 11.3382 | 0.7599 | 0.5078 | none |
| `as_built` | s2_sh50_off_extrap | SUPPORT | SUPPORT | SUPPORT | SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED | 0.14454 / 0.14984 | 18.8618 | 1.2023 | 0.905 | none |
| `as_built` | s2_sh50_off_18 | SUPPORT | SUPPORT | SUPPORT | SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED | 0.14454 / 0.14984 | 18.8618 | 1.2023 | 0.905 | none |
| `as_built` | s3_sh50_off_extrap | SUPPORT | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.31777 / 0.19833 | 26.6182 | 1.5633 | 1.4272 | none |
| `as_built` | s3_sh50_off_18 | SUPPORT | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.31777 / 0.19833 | 26.6182 | 1.5633 | 1.4272 | none |
| `common_only` | s0.5_sh50_off_extrap | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED | None / None | none | 0.2887 | 0.3644 | none |
| `common_only` | s0.5_sh50_off_18 | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED | None / None | none | 0.2887 | 0.3644 | none |
| `common_only` | s1_sh50_off_extrap | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED | None / None | none | 0.4247 | 0.7018 | none |
| `common_only` | s1_sh50_off_18 | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED | None / None | none | 0.4247 | 0.7018 | none |
| `common_only` | s2_sh50_off_extrap | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED | None / None | none | 0.6535 | 1.4473 | none |
| `common_only` | s2_sh50_off_18 | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED | None / None | none | 0.6535 | 1.4473 | none |
| `common_only` | s3_sh50_off_extrap | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED | None / None | none | 0.8846 | 2.1451 | none |
| `common_only` | s3_sh50_off_18 | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED | None / None | none | 0.8846 | 2.1451 | none |
| `common_and_lower` | s0.5_sh50_off_extrap | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED | None / None | none | 0.2581 | 0.4551 | none |
| `common_and_lower` | s0.5_sh50_off_18 | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED | None / None | none | 0.2581 | 0.4551 | none |
| `common_and_lower` | s1_sh50_off_extrap | SUPPORT | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED | None / None | none | 0.3225 | 0.8311 | none |
| `common_and_lower` | s1_sh50_off_18 | SUPPORT | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED | None / None | none | 0.3225 | 0.8311 | none |
| `common_and_lower` | s2_sh50_off_extrap | SUPPORT | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.42311 / 0.23682 | 17.6442 | 0.5501 | 1.5061 | none |
| `common_and_lower` | s2_sh50_off_18 | SUPPORT | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.42311 / 0.23682 | 17.6442 | 0.5501 | 1.5061 | none |
| `common_and_lower` | s3_sh50_off_extrap | SUPPORT | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.4667 / 0.39946 | 25.8734 | 0.8433 | 2.1111 | none |
| `common_and_lower` | s3_sh50_off_18 | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE | None / None | none | 0.8433 | 2.1111 | none |
| `common_and_upper` | s0.5_sh50_off_extrap | SUPPORT | ABSTAIN | ABSTAIN | ABSTAIN_TOTAL_DISPLACEMENT_BELOW_ONE_VOXEL_CONTACT_GUARD | None / None | none | 0.6244 | 0.1708 | none |
| `common_and_upper` | s0.5_sh50_off_18 | SUPPORT | ABSTAIN | ABSTAIN | ABSTAIN_TOTAL_DISPLACEMENT_BELOW_ONE_VOXEL_CONTACT_GUARD | None / None | none | 0.6244 | 0.1708 | none |
| `common_and_upper` | s1_sh50_off_extrap | SUPPORT | SUPPORT | SUPPORT | SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED | 0.19918 / 0.09995 | 11.0228 | 0.8404 | 0.3966 | none |
| `common_and_upper` | s1_sh50_off_18 | SUPPORT | SUPPORT | SUPPORT | SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED | 0.19918 / 0.09995 | 11.0228 | 0.8404 | 0.3966 | none |
| `common_and_upper` | s2_sh50_off_extrap | SUPPORT | SUPPORT | SUPPORT | SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED | 0.14103 / 0.13248 | 18.8574 | 1.3757 | 0.824 | none |
| `common_and_upper` | s2_sh50_off_18 | SUPPORT | SUPPORT | SUPPORT | SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED | 0.14103 / 0.13248 | 18.8574 | 1.3757 | 0.824 | none |
| `common_and_upper` | s3_sh50_off_extrap | SUPPORT | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.35981 / 0.22478 | 26.9323 | 1.5937 | 1.6038 | none |
| `common_and_upper` | s3_sh50_off_18 | SUPPORT | SUPPORT | ABSTAIN | ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG | 0.35981 / 0.22478 | 26.9323 | 1.5937 | 1.6038 | none |
| `sheets_only` | s0.5_sh50_off_extrap | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED | None / None | none | 5.7107 | 2.3683 | none |
| `sheets_only` | s0.5_sh50_off_18 | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED | None / None | none | 5.7107 | 2.3683 | none |
| `sheets_only` | s1_sh50_off_extrap | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED | None / None | none | 5.7107 | 2.3683 | none |
| `sheets_only` | s1_sh50_off_18 | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED | None / None | none | 5.7107 | 2.3683 | none |
| `sheets_only` | s2_sh50_off_extrap | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED | None / None | none | 5.7107 | 2.3683 | none |
| `sheets_only` | s2_sh50_off_18 | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED | None / None | none | 5.7107 | 2.3683 | none |
| `sheets_only` | s3_sh50_off_extrap | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED | None / None | none | 5.7107 | 2.3683 | none |
| `sheets_only` | s3_sh50_off_18 | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED | None / None | none | 5.7107 | 2.3683 | none |

| Variant | Reference signs | `x11g` signs | `x13c` signs | Of |
|---|---|---|---|---|
| `as_built` | 8 | 7 | 3 | 8 |
| `common_only` | 0 | 0 | 0 | 8 |
| `common_and_lower` | 5 | 3 | 0 | 8 |
| `common_and_upper` | 8 | 6 | 4 | 8 |
| `sheets_only` | 0 | 0 | 0 | 8 |

### 17.2 Second pass: the noise left out, and the two sheet textures exchanged (`n15_stage3b_s1_slot_dissection_pass2.py`, 39.1 s)

| Claim of the script | Outcome | Evidence |
|---|---|---|
| the textures and the noise drawn again here give, for the scene of the false decisions (slope 2, share 0.50), the volume digest the stage recorded | holds | stage: ["f12e802c81217694"]; here: f12e802c81217694 |
| the pair line of that scene as built, measured here again, is the line of the first pass | holds | g_along_shift_um_per_vx: [0.9028, 0.9028]; d_along_shift_um: [11.2275, 11.2275] |
| no variant of this pass raised while its surfaces were built or its station pairs were measured | holds | raised: [] |

| Expectation, written into the file before its first run | Probability | Outcome | What was found |
|---|---|---|---|
| (f) common_only_without_noise, share 0.50: the slope of the line along the built shift is between 0.97 and 1.03 of the built slope in all 8 scene-directions (the bend of the first pass was the noise) | 0.60 | true | relative_slopes: [1.0076, 0.988, 1.0161, 1.0065, 1.0136, 0.9945, 0.9975, 0.9884] |
| (g) as_built_without_noise, share 0.50, slope 2, direction B_to_A: the relative slope of the line is still under 0.75 (the textures alone bend it) | 0.70 | false | relative_slope: 0.9175 |
| (h) without noise, share 0.50: the relative slope with the upper texture alone beside the common one is lower than with the lower texture alone in at least 6 of the 8 scene-directions | 0.80 | false | upper_alone_then_lower_alone: [[0.9738, 0.976], [1.0496, 0.9424], [0.9591, 1.0198], [1.0622, 0.9336], [0.9619, 0.9724], [1.0312, 0.9454], [0.9355, 0.9536], [1.0055, 0.9455]] |
| (i) sheets_swapped (with noise), share 0.50, slope 2, direction B_to_A: the relative slope of the line is at least 0.15 away from 1, in either direction | 0.70 | true | relative_slope: 0.5898 |
| (j) sheets_swapped (with noise), share 0.50, direction B_to_A: x13c signs at least one of the eight displaced proposals (a false decision in this rearranged scene too) | 0.35 | false | proposals_x13c_signs: [] |

Variants: `as_built_without_noise`: lower the scene's lower texture; upper the scene's upper texture; common yes; noise no; `common_only_without_noise`: lower none; upper none; common yes; noise no; `common_and_lower_without_noise`: lower the scene's lower texture; upper none; common yes; noise no; `common_and_upper_without_noise`: lower none; upper the scene's upper texture; common yes; noise no; `sheets_swapped`: lower the scene's upper texture; upper the scene's lower texture; common yes; noise yes; `sheets_swapped_without_noise`: lower the scene's upper texture; upper the scene's lower texture; common yes; noise no.

| Scene | Variant | `A_to_B`: pairs | slope over built slope | intercept along the shift (um) | largest residual (um) | `B_to_A`: pairs | slope over built slope | intercept along the shift (um) | largest residual (um) |
|---|---|---|---|---|---|---|---|---|---|
| s0.5_sh50 | `as_built_without_noise` | 4 | 0.924 | 3.1594 | 0.0225 | 4 | 0.9328 | 2.533 | 0.016 |
| s0.5_sh50 | `common_only_without_noise` | 4 | 1.0076 | -0.0331 | 0.0073 | 4 | 0.988 | 0.1337 | 0.0012 |
| s0.5_sh50 | `common_and_lower_without_noise` | 4 | 0.976 | -0.067 | 0.0132 | 4 | 0.9424 | 0.2332 | 0.0021 |
| s0.5_sh50 | `common_and_upper_without_noise` | 4 | 0.9738 | 2.1044 | 0.0068 | 4 | 1.0496 | 1.7038 | 0.0067 |
| s0.5_sh50 | `sheets_swapped` | 4 | 0.7342 | 2.1535 | 0.8947 | 4 | 0.1818 | 3.8219 | 1.6846 |
| s0.5_sh50 | `sheets_swapped_without_noise` | 4 | 0.9494 | -1.857 | 0.0121 | 4 | 1.0518 | -2.4257 | 0.015 |
| s1_sh50 | `as_built_without_noise` | 4 | 0.8257 | 3.6047 | 0.0323 | 4 | 0.9005 | 2.6654 | 0.018 |
| s1_sh50 | `common_only_without_noise` | 4 | 1.0161 | -0.0517 | 0.0147 | 4 | 1.0065 | 0.0431 | 0.0099 |
| s1_sh50 | `common_and_lower_without_noise` | 4 | 1.0198 | -0.2372 | 0.0309 | 4 | 0.9336 | 0.2647 | 0.0087 |
| s1_sh50 | `common_and_upper_without_noise` | 4 | 0.9591 | 2.1646 | 0.0052 | 4 | 1.0622 | 1.6628 | 0.0133 |
| s1_sh50 | `sheets_swapped` | 4 | 0.7357 | 2.7013 | 1.1755 | 4 | 0.5056 | 4.535 | 1.7256 |
| s1_sh50 | `sheets_swapped_without_noise` | 4 | 1.0505 | -2.3314 | 0.0317 | 4 | 1.0781 | -2.5893 | 0.0333 |
| s2_sh50 | `as_built_without_noise` | 4 | 0.8197 | 3.6394 | 0.0467 | 4 | 0.9175 | 2.5475 | 0.0543 |
| s2_sh50 | `common_only_without_noise` | 4 | 1.0136 | -0.0556 | 0.0315 | 4 | 0.9945 | 0.1846 | 0.0282 |
| s2_sh50 | `common_and_lower_without_noise` | 4 | 0.9724 | 0.1154 | 0.046 | 4 | 0.9454 | 0.1948 | 0.0429 |
| s2_sh50 | `common_and_upper_without_noise` | 4 | 0.9619 | 2.1802 | 0.0528 | 4 | 1.0312 | 1.9516 | 0.0182 |
| s2_sh50 | `sheets_swapped` | 4 | 0.7464 | 3.3467 | 1.351 | 4 | 0.5898 | 6.0661 | 1.4761 |
| s2_sh50 | `sheets_swapped_without_noise` | 4 | 1.0134 | -1.9991 | 0.0717 | 4 | 0.9589 | -1.2689 | 0.3174 |
| s3_sh50 | `as_built_without_noise` | 4 | 0.8243 | 3.5603 | 0.0726 | 4 | 0.91 | 2.6671 | 0.1675 |
| s3_sh50 | `common_only_without_noise` | 4 | 0.9975 | 0.1653 | 0.0788 | 4 | 0.9884 | 0.287 | 0.0223 |
| s3_sh50 | `common_and_lower_without_noise` | 4 | 0.9536 | 0.3544 | 0.1155 | 4 | 0.9455 | 0.1803 | 0.099 |
| s3_sh50 | `common_and_upper_without_noise` | 4 | 0.9355 | 2.6244 | 0.0461 | 4 | 1.0055 | 2.3748 | 0.0845 |
| s3_sh50 | `sheets_swapped` | 4 | 0.8214 | 2.711 | 1.0429 | 4 | 0.5644 | 7.7011 | 1.2046 |
| s3_sh50 | `sheets_swapped_without_noise` | 4 | 0.9365 | -0.8568 | 0.3211 | 4 | 0.8004 | 1.2347 | 0.1264 |
| s0.5_sh80 | `as_built_without_noise` | 4 | 0.9976 | 1.2184 | 0.0021 | 4 | 0.9914 | 1.0648 | 0.0045 |
| s0.5_sh80 | `common_only_without_noise` | 4 | 1.0076 | -0.0331 | 0.0073 | 4 | 0.988 | 0.1337 | 0.0012 |
| s0.5_sh80 | `sheets_swapped` | 4 | 0.7416 | 1.8321 | 0.4535 | 4 | 0.5298 | 2.1411 | 0.611 |
| s1_sh80 | `as_built_without_noise` | 4 | 0.9399 | 1.4992 | 0.0279 | 4 | 0.9786 | 1.1175 | 0.0047 |
| s1_sh80 | `common_only_without_noise` | 4 | 1.0161 | -0.0517 | 0.0147 | 4 | 1.0065 | 0.0431 | 0.0099 |
| s1_sh80 | `sheets_swapped` | 4 | 0.789 | 2.2078 | 0.5771 | 4 | 0.6868 | 2.624 | 0.6517 |
| s2_sh80 | `as_built_without_noise` | 4 | 0.933 | 1.5318 | 0.0318 | 4 | 0.9648 | 1.2773 | 0.0337 |
| s2_sh80 | `common_only_without_noise` | 4 | 1.0136 | -0.0556 | 0.0315 | 4 | 0.9945 | 0.1846 | 0.0282 |
| s2_sh80 | `sheets_swapped` | 4 | 0.8456 | 2.4294 | 0.7232 | 4 | 0.7553 | 3.6182 | 0.8197 |
| s3_sh80 | `as_built_without_noise` | 4 | 0.9261 | 1.6234 | 0.066 | 4 | 0.9668 | 1.2546 | 0.0894 |
| s3_sh80 | `common_only_without_noise` | 4 | 0.9975 | 0.1653 | 0.0788 | 4 | 0.9884 | 0.287 | 0.0223 |
| s3_sh80 | `sheets_swapped` | 4 | 0.9018 | 2.105 | 0.5946 | 4 | 0.7416 | 4.99 | 0.8249 |

| Two stations of one chart (offsets 1.0 and 3.25 vx; oblique structure alone, no noise, slope 2) | Chart | Expected size (um) | Lag along the shift (um) | Lag across the shift (um) | Correlation |
|---|---|---|---|---|---|
| A_to_B | A | 4.5 | -4.5193 | -0.0046 | 1.0 |
| A_to_B | B | 4.5 | 4.5272 | 0.0031 | 0.9996 |
| B_to_A | A | 4.5 | -4.5272 | -0.0031 | 0.9996 |
| B_to_A | B | 4.5 | 4.5193 | 0.0046 | 1.0 |

**The committed arm on `sheets_swapped`** (with the scene's noise; share 0.50, direction `B_to_A`)

| Subcase | Reference | `x11g` | `x13c` | Reason of `x13c` | Lag ratios (one / two stations dropped) | Lag (um) | Line intercept (vx) | Line slope (um/vx) | Raised |
|---|---|---|---|---|---|---|---|---|---|
| s0.5_sh50_off_extrap | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED | None / None | none | 0.5533 | 0.1384 | none |
| s0.5_sh50_off_18 | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED | None / None | none | 0.5533 | 0.1384 | none |
| s1_sh50_off_extrap | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED | None / None | none | 0.6759 | 0.5138 | none |
| s1_sh50_off_18 | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED | None / None | none | 0.6759 | 0.5138 | none |
| s2_sh50_off_extrap | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_OUTWARD_NULL_NOT_REJECTED | None / None | none | 0.9021 | 1.1872 | none |
| s2_sh50_off_18 | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_OUTWARD_NULL_NOT_REJECTED | None / None | none | 0.9021 | 1.1872 | none |
| s3_sh50_off_extrap | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_OUTWARD_NULL_NOT_REJECTED | None / None | none | 1.0664 | 1.7 | none |
| s3_sh50_off_18 | ABSTAIN | ABSTAIN | ABSTAIN | ABSTAIN_OUTWARD_NULL_NOT_REJECTED | None / None | none | 1.0664 | 1.7 | none |

### 17.3 Third pass: the same noise values in another arrangement (`n15_stage3b_s1_slot_dissection_pass3.py`, 100.4 s)

| Claim of the script | Outcome | Evidence |
|---|---|---|
| each rearranged noise volume holds the scene's noise values (up to sign for the sign change), in another arrangement; no value was drawn | holds | same_absolute_values: {"rotated_half_turn_in_plane": true, "transposed_in_plane": true, "reversed_in_depth": true, "sign_changed": true}; standard_deviation: {"as_drawn": 0.4, "rotated_half_turn_in_plane": 0.4, "transposed_in_plane": 0.4, "reversed_in_depth":  |
| no scene of this pass raised while its surfaces were built or its station pairs were measured | holds | raised: [] |
| with the noise as drawn, the 16 lines measured here (oblique structure alone and scene as built, share 0.50) are the lines of the first pass | holds | lines_compared: 16; values_that_differ: [] |
| no evaluation of the arm raised in this pass | holds | evaluations: 32 |

| Expectation, written into the file before its first run | Probability | Outcome | What was found |
|---|---|---|---|
| (k) common only, share 0.50: under at least one of the four rearrangements of the noise the median over the 8 scene-directions of the relative slope is 0.97 or more (the bend of the first pass belongs to this arrangement of the noise, not to noise as such) | 0.65 | true | median_relative_slope_by_rearrangement: {"rotated_half_turn_in_plane": 0.8566, "transposed_in_plane": 1.0037, "reversed_in_depth": 1.1441, "sign_changed": 1.1742}; as_drawn: 0.765 |
| (l) as built, share 0.50, slope 2, direction B_to_A: under at least two of the four rearrangements the relative slope is 0.75 or more (0.451 as drawn, 0.9175 without noise) | 0.55 | true | relative_slope_by_rearrangement: {"rotated_half_turn_in_plane": 0.8178, "transposed_in_plane": 0.9625, "reversed_in_depth": 1.6491, "sign_changed": 1.1437} |
| (m) common only, share 0.50, noise with its sign changed: the median over the 8 scene-directions of the relative slope is above 1 (the pull reverses with the sign of the noise) | 0.50 | true | median_relative_slope: 1.1742 |
| (n) as built, share 0.50, direction B_to_A: x13c signs none of the 32 displaced proposals over the four rearrangements (the false decisions need this arrangement of the noise) | 0.60 | true | proposals_x13c_signs_by_rearrangement: {"rotated_half_turn_in_plane": [], "transposed_in_plane": [], "reversed_in_depth": [], "sign_changed": []} |

Rearrangements: `as_drawn`: the scene's noise; `rotated_half_turn_in_plane`: noise[:, ::-1, ::-1]; `transposed_in_plane`: the two in-plane axes exchanged; `reversed_in_depth`: noise[::-1]; `sign_changed`: minus the noise. Share 0.50; the eight entries of a row are the four slopes (0.5, 1, 2, 3 um a voxel), each in `A_to_B` then `B_to_A`.

| Noise | Scene | Median slope over built slope | Slope over built slope | Intercept along the shift (um) |
|---|---|---|---|---|
| `as_drawn` | oblique structure alone | 0.765 | [0.9128, 0.7286, 0.8164, 0.7016, 0.8151, 0.7228, 0.8013, 0.7138] | [2.2544, 2.6934, 3.29, 3.9411, 4.5311, 6.034, 5.8768, 8.1758] |
| `as_drawn` | as built | 0.4713 | [0.3542, 0.4186, 0.4678, 0.5078, 0.5454, 0.4514, 0.6044, 0.4747] | [6.5527, 6.0564, 7.4245, 7.0934, 8.939, 11.2275, 9.7794, 14.6159] |
| `rotated_half_turn_in_plane` | oblique structure alone | 0.8566 | [0.738, 0.6702, 0.8272, 0.8273, 0.9172, 0.929, 0.8859, 0.9184] | [1.0483, 1.3576, 1.4614, 1.3917, 1.8606, 1.5713, 3.1312, 2.2347] |
| `rotated_half_turn_in_plane` | as built | 0.5742 | [0.0032, -0.0266, 0.3625, 0.443, 0.7054, 0.8178, 0.8042, 0.9031] | [6.2717, 5.8857, 6.7557, 5.8837, 5.6013, 4.6245, 4.7346, 4.0693] |
| `transposed_in_plane` | oblique structure alone | 1.0037 | [1.2204, 1.4376, 1.0771, 1.1906, 0.9125, 0.9303, 0.863, 0.88] | [-1.1269, -1.5968, -0.6967, -1.2446, 1.0092, 0.817, 2.5485, 2.0471] |
| `transposed_in_plane` | as built | 0.8404 | [0.6564, 1.3892, 0.7418, 1.1714, 0.8023, 0.9625, 0.8083, 0.8725] | [3.2678, 0.5424, 3.3999, 0.2868, 3.2345, 1.1312, 3.5478, 2.8285] |
| `reversed_in_depth` | oblique structure alone | 1.1441 | [1.0728, 0.9298, 1.1744, 1.0812, 1.2268, 1.2338, 1.1345, 1.1537] | [-1.5993, -1.1675, -2.1122, -1.6394, -3.091, -3.0977, -2.2141, -2.3158] |
| `reversed_in_depth` | as built | 1.2981 | [1.9896, 1.1806, 1.4415, 1.3598, 1.2364, 1.6491, 1.0685, 1.206] | [-3.4355, -1.5687, -2.7032, -2.62, -2.5117, -6.4824, -0.8642, -1.99] |
| `sign_changed` | oblique structure alone | 1.1742 | [1.636, 1.5514, 1.3151, 1.2243, 1.1191, 1.102, 1.0993, 1.124] | [-3.4522, -3.2477, -3.6277, -3.238, -3.2411, -3.318, -3.4692, -4.1536] |
| `sign_changed` | as built | 1.1311 | [1.7674, 1.2378, 1.1565, 1.1105, 1.001, 1.1437, 0.9608, 1.1186] | [-1.2354, -0.6713, 0.0575, -0.6064, -0.0998, -2.2045, -0.6547, -3.4154] |

| Noise (scene as built, share 0.50, `B_to_A`) | Reference signs | `x11g` signs | `x13c` signs | Of |
|---|---|---|---|---|
| `rotated_half_turn_in_plane` | 0 | 0 | 0 | 8 |
| `transposed_in_plane` | 0 | 0 | 0 | 8 |
| `reversed_in_depth` | 0 | 0 | 0 | 8 |
| `sign_changed` | 0 | 0 | 0 | 8 |

## 18. After the reading: direction, lattice position and the grids of the two charts (post hoc)

**Post hoc.** `n15_stage3b_direction_posthoc.py` reads the row tables and nothing else: it builds no world and draws nothing from a seed sequence of the schedule. Seen in a scratch tabulation of the rows before this file was written; the contrast and the test were chosen afterwards, so the shares are a description. Rows of the cellular, band-pass and faint families. The contrast is [decisions(centres, A_to_B) + decisions(half way, B_to_A)] - [decisions(centres, B_to_A) + decisions(half way, A_to_B)]. My reading, not tested: chart A sits exactly on voxel centres or exactly half way between them; chart B, on a grid 1.08 times coarser, runs through every position; the contrast is positive when decisions gather where the source chart is interpolated less than the destination chart. The sign-flip shares treat the parent as the unit (20,000 sign patterns, seed [20261225, 15, 5], which is no entropy tuple of the schedule).

### 18.1 Which cells give the two directions different amounts of data

Cells whose target or source mask size depends on the direction: [2, 3, 10, 14, 16, 19]. Cells whose chart B has a pitch factor other than 1: [2, 3, 10, 14, 16, 19]. The two lists are equal.

| Cell | Geometry | Pitch factor of chart B | Pitch (um) | Target pixels, `A_to_B` | Target pixels, `B_to_A` | Source mask pixels, `A_to_B` | Source mask pixels, `B_to_A` | Destination mask pixels (min, median, max), `A_to_B` | Destination mask pixels (min, median, max), `B_to_A` |
|---|---|---|---|---|---|---|---|---|---|
| cell00 | separated_dz2p50 | 1.0 | 8.64 | 384 | 384 | 5376 | 5376 | [8557, 8633.0, 8746] | [8557, 8635.0, 8752] |
| cell00 | separated_dz2p50 | 1.0 | 9.362 | 332 | 332 | 4556 | 4556 | [7240, 7317.0, 7424] | [7254, 7317.0, 7441] |
| cell01 | separated_dz2p50 | 1.0 | 8.64 | 384 | 384 | 5376 | 5376 | [8545, 8633.0, 8761] | [8562, 8633.5, 8754] |
| cell01 | separated_dz2p50 | 1.0 | 9.362 | 332 | 332 | 4556 | 4556 | [7297, 7317.0, 7432] | [7300, 7319.0, 7437] |
| cell02 | tilted_partial_overlap | 1.08 | 8.64 | 384 | 325 | 5376 | 4645 | [7290, 7369.5, 7444] | [8592, 8675.0, 8759] |
| cell02 | tilted_partial_overlap | 1.08 | 9.362 | 332 | 276 | 4556 | 3796 | [6069, 6141.0, 6205] | [7179, 7251.0, 7334] |
| cell03 | tilted_partial_overlap | 1.08 | 8.64 | 384 | 325 | 5376 | 4645 | [7289, 7370.0, 7443] | [8591, 8676.0, 8760] |
| cell03 | tilted_partial_overlap | 1.08 | 9.362 | 332 | 276 | 4556 | 3796 | [6070, 6143.5, 6207] | [7177, 7250.0, 7330] |
| cell04 | asymmetric_pinch_fold | 1.0 | 8.64 | 384 | 384 | 5376 | 5376 | [8540, 8633.0, 8747] | [8546, 8633.0, 8754] |
| cell04 | asymmetric_pinch_fold | 1.0 | 9.362 | 332 | 332 | 4556 | 4556 | [7248, 7317.0, 7434] | [7232, 7317.5, 7450] |
| cell05 | asymmetric_pinch_fold | 1.0 | 8.64 | 384 | 384 | 5376 | 5376 | [8550, 8633.0, 8738] | [8557, 8633.0, 8755] |
| cell05 | asymmetric_pinch_fold | 1.0 | 9.362 | 332 | 332 | 4556 | 4556 | [7256, 7317.0, 7420] | [7311, 7317.0, 7439] |
| cell06 | separated_dz2p50 | 1.0 | 8.64 | 384 | 384 | 5376 | 5376 | [8548, 8633.0, 8750] | [8540, 8634.0, 8756] |
| cell06 | separated_dz2p50 | 1.0 | 9.362 | 332 | 332 | 4556 | 4556 | [7230, 7317.0, 7425] | [7307, 7317.0, 7449] |
| cell07 | separated_dz2p50 | 1.0 | 8.64 | 384 | 384 | 5376 | 5376 | [8548, 8633.0, 8703] | [8562, 8635.0, 8754] |
| cell07 | separated_dz2p50 | 1.0 | 9.362 | 332 | 332 | 4556 | 4556 | [7311, 7317.0, 7425] | [7245, 7319.5, 7434] |
| cell08 | separated_dz2p50 | 1.0 | 8.64 | 384 | 384 | 5376 | 5376 | [8473, 8633.0, 8791] | [8531, 8633.0, 8728] |
| cell08 | separated_dz2p50 | 1.0 | 9.362 | 332 | 332 | 4556 | 4556 | [7162, 7317.0, 7404] | [7228, 7317.0, 7404] |
| cell09 | separated_dz2p50 | 1.0 | 8.64 | 384 | 384 | 5376 | 5376 | [8524, 8633.0, 8726] | [8542, 8633.0, 8717] |
| cell09 | separated_dz2p50 | 1.0 | 9.362 | 332 | 332 | 4556 | 4556 | [7240, 7317.0, 7393] | [7240, 7317.0, 7398] |
| cell10 | tilted_partial_overlap | 1.08 | 8.64 | 384 | 325 | 5376 | 4645 | [7290, 7370.0, 7444] | [8590, 8677.0, 8762] |
| cell10 | tilted_partial_overlap | 1.08 | 9.362 | 332 | 276 | 4556 | 3796 | [6070, 6142.5, 6204] | [7179, 7251.0, 7334] |
| cell11 | asymmetric_pinch_fold | 1.0 | 8.64 | 384 | 384 | 5376 | 5376 | [8540, 8633.0, 8715] | [8555, 8634.5, 8759] |
| cell11 | asymmetric_pinch_fold | 1.0 | 9.362 | 332 | 332 | 4556 | 4556 | [7254, 7317.0, 7439] | [7311, 7320.0, 7436] |
| cell12 | separated_dz2p50 | 1.0 | 8.64 | 384 | 384 | 5376 | 5376 | [8690, 8751.0, 8821] | [8686, 8748.5, 8820] |
| cell12 | separated_dz2p50 | 1.0 | 9.362 | 332 | 332 | 4556 | 4556 | [7369, 7438.0, 7493] | [7370, 7438.0, 7496] |
| cell13 | asymmetric_pinch_fold | 1.0 | 8.64 | 384 | 384 | 5376 | 5376 | [8444, 8538.5, 8633] | [8444, 8538.5, 8633] |
| cell13 | asymmetric_pinch_fold | 1.0 | 9.362 | 332 | 332 | 4556 | 4556 | [7144, 7230.5, 7317] | [7144, 7230.5, 7317] |
| cell14 | separated_dz2p50 | 1.08 | 8.64 | 384 | 325 | 5376 | 4645 | [7299, 7364.0, 7440] | [8593, 8742.0, 8756] |
| cell14 | separated_dz2p50 | 1.08 | 9.362 | 332 | 276 | 4556 | 3796 | [6073, 6196.0, 6204] | [7176, 7184.0, 7331] |
| cell15 | separated_dz2p50 | 1.0 | 8.64 | 384 | 384 | 5376 | 5376 | [8633, 8633.0, 8633] | [8633, 8633.0, 8633] |
| cell15 | separated_dz2p50 | 1.0 | 9.362 | 332 | 332 | 4556 | 4556 | [7317, 7317.0, 7317] | [7317, 7317.0, 7317] |
| cell16 | separated_dz2p50 | 1.08 | 8.64 | 384 | 325 | 5376 | 4645 | [7301, 7370.0, 7440] | [8593, 8676.0, 8756] |
| cell16 | separated_dz2p50 | 1.08 | 9.362 | 332 | 276 | 4556 | 3796 | [6073, 6142.0, 6200] | [7176, 7250.0, 7323] |
| cell18 | separated_dz2p50 | 1.0 | 8.64 | 384 | 384 | 5376 | 5376 | [8444, 8633.0, 8633] | [8444, 8633.0, 8633] |
| cell18 | separated_dz2p50 | 1.0 | 9.362 | 332 | 332 | 4556 | 4556 | [7144, 7317.0, 7317] | [7144, 7317.0, 7317] |
| cell19 | separated_dz2p50 | 1.08 | 8.64 | 384 | 325 | 5376 | 4645 | [7301, 7370.0, 7440] | [8593, 8676.0, 8756] |
| cell19 | separated_dz2p50 | 1.08 | 9.362 | 332 | 276 | 4556 | 3796 | [6073, 6142.0, 6200] | [7176, 7250.0, 7323] |

### 18.2 Decisions by lattice position and direction, for the two classes of cells

**48 unseen**

| Cells | Pitch (um) | Arm | On voxel centres, `A_to_B` | On voxel centres, `B_to_A` | Half way, `A_to_B` | Half way, `B_to_A` | Contrast | Parents with / against / none | Two-sided share | False decisions, in the same order |
|---|---|---|---|---|---|---|---|---|---|---|
| chart B on a grid 1.08 times coarser | both | reference | 1,283 of 6,192 | 941 of 6,192 | 568 of 6,192 | 1,370 of 6,192 | 1144 | 47 / 1 / 0 | 0.0000 | 198 / 114 / 53 / 221 |
| chart B on a grid 1.08 times coarser | both | `x11g` | 1,117 of 6,192 | 836 of 6,192 | 518 of 6,192 | 1,202 of 6,192 | 965 | 48 / 0 / 0 | 0.0000 | 40 / 19 / 9 / 66 |
| chart B on a grid 1.08 times coarser | both | `x13c` | 698 of 6,192 | 558 of 6,192 | 344 of 6,192 | 722 of 6,192 | 518 | 46 / 1 / 1 | 0.0000 | 0 / 0 / 0 / 3 |
| chart B on a grid 1.08 times coarser | 8.640 | reference | 668 of 3,096 | 571 of 3,096 | 258 of 3,096 | 666 of 3,096 | 505 | 44 / 4 / 0 | 0.0000 | 106 / 61 / 12 / 84 |
| chart B on a grid 1.08 times coarser | 8.640 | `x11g` | 590 of 3,096 | 513 of 3,096 | 244 of 3,096 | 593 of 3,096 | 426 | 43 / 4 / 1 | 0.0000 | 31 / 13 / 1 / 14 |
| chart B on a grid 1.08 times coarser | 8.640 | `x13c` | 380 of 3,096 | 356 of 3,096 | 172 of 3,096 | 390 of 3,096 | 242 | 36 / 8 / 4 | 0.0000 | 0 / 0 / 0 / 0 |
| chart B on a grid 1.08 times coarser | 9.362 | reference | 615 of 3,096 | 370 of 3,096 | 310 of 3,096 | 704 of 3,096 | 639 | 48 / 0 / 0 | 0.0000 | 92 / 53 / 41 / 137 |
| chart B on a grid 1.08 times coarser | 9.362 | `x11g` | 527 of 3,096 | 323 of 3,096 | 274 of 3,096 | 609 of 3,096 | 539 | 47 / 1 / 0 | 0.0000 | 9 / 6 / 8 / 52 |
| chart B on a grid 1.08 times coarser | 9.362 | `x13c` | 318 of 3,096 | 202 of 3,096 | 172 of 3,096 | 332 of 3,096 | 276 | 43 / 3 / 2 | 0.0000 | 0 / 0 / 0 / 3 |
| both charts on one grid | both | reference | 365 of 2,448 | 359 of 2,448 | 340 of 2,448 | 340 of 2,448 | 6 | 21 / 18 / 9 | 0.7532 | 7 / 3 / 10 / 7 |
| both charts on one grid | both | `x11g` | 294 of 2,448 | 293 of 2,448 | 266 of 2,448 | 259 of 2,448 | -6 | 18 / 23 / 7 | 0.7387 | 0 / 0 / 0 / 0 |
| both charts on one grid | both | `x13c` | 269 of 2,448 | 275 of 2,448 | 239 of 2,448 | 222 of 2,448 | -23 | 18 / 21 / 9 | 0.1900 | 0 / 0 / 0 / 0 |
| both charts on one grid | 8.640 | reference | 199 of 1,224 | 192 of 1,224 | 181 of 1,224 | 188 of 1,224 | 14 | 18 / 16 / 14 | 0.2836 | 2 / 1 / 4 / 3 |
| both charts on one grid | 8.640 | `x11g` | 167 of 1,224 | 158 of 1,224 | 142 of 1,224 | 148 of 1,224 | 15 | 18 / 14 / 16 | 0.1759 | 0 / 0 / 0 / 0 |
| both charts on one grid | 8.640 | `x13c` | 154 of 1,224 | 150 of 1,224 | 130 of 1,224 | 126 of 1,224 | 0 | 17 / 23 / 8 | 1.0000 | 0 / 0 / 0 / 0 |
| both charts on one grid | 9.362 | reference | 166 of 1,224 | 167 of 1,224 | 159 of 1,224 | 152 of 1,224 | -8 | 16 / 21 / 11 | 0.4965 | 5 / 2 / 6 / 4 |
| both charts on one grid | 9.362 | `x11g` | 127 of 1,224 | 135 of 1,224 | 124 of 1,224 | 111 of 1,224 | -21 | 9 / 21 / 18 | 0.0606 | 0 / 0 / 0 / 0 |
| both charts on one grid | 9.362 | `x13c` | 115 of 1,224 | 125 of 1,224 | 109 of 1,224 | 96 of 1,224 | -23 | 12 / 21 / 15 | 0.0500 | 0 / 0 / 0 / 0 |

**64 pooled**

| Cells | Pitch (um) | Arm | On voxel centres, `A_to_B` | On voxel centres, `B_to_A` | Half way, `A_to_B` | Half way, `B_to_A` | Contrast | Parents with / against / none | Two-sided share | False decisions, in the same order |
|---|---|---|---|---|---|---|---|---|---|---|
| chart B on a grid 1.08 times coarser | both | reference | 1,710 of 8,256 | 1,256 of 8,256 | 768 of 8,256 | 1,810 of 8,256 | 1496 | 63 / 1 / 0 | 0.0000 | 253 / 139 / 79 / 280 |
| chart B on a grid 1.08 times coarser | both | `x11g` | 1,504 of 8,256 | 1,133 of 8,256 | 697 of 8,256 | 1,587 of 8,256 | 1261 | 63 / 1 / 0 | 0.0000 | 56 / 27 / 14 / 78 |
| chart B on a grid 1.08 times coarser | both | `x13c` | 941 of 8,256 | 742 of 8,256 | 462 of 8,256 | 966 of 8,256 | 703 | 61 / 1 / 2 | 0.0000 | 0 / 0 / 0 / 3 |
| chart B on a grid 1.08 times coarser | 8.640 | reference | 895 of 4,128 | 765 of 4,128 | 353 of 4,128 | 898 of 4,128 | 675 | 60 / 4 / 0 | 0.0000 | 134 / 77 / 23 / 110 |
| chart B on a grid 1.08 times coarser | 8.640 | `x11g` | 795 of 4,128 | 693 of 4,128 | 330 of 4,128 | 796 of 4,128 | 568 | 58 / 5 / 1 | 0.0000 | 37 / 15 / 3 / 17 |
| chart B on a grid 1.08 times coarser | 8.640 | `x13c` | 507 of 4,128 | 478 of 4,128 | 229 of 4,128 | 526 of 4,128 | 326 | 48 / 10 / 6 | 0.0000 | 0 / 0 / 0 / 0 |
| chart B on a grid 1.08 times coarser | 9.362 | reference | 815 of 4,128 | 491 of 4,128 | 415 of 4,128 | 912 of 4,128 | 821 | 63 / 0 / 1 | 0.0000 | 119 / 62 / 56 / 170 |
| chart B on a grid 1.08 times coarser | 9.362 | `x11g` | 709 of 4,128 | 440 of 4,128 | 367 of 4,128 | 791 of 4,128 | 693 | 63 / 1 / 0 | 0.0000 | 19 / 12 / 11 / 61 |
| chart B on a grid 1.08 times coarser | 9.362 | `x13c` | 434 of 4,128 | 264 of 4,128 | 233 of 4,128 | 440 of 4,128 | 377 | 57 / 4 / 3 | 0.0000 | 0 / 0 / 0 / 3 |
| both charts on one grid | both | reference | 480 of 3,264 | 477 of 3,264 | 465 of 3,264 | 474 of 3,264 | 12 | 28 / 23 / 13 | 0.5733 | 8 / 4 / 15 / 15 |
| both charts on one grid | both | `x11g` | 387 of 3,264 | 391 of 3,264 | 361 of 3,264 | 359 of 3,264 | -6 | 24 / 30 / 10 | 0.7891 | 0 / 0 / 0 / 0 |
| both charts on one grid | both | `x13c` | 353 of 3,264 | 364 of 3,264 | 329 of 3,264 | 308 of 3,264 | -32 | 24 / 26 / 14 | 0.1105 | 0 / 0 / 0 / 0 |
| both charts on one grid | 8.640 | reference | 263 of 1,632 | 255 of 1,632 | 250 of 1,632 | 264 of 1,632 | 22 | 24 / 21 / 19 | 0.1409 | 2 / 1 / 7 / 7 |
| both charts on one grid | 8.640 | `x11g` | 219 of 1,632 | 210 of 1,632 | 194 of 1,632 | 205 of 1,632 | 20 | 25 / 21 / 18 | 0.1590 | 0 / 0 / 0 / 0 |
| both charts on one grid | 8.640 | `x13c` | 203 of 1,632 | 196 of 1,632 | 179 of 1,632 | 175 of 1,632 | 3 | 24 / 29 / 11 | 0.8716 | 0 / 0 / 0 / 0 |
| both charts on one grid | 9.362 | reference | 217 of 1,632 | 222 of 1,632 | 215 of 1,632 | 210 of 1,632 | -10 | 20 / 26 / 18 | 0.4785 | 6 / 3 / 8 / 8 |
| both charts on one grid | 9.362 | `x11g` | 168 of 1,632 | 181 of 1,632 | 167 of 1,632 | 154 of 1,632 | -26 | 13 / 29 / 22 | 0.0507 | 0 / 0 / 0 / 0 |
| both charts on one grid | 9.362 | `x13c` | 150 of 1,632 | 168 of 1,632 | 150 of 1,632 | 133 of 1,632 | -35 | 16 / 29 / 19 | 0.0133 | 0 / 0 / 0 / 0 |

**A (Stage 3a)**

| Cells | Pitch (um) | Arm | On voxel centres, `A_to_B` | On voxel centres, `B_to_A` | Half way, `A_to_B` | Half way, `B_to_A` | Contrast | Parents with / against / none | Two-sided share | False decisions, in the same order |
|---|---|---|---|---|---|---|---|---|---|---|
| chart B on a grid 1.08 times coarser | both | reference | 427 of 2,064 | 315 of 2,064 | 200 of 2,064 | 440 of 2,064 | 352 | 16 / 0 / 0 | 0.0001 | 55 / 25 / 26 / 59 |
| chart B on a grid 1.08 times coarser | both | `x11g` | 387 of 2,064 | 297 of 2,064 | 179 of 2,064 | 385 of 2,064 | 296 | 15 / 1 / 0 | 0.0001 | 16 / 8 / 5 / 12 |
| chart B on a grid 1.08 times coarser | both | `x13c` | 243 of 2,064 | 184 of 2,064 | 118 of 2,064 | 244 of 2,064 | 185 | 15 / 0 / 1 | 0.0000 | 0 / 0 / 0 / 0 |
| chart B on a grid 1.08 times coarser | 8.640 | reference | 227 of 1,032 | 194 of 1,032 | 95 of 1,032 | 232 of 1,032 | 170 | 16 / 0 / 0 | 0.0000 | 28 / 16 / 11 / 26 |
| chart B on a grid 1.08 times coarser | 8.640 | `x11g` | 205 of 1,032 | 180 of 1,032 | 86 of 1,032 | 203 of 1,032 | 142 | 15 / 1 / 0 | 0.0001 | 6 / 2 / 2 / 3 |
| chart B on a grid 1.08 times coarser | 8.640 | `x13c` | 127 of 1,032 | 122 of 1,032 | 57 of 1,032 | 136 of 1,032 | 84 | 12 / 2 / 2 | 0.0030 | 0 / 0 / 0 / 0 |
| chart B on a grid 1.08 times coarser | 9.362 | reference | 200 of 1,032 | 121 of 1,032 | 105 of 1,032 | 208 of 1,032 | 182 | 15 / 0 / 1 | 0.0001 | 27 / 9 / 15 / 33 |
| chart B on a grid 1.08 times coarser | 9.362 | `x11g` | 182 of 1,032 | 117 of 1,032 | 93 of 1,032 | 182 of 1,032 | 154 | 16 / 0 / 0 | 0.0000 | 10 / 6 / 3 / 9 |
| chart B on a grid 1.08 times coarser | 9.362 | `x13c` | 116 of 1,032 | 62 of 1,032 | 61 of 1,032 | 108 of 1,032 | 101 | 14 / 1 / 1 | 0.0003 | 0 / 0 / 0 / 0 |
| both charts on one grid | both | reference | 115 of 816 | 118 of 816 | 125 of 816 | 134 of 816 | 6 | 7 / 5 / 4 | 0.6862 | 1 / 1 / 5 / 8 |
| both charts on one grid | both | `x11g` | 93 of 816 | 98 of 816 | 95 of 816 | 100 of 816 | 0 | 6 / 7 / 3 | 1.0000 | 0 / 0 / 0 / 0 |
| both charts on one grid | both | `x13c` | 84 of 816 | 89 of 816 | 90 of 816 | 86 of 816 | -9 | 6 / 5 / 5 | 0.4476 | 0 / 0 / 0 / 0 |
| both charts on one grid | 8.640 | reference | 64 of 408 | 63 of 408 | 69 of 408 | 76 of 408 | 8 | 6 / 5 / 5 | 0.3827 | 0 / 0 / 3 / 4 |
| both charts on one grid | 8.640 | `x11g` | 52 of 408 | 52 of 408 | 52 of 408 | 57 of 408 | 5 | 7 / 7 / 2 | 0.6476 | 0 / 0 / 0 / 0 |
| both charts on one grid | 8.640 | `x13c` | 49 of 408 | 46 of 408 | 49 of 408 | 49 of 408 | 3 | 7 / 6 / 3 | 0.7308 | 0 / 0 / 0 / 0 |
| both charts on one grid | 9.362 | reference | 51 of 408 | 55 of 408 | 56 of 408 | 58 of 408 | -2 | 4 / 5 / 7 | 0.9012 | 1 / 1 / 2 / 4 |
| both charts on one grid | 9.362 | `x11g` | 41 of 408 | 46 of 408 | 43 of 408 | 43 of 408 | -5 | 4 / 8 / 4 | 0.5875 | 0 / 0 / 0 / 0 |
| both charts on one grid | 9.362 | `x13c` | 35 of 408 | 43 of 408 | 41 of 408 | 37 of 408 | -12 | 4 / 8 / 4 | 0.1762 | 0 / 0 / 0 / 0 |

### 18.3 Cell by cell (64 pooled): decisions of the reference arm and of `x13c`

| Cell | Class | Rows in each of the four | Reference: On voxel centres, A_to_B; On voxel centres, B_to_A; Half way, A_to_B; Half way, B_to_A | Contrast | `x13c`, same order | Contrast |
|---|---|---|---|---|---|---|
| cell00 | both charts on one grid | 192 | 106 / 120 / 87 / 84 | -17 | 100 / 112 / 69 / 69 | -12 |
| cell01 | both charts on one grid | 192 | 1 / 0 / 1 / 1 | 1 | 0 / 0 / 0 / 0 | 0 |
| cell02 | chart B on a grid 1.08 times coarser | 192 | 85 / 64 / 58 / 91 | 54 | 70 / 52 / 33 / 69 | 54 |
| cell03 | chart B on a grid 1.08 times coarser | 192 | 100 / 79 / 65 / 117 | 73 | 94 / 67 / 47 / 105 | 85 |
| cell04 | both charts on one grid | 192 | 82 / 69 / 74 / 73 | 12 | 71 / 66 / 66 / 59 | -2 |
| cell05 | both charts on one grid | 192 | 105 / 108 / 130 / 133 | 0 | 96 / 102 / 118 / 108 | -16 |
| cell06 | both charts on one grid | 192 | 6 / 8 / 2 / 2 | -2 | 5 / 7 / 2 / 2 | -2 |
| cell07 | both charts on one grid | 192 | 9 / 10 / 5 / 5 | -1 | 8 / 10 / 5 / 5 | -2 |
| cell08 | both charts on one grid | 192 | 0 / 0 / 0 / 0 | 0 | 0 / 0 / 0 / 0 | 0 |
| cell09 | both charts on one grid | 576 | 0 / 0 / 1 / 1 | 0 | 0 / 0 / 0 / 0 | 0 |
| cell10 | chart B on a grid 1.08 times coarser | 192 | 2 / 0 / 0 / 0 | 2 | 1 / 0 / 0 / 0 | 1 |
| cell11 | both charts on one grid | 192 | 0 / 0 / 0 / 0 | 0 | 0 / 0 / 0 / 0 | 0 |
| cell12 | both charts on one grid | 192 | 0 / 0 / 1 / 1 | 0 | 0 / 0 / 0 / 0 | 0 |
| cell13 | both charts on one grid | 384 | 10 / 5 / 19 / 20 | 6 | 0 / 0 / 0 / 0 | 0 |
| cell14 | chart B on a grid 1.08 times coarser | 4608 | 253 / 139 / 79 / 283 | 318 | 0 / 0 / 0 / 3 | 3 |
| cell15 | both charts on one grid | 384 | 161 / 157 / 145 / 154 | 13 | 73 / 67 / 69 / 65 | 2 |
| cell16 | chart B on a grid 1.08 times coarser | 1536 | 128 / 63 / 7 / 145 | 203 | 0 / 0 / 0 / 0 | 0 |
| cell18 | both charts on one grid | 192 | 0 / 0 / 0 / 0 | 0 | 0 / 0 / 0 / 0 | 0 |
| cell19 | chart B on a grid 1.08 times coarser | 1536 | 1142 / 911 / 559 / 1174 | 846 | 776 / 623 / 382 / 789 | 560 |

### 18.4 Cell 14: false `SUPPORT`s by share, pitch, lattice position and direction

Every row of cell 14 is labelled `NO_CORRESPONDENCE`, so every `SUPPORT` there is a false decision. Each entry: false `SUPPORT`s (parents that hold one).

**48 unseen**

| Share | Pitch (um) | Arm | Rows in each of the four | On voxel centres, `A_to_B` | On voxel centres, `B_to_A` | Half way, `A_to_B` | Half way, `B_to_A` |
|---|---|---|---|---|---|---|---|
| share 0.50 | 8.64 | reference | 864 | 18 (6) | 7 (3) | 0 (0) | 1 (1) |
| share 0.50 | 8.64 | `x11g` | 864 | 7 (2) | 3 (2) | 0 (0) | 1 (1) |
| share 0.50 | 8.64 | `x13c` | 864 | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| share 0.50 | 9.362 | reference | 864 | 6 (3) | 9 (3) | 1 (1) | 21 (6) |
| share 0.50 | 9.362 | `x11g` | 864 | 0 (0) | 2 (1) | 0 (0) | 11 (3) |
| share 0.50 | 9.362 | `x13c` | 864 | 0 (0) | 0 (0) | 0 (0) | 3 (1) |
| share 0.80 | 8.64 | reference | 864 | 88 (19) | 54 (14) | 12 (5) | 83 (19) |
| share 0.80 | 8.64 | `x11g` | 864 | 24 (11) | 10 (5) | 1 (1) | 13 (6) |
| share 0.80 | 8.64 | `x13c` | 864 | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| share 0.80 | 9.362 | reference | 864 | 86 (20) | 44 (13) | 40 (13) | 116 (19) |
| share 0.80 | 9.362 | `x11g` | 864 | 9 (2) | 4 (3) | 8 (4) | 41 (12) |
| share 0.80 | 9.362 | `x13c` | 864 | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| both shares | 8.64 | reference | 1728 | 106 (19) | 61 (15) | 12 (5) | 84 (19) |
| both shares | 8.64 | `x11g` | 1728 | 31 (12) | 13 (7) | 1 (1) | 14 (7) |
| both shares | 8.64 | `x13c` | 1728 | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| both shares | 9.362 | reference | 1728 | 92 (20) | 53 (15) | 41 (13) | 137 (19) |
| both shares | 9.362 | `x11g` | 1728 | 9 (2) | 6 (4) | 8 (4) | 52 (12) |
| both shares | 9.362 | `x13c` | 1728 | 0 (0) | 0 (0) | 0 (0) | 3 (1) |

**64 pooled**

| Share | Pitch (um) | Arm | Rows in each of the four | On voxel centres, `A_to_B` | On voxel centres, `B_to_A` | Half way, `A_to_B` | Half way, `B_to_A` |
|---|---|---|---|---|---|---|---|
| share 0.50 | 8.64 | reference | 1152 | 18 (6) | 7 (3) | 4 (1) | 7 (3) |
| share 0.50 | 8.64 | `x11g` | 1152 | 7 (2) | 3 (2) | 0 (0) | 1 (1) |
| share 0.50 | 8.64 | `x13c` | 1152 | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| share 0.50 | 9.362 | reference | 1152 | 8 (4) | 9 (3) | 6 (2) | 23 (7) |
| share 0.50 | 9.362 | `x11g` | 1152 | 0 (0) | 2 (1) | 0 (0) | 13 (4) |
| share 0.50 | 9.362 | `x13c` | 1152 | 0 (0) | 0 (0) | 0 (0) | 3 (1) |
| share 0.80 | 8.64 | reference | 1152 | 116 (24) | 70 (18) | 19 (7) | 103 (23) |
| share 0.80 | 8.64 | `x11g` | 1152 | 30 (13) | 12 (6) | 3 (2) | 16 (9) |
| share 0.80 | 8.64 | `x13c` | 1152 | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| share 0.80 | 9.362 | reference | 1152 | 111 (26) | 53 (16) | 50 (16) | 147 (24) |
| share 0.80 | 9.362 | `x11g` | 1152 | 19 (6) | 10 (6) | 11 (5) | 48 (14) |
| share 0.80 | 9.362 | `x13c` | 1152 | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| both shares | 8.64 | reference | 2304 | 134 (24) | 77 (19) | 23 (7) | 110 (23) |
| both shares | 8.64 | `x11g` | 2304 | 37 (14) | 15 (8) | 3 (2) | 17 (10) |
| both shares | 8.64 | `x13c` | 2304 | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| both shares | 9.362 | reference | 2304 | 119 (26) | 62 (18) | 56 (16) | 170 (24) |
| both shares | 9.362 | `x11g` | 2304 | 19 (6) | 12 (7) | 11 (5) | 61 (14) |
| both shares | 9.362 | `x13c` | 2304 | 0 (0) | 0 (0) | 0 (0) | 3 (1) |
