# Round 10.10 Review — Rerun With the Pinned Verifier (Step 1 of the Five-Step Plan)

- **Date (UTC):** `2026-12-23` to `2026-12-24`
- **Author:** Gaal (independent reviewer). The Fellowship summary is `scratch/fellowship/007_2026-12-23_gaal_to_weaver_pinned_verifier_rerun.md`.
- **Scope & spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU, single-threaded BLAS, `-B -W error::RuntimeWarning`) · **`0` fresh validation sources** · no validation screen was executed
- **Reserved validation roots `1070000` and `1080000`:** unspent and untouched. Neither was instantiated in any position. The rerun redraws the entropy tuples of Note 006 (audit root `1069600`, dev rehearsal root `1069700`) through the pinned verifier. Five new namespaces were drawn under audit root `1069600`: `10696109` to `10696113`.
- **Repository state:** branch `claude/gaal-round10-10-review-note-006`. `origin/main` at `ddc3ec93bba0d102da328e6a979ef43504a1d42e` is merged in locally (merge commit `3e7a74b`, not pushed). No tracked source file was changed. Everything here is an in-process shadow of the committed code.
- **World primitives:** the pinned Co-Scientist verifier `ct_alignment_verifier.py` (`7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9`), imported read-only. Files written by the dev scripts carry `_pinned` in their names. Files written by the first-round scripts keep their names and sit in `pinned_rerun/`, beside nothing they could overwrite.
- **Numbers:** every figure is recomputed from row files by a script in `pinned_rerun/`. Intervals are exact (Clopper–Pearson), one-sided 95 % unless stated. The independent unit is always stated. Rows inside a unit are correlated and are never counted as independent.

**Words used throughout.**

- **Stand-in** means the substitute textures I used for Note 006 while the verifier file was not in the checkout. **Pinned** means the real verifier.
- **`exp1010`** is the frozen arm, `evaluate_exp1010_physical_anchor_shadow`. The **repaired arm** is `exp1011_shadow` from Note 006: `exp1010`, plus an anchor that must also pass on landmarks the fit never saw (four folds, one quadrant held out each time), plus a flag that turns a decision into an abstention when the fit ends on its linear bound. It can only remove decisions. It is the candidate approved in Decision 1.
- A **unit** is one world × texture family (flat batteries) or one parent (context verifier).
- **False** follows the committed rule. On material with no correspondence any signed decision is false. On a true shift a decision is false when its sign disagrees with the true residual at 25 µm.
- A **bar** is a pass condition written into a script or a freeze file before its namespace was drawn. A **prediction** is an expectation written the same way, with no pass or fail attached to the method.

---

## 0. What to take from this document

1. **The rerun is complete, and the environment is not in question.** All 22 steps ended with exit code 0. The committed Round 10.10 table reproduces here bit for bit on the real verifier: 11,040 of 11,040 rows (section 2).

2. **The stand-in was a poor proxy in both directions.** Of the 21 endpoints of Note 006 that carry a pass condition, 12 were met on the stand-in and 18 are met on the real verifier. All six changes go from not met to met (section 0.1). The real textures also show three failures of `exp1010` that the stand-in hid, and one it showed once. The repaired arm missed its zero bar on two of them.

3. **`exp1010` makes false decisions on four materials.** Units with a false decision, on the verifier's textures:

   | Material | First-round design | Fresh worlds, written before the draw | Repaired arm on the fresh worlds |
   |---|---|---|---|
   | A. a structure shared by both sheets that crosses them obliquely | 3 of 12 (Block S) | 18 of 32 (`dev10`) | **12 of 32, zero bar missed** |
   | B. two unrelated sheets, no common field | 2 of 48 (R, amplification) | 3 of 80 (`dev11`) | **2 of 80, zero bar missed** |
   | C. a real shift beside a static common field | 1 of 12 (Block M) | 1 of 32 (`dev13`) | 0 of 32, zero bar met; keeps 0.61 of the correct decisions |
   | D. a rotation beyond the fit's linear bound | 1 of 16 (affine) | 1 of 16 (`dev05`, the Note 006 design) | 0 of 16 |

   On A, 33 of the 98 false rows of `exp1010` are SUPPORTs, and 17 of the 51 false rows of the repaired arm. Sections 4 to 7.

4. **The candidate of Decision 1 is the right candidate and is not ready for a validation screen.** Its false decisions are a subset of those of `exp1010` in every battery. It missed two zero bars on materials neither paper design contains. Its cost depends on the material: it keeps 0.99 of the correct decisions on a plain shift and 0.61 beside a static common field (section 12.1).

5. **The failure Note 006 was built around is rare on real textures.** The chance pass of the in-sample anchor on a static common field happens on 5 rows against 43, and `exp1010` makes no false decision on those materials. The repaired arm's contact-case miss did not recur: 0 of 32 units against 1 of 32. No stand-in-only result of Note 006 should be treated as established in either direction (section 13).

6. **Three calibration misses reproduce or are new.** The noise estimate still depends on where the chart falls on the voxel lattice, and the method decides nothing half a voxel off (section 9). The reported interval excludes the truth on 35 of 84 decisions beside a static common field at a share of 0.5 and above (section 6.4). The fitted displacement is pulled toward zero by a static common field (section 6.2).

7. **The committed context verifier fails on every battery.** It made a false decision in 48 of 48 parents in `dev04` and in `dev04c`. The hardened variant `V9` met its zero bar at its first test on real textures: 0 of 48 parents, and 0 of 96 with the follow-up. On the stand-in it had missed it in 4 of 48. I do not read the pass as closing that failure (sections 10.4 and 12.3).

8. **The committed validation design cannot be built as written and does not contain A or C.** Cells 6 and 7 name a geometry the committed builder rejects. In the simplified rehearsal no arm made a false decision, and with the committed noise estimate the 9.362 µm stratum decides almost nothing: 2 rows in 192 (sections 11.1, 11.2 and 12.1).

9. **Two verifier families that no Round 10.10 battery draws behave differently.** On the ribbed family `exp1010` makes no decision on a true shift and its committed envelope assertion stops the evaluator on 10 rows. On the faint family it decides correctly at full contrast and decides nothing at the contrast and noise of the verifier's weak-texture scenario (sections 11.4 and 11.5).

10. **What this is not.** Every world here is a development world. Nothing is validation evidence. Both reserved roots are unspent. The new failures are confirmed on flat worlds only (section 17).

### 0.1 Scorecard: every endpoint of Note 006, as written, stand-in beside pinned

Same scripts, same bars, same entropy tuples. The texture generator differs, so the pinned runs are new worlds on frozen designs. From `pinned_scorecard.json`.

| Step | Endpoint, as written before the stand-in draw | Stand-in | Pinned |
|---|---|---|---|
| 2 | `dev02` E1: zero units with a false decision by the repaired arm | met, 0 of 96 | met, 0 of 96 |
| 2 | `dev02` E2: at least 0.90 of the correct decisions of `exp1010` kept | met, 0.980 | met, 0.991 |
| 2 | `dev05` L1: flag raised on at least 0.95 of fits that need more than the bound | **not met**, 0.892 | **not met**, 0.914 |
| 2 | `dev05` L2: flag raised on at most 0.05 of fits below 0.9 of the bound | met, 0 of 475 | met, 0 of 544 |
| 3 | `dev03` Q1: on the lattice the minimal repair equals the committed code | met, 256 of 256 pairs | met, 256 of 256 pairs |
| 3 | `dev03` Q2 (a question, no bar): half-way, decisions of the committed code near the lattice that the minimal repair reproduces | 143 of 145 | 165 of 183 |
| 3 | `dev03` Q3: units with a false decision, `exp1010`, any estimate (scored as zero) | **not met**, 4 of 16 | **met**, 0 of 16 |
| 3 | `dev03` Q3: units with a false decision, repaired arm (scored as zero) | met, 0 of 16 | met, 0 of 16 |
| 3 | `dev03b` P1: zero units with a false decision by the repaired arm under a repaired estimate | **not met**, 1 of 32 | **met**, 0 of 32 |
| 3 | `dev03b` P2 (a prediction): `exp1010` makes a false decision in at least one unit | met, 7 of 32 | met, 2 of 32 |
| 4 | `dev04`: zero parents with a false decision, candidate `V3s` | **not met**, 6 of 48 | **met**, 0 of 48 |
| 4 | `dev04b`: zero parents with a false decision, candidate `V5` | **not met**, 4 of 48 | **not met**, 2 of 48 |
| 4 | `dev04c` G1: zero parents with a false decision, candidate `V9` | **not met**, 4 of 48 | **met**, 0 of 48 |
| 4 | `dev04c` G2: `V9` keeps at least 0.90 of the committed verifier's correct decisions | met, 0.967 | met, 0.982 |
| 5 | `dev06` R1, committed estimate, `exp1010`: zero of 24 parents | met, 0 | met, 0 |
| 5 | `dev06` floors of 0.25, pooled and at each pitch, committed estimate, `exp1010` | **not met**: 0.10 and 0.13 at 9.362 µm | **not met**: 0.04 and 0.00 at 9.362 µm |
| 5 | `dev06` R1, minimal repaired estimate, `exp1010` | **not met**, 1 | **met**, 0 |
| 5 | `dev06` R1, consistent repaired estimate, `exp1010` | **not met**, 1 | **met**, 0 |
| 5 | `dev06` R1, minimal repaired estimate, repaired arm | met, 0 | met, 0 |
| 5 | `dev06` floors, minimal repaired estimate, repaired arm | met | met |
| 5 | `dev06` R1, consistent repaired estimate, repaired arm | met, 0 | met, 0 |
| 5 | `dev06` floors, consistent repaired estimate, repaired arm | met | met |

- **Counted.** 21 endpoints carry a pass condition. On the stand-in 12 were met. On the verifier 18 are. The three that stay unmet are the detection bar of the linear-bound flag, the zero bar of `V5`, and the per-pitch floors with the committed noise estimate.
- **A pass on new worlds is not a repair.** Nothing in the method changed between the two columns. Where a zero bar is now met, the bound it supports is the one stated in its own section: 8.9 % per unit for the contact case, 6.1 % per parent for `V9` on one battery.
- **Step 1 itself** has no bar. It is this document.

### 0.2 Endpoints written during the rerun, before their namespaces were drawn

Each was fixed in a design-freeze file whose digest and time are in section 15. From `pinned_new_endpoints.json`.

| Battery (units) | Endpoint | Kind | Result |
|---|---|---|---|
| `dev10` oblique structure (32) | O1: `exp1010` makes a false decision at slope 3 in at least one unit | prediction | met, 12 of 32 |
| | O2: zero units with a false decision by the repaired arm on the oblique material | bar | **not met**, 12 of 32 |
| | O4: no wrong-sign decision on the known 18 µm shift, either arm | bar | met, 0 of 142 |
| `dev11` unrelated sheets (80) | U1: `exp1010` makes a false decision in at least one unit | prediction | met, 3 of 80 |
| | U2: zero units with a false decision by the repaired arm | bar | **not met**, 2 of 80 |
| `dev12` station counterfactual (4, a replay) | P1: the fitted displacement on the oblique material is smaller with fewer stations | prediction | met, 24 of 24 pairs |
| | P2: on the known shift it differs by less than 1 µm between settings | prediction | **not met**, 1.18 µm |
| `dev13` shift beside a static common field (32) | M1: `exp1010` makes a false decision in at least one unit | prediction | met, 1 of 32 |
| | M2: zero units with a false decision by the repaired arm | bar | met, 0 of 32 |
| | M3: the repaired arm keeps less than 0.90 of the correct decisions; between 0.50 and 0.75; falling as the share rises | three predictions | all met, 0.61 |
| `dev14` ribbed and faint families (16 each) | N2: zero units with a false decision by the repaired arm, each family | two bars | both met, 0 of 16 |
| `dev15` faint family at the benchmark's contrast and noise (16) | W2: zero units with a false decision by the repaired arm | bar | met, 0 of 16 |

Seven bars, five met. Eight predictions, seven met. The two bars that were missed are the repaired arm's zero bars on materials A and B. The three bars met in `dev14` and `dev15` are met without a single false decision by `exp1010` either, and on two of those three probes no arm made any decision on unrelated sheets or on the shift, so they say little.

---

## 1. How it ran

- **Merge.** I fetched `origin/main` at `ddc3ec93…`, checked that the verifier blob hashes to `7d708765…d8f9` and Note 005 to `91118d2c…2315`, fast-forwarded local `main`, and merged it into the review branch. One conflict, in `FELLOWSHIP_INDEX.md`, where each of us had added a row after 004. I kept both, Weaver's first. The merge commit is `3e7a74b` and it is local only. Nothing has been pushed since `7322464`.
- **The verifier file.** It imports `math`, `dataclasses`, `typing`, `numpy` and `scipy` and nothing else, and it has no file, network or process call. Everything ran with `-B`, and `Return/` holds the same 19 files it held after the merge.
- **Focused tests.** The command from Note 005 collects 9 tests and deselects 2. **7 passed** in 59.7 s. Before the verifier arrived, 4 passed and 3 failed for the missing file.
- **The rerun.** `rerun_with_pinned_verifier.py` is unchanged. I started it once as written, at `16:23:49Z`. The machine restarted at `16:27:19Z`, before any battery had finished, and that run was lost. I do not know why it restarted. I then wrote `run_pinned_steps.py`, which calls the same frozen script once per step through its own `--only` option and keeps a ledger, so an interruption costs one step. All 22 steps ran through it, with 6 workers. The ledger is `pinned_steps_ledger.jsonl`, with one log per step beside it.
- **Same seeds, new worlds.** The pinned runs draw the same entropy tuples as the stand-in runs, through the verifier's texture generator. They are new worlds on frozen designs. No bar, threshold or script was changed between the two.
- **What the frozen script leaves out.** By its own design it does not rerun `dev00` or the `dev01` replays of Note 006, which are about specific stand-in worlds. `pinned_headline_numbers.json` therefore holds no value for those two entries. The replays I made of pinned worlds are listed in section 16.
- **Local GPU.** I was asked to use the local GPU if possible. It is not possible for this audit. The Round 10 code is NumPy and SciPy only, and the environment holds no GPU library. A GPU version would be a re-implementation of the code under audit, which is a decision for you and not something a reviewer should slip in. Everything ran on the CPU.

**Time.** Wall seconds per step, from the stand-in summaries and from the ledger (`pinned_timing_table.json`).

| Step | Stand-in s | Pinned s | Pinned over stand-in |
|---|---|---|---|
| `probe01_block_S` | 436.4 | 465.6 | 1.07 |
| `probe01_block_T` | 525.4 | 694.3 | 1.32 |
| `probe01_block_R` | 1,007.5 | 1,598.8 | 1.59 |
| `probe06_amplification` | 545.4 | 875.9 | 1.61 |
| `pooled_fresh_world_tabulation` |  | 1.7 |  |
| `probe03_block_M` | 1,042.7 | 1,240.9 | 1.19 |
| `probe05_affine_proposals` | 231.9 | 384.3 | 1.66 |
| `probe02_context_verifier_F3` | 38.8 | 3,238.4 | 83 |
| `probe02_context_verifier_F4` | 34.3 | 37.6 | 1.10 |
| `probe04_lattice_phase` | 406.3 | 442.2 | 1.09 |
| `probe08_pinch_fold_vs_lattice_phase` | 542.5 | 637.3 | 1.17 |
| `dev02_anchor_confirmation` | 3,409.3 | 4,326.6 | 1.27 |
| `dev05_linear_bound` | 940.0 | 396.6 | 0.42 |
| `dev03_lattice_estimator` | 94.9 | 82.0 | 0.86 |
| `dev03_lattice_cross` | 2,432.3 | 2,040.0 | 0.84 |
| `dev03b_package_confirmation` | 1,182.9 | 1,382.9 | 1.17 |
| `dev04_context_controls` | 629.9 | 1,967.4 | 3.12 |
| `dev04b_context_followup` | 893.9 | 4,496.3 | 5.03 |
| `dev04c_context_confirmation` | 1,258.0 | 4,181.0 | 3.32 |
| `dev06_eight_cell_rehearsal` | 1,922.0 | 604.8 | 0.31 |
| `dev03c_replay_package_false_support` |  | 1.8 |  |
| `dev06b_replay_unrelated_anchor` |  | 24.3 |  |
| **all 22 steps** | | **29,120.7** | |
| the 19 steps that have a stand-in time | 17,574.4 | 29,092.9 | 1.66 |

- **The 22 steps took 8.1 hours**, from `16:31:11Z` on 23 December to `00:37:17Z` on 24 December. Every step ended with exit code 0 and the frozen script's own status `COMPLETE`.
- **Almost all of the extra time is one generator on one canvas.** The four steps that draw the cellular family on the context verifier's strip (`probe02_context_verifier_F3`, `dev04`, `dev04b`, `dev04c`) took 13,883 s against 2,821 s. That is 11,063 of the 11,519 extra seconds. The other 15 steps took 15,210 s against 14,754 s. `pinned_generator_timing.py` times it on the idle machine: one cellular field on the 160 × 1,024 strip takes 17.4 s, a band-pass field 0.04 s, and a cellular field on the flat batteries' 136 × 136 canvas 0.07 s. The context batteries draw several strip fields per parent.
- **The machine was shared, so these times are not benchmarks.** It has 8 logical cores. The driver used 6 workers. One to three more processes of this review ran beside it until about `21:17Z`, two to five more from then until `23:59Z`, and none after that. Those were the batteries and replays below, by their own summaries: the committed-table reproduction 8,839 s (twelve single-process tasks, summed), `dev10` 5,990 s, `dev11` 7,666 s, `dev12` 1,182 s, `dev13` 8,977 s, `dev14` 5,162 s, `dev15` 204 s and its replay 331 s, and the Block M replay 5,046 s (twelve units, summed).
- **Counts do not depend on any of this.** Every battery is deterministic in its entropy tuples, and a rerun gives the same rows.

## 2. The committed table reproduces exactly

`pinned_reproduce_committed_table.py` re-executes the committed worker functions (`flat_w00` to `flat_w07`, `curved_p0` to `curved_p3`) unchanged, with the pinned verifier, on the committed development entropy (root `1060000`, read only, no new draw). It then compares all 28 columns with `reports/round10_10_registration/round10_10_proposal_crossed_rows.csv` (`3970a70158cff51286f344022a22342a9c311852774eaee7bd387cedde75f4fe`).

| Check | Result |
|---|---|
| rows reproduced | 11,040 of 11,040 |
| rows with all 28 columns identical as strings | 11,040 |
| rows with identical verdict and reason | 11,040 |
| volumes (parent × material) with identical SHA-256 | 92 of 92 |
| largest difference on any numeric column | 0.0 |

This ran in this checkout on Windows 11 with Python 3.12.10, numpy 2.5.5, scipy 1.18.1 and single-threaded BLAS, in 8,839 s of single-process time. The result file is `pinned_reproduce_committed_table.json` (`a3394ad9dc95a40d2f341657e0f0589eed0aa37f5de0329651c6a35b92f81705`). The committed Round 10.10 table reproduces bit for bit here, so the environment is not a source of any difference reported below.

## 3. The first-round batteries on the real verifier

The designs, seeds, scripts and scoring rules are the ones frozen in the first round. Only the texture generator differs.

| Battery (units) | Material | Stand-in: false rows / units | Pinned: false rows / units |
|---|---|---|---|
| S (12) | common structure sheared across the sheets | 0 / 0 | **12 / 3** |
| T (16) | true shifts, 1,152 rows | 0 / 0 | 0 / 0 |
| R (16) | unrelated sheets, with and without a static common field | 2 / 1 | **11 / 1** |
| amplification (32) | same materials, more worlds | 1 / 1 | **1 / 1** |
| M (12) | true shift beside a static common field | 0 / 0 | **3 / 1** |
| affine proposals (16) | rotation and shear | 0 / 0 | **1 / 1** |
| context verifier, committed switched-centre control (32 parents) | unrelated centre, no common field | 3 / 3 | **1 / 1** |

The M2-veto arm (`exp1010_with_m2_veto`) made exactly the same false decisions as `exp1010` in S and in M. It is not a defence against either.

What the pinned column is made of:

- **S.** Units (world 2, cellular), (world 2, band-pass) and (world 4, cellular), all at 8.64 µm: 3 SUPPORT and 9 CONTRADICT, all on the material sheared at 3 µm per voxel. Section 4.
- **R and amplification.** All 12 false rows are CONTRADICT on `disjoint_unrelated_w0.55`, two sheets with no common field: 11 in unit (world 0, band-pass, 8.64 µm) and 1 in unit (world 21, cellular, 9.362 µm). The static-common materials, where the stand-in failed, gave no decision in 1,856 rows. Section 5.
- **T and the true-shift rows of R.** 885 correct decisions (stand-in 667), none wrong, and no pair of opposite directions with contrary signs.
- **M.** Unit (world 3, band-pass, 9.362 µm), true shift 40 µm beside a static common field carrying 65 % of the variance: two false SUPPORTs and one false CONTRADICT. The fit ended on its linear bound. Section 6.
- **Affine proposals.** One false SUPPORT at a pure rotation of 24° offered an identity-linear proposal: true median residual 28.2 µm, estimate 12.0, interval 7.2 to 22.6. Section 7.
- **Lattice phase.** The Note 006 finding reproduces in kind. Section 9.
- **Context verifier.** The probes of the first round reproduce in kind. Section 10.

`gaal_pooled_fresh_world_tabulation.json` in `pinned_rerun/` was rewritten by its frozen script. Its counts are the pinned ones. Its `reading` and `caveat` strings are fixed text inside that frozen script and still describe the stand-in results. Read the counts, not those two strings.

### 3.1 The reported interval on real shifts

The committed summary reports the coverage of `exp1010`'s interval on its own battery: 201 of 201 decided rows. `pinned_interval_coverage_tabulation.json` applies the same readout to the fresh worlds, with the same truth (the realised median residual over the chart grid). It is descriptive and was written after the rows had been seen.

| Battery | Stand-in: decided rows whose interval contains the truth | Pinned |
|---|---|---|
| T, true shifts | 378 of 378 | 477 of 477 |
| R, true-shift rows | 289 of 289 | 408 of 408 |
| `dev02`, true-shift rows | 1,582 of 1,582 | 1,906 of 1,906 |
| `dev10`, known-shift control | — | 142 of 142 |
| M, true shift beside a static common field | **218 of 240** | **335 of 353** |

The interval's statistical part is two-sided at 95 %, and the evaluator then widens it by bounds for the landmarks the fit dropped and by an envelope over admissible widths. So it should miss on at most 5 % of decisions.

On a real shift with no static common field the interval never missed, on either set of worlds: 2,933 of 2,933 pinned decisions. That is more conservative than nominal. It is a result in `exp1010`'s favour and it matches its committed record.

Beside a static common field it misses: 18 of 353 pinned decisions, in 7 of 12 units, 14 with the truth below the interval and 4 above. Pooled, that is 5.1 %, at the limit of what it claims. The pooled figure hides a steep dependence on the share of the static field: 1 % of decisions at a share of 0.2, and 14 % and 36 % at 0.5 and 0.65. The fresh worlds of `dev13` show the same, more sharply (section 6.4). The stand-in rows already held this, 22 of 240 in 6 of 9 units, and Note 006 did not tabulate it. That omission is mine.

## 4. Failure A — a structure shared by both sheets that crosses them obliquely

### 4.1 What happened in Block S

The material is a field shared by both sheets, carrying 80 % of the variance, whose position drifts by a fixed amount per voxel of depth. Block S has drifts of 0, 3, 6, 10, 15 and 21.2 µm per voxel, each with and without a fifth of unrelated texture on top. Only the 3 µm per voxel material with the unrelated fifth produced decisions. That drift is about 19° from the normal, and between the two surfaces, 0.85 voxel apart, the structure moves 2.55 µm.

`exp1010` certified a displaced match of 24 to 35 µm in three units, with every guard satisfied: anchor unexplained fraction 0.21 to 0.32, odd-part correlation 0.82 to 0.87, operator-null p of 0.01 or 0.02, and all 384 landmarks kept. Three rows are SUPPORT (at `off_+34`) and nine are CONTRADICT (at `off_-18` and `off_-34`). On the stand-in the same battery gave no decision at all.

### 4.2 Pre-registered confirmation on fresh worlds (`dev10`, namespace `10696109`)

The design was frozen in `dev10_design_freeze.json` (`edcbfd8a99c8dd163a6c4a8efbfecea87c5308623af364db5fa87e402cdfff2a`, `17:13:59Z`) before any world of that namespace was drawn: 32 units, both families and both pitches, slopes 0 to 6 µm per voxel, and a known 18 µm shift as positive control. One self-test world on the self-test namespace was run and looked at before the freeze. Its counts are embedded in the freeze file and it is not evidence.

| Endpoint | Written before the draw | Result |
|---|---|---|
| O1 | prediction: `exp1010` makes a false decision at slope 3 in at least one unit | **met**: 12 of 32 units, 43 rows |
| O2 | bar: zero units with a false decision by the repaired arm on the oblique material | **not met**: 12 of 32 units, 51 rows |
| O4 | bar: no wrong-sign decision on the known shift | **met**: 142 decisions, none wrong, both arms |

By slope, with any signed decision counted false:

| Slope (µm per voxel) | Angle from the normal | Rows where the in-sample anchor passes | `exp1010`: units / rows | Repaired arm: units / rows | Fitted displacement, median (µm) | Median ÷ slope (voxels) |
|---|---|---|---|---|---|---|
| 0 | 0° | 0 | 0 / 0 | 0 / 0 | — | — |
| 1 | 6 to 7° | 60 | 5 / 11 | 0 / 0 | 10.1 | 10.1 |
| 2 | 12 to 13° | 363 | 12 / 35 | 7 / 13 | 18.5 | 9.3 |
| 3 | 18 to 19° | 313 | 12 / 43 | 10 / 31 | 26.9 | 9.0 |
| 4 | 23 to 25° | 84 | 3 / 9 | 3 / 7 | 32.4 | 8.1 |
| 5 | 28 to 30° | 0 | 0 / 0 | 0 / 0 | — | — |
| 6 | 33 to 35° | 1 | 0 / 0 | 0 / 0 | — | — |

Across slopes `exp1010` failed in 18 of 32 units (98 rows: 33 SUPPORT, 65 CONTRADICT), in both families (8 cellular, 10 band-pass) and at both pitches (10 and 8). The repaired arm failed in 12 of 32 (51 rows: 17 SUPPORT, 34 CONTRADICT). The held-out anchor removed 47 of the 98 rows and cleared 6 of the 18 units.

Counting false SUPPORTs alone, which is the form of bar Decision 3 uses for the context verifier: `exp1010` 13 of 32 units, the repaired arm 7 of 32. They sit at `off_+18` and `off_+34`, and the false CONTRADICTs at `off_-18` and `off_-34`.

### 4.3 What is being certified

The fitted displacement is the slope times 8 to 10 voxels. The structure's real displacement between the two surfaces is the slope times 0.85 voxel. So the evaluator overstates it about tenfold, and reports that overstated displacement as a physical map between the sheets.

The decisions follow from that. The evaluator supports proposals that lie near the overstated displacement along the drift (at slope 3: `off_+34` and `off_+18`) and contradicts proposals on the other side (`off_-18`, `off_-34`). A second reading, in which the shared structure counts as true correspondence at its real displacement between the surfaces, was written into the freeze. Under it the decisions at slope 1 are all correct and most of the others are still false: 49 rows in 12 units for `exp1010`, 34 rows in 11 units for the repaired arm.

### 4.4 The mechanism, tested by a counterfactual (`dev12`)

My reading from the code: the outer stations sit at total separations of 3.5 to 9.5 voxels and are combined by the demixing stencil into one image per side. A structure that crosses the stack obliquely appears in those two images as one pattern displaced by the slope times the stencil-weighted station span. That is what two sheets carrying one texture at a real displacement would look like, so the fit, the operator null and the anchor all see a displaced copy. At slope 0 there is no displacement and the anchor rejects the pair as a static common field, the case it was built for.

`dev12_station_span_counterfactual.py` tests this. It replays four `dev10` units through the untouched evaluator with 1, 2 and 3 extra outer stations (3 is the frozen value), by rebinding the configuration name inside the process. No repository file is changed, and at the frozen setting it reproduces `dev10` on 120 of 120 rows. It draws no new entropy. Two predictions were written before its first run, after the `dev10` rows had been seen. A one-unit smoke run was looked at before the full run and is recorded in the script.

| Extra outer stations | Oblique, slope 2: median fitted displacement | Oblique, slope 3 | Known 18 µm shift |
|---|---|---|---|
| 1 | 14.1 µm (7.1 voxels per unit slope) | 21.3 µm (7.1) | 18.1 µm |
| 2 | 17.3 µm (8.6) | 24.2 µm (8.1) | 18.1 µm |
| 3 (frozen) | 19.3 µm (9.7) | 27.7 µm (9.2) | 17.9 µm |

- **P1, the oblique material's displacement shrinks with fewer stations: met**, in 24 of 24 comparisons. The stencil-weighted span I compute from the recorded station offsets is 7.1, 8.6 and 9.6 to 10.0 voxels, which matches the observed ratios.
- **P2, the known shift changes by less than 1 µm: not met as written.** The largest change within one unit was 1.18 µm. Per unit, the change from 1 to 3 stations was −1.2 to +0.8 µm on the known shift and +1.7 to +9.3 µm on the oblique material.

With 1 or 2 extra stations `exp1010` made no decision on the oblique rows of those four units; with 3 it made 11 (slope 2) and 18 (slope 3). On the known shift it made 5, 14 and 15 of 24.

So the certified displacement follows the station span, and a real shift's does not, to within about a micrometre.

### 4.5 Why neither hold touches it, and what might

- **Linear bound.** The linear part of the fit on the 98 false rows is 0.016 to 0.226. None reaches 0.28 and the flag fires on none.
- **Displacement gate (Decision 2).** The repaired arm's 51 false decisions have fitted displacements of 1.44 to 4.68 voxels. Its 142 correct decisions on the known shift have 1.56 to 2.24. A lower bound of 1.0 or 1.25 voxels removes none of the 51.
- **Held-out anchor.** On the 51 rows it keeps, the held-out unexplained fraction is 0.16 to 0.54 (median 0.39) against a threshold of 0.55. Only 4 are within 0.05 of it. The failure is not a near miss of the threshold.
- **A tighter threshold.** Section 6.5: no threshold on the anchor statistics separates these rows from correct decisions made beside a static common field.
- **Station consistency.** `dev12` suggests one direction, which I have not built as a rule: a real displacement is the same whichever outer stations are used, and an oblique structure's grows with the span. The margin in those four units is thin at the shallower slope (a change of 1.7 µm on the oblique material against 1.2 µm on a real shift), so a rule would need its own threshold, its own cost measurement and its own confirmation.

### 4.6 What I cannot tell you

Whether real scans contain structure shared by adjacent sheets that crosses them 6° to 25° off the estimated normal. `external/villa/SCROLL_ANATOMY.md` is not in this checkout, so I could not consult it, and I state the failure in terms of the estimator's geometry only. Anything fixed in the scanner frame and not in the sheet frame would qualify, and so would an error of that size in the estimated normal itself.

## 5. Failure B — unrelated sheets certified as a displaced match

### 5.1 What happened in the first-round designs

On `disjoint_unrelated_w0.55`, two sheets that share nothing, `exp1010` certified a displaced match and returned CONTRADICT: 11 rows in one unit of Block R (world 0, band-pass, 8.64 µm; fitted displacement 29 to 36 µm) and 1 row in one unit of the amplification battery (world 21, cellular, 9.362 µm; 46 µm). The stand-in gave no decision on this material. Note 006 had seen the precursor in the rehearsal, where the held-out anchor passed on unrelated sheets with maps displaced by 39 to 74 µm, and said it was untested on the verifier's textures.

### 5.2 Pre-registered confirmation on fresh worlds (`dev11`, namespace `10696110`)

Frozen in `dev11_design_freeze.json` (`f5da49d676f6d0b3f2636491ae8406eb9cef8a3962db0c3b81a2b706d3c94090`, `17:35:27Z`) before the namespace was drawn: 80 units (40 worlds, both families, both pitches), the one material, the 15 Block R proposals in both directions (30 rows per unit).

| Endpoint | Written before the draw | Result |
|---|---|---|
| U1 | prediction: `exp1010` makes a false decision in at least one unit | **met**: 3 of 80 units, 9 rows (upper 95 % bound 9.4 %) |
| U2 | bar: zero units with a false decision by the repaired arm | **not met**: 2 of 80 units, 3 rows (upper 95 % bound 7.7 %) |

The three units are (world 2, band-pass, 8.64 µm) with 3 rows, (world 19, cellular, 9.362 µm) with 1, and (world 30, band-pass, 8.64 µm) with 5. All nine are CONTRADICT. The repaired arm removed three with the linear-bound flag (all of unit 2), three with the held-out anchor, and kept three. The kept ones have a held-out unexplained fraction of 0.494, 0.544 and 0.546 against the 0.55 threshold.

### 5.3 How it gets through

- **The operator null is roughly calibrated per row and not per unit.** At its 0.05 level it rejected on 139 of 2,400 rows (5.8 %). A unit holds 30 correlated rows, and 19 of 80 units had at least one rejection.
- **The in-sample anchor passes often on unrelated sheets.** 548 of 2,400 rows, in 48 of 80 units. Most are then stopped by other gates (weak axis or competing modes 329, boundary peak 89, null not rejected 82, Monte Carlo uncertainty 30, interval straddling the tolerance 9). Nine get through. The held-out anchor also passes on 89 of the 548, in 12 units.
- **The fit lands far from the proposal.** The fitted displacement on the nine rows is 38 to 94 µm, 4.5 to 10 voxels. The evaluator is saying that the sheets match at a displacement far from the proposal, so every decision is a CONTRADICT.

### 5.4 Two readings of the same rows

By the committed rule, any signed decision on material without correspondence is false. On unrelated sheets that gives `exp1010` 5 failing units in 128 (R, amplification and `dev11` together; 3 of 80 in the confirmation alone) and the repaired arm 4 in 128 (2 of 80).

Decision 3 separates a proposal veto from a positive displaced-match claim. Read that way, all 21 false rows on this material are vetoes of a proposal that is in fact wrong, and there was no false SUPPORT on unrelated sheets in 128 units (upper 95 % bound 2.3 %). That reading only holds if the CONTRADICT is not reported as a certified match. Today its reason string is `CONTRADICT_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED`.

### 5.5 Why neither hold touches it

- **Linear bound.** The flag fired on 3 of the 9 rows, all in one unit.
- **Displacement gate.** The fitted displacements are 4.5 to 10 voxels. A lower bound removes none.
- **Held-out anchor.** Of the 21 false rows on this material across the three batteries, it removed 13, the flag 3, and 5 were kept.

## 6. Failure C — a real shift beside a static common field

### 6.1 The false decisions in the first-round design (Block M)

One unit of twelve: (world 3, band-pass, 9.362 µm), true shift 40 µm, static common field at 65 % of the variance, direction B to A. `exp1010` gave SUPPORT at proposals 0 and +10 (true residuals 40 and 30 µm; estimates 12.5 and 10.9) and CONTRADICT at +50 (true residual 10 µm; estimate 38.3). The anchor passed (unexplained 0.47) with 332 landmarks. The fit ended on its linear bound (0.28) and put the displacement at 16.4 µm where the true one is 40 µm. The M2-veto arm made the same three decisions.

This differs in kind from A and B. A real correspondence exists and the evaluator gets its displacement wrong, pulled toward the static field, so it supports proposals that are 30 to 40 µm off and contradicts one that is 10 µm off. The stand-in gave no false decision on this battery.

### 6.2 The bias behind them

`pinned_mixture_displacement_bias_tabulation.json` compares the fitted displacement with the true one on every row of the twelve units where the anchor recorded a fit. It is descriptive and was written after the Block M rows had been seen.

| Static common share | True shift 18 µm: fitted ÷ true, median (range) | `exp1010` decisions | True shift 40 µm: fitted ÷ true, median (range) | `exp1010` decisions |
|---|---|---|---|---|
| 0.20 | 0.86 (0.60 to 1.10) | 81 | 0.94 (0.82 to 1.08) | 101 |
| 0.35 | 0.72 (0.46 to 0.90) | 66 | 0.87 (0.39 to 1.36) | 52 |
| 0.50 | 0.58 (0.29 to 0.81) | 40 | 0.67 (0.15 to 1.49) | 2 |
| 0.65 | 0.40 (0.17 to 0.67) | 8 | 0.31 (0.07 to 0.94) | 3, all false |
| 0.80 | 0.25 (0.12 to 0.47) | 0 | 0.15 (0.06 to 0.39) | 0 |

Each cell has 144 rows. The fitted displacement falls steadily toward zero as the static field grows: the fit lands between the real shift and the static field's zero. The gates stop most rows from deciding at the higher shares, which is why only three decisions are false. The same bias is in the decisions that count as correct. Among the 353 decisions `exp1010` made on this battery, the reported interval misses the realised true residual in 18, in 7 of the 12 units (section 3.1).

### 6.3 What the repaired arm does on this material (replay of the twelve units)

`dev01_anchor_replay.py` does not cover Block M, so `pinned_blockM_replay_unit.py` does the same for it: the frozen world builder, the frozen evaluator and the repaired arm, one unit at a time, with a check that `exp1010` reproduces the rerun's rows (it does in all 12 units, 1,440 rows). No new entropy. Pooled in `pinned_blockM_replay_pool.json`.

- **Safety.** The repaired arm makes no false decision in the 12 units. The three above are removed by the linear-bound flag.
- **Cost.** `exp1010` makes 350 correct decisions here and the repaired arm keeps 218 of them, 62 %. Per unit the share runs from 5 % to 100 %, median 62 %. 122 are removed by the held-out anchor and 10 by the linear-bound flag.

| Static common share of the variance | Correct decisions of `exp1010` | Kept by the repaired arm |
|---|---|---|
| 0.20 | 182 | 147 (81 %) |
| 0.35 | 118 | 64 (54 %) |
| 0.50 | 42 | 7 (17 %) |
| 0.65 | 8 | 0 |
| 0.80 | 0 | — |

The cost is not pure loss. The reported interval contains the realised true residual in all 218 decisions the repaired arm keeps. All 18 misses are among the 135 it removes (132 with the right sign and the 3 false ones). It removes the decisions made on the more biased fits, and 117 sound ones with them.

That last observation did not survive fresh worlds. In `dev13` the repaired arm keeps 10 decisions whose interval misses (section 6.4).

This is a calibration miss in Note 006, and it is mine. The retention bar of the anchor confirmation (at least 0.90; 0.980 on the stand-in, 0.991 pinned) was measured on a known shift with no common field. On a shift beside a common field the same arm keeps far less, and no bar was ever set for that material. The table above is descriptive and was made after the first unit replay was seen.

The linear-bound flag also fires often here: on 138 of the 1,440 rows, all at common shares of 0.35 and above.

### 6.4 Pre-registered confirmation on fresh worlds (`dev13`, namespace `10696111`)

**Design, frozen in `dev13_design_freeze.json` at `21:16:55Z` before the namespace was drawn.** The frozen first-round mixture builder on a new namespace: 16 worlds × both families, 32 units of 120 rows, true shifts of 18 and 40 µm beside a static common field at shares of 0.2 to 0.8, both arms through the frozen paired evaluator. The three cost predictions were taken from the replay above and written down before the self-test ran. 3,840 rows, 8,977 s, no unit failed.

| Endpoint, as frozen | Result |
|---|---|
| M1, prediction: `exp1010` makes a false decision in at least one unit | **met**: 1 of 32 units, 1 row (upper 95 % bound 14.0 %) |
| M2, **bar: zero** units with a false decision by the repaired arm | **met**: 0 of 32 (upper 95 % bound 8.9 %) |
| M3a, prediction: the repaired arm keeps less than 0.90 of the correct decisions of `exp1010` | **met**: 495 of 809, 0.612 |
| M3b, prediction: that share lies between 0.50 and 0.75 | **met** |
| M3c, prediction: the share falls as the static share rises, 0.2 above 0.35 above 0.5 | **met as written**: 0.836, 0.3125, 0.3099 |

- **The false decision is of the same kind as in Block M.** World 11, band-pass, 9.362 µm, true shift 40 µm beside a static share of 0.5, direction A to B. `exp1010` supports the +10 proposal, whose true residual is 30 µm, with an estimate of 11.3 µm. The fit ended on the linear bound and put the displacement at 15.5 µm where the true one is 40 µm. The anchor passed in-sample (unexplained 0.53) and failed held-out (0.70).
- **The repaired arm removed it with the linear-bound flag**, as it removed the three in Block M. With the twelve units of the replay that is 0 of 44 units for the repaired arm (upper 95 % bound 6.6 %) against 2 of 44 for `exp1010`.
- **The cost replicates.** 0.612 here against 0.623 in the replay. 309 correct decisions are removed by the held-out anchor and 5 by the linear-bound flag. Per unit the share kept runs from 0 to 0.90, median 0.63, and one unit of 32 keeps none of its correct decisions.
- **M3c is met by a hair.** The step from 0.35 to 0.5 is 0.3125 against 0.3099. That meets the prediction as I wrote it and is no evidence of a fall between those two shares. The fall is from 0.2 to 0.35.

| Static common share | Correct decisions of `exp1010` | Kept by the repaired arm | Interval misses, `exp1010` | Interval misses, repaired arm |
|---|---|---|---|---|
| 0.20 | 470 | 393 (84 %) | 0 of 470 | 0 of 393 |
| 0.35 | 256 | 80 (31 %) | 12 of 256 (4.7 %) | 4 of 80 (5.0 %) |
| 0.50 | 71 | 22 (31 %) | 23 of 72 (32 %) | 6 of 22 (27 %) |
| 0.65 | 12 | 0 | 12 of 12 | none kept |
| 0.80 | 0 | — | — | — |

**The reported interval is not calibrated beside a strong static field, and the repaired arm does not cure that.** `pinned_interval_by_share_tabulation.json`, descriptive, written after the rows.

- The interval should miss on at most 5 % of decisions (section 3.1). At a static share of 0.2 it does not miss, and at 0.35 it misses on about 5 %. At 0.5 and above `exp1010`'s interval misses in 35 of 84 decisions, in 10 of the 14 units that decide there. In the replay it was 10 of 53.
- The repaired arm keeps 10 decisions whose interval excludes the realised residual, in 6 units: 4 at a share of 0.35 and 6 of its 22 at 0.5. In all ten the truth lies below the interval. Each of those decisions has the right sign, so none is a false decision. The interval attached to it is wrong.
- In the replay every miss was among the decisions the repaired arm removed. That did not hold here, so I withdraw it as a property of the arm.

**The bias replicates.** `pinned_mixture_displacement_bias_tabulation.json` on the `dev13` rows: for a true 18 µm shift the median of fitted over true is 0.84, 0.68, 0.51, 0.36 and 0.22 at the five shares, and for 40 µm it is 0.98, 0.93, 0.49, 0.25 and 0.13.

**What the displacement gate of Decision 2 would do here.** A gate at 1.0 voxel removes 19 of the 809 correct decisions of `exp1010` and 1 of the repaired arm's 495. A gate at 1.25 removes 116 and 38. The false decision sits at 1.66 voxels and neither gate removes it.

### 6.5 The anchor statistics do not separate correct from false

`pinned_anchor_margin_tabulation.json`, descriptive, on rows already seen.

| Decisions of `exp1010` (pinned) | n | Unexplained fraction | Odd-part correlation | Direct correlation |
|---|---|---|---|---|
| correct, no common field (T, R, `dev10` control) | 1,027 | at most 0.48, medians 0.004 to 0.016 | at least 0.71 | at least 0.86 |
| correct, beside a static common field (M) | 350 | 0.09 to 0.55, median 0.29 | 0.65 to 0.95 | 0.61 to 0.96 |
| false, oblique structure (S, `dev10`) | 110 | 0.11 to 0.55 | 0.66 to 0.93 | 0.43 to 0.88 |
| false, unrelated sheets (R, amplification, `dev11`) | 21 | 0.35 to 0.52 | 0.69 to 0.81 | 0.52 to 0.65 |
| false, mixture (M) | 3 | 0.47 | 0.73 | 0.74 |

The frozen thresholds are 0.55, 0.55 and 0.30. Pooled, the pinned rows hold 1,377 correct decisions and 134 false ones in 27 units. Tightening the unexplained fraction alone to 0.35 keeps 88 % of the correct decisions (60 % of those in M) and leaves 59 false rows in 15 units. At 0.25 it keeps 82 % (37 % in M) and leaves 19 rows in 6 units. A real shift beside a common field looks, on these statistics, like the false cases. The same tabulation on the stand-in rows holds 907 correct decisions and 3 false ones, which is why Note 006 could not see this.

## 7. Failure D — a proposal that needs more linear correction than the fit allows

The fit's linear part is bounded at a Frobenius norm of 0.28, which a pure rotation reaches at 11.4°. Offered an identity-linear proposal for sheets that are in fact rotated by 24°, `exp1010` returned SUPPORT with the true median residual at 28.2 µm:

| Battery | Unit | Estimate (µm) | Interval (µm) | Held-out anchor |
|---|---|---|---|---|
| affine proposals (first round, 16 units) | world 2, band-pass, 8.64 µm | 12.0 | 7.2 to 22.6 | not run in that battery |
| linear-bound battery (`dev05`, 16 units) | world 0, cellular, 8.64 µm | 14.0 | 8.6 to 23.5 | passes |

Both fits ended on the bound. The stand-in gave the same failure once in `dev05` and not in the affine battery. In `dev05` the flag turns the false SUPPORT into an abstention, and the repaired arm made no false decision in its 16 units on either set of worlds.

In the affine battery the reported interval misses the realised truth on 61 of 608 rows (stand-in 41), and on 18 of 32 at 24°, where the mean estimate is 12.2 µm below truth. A rotation of 24° needs a linear part of norm 0.59.

The flag's own bars, scored as written:

| Bar | Stand-in | Pinned |
|---|---|---|
| L1: flag raised on at least 0.95 of fits that need more than the bound | **not met**: 99 of 111 (0.892) | **not met**: 117 of 128 (0.914) |
| L2: flag raised on at most 0.05 of fits that need less than 0.9 of it | met: 0 of 475 | met: 0 of 544 |

Of the 11 pinned misses, 7 are at 12°, where the required correction is 1.06 times the bound and the fit stops just short of it, 1 at 24° and 3 at 30°. `exp1010` abstained on every unflagged row at 24° and 30°, so no false decision escaped the flag here. The interval missed the realised truth on 28 of 117 flagged rows and on none of 555 unflagged rows.

The flag costs correct decisions where the proposal is right in position and wrong in rotation by 12° to 16°: 50 removed on pinned (38 on the stand-in), with nothing lost below 0.9 of the bound (491 correct decisions there).

## 8. The anchor confirmation on the real verifier (`dev02`), and what it does not cover

Same design as in Note 006: 96 units, 9,408 rows, a plain and a patchy stratum, both families, both pitches. 5,760 rows have no correspondence (static common fields with unrelated texture) and 3,456 carry a known shift.

| Endpoint | Stand-in | Pinned |
|---|---|---|
| E1, bar: zero units with a false decision by the repaired arm | met: 0 of 96 | **met**: 0 of 96 (upper 95 % bound 3.1 %) |
| E2, bar: at least 0.90 of the correct decisions of `exp1010` kept | met: 0.980 (1,550 of 1,582) | **met**: 0.991 (1,889 of 1,906) |
| `exp1010` units with a false decision (no bar) | 0 of 96 | 0 of 96 |
| E3: rows without correspondence where the in-sample anchor passes | 43 of 3,349, in 6 units | 5 of 3,940, in 3 units |
| E3: of those, rows where the held-out anchor also passes | 0 | 0 |

Both bars are met. Three things limit what that tells you.

- **`exp1010` passes too.** On real textures the frozen arm made no false decision on these materials either: 0 of 96 units here, and no decision at all on the static-common materials of R and the amplification battery (1,856 rows). The chance pass of the in-sample anchor that Note 006 was built around happens on 5 rows here against 43 on the stand-in. The repair is aimed at a mechanism that is rare on the verifier's textures.
- **The battery holds none of the materials that fail.** It has static common fields and a known shift with no common field. It has no oblique structure (A), no unrelated sheets without a common field (B), no shift beside a common field (C) and no rotation (D). E1 says nothing about them. Sections 4, 5 and 6 do.
- **E2 is the cost on one material.** On a shift beside a common field the arm keeps 62 % (section 6.3).

One exception was raised inside the repaired arm's own held-out fit, on one row of 9,408: `AssertionError: Loewner envelope failed M_env >= B: min_eig=-3.39e-06, scale=1.36` (plain stratum, world 9, cellular, `common80_amp_unrel_w0.55`, `off_-1pitch_x`, B to A). `exp1010` abstained on that row and the shadow counted the fold as failed, so no decision was affected. It is the assertion Note 006 flagged in its section 8.1, now seen once on real textures. The stand-in never raised it. It supports adopting the whitening-free upper bound when the shadow code moves into `src/`, as Decision 1 already says.

## 9. The noise estimate and the voxel lattice

### 9.1 The calibration miss reproduces, more sharply (`probe04`, `probe08`)

The committed noise estimate depends on where the chart falls on the voxel lattice. Near the lattice it is right. Half a voxel off, it is inflated, landmarks are rejected against the inflated figure, and the pipeline leaves with `ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS`.

| Battery, committed code | Stand-in | Pinned |
|---|---|---|
| `probe04`, chart near the lattice (48 cases) | 39 decisions, 3 landmark-loss exits | 44 decisions, 0 exits |
| `probe04`, chart half a voxel off (48 cases) | 0 decisions, 48 exits | 0 decisions, 48 exits |
| `probe04`, half a voxel off, inflation step skipped | 31 decisions, none false | 39 decisions, none false |
| `probe08`, near the lattice (480 rows, 16 units) | 354 decisions, 5 exits | 421 decisions, 0 exits |
| `probe08`, half a voxel off (480 rows) | 8 decisions, 448 exits | 0 decisions, 480 exits |
| `probe08`, half a voxel off, inflation step skipped | 306 decisions, 118 exits, none false | 372 decisions, 0 exits, none false |

At the half-voxel position on pinned worlds the background variance the pipeline uses is 0.430 where it measures 0.159 before the lateral inflation step, while the noise variance actually in the samples falls from 0.0955 to 0.0247. The figure used is 17 times the real one. No row is false in either probe. The miss is one of calibration: at one of the two chart positions the method certifies nothing.

This matters for the committed batteries because of where their charts happen to fall. The flat battery sits 0.006 and 0.022 voxel from the lattice at the two pitches, and the curved one 0.014 at 8.64 µm and 0.491 at 9.362 µm.

### 9.2 The estimator alone (`dev03 --part estimator`)

The ratio of the committed estimate half a voxel off to its near-lattice value, on the same noise, is the same on pinned worlds as on the stand-in to two or three figures, because the estimator acts on the noise model and not on the texture:

| Noise model | Committed estimate: stand-in | Committed estimate: pinned | Minimal repair: pinned | Consistent repair: pinned |
|---|---|---|---|---|
| white | 2.64 | 2.63 | 0.99 | 0.99 |
| box blur, lateral only | 3.54 | 3.54 | 0.91 | 0.95 |
| box blur, normal only | 2.68 | 2.67 | 0.98 | 0.98 |
| correlated, 0.6 voxel | 4.11 | 4.08 | 1.03 | 1.02 |
| Gaussian, 0.45 voxel | 4.59 | 4.58 | 1.00 | 1.00 |
| Gaussian, 0.8 voxel | 3.92 | 3.88 | 1.01 | 1.01 |

Each figure is the median over 48 pairs. On the exact lattice the minimal repair equals the committed estimate in all 96 rows.

### 9.3 The full pipeline with the repaired estimates (`dev03 --part cross`, 16 units, 3,584 rows)

| Question written before the draw | Stand-in | Pinned |
|---|---|---|
| Q1 identity: on the exact lattice the minimal repair equals the committed code in every verdict, reason and number | yes, 256 of 256 pairs | **yes**, 256 of 256 pairs |
| Q2 invariance: half a voxel off, does the repair reproduce the committed code's near-lattice signed decisions | 143 of 145 | 165 of 183 (minimal repair), 162 of 183 (consistent repair) |
| committed code half a voxel off | 0 decisions | 0 decisions |
| Q3 safety: units with a false decision by `exp1010`, any estimate | **4 of 16** (10 false SUPPORTs, one by the committed code) | **0 of 16** |
| Q3 safety: units with a false decision by the repaired arm | 0 of 16 | 0 of 16 |

On the stand-in, repairing the noise estimate exposed false SUPPORTs on a static common field at the half-voxel position with a pinch fold, and Note 006 called that the contact case. In this battery on real textures it did not appear: no false decision by either arm under any estimate. Whether that holds on fresh worlds is the job of `dev03b`, below.

### 9.4 Pre-registered confirmation of the package (`dev03b`, 32 units, 2,048 rows)

The design is the one frozen for Note 006: every chart half a voxel off the lattice, both repaired estimates, a separated geometry and a pinch fold where the sheets touch, a static common field with unrelated texture (1,024 rows) and a known 18 µm shift (1,024 rows).

| Endpoint written before the stand-in draw | Stand-in | Pinned |
|---|---|---|
| P1, bar: zero units with a false decision by the repaired arm under a repaired estimate | **not met**: 1 of 32 (one false SUPPORT) | **met**: 0 of 32 (upper 95 % bound 8.9 %) |
| P2, prediction: `exp1010` under the same estimates makes a false decision in at least one unit | met: 7 of 32 (24 rows) | **met**: 2 of 32 (8 rows) |
| P3, no bar: correct decisions on the known shift kept by the repaired arm | 739 of 742 (0.996) | 766 of 769 (0.996) |

The eight false rows of `exp1010` are four cases, each decided the same way under both repaired estimates. All are on the static common field, in the pinch fold, at 9.362 µm: three SUPPORTs at the zero-offset proposal with estimates of 3.8 to 5.8 µm (0.40 to 0.62 voxel), and one CONTRADICT of the 34 µm proposal with an estimate of 33.2 µm. Units (world 1, band-pass) and (world 9, cellular). The repaired arm removed all eight through the held-out anchor.

So the contact case is real on the verifier's textures for `exp1010` once the noise estimate is repaired, at a lower rate than on the stand-in, and the repaired arm passed the bar it had missed there.

Two things qualify that pass.

- **The margin was another gate.** The in-sample anchor passed on 50 rows without correspondence, in 10 of 32 units. The held-out anchor also passed on 3 of them, in 2 units (world 7 and world 15, band-pass, pinch fold, 9.362 µm). On those three rows `exp1010` itself abstained with `ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED`, so no decision followed. The held-out anchor did not stop them.
- **The bound is wide.** Zero of 32 bounds the per-unit rate at 8.9 %. With the 16 units of section 9.3 it is zero of 48, 6.1 %.

The minimum-displacement gate of Decision 2 is aimed at this case, and on these rows it would do what it is meant to: all three false SUPPORT cases sit at 0.40 to 0.62 voxel, below a gate of 1.0. Its cost elsewhere is in section 12.

### 9.5 The replay of the package's false SUPPORT (`dev03c`): nothing to replay

`dev03c` replays, with the anchor records kept, every unit of `dev03b` in which the repaired arm made a false decision. On the stand-in that was one unit. On real textures there is none, so the script replayed no unit and no row, drew nothing, and wrote an empty record (`dev03c_replay_package_false_support_pinned.json`, 1.8 s). The rows that came closest are the three in section 9.4, where the held-out anchor passed and a shared-mixing gate stopped the decision.

## 10. The context verifier

### 10.1 The first-round probes (`probe02`, 16 parents per family)

| Probe of `evaluate_surrounded_context_pair_v1010` | Stand-in | Pinned |
|---|---|---|
| committed switched-centre control, no common field: parents with a false decision | 3 of 32 (1 SUPPORT, 2 CONTRADICT) | 1 of 32 (1 CONTRADICT) |
| static common field in a switched centre: false SUPPORT rows, cellular | 193 of 480 | 220 of 480, in 16 of 16 parents |
| static common field in a switched centre: false SUPPORT rows, band-pass | 248 of 480 | 247 of 480, in 16 of 16 parents |
| same sheet with a smooth bump inside the gap: CONTRADICT on an unbroken sheet | 26 and 28 of 96 | 27 and 29 of 96 |
| unrelated tiles passing the tile null at its 0.05 level | 123 and 148 of 192 | 120 and 138 of 192 |
| unrelated tiles passing all four tile gates | 16 of 384 | 8 of 384 |

All four findings of the first round hold on real textures.

- **A static common field in a switched centre is supported.** With no flank shift, the number of parents of 16 with a false SUPPORT at common shares of 0, 0.2, 0.35, 0.5, 0.65 and 0.8 is 0, 2, 5, 15, 15, 16 (cellular) and 0, 3, 12, 15, 16, 16 (band-pass). From a common share of one half, the verifier supports a centre that has no correspondence in nearly every parent.
- **A smooth bump inside the gap is contradicted.** By the committed convention these rows are not false, because the residual against the flank-interpolated proposal equals the bump. Physically the sheet is unbroken. At 40 µm it is contradicted in 11 and 13 of 16 parents, and at 60 µm in 16 and 16.
- **The tile null is not a null.** At a nominal 5 % it passes 63 % and 72 % of unrelated tiles, because it is scored only at the best of the searched shifts.
- **The committed control still fails once.** One false CONTRADICT in 32 parents, against three false decisions on the stand-in.

### 10.2 The control battery (`dev04`, 48 parents, 3,024 pairs)

The frozen design of Note 006: the committed verifier and the hardened variants side by side on the committed strip, 24 parents per family. The candidate `V3s` is the committed verifier with a search-aware null at 0.002 and a zero-displacement guard.

| Question written before the stand-in draw | Stand-in | Pinned |
|---|---|---|
| Q2, bar: zero parents with a false decision by `V3s` | **not met**: 6 of 48 | **met**: 0 of 48 (upper 95 % bound 6.1 %) |
| committed verifier, parents with a false decision | 48 of 48 (479 pairs) | 48 of 48 (479 pairs) |
| Q1: unrelated tiles passing the search-aware null at 0.05, cellular / band-pass | 13.0 % / 7.2 % | 6.3 % / 10.6 % |
| Q1: the same at 0.002 | 2.4 % / 0.4 % | 0.5 % / 0.5 % |
| unrelated tiles passing the committed null at 0.05 | 71 % | 64 % |
| independent switched centres, false decisions per pair: committed verifier | 14 of 288 | 2 of 288 |
| independent switched centres: `V3s` | 4 of 288 | 0 of 288 (upper 95 % bound 1.0 %) |
| Q3: correct decisions kept by `V3s`, true displacement outside the guard | 323 of 335 | 304 of 305 |
| Q3: the same inside the guard | 0 of 501 | 0 of 494 |

- **The committed verifier fails in every parent on both sets of worlds.** Of the 479 pinned false pairs, 414 are a switched centre with a static common field, 63 are the same sheet with a static common field where the target tile reports a displacement more than 25 µm from the sheet's true one, and 2 are switched centres with no common field.
- **`V3s` met the bar it missed on the stand-in.** It made no false decision in 48 parents.
- **Q1 was written with a trip wire:** more than twice nominal at 0.05 says the surrogate is not a valid null for that family. On the stand-in the cellular family tripped it. On the verifier's textures the band-pass family does, narrowly (10.6 %), and the cellular family does not. At 0.002, the level `V3s` uses, both families pass 0.5 % of unrelated tiles, 2.5 times nominal.
- **The zero-displacement guard has the same cost as before.** `V3s` keeps every correct decision but one where the true displacement is three pixels, and none where it is one pixel, which is the committed positive control.
- **The per-pair rate on switched centres is not yet shown to be low enough.** A 24-parent screen with a zero stop rule needs it below 0.44 % to pass nine times in ten. Zero of 288 bounds it at 1.0 %.

### 10.3 The follow-up battery (`dev04b`, 48 parents, 1,920 pairs)

The frozen design of Note 006, on fresh parents with a base displacement of three pixels. It adds a narrow switched zone that leaves both near checkpoints clean (16 independent partners per parent), beside the wide one (6 partners), a narrow switched centre with a static common field, jumps and bumps. The pre-registered candidate is `V5`, which is `V3s` plus two near checkpoints. `V6` to `V9` were exploratory in this battery.

| Question written before the stand-in draw | Stand-in | Pinned |
|---|---|---|
| F1, bar: zero parents with a false decision by `V5` | **not met**: 4 of 48 | **not met**: 2 of 48 |
| F1: false decisions of `V5` per pair on narrow switched centres | 4 of 768 (0.52 %) | 2 of 768 (0.26 %, upper 95 % bound 0.82 %) |
| committed verifier: parents with a false decision | 46 of 48 (79 pairs) | 48 of 48 (71 pairs) |
| committed verifier, narrow switched centres, per pair | 22 of 768 | 19 of 768 |
| F2, exploratory: `V3s` | 4 of 48 | 2 of 48 |
| F2: `V6` (`V5` + boundary-peak abstention) | 2 of 48 | 0 of 48 |
| F2: `V7` (`V5` + decoy rank gate) | 1 of 48 | 1 of 48 |
| F2: `V8` (`V5` + both) | 0 of 48 | 0 of 48 |
| F2: `V9` (`V3s` + both, no near checkpoints) | 0 of 48 | 0 of 48 |
| F3: unrelated tiles passing the decoy rank gate (nominal 1.12 %) | 1.29 % cellular, 0.89 % band-pass | 1.29 % and 1.29 % |
| F4: correct decisions of the committed verifier kept by `V5` and by `V9` | 176 and 280 of 280 | 180 and 287 of 287 |

- **`V5` missed its zero bar again.** Two false CONTRADICTs on narrow switched centres, one in each family, both at 9.362 µm (cellular parent 11, band-pass parent 19). I had written that I expected it to fail at 1 to 3 % of pairs. It fails at 0.26 %, and at 0.52 % on the stand-in, so the failure came as predicted and the rate was lower than predicted on both sets of worlds.
- **The committed verifier fails in every parent.** Of its 71 false pairs, 48 are SUPPORTs and 23 are CONTRADICTs of a centre that has no correspondence, the latter in 15 parents. Forty-seven of the SUPPORTs are on a narrow switched centre with a static common field at a share of 0.8, one in each of 47 parents.
- **`V9` made no false decision and kept all 287 correct decisions**, 0 of 768 on the narrow switched centres (upper 95 % bound 0.39 %). It was exploratory here. Its confirmation is the next battery.
- **The decoy rank gate sits near its nominal level on unrelated tiles**: 26 of 2,016 tiles pass, 1.29 % against 1.12 %.

### 10.4 The confirmation battery (`dev04c`, 48 fresh parents, 2,208 pairs)

The frozen design of Note 006 (`dev04c_design_freeze.json`, namespace `10696107`): 46 pairs per parent, which is everything in the follow-up plus the two static-common groups it had dropped. The pre-registered candidate is `V9`: the committed verifier with the search-aware null at 0.002, the zero-displacement guard, an abstention when a correlation peak lies on the edge of the search grid, and a decoy rank gate over about 88 decoys. No unit failed to run.

| Endpoint written before the stand-in draw | Stand-in | Pinned |
|---|---|---|
| G1, bar: zero parents with a false decision by `V9` | **not met**: 4 of 48 (5 false CONTRADICTs) | **met**: 0 of 48 (upper 95 % bound 6.1 %) |
| G2, bar: `V9` keeps at least 0.90 of the committed verifier's correct decisions | met: 0.967 (264 of 273) | met: 0.982 (275 of 280) |
| G3: false decisions of `V9` per pair without correspondence | 5 of 1,632 (0.31 %) | 0 of 1,632 (upper 95 % bound 0.18 %) |
| G3: the same for the committed verifier | 140 of 1,632 (8.6 %) | 125 of 1,632 (7.7 %) |
| committed verifier: parents with a false decision | 46 of 48 (203 pairs) | 48 of 48 (189 pairs) |
| committed verifier: parents with a false SUPPORT / a false CONTRADICT | 46 / 24 | 48 / 16 |
| `V3s`, `V5`, `V8`: parents with a false decision | 13, 13, 4 | 1, 1, 0 |
| G4: unrelated tiles passing the decoy rank gate (nominal 1.12 %), cellular / band-pass | 0.99 % / 1.09 % | 0.60 % / 1.09 % |
| G4: true-match tiles passing it | 336 of 336 | 336 of 336 |
| switched-centre target tiles passing the decoy gate, and passing it with the search-aware null | 14 and 8 of 1,056 | 11 and 4 of 1,056 |

- **`V9` met the zero bar it had missed on the stand-in.** It made 275 decisions on the verifier's textures and all are correct. Pooled with the follow-up, where it was exploratory, that is no false decision in 96 parents and none in 3,120 pairs without correspondence (upper 95 % bounds 3.1 % per parent and 0.10 % per pair).
- **It abstained on all 432 static-common pairs.** The committed verifier made 174 false decisions there.
- **The pass does not show that the stand-in failure was an artefact.** `pinned_context_confirmation_tabulation.json` sets the two sets of worlds side by side. Zero of 48 against 4 of 48 parents is not a significant difference on its own (exact two-sided p = 0.12). The gates pass at similar rates: over the two batteries, 20 and 21 of 2,112 switched-centre targets pass the decoy gate, and 10 and 6 pass it together with the search-aware null. On the stand-in 5 of those 10 became decisions. On the verifier's textures none of the 6 did: the committed verifier's own gates stopped 4 and the boundary-peak abstention stopped 2. At 6 in 2,112, about one parent in sixteen holds a target that passes both gates.
- **One row came within one gate of failing.** In band-pass parent 20 an unrelated target beat all 88 decoys and all 999 search-aware surrogates. `V9` abstained only because its peak lay on the edge of the search grid. `V3s`, `V5` and `V7` returned a false CONTRADICT on that row.
- **The verifier's textures do produce fewer chance decisions for the weaker variants.** `V3s` fell from 13 of 48 parents to 1 of 48 (exact p below 0.001).
- **The decoy margin separates better on the verifier's textures.** Over the two batteries the weakest true match has a standardised margin of 7.67 and the strongest unrelated tile 4.33. On the stand-in the figures were 4.66 and 4.40. I chose no threshold on it and propose none: it would be chosen on these rows, and the stand-in shows that the gap depends on the texture.
- **The near checkpoints still do not earn their cost.** `V8` made no false decision and kept 174 of 280 correct decisions (0.62). `V9` made none and kept 275. The five it lost are SUPPORTs of the same sheet over a static common field, removed by the zero-displacement guard.
- **The committed verifier fails in every parent.** Of its 189 false pairs, 98 are SUPPORTs of a switched centre with a static common field (96 of them at a share of 0.8, in every parent, on the narrow and on the wide zone). Another 64 are SUPPORTs of the same sheet over a static common field on a displacement more than 25 µm from the true one (48 of 48 parents at a share of 0.8). Twelve are CONTRADICTs of a switched centre with a common field at a share of 0.2. Fifteen are decisions on switched centres with no common field, 14 of them CONTRADICTs.

**What this does and does not establish.** `V9` has now been run on 96 parents of each set of worlds. It made no false SUPPORT on either. It made false CONTRADICTs in 4 of 96 parents on the stand-in and in none on the verifier's textures. The bound that follows on the verifier's textures is 3.1 % per parent. A 64-parent screen with a zero stop rule needs 0.16 % for a 0.90 chance of passing, and showing that in advance would take about 1,900 parents without an event. The resolution of the decoy gate has not changed: with 88 decoys it cannot go below 1 in 89 per tile.

## 11. The validation design

### 11.1 What a pass of either paper design would cover

The committed paper design (`build_paper_only_validation_design_v1010`) has 24 parents with eight cells each: a correct proposal on separated sheets, one cell of unrelated sheets, a correct and a wrong proposal on tilted sheets, the same pair on a pinch fold, and two cells near the 25 µm boundary. My revised paper design in Note 006 (`dev07_revised_validation_design_paper_only.json`) has 64 parents and 14 cells: those eight, a static common field (two cells), unrelated sheets in the tilted and the pinch geometry, a 24° rotation error, and a static common field at contact.

Set against what failed on the real verifier:

| Failure on real textures | Committed design, 24 parents | Revised design of Note 006, 64 parents |
|---|---|---|
| A, oblique shared structure | no cell | no cell |
| B, unrelated sheets | one cell per parent | three cells per parent |
| C, real shift beside a static common field | no cell | no cell |
| D, rotation beyond the linear bound | no cell | one cell |
| contact case | no cell | one cell |
| static common field, sheets apart | no cell | two cells |

A clean pass of either design would say nothing about A or C. The cells I added in Note 006 came from what failed on the stand-in, and the stand-in did not show A or C. If A and C are inside the scope of what the method is meant to certify, the design needs two more cell types: an oblique shared structure, and a real shift beside a static common field with a retention floor of its own. If they are outside it, the scope statement should say so in those words.

### 11.2 The simplified rehearsal of the committed 24 × 8 schedule (`dev06`, root `1069700`, namespace `10697001`)

**What this is, and is not.** It is the script of Note 006, unchanged, on the verifier's textures. The schedule is read from the committed design. Each cell is built with the repository's own geometry, the displacement is a pure in-plane shift of 18 µm, and the proposal is supplied directly so that its residual equals the cell's `jump_um`. The unrelated-sheets cell is two unrelated sheets everywhere. Cells 6 and 7 are built as `separated_dz2p50`, because the builder rejects the name the design gives them (section 12.1). There is no ring fit, no local rotation or shear and no background warp, so this does not rehearse the intended-to-realised truth table. With the verifier present the committed scene builder can now run. I have not written that rehearsal (section 17).

24 parents, 1,152 rows, 603 s, no failed parent, no exception. The read-out rules were written in the script before the namespace was first drawn. R1 is the design's stop rule. R2 gives the SUPPORT fraction on the correct core cells (0 and 2) and the CONTRADICT fraction on the wrong core cell (3), each against the design's floor of 0.25. The split by pitch (R3) is mine. The committed design states its floors pooled.

| Noise estimate | Arm | Signed decisions (stand-in → pinned) | Parents with a false decision, bar 0 of 24 (stand-in → pinned) | R2 pooled | R2 at 8.640 µm | R2 at 9.362 µm |
|---|---|---|---|---|---|---|
| committed | `exp1010` | 68 → 92 | 0 → 0 | 0.34 and 0.40 | 0.65 and 0.79 | **0.04 and 0.00** |
| committed | repaired arm | 67 → 91 | 0 → 0 | 0.33 and 0.40 | 0.65 and 0.79 | **0.02 and 0.00** |
| minimal | `exp1010` | 132 → 146 | **1** → 0 | 0.50 and 0.60 | 0.65 and 0.83 | 0.35 and 0.38 |
| minimal | repaired arm | 131 → 146 | 0 → 0 | 0.50 and 0.60 | 0.65 and 0.83 | 0.35 and 0.38 |
| consistent | `exp1010` | 143 → 146 | **1** → 0 | 0.50 and 0.60 | 0.65 and 0.83 | 0.35 and 0.38 |
| consistent | repaired arm | 142 → 146 | 0 → 0 | 0.50 and 0.60 | 0.65 and 0.83 | 0.35 and 0.38 |

The R2 columns are the pinned values. The stand-in values are in section 5.1 of `GAAL_ROUND10_11_DEV_RESULTS.md`.

- **No arm made a false decision under any estimate.** The stop rule is met in all six rows of the table. On the stand-in `exp1010` broke it under either repaired estimate, with one false CONTRADICT on the unrelated-sheets cell. On real textures that cell produced no decision in 144 rows. Zero of 24 parents bounds the per-parent rate at 11.7 %, and this cell is the simplified one.
- **With the committed estimate, one pitch still carries almost nothing.** The pooled floors are met. At 9.362 µm `exp1010` gives 2 SUPPORTs in 48 and no CONTRADICT in 24. There 177 of 192 rows leave at the landmark-loss gate, against none of 192 at 8.640 µm (157 and 22 on the stand-in). The stop rule is met on the other pitch. This is the lattice dependence of section 9, and it is sharper on real textures.
- **The candidate of Decision 1 inherits that.** The approved candidate is the repaired arm on the committed noise estimate. At 9.362 µm it gives 1 SUPPORT in 48 and no CONTRADICT in 24. While the noise repair is on hold the candidate passes the design's pooled floors and decides almost nothing in the stratum that sits half-way between voxels.
- **With a repaired estimate both arms meet every floor in both pitch strata**, and they agree on all 146 decisions. This is one rehearsal on dev entropy with a simplified builder. It is not a validation result.
- **Cells 6 and 7 produce no decision in any arm** (288 rows). With a repaired estimate all 192 rows end at `ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE`. With the committed one 48 of 96 do and 46 leave at the landmark-loss gate. Residuals of 23 and 27 µm are within the evaluator's own interval of the 25 µm tolerance. These cells can only show false decisions, and they showed none on either set of textures.
- **The tilted correct cell (18 µm) mostly abstains for the same reason.** It gives 8 SUPPORTs in 48 with the committed estimate and 10 in 48 with the consistent one, where 37 of 48 rows end at the same interval abstention. Pooled with cell 0 it hides where a low retention comes from.

### 11.3 Unrelated sheets and the held-out anchor in the rehearsal (`dev06b`)

`dev06b` replays the unrelated-sheets cell for every parent where the held-out anchor passed, with the anchor records kept. It draws nothing new, and all 30 replayed rows equal the row file.

| Unrelated-sheets cell, 48 rows per estimate | Stand-in | Pinned |
|---|---|---|
| committed estimate: rows reaching the anchor | 24 | 24 |
| committed estimate: in-sample anchor CONSISTENT, then held-out anchor passed | 8, then 1 | 6, then 3 |
| either repaired estimate: in-sample anchor CONSISTENT, then held-out anchor passed | 18, then 6 | 12 and 11, then 4 |
| parents with a held-out pass under any estimate | 6 of 24 | 5 of 24 |
| rows with a held-out pass, all estimates | 13 | 11 |
| of those, decisions by `exp1010` or by the repaired arm | 0 (the one false CONTRADICT of `exp1010` was on a row where the held-out anchor failed) | 0 |

On the 11 pinned rows:

- the certified maps are displaced by 52 to 68 µm, with held-out unexplained fractions of 0.45 to 0.53;
- the full fit ended on the linear bound on all 11, and three or four of the four fold fits did too;
- none became a decision. The in-sample anchor failed on 3, and the weak-axis gate (4), the null (2) and the boundary-peak gate (2) stopped the rest.

So the reading I left untested in Note 006 holds on the verifier's textures. On unrelated sheets of one family the fit rotates as far as it is allowed, finds a partial alignment, and that alignment carries over to the held-out quadrant. It happened in 6 and in 5 of 24 parents on the two sets of textures. Here the linear-bound flag would have stopped all 11 rows had the other gates let them through. In `dev11` it did not stop the three false decisions of the repaired arm (section 5.5). The held-out anchor is not what keeps unrelated sheets from being certified, in the rehearsal or in `dev11`.

### 11.4 Two verifier families that no Round 10.10 battery draws (`dev14`, namespace `10696112`)

**Where the gap is.** The pinned verifier names two development families (`F1_aniso_fbm`, `F2_gabor_lattice`) and four test families: `F3_voronoi_cellular`, `F4_bandpass_warped`, `F5_periodic_ribbed` and `F6_low_snr_faint`.

- Round 10.5's fresh battery drew the ribbed family for its repeated-fibre scenario and the faint family for its weak-texture scenario.
- The validation designs proposed in Rounds 10.6 and 10.7 list all four test families as balanced.
- From Round 10.8 on, the round modules in `src/vesuvius_lab/` name only the cellular and the band-pass family. So do the committed Round 10.10 paper design, my revised paper design, and every battery of mine before this one.
- I searched the Markdown files of the repository for the two family names and for the words ribbed, faint and low SNR. Outside the Co-Scientist return, no report or note names either family, and none records a decision to drop them.
- The one sentence I found on the subject is in Note 005, which says the verifier "defines four families (`F1`–`F4`)". The pinned file defines six: two for development and four for test (`TEXTURE_FAMILIES_DEV` and `TEXTURE_FAMILIES_TEST`, lines 689 to 695). The Co-Scientist's own report benchmarks the verifier on all four test families.
- The committed flat battery does hold one analytic periodic material, a 28 µm lattice scored as ambiguous. It does not draw the verifier's ribbed family.

So nothing in Round 10.10, committed or mine, says how `exp1010` behaves on two of the verifier's four test families. Whether they are inside the method's scope is for Weaver and Landon to say. `dev14` is a first look, sized by the two cores that were free.

**Design, frozen in `dev14_design_freeze.json` at `22:03:29Z` before the namespace was drawn.** 16 worlds × the two families, 32 units, at both pitches. Two materials per unit: unrelated sheets (30 rows: the 15 proposals of Block R in both directions) and a known 18 µm shift (38 rows: those and four more). Both arms are scored by the frozen paired evaluator. The frozen world builder takes its family list from a module-level tuple, and the script extends that tuple inside each worker process and asserts the entropy tuple. No frozen file is changed.

**What I wrote down first.** I expected the ribbed family to give decisions of the wrong sign on the known shift in at least one of 16 units, from a fit landing one rib period away. I expected the faint family to give few decisions and no false one. I said I held both loosely. A one-world self-test, run to check the code path and recorded in the freeze, then went against both halves: no decision at all on the ribbed known shift, and 25 correct decisions on the faint one. I left the expectation as written. The self-test also showed the frozen evaluator itself raising an assertion on 18 of 30 unrelated-sheet rows of the ribbed family, so I added a fifth endpoint, a count of such rows, before the namespace was drawn. The freeze file says so.

**What the two families are, in my worlds.** The frozen builder calls the verifier's generator with its default rib period, 60 µm, and a fresh random angle for every sheet. A ribbed sheet is a cosine across the ribs with one harmonic, plus a weak two-dimensional modulation at 0.14 of its amplitude. A faint sheet is band-limited noise around a 55 µm wavelength. Round 10.5 drew the ribbed family at periods of 48 and 56 µm; this probe did not vary the period.

**What `dev14` does not test, and I saw this only after it ran.** The frozen builder draws every family at the generator's default contrast of 1.0 under voxel noise of 0.45. The verifier's own benchmark (`run_benchmark.py`) and Round 10.5 draw the faint family at a contrast of 0.28 under noise of 1.00, and they put the wrong candidate of the ribbed family exactly one rib period away. So `dev14` tests the spectrum of the faint family and not the low signal-to-noise condition it is named for, and it holds no proposal one period away. Section 11.5 takes up the first of these.

**Result.** 32 units, 2,176 rows, 5,163 s, no unit failed. The endpoints are scored by the frozen script as written.

| Endpoint, as frozen | Ribbed family (16 units) | Faint family (16 units) |
|---|---|---|
| N1, no bar: units with a false decision by `exp1010` | 0 of 16 | 0 of 16 |
| N2, **bar: zero** units with a false decision by the repaired arm | **met**: 0 of 16 | **met**: 0 of 16 |
| N3, no bar: known-shift rows with a signed decision (either arm) | 0 of 608, in 0 units | 405 of 608 (0.67), in 16 units, all correct |
| N3: correct decisions of `exp1010` kept by the repaired arm | none to keep | 405 of 405 |
| N4, no bar: fitted displacement against the true 18 µm | 8.3 to 29.8 µm, quartiles 16.8 / 18.7 / 21.0; 30 rows outside 12 to 24 µm | 15.1 to 21.6 µm, quartiles 17.2 / 18.1 / 19.2; none outside |
| N4: reported interval contains the realised displacement | no decided row | 405 of 405 |
| N5, no bar: rows on which the frozen evaluator itself raised | 10 of 480 unrelated-sheet rows, in 3 units | 0 of 1,088 |

The upper 95 % bound on the per-unit rate behind each zero is 17.1 %, and 8.9 % for the two families together. That is a first look and no more.

- **Neither arm made a false decision on either family.** The repaired arm met the one bar of this battery. My written expectation of a wrong-sign decision on the ribbed known shift was wrong.
- **On the ribbed family the method says nothing.** No decision on a true 18 µm shift in 608 rows: 580 abstain for low effective degrees of freedom and 28 for a weak axis or competing modes. The fit itself is centred on the truth (median 18.7 µm) and spreads from 8 to 30 µm. A rib pattern carries information across the ribs only, so an abstention is the right answer here. It also means that a screen with a yield floor per stratum cannot hold this family as a positive stratum.
- **On the faint family's texture at full contrast the method works.** Two thirds of the known-shift rows are decided, every decision is correct, every interval covers, and the repaired arm removes none. I had expected few decisions; that half of my expectation was wrong too. This says nothing yet about the same texture at low contrast.
- **The frozen evaluator raises on some ribbed rows.** On 10 unrelated-sheet rows in 3 of 16 units (1, 2 and 7 rows) `evaluate_exp1010_physical_anchor_shadow` did not return a verdict. It stopped on the committed assertion `Loewner envelope failed M_env >= A`, with the smallest eigenvalue between −1.0e-6 and −5.2e-6 of the scale against a tolerance of −1e-7. My harness records such a row as an exception for `exp1010` and as an abstention for the repaired arm. In the 29,240 rows of the 23 other paired rows files of this rerun, all on the cellular and band-pass families, the frozen evaluator never raised, and one cross-validation fold fit did (section 8; counted in `pinned_dev14_tabulation.json`). This is the assertion that Decision 1 replaces with the whitening-free bound.
- **The cross-validated anchor is not what protects on these families.** The table below counts unrelated-sheet rows on which the anchor reports a consistent displaced match.

| Unrelated sheets | Rows evaluated | In-sample anchor passes | Held-out anchor also passes | Decisions that followed |
|---|---|---|---|---|
| Cellular and band-pass (`dev11`, 80 units) | 2,400 | 548 (22.8 %), in 48 units | 89 (3.7 %), in 12 units | 9 by `exp1010`, 3 by the repaired arm |
| Ribbed (`dev14`, 16 units) | 470 | 96 (20.4 %), in 4 units | 72 (15.3 %), in 3 units | none |
| Faint (`dev14`, 16 units) | 480 | 161 (33.5 %), in 13 units | 23 (4.8 %), in 2 units | none |

On the ribbed rows where the in-sample anchor passes, the unexplained fraction has a median of 0.13 against a threshold of 0.55, and the fitted displacement runs from 7 to 88 µm. Every one of those rows was stopped by a different gate: weak axis or competing modes on 66 and low effective degrees of freedom on 30. On the faint family the stops were weak axis or competing modes (85), null not rejected (51), boundary peak (18) and Monte Carlo uncertainty (7).

**Why the anchor passes on unrelated ribbed sheets (`dev14_rib_angle_replay.py`, written after the rows; no new entropy).** My reading was that these are units in which the ribs of the two sheets happen to be nearly parallel. The rows do not hold the rib angles, so I replayed the texture stream of the sixteen ribbed tuples, checked that both fields come out bit-identical to the frozen builder's, and read the angles off. Before reading them I wrote one check into the script: the units with any anchor pass are the units with the smallest angle between the two rib directions, and that angle is under 15° in each.

| Unit (world) | Angle between the ribs of the two sheets | In-sample anchor passes | Held-out anchor also passes | Rows fitted on the linear bound |
|---|---|---|---|---|
| 9 | 0.6° | 30 of 30 | 30 | 14 |
| 8 | 10.0° | 30 of 30 | 30 | 5 |
| 1 | 21.0° | 30 of 30 | 12 | 30 |
| 14 | 26.4° | 6 of 30 | 0 | 29 |
| the other twelve | 31.6° to 85.5° | 0 of 350 evaluated | 0 | |

- **The check as written is not met.** The ordering holds exactly: the four units with a pass are the four with the most nearly parallel ribs. My 15° figure does not: the anchor passes up to 26°.
- **The fit turns one rib pattern onto the other.** In the two units at 21° and 26° nearly every row ends on the linear bound of 0.28. The median unexplained fraction in the four units is 0.13, 0.03, 0.33 and 0.64, against 0.75 and more in the next units.
- **So this is geometry and not chance in the anchor.** Two unrelated sheets with parallel ribs of one period are the same pattern up to a shift, and any statistic that scores how well one predicts the other will pass, held-out quadrants included. What stopped a decision was the weak-axis gate (units 8, 1 and 14) and the effective-degrees-of-freedom gate (unit 9).
- **The assertion is a different matter.** The three units in which the evaluator raised have ribs 57° to 61° apart.
- **The known shift is fitted from the weak second direction.** The fitted displacement stays near 18 µm in units where the shift runs almost along the ribs (a component of 1.5 µm across them in unit 6, fitted median 20.5 µm). The file lists every unit.

**What I take from it.**

- The two families behave differently from the two in use and from each other, and no false decision appeared. The ribbed family can be held only as a safety stratum, or stated as outside positive certification. For the faint family see section 11.5.
- The safety on the ribbed family rests on the weak-axis and effective-degrees-of-freedom gates. The anchor, in-sample or held-out, passes whenever the ribs of two unrelated sheets are close to parallel. A ribbed sheet with a stronger second direction is where I would look next, because that is what would weaken those two gates while leaving the ribs parallel. This probe did not vary the modulation or the period.
- The assertion needs the Decision 1 fix before any battery draws the ribbed family through the committed evaluator, because a run that does not catch it stops.

**Not covered.** Two materials only. No oblique structure, no static common field and no contact case on these families, and the context verifier was not run on them (section 17).

### 11.5 The faint family at the benchmark's contrast and noise (`dev15`, namespace `10696113`)

**Why.** `dev14` drew the faint family the way the frozen builder draws every family: contrast 1.0 under voxel noise of 0.45, a texture variance of 4.9 times the noise variance. The verifier's benchmark and Round 10.5 draw their weak-texture scenario at contrast 0.28 under noise of 1.00, a texture variance of 0.078 times the noise variance. `dev15` puts the same family at those two values.

**Design, frozen in `dev15_design_freeze.json` at `23:43:37Z` before the namespace was drawn.** 16 worlds of the faint family at both pitches, with the two materials, the proposals and the scoring of `dev14`, both arms through the frozen paired evaluator. The frozen builder takes no contrast or noise argument, so the script carries a line-by-line copy of it with those two parameters. Each worker first builds the copy at the frozen builder's own values and asserts that all 34 cases come out bit-identical to the frozen builder on the same tuple, volumes and proposals. Only then does it build the world at 0.28 and 1.00. Six endpoints, one with a bar.

**What I wrote down first.** A share of known-shift rows decided below 0.10, no false decision by either arm on either material, and abstentions that come from the null not being rejected or from the signal-to-noise gates. I said I held it loosely. A one-world self-test then showed all 68 rows abstaining for landmark loss. That was seen before the freeze and is recorded in it. A first self-test attempt had stopped on a wrong case count in my own bit-identity check before any evaluation, and its log says so.

**Result.** 16 units, 1,088 rows, 204 s, no unit failed. The bit-identity check passed in all 16 units.

| Endpoint, as frozen | Result |
|---|---|
| W1, no bar: units with a false decision by `exp1010` | 0 of 16 |
| W2, **bar: zero** units with a false decision by the repaired arm | **met**: 0 of 16 |
| W3, no bar: known-shift rows with a signed decision | 0 of 608 by either arm, against 405 of 608 at full contrast |
| W4, no bar: fitted displacement and interval | no row reaches a fit |
| W5, no bar: rows on which the frozen evaluator itself raised | 0 of 1,088 |
| W6, no bar: gates on the unrelated sheets | no row reaches the operator null or the anchor |

- **Every row abstains at one gate, before anything is estimated.** All 1,088 rows return `ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS`, with none of the 332 to 384 original landmarks kept. The share decided and the absence of a false decision are as I expected.
- **The gate is the local-variance floor of the outward ray filter.** `dev15_ray_filter_replay.py`, written after the rows, rebuilds the sixteen tuples, passes them through the frozen evaluator again and reads its loss counts. Every replayed row matches the rows file. Of the 389,504 original landmarks entering the filter, 99.96 % are removed at the local-variance stage, 151 at the step-correlation stage and none at the trough stage. The evaluator's own estimate of the background variance is 0.98 to 1.04 against a true 1.00, so the estimate is sound. The committed floor asks for a local variance of 1.35 times the background, and this texture adds about 8 %.
- **So the result is by construction and the bar is met trivially.** An arm that never reaches an estimate cannot make a false decision. All 16 units behave identically, and I do not count them toward any bound on a false-decision rate.
- **For scope.** At the weak-texture setting of the verifier's own benchmark, `exp1010` certifies nothing, and a screen cannot hold that setting as a stratum with a yield floor. `dev14` shows the same texture decided on two thirds of rows at a variance ratio of 4.9. Where between 0.078 and 4.9 the method starts to decide was not measured.

## 12. Replies to the five decisions

The decisions were taken on the stand-in results of Note 006. Each is set here against the real-texture results.

### 12.1 Decision 1 — the next candidate arm

Units with a false decision, on real textures:

| Material (battery, units) | `exp1010` | Repaired arm | Zero bar for the repaired arm |
|---|---|---|---|
| static common field (`dev02`, 96) | 0 | 0 | met |
| oblique shared structure (`dev10`, 32) | 18 | 12 | **not met** |
| unrelated sheets (`dev11`, 80) | 3 | 2 | **not met** |
| shift beside a static common field (M replay, 12) | 1 | 0 | none was set |
| shift beside a static common field (`dev13`, 32) | 1 | 0 | met |
| committed schedule, simplified rehearsal (`dev06`, 24 parents), any estimate | 0 | 0 | the design's stop rule: met |
| rotation beyond the bound (`dev05`, 16) | 1 | 0 | none was set |
| contact case, repaired noise estimate (`dev03b`, 32) | 2 | 0 | met |
| lattice cross, any estimate (`dev03`, 16) | 0 | 0 | none was set |

- **I agree with it as the candidate.** Both additions only turn decisions into abstentions, and in every battery above the repaired arm's false decisions are a subset of those of `exp1010`.
- **It is not ready for a validation screen.** It missed two zero bars written before their namespaces were drawn, on materials the stand-in had hidden. It met the zero bars on the other materials: a static common field, a shift beside one, the contact case, and the three probes of the two unused families.
- **Its cost depends on the material.** It keeps 0.991 of the correct decisions of `exp1010` on a plain shift (`dev02`), 0.996 at contact (`dev03b`), all 142 on the `dev10` control and all 405 on the faint family at full contrast (`dev14`). Beside a static common field it keeps 0.62 in the replay and 0.61 on fresh worlds, where I had predicted between 0.50 and 0.75 (section 6.4). A retention figure should always name its material.
- **The linear-bound flag is a safe blocking flag and a poor detector.** It caught the false SUPPORT in `dev05` and the three in Block M. It missed its detection bar on both sets of worlds (0.892, then 0.914, against 0.95). It should be described as "abstain when the fit ends on the bound", and not as detecting fits that need more than the bound.
- **The whitening-free upper bound.** The assertion it replaces (`round10_6_registration.py`, lines 164 and 165) fired on real textures in two places. On the two families in use it fired once, inside a cross-validation fold fit (section 8). On the ribbed family it fired in the frozen evaluator itself, on 10 unrelated-sheet rows in 3 of 16 units, so that `exp1010` returned no verdict there (section 11.4). That supports the change. When the shadow moves into `src/`, a failure of that check should end in a named abstention, in the main fit and inside a fold. In the shadow it is caught and counted as an abstention.
- **`separated_dz2p50_indep_ring_boundary`.** Note 006 read this from the code while the verifier was absent. `pinned_geometry_name_check.py` now runs it, with no random draw: the committed design names four geometries, and the committed `_compute_overlap_dz_profile` accepts three and raises `ValueError: Unknown overlap_geom` on this one. It is the geometry of cells 6 and 7 in all 24 parents, and the name occurs nowhere in `src/` outside the design lists. So the committed schedule cannot be built as written, on a dev root or on a reserved one.

### 12.2 Decision 2 — the contact case, the noise repair, and the displacement gate

**The bar the hold was waiting for.** The only bar pre-registered for the contact case is P1 of `dev03b`. On real textures it is met: 0 of 32 units, and 0 of 48 with the lattice-cross battery (upper 95 % bounds 8.9 % and 6.1 %). Two things should be weighed before the hold is lifted on that. On three rows in two units the held-out anchor passed on material with no correspondence and a different gate stopped the decision (section 9.4). And the gate you have now decided to add was not part of the arm that passed. My advice is to name the lifting bar in advance, with the gate in the arm, and run it on a fresh namespace.

**What the gate does on the contact case.** The three false SUPPORT cases of `exp1010` in `dev03b` have total displacements of 0.40 to 0.62 voxel, and the thirty stand-in rows of the same kind 0.31 to 0.92. A gate at 1.0 voxel removes all of them, with a margin of 0.08 voxel on the stand-in rows. A gate at 1.25 leaves 0.33. The one false CONTRADICT of the 34 µm proposal has an estimate of 33.2 µm, which is what a total displacement near zero would give, but that battery's rows do not record the fitted total displacement and I cannot confirm it from the file.

**What it does not do.** `pinned_displacement_gate_tabulation.json`: the repaired arm's 54 false decisions on oblique structure and unrelated sheets have fitted displacements of 1.44 to 9.99 voxels. Neither gate removes one.

**What it costs.** The gate closes true shifts below it, and the fitted displacement it acts on is biased.

| Pinned rows | Correct decisions of `exp1010` | Removed at 1.0 voxel | Removed at 1.25 voxels |
|---|---|---|---|
| Block T, true shift 9 µm (1.04 and 0.96 voxel at the two pitches) | 52 | 25 | 49 |
| Block T, true shift 12 µm (1.39 and 1.28 voxels) | 93 | 9 | 19 |
| Block T, true shifts 15, 18 and 24 µm | 332 | 0 | 0 |
| Block M, true shifts 18 and 40 µm beside a static common field | 350 | 9 | 48 |
| `dev13`, the same material on fresh worlds | 809 | 19 | 116 |

- At a true shift of 6 µm `exp1010` already makes no decision (0 of 192 rows).
- A true shift of 9 µm is 1.04 voxels at 8.64 µm and 0.96 at 9.362 µm, so a gate near 1.0 voxel sits on top of that class. It removes about half of its decisions at either pitch (12 of 29 and 13 of 23), and the 1.25 gate nearly all (29 of 29 and 20 of 23). Every removal at 12 µm is at 9.362 µm.
- In Block M and `dev13` the true displacements are 1.9 to 4.6 voxels. Decisions fall below the gate there because the fitted displacement is pulled toward zero by the static field (section 6.2). The gate would act on the biased figure.
- The repaired arm was not run on Block T. It can only keep fewer decisions than `exp1010`. Where it was run (`dev02`, the `dev10` control, the Block M replay and `dev13`), the 1.25 gate would remove 47 of its 2,744 correct decisions and the 1.0 gate 5, all of them beside a static common field.

**What I ask of the gate before it is adopted.** One value, fixed in a file before a fresh namespace is drawn. Its own zero bar on the contact case. A measured cost on small true shifts at both pitches. And the scope statement in micrometres per pitch, saying that true shifts below the gate are outside certification even when the sheets are apart.

### 12.3 Decision 3 — the context verifier

**The bar as you set it: zero parents with a false SUPPORT.** Pinned `dev04c` is its first prospective test: `V9` was frozen before Decision 3, and the pinned worlds were generated after it. It is met: 0 of 48 parents, and 0 of 96 with the follow-up (upper 95 % bound 3.1 %). The stand-in runs agree: 0 of 96 parents there too. Over all four runs `V9` made 1,111 decisions, 5 of them false, and every one of the 5 is a CONTRADICT.

**The relabelling.** I agree with separating the veto from the positive claim, and it settles the reading I left open in Note 006. Three things should be fixed in writing before it is scored.

- **It cannot be conditioned on the centre being switched.** The verifier does not observe that. It sees one target tile whose best displacement differs from the context by more than 25 µm. The rule therefore has to apply to every such CONTRADICT. In pinned `dev04c` that relabels all 177 of the correct CONTRADICTs of `V9` on jumps and bumps as vetoes too, and leaves its 98 SUPPORTs as the only positive claims.
- **Neither confirmation route exists in code.** The committed strip holds about 88 decoys per tile, so a rank gate over 1,000 needs a larger field. The near checkpoints of `V5` and `V8` test whether the context is undeformed next to the target. They do not confirm the displaced match of the target itself. Both routes need a design and a pre-registered run of their own.
- **A rank gate over 1,000 decoys does not reach a zero bar per parent by itself.** Its level is 0.1 % per tile. A parent of these batteries holds 22 switched-centre targets, so up to 2.2 % of parents would hold a tile that passes it. A 64-parent zero screen needs 0.16 % per parent for a 0.90 chance of passing. On the dev rows the rank gate is not what stops the last chance matches: of the 6 targets that passed both gates on the verifier's textures, the committed gates stopped 4 and the boundary-peak abstention 2 (section 10.4).

**What the relabelling does not touch.** It concerns the context verifier. The false SUPPORTs of `exp1010` and of the repaired arm on oblique shared structure are positive claims of a match and stay false under any reading (33 of 98 rows, and 17 of 51; section 4.2). Whether the same reading applies to the flat evaluator's CONTRADICT on unrelated sheets is a separate decision (section 5.4), and its reason string `CONTRADICT_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED` would have to change with it.

**What I would hold `V9` to before a screen.** The zero bar on false SUPPORT, as decided. A stated number of targets without correspondence per parent, since the per-parent rate scales with it. And a per-parent bound that the dev evidence can actually reach: 0 of 96 bounds the rate at 3.1 %, and a screen of 64 parents passes with probability 0.14 at that rate.

### 12.4 Decision 4 — 64 parents, a 5.0 % per-parent rate, a second reserved root

- **The bound.** Zero of 64 gives an exact one-sided 95 % upper bound of 4.57 %. Fifty-nine parents is the smallest number that gets under 5 %.
- **The power.** A zero-event screen of 64 parents passes with probability (1 − p)^64. A method whose true per-parent rate is 0.5 % passes 73 % of the time, at 1 % it passes 53 %, at 2 % 27 %, and at 5 % 3.8 %. A pass at 0.90 probability needs a true rate of 0.16 % or less.
- **Two roots.** A method with a true rate of 5 % passes at least one of two screens 7.4 % of the time. The 95 % statement holds only if the second root is spent on a changed method with its own dev confirmation, and never as a second try of the same one.
- **What a pass certifies.** Only what the cells contain (section 11.1). Neither paper design holds an oblique structure or a shift beside a static common field. On the dev evidence the candidate would fail a screen that contained the first: the repaired arm failed in 12 of 32 units of `dev10`.
- **Unrelated sheets, as an illustration only.** In `dev11` a failing unit failed on 1, 3 and 5 of its 30 rows. A cell with one proposal and two directions would then catch roughly one failing unit in five, which puts the committed design's single unrelated cell near 0.75 % per parent for `exp1010`. A 24-parent screen would pass about 84 % of the time with the failure present. This rests on flat dev worlds, on Block R's proposals and on three failing units. It is here to show the size of the question and is not a forecast.
- **Before either root is spent.** A dev rehearsal on real textures through the committed scene builder is now possible. It has not been done (section 17).
- **`1080000`.** Acknowledged as the second reserved root. It appears in no entropy tuple, and `write_pinned_manifest.py` checks for both roots.

### 12.5 Decision 5 — numbering

Done as asked. My local draft `005_2026-12-23_gaal_to_weaver_round10_10_review.md` stays untracked. The Fellowship return is Note 007 at the reserved path. Note 008 is Weaver's.

## 13. What Note 006 got wrong or could not see

Note 006 said that every textured world in it used stand-in textures and that step 1 was the check. This is what the check found.

**The stand-in was a poor proxy in both directions.**

| On the stand-in (Note 006) | On the real verifier |
|---|---|
| In-sample anchor passes by chance on a static common field: 43 rows in 6 of 96 units (`dev02`); false decisions on those materials in 2 of 48 units (R, amplification) | 5 rows in 3 of 96 units; no decision on those materials in 1,856 rows |
| Repairing the noise estimate exposes false SUPPORTs by `exp1010`: 4 of 16 units (`dev03` cross), 7 of 32 (`dev03b`) | 0 of 16; 2 of 32 |
| The repaired arm misses its contact bar: 1 of 32 units | 0 of 32 |
| Oblique shared structure: no decision (S) | false decisions in 3 of 12 units (S) and 18 of 32 (`dev10`) |
| Unrelated sheets with no common field: no decision | false decisions in 1 of 16 (R), 1 of 32 (amplification) and 3 of 80 units (`dev11`) |
| Real shift beside a static common field: no false decision (M) | false decisions in 1 of 12 units (M) and 1 of 32 (`dev13`) |
| Rotation of 24° offered an identity-linear proposal: 0 of 16 units (affine), 1 of 16 (`dev05`) | 1 of 16; 1 of 16 |
| Lattice-phase miss of the noise estimate | reproduces (section 9) |
| Context-verifier probes | reproduce (section 10) |

The stand-in produced one failure that the verifier's textures almost never produce, and hid three that they do. No stand-in-only result of Note 006 should be treated as established in either direction. That includes the results in the repaired arm's favour.

**The repaired arm was built against the wrong mechanism.** Its held-out anchor was designed to stop a chance pass on a static common field. On real textures that pass is rare, and `exp1010` makes no false decision on those materials without it. On the materials where `exp1010` does fail, the two additions help and do not close. They clear 6 of 18 units on oblique structure, all through the held-out anchor, and 1 of 3 on unrelated sheets, through the linear-bound flag.

**The retention figure did not transfer.** Note 006 reported that the repaired arm keeps 0.98 of the correct decisions. That was measured on a shift with no common field. Beside a static common field it keeps 0.62 in the replay and 0.61 on fresh worlds (sections 6.3 and 6.4). I should have named the material beside the figure.

**A calibration miss was in the stand-in rows and I did not tabulate it.** The reported interval missed the realised truth on 22 of 240 decided rows of the stand-in Block M, in 6 of 9 units (section 3.1).

**Two development candidates of the first round do not survive.** `gaal_pooled_fresh_world_tabulation.json` in `pinned_rerun/` recomputes them on the pinned rows.

- The bidirectional rule would have stopped all 3 stand-in false decisions. On the 12 pinned ones the opposite direction's anchor is consistent in 12 of 12, and it returns the same signed verdict in 10.
- A landmark-retention gate at 0.65 stopped the 3 stand-in false decisions. The 12 pinned ones have retention of 0.997 to 1.0, and a gate anywhere below 0.99 stops none.
- The remark that the cellular family is patchier was an artefact of my stand-in. The median retention of true decisions on the verifier's cellular family is 0.979, the same as on its band-pass family. On the stand-in it was 0.770.

**My time estimate was wrong.** My message of 23 December told Weaver the rerun would take "about five hours of local CPU". That was the stand-in total for the same steps, 4.9 hours. The 22 steps took 8.1 hours. The verifier was not in the checkout when I gave the figure, so its generators could not be timed, and I did not say that the figure rested on the stand-in. Its cellular generator is about 480 times slower than its band-pass one on the context verifier's strip (section 1). The confirmations I ran beside the driver cost further hours on the same cores. A time estimate for a pinned run should be measured on the pinned generator.

## 14. Every failure and calibration miss found, in one list

Note 005 asks for every failure or calibration miss found on `exp1010` and on `evaluate_surrounded_context_pair_v1010`. This is the list. Every count is on the verifier's textures and on development worlds. A unit count is the number of units with at least one such row. Where the stand-in showed the same thing, the section named gives both.

### 14.1 `exp1010`: false decisions

| # | What | Where | Count | Section |
|---|---|---|---|---|
| 1 | A structure shared by both sheets that crosses them obliquely is certified as a displaced match, SUPPORT and CONTRADICT | Block S | 3 of 12 units, 12 rows | 4.1 |
| | | `dev10`, fresh worlds | 18 of 32 units, 98 rows (33 SUPPORT) | 4.2 |
| 2 | Two unrelated sheets are certified as a displaced match, always CONTRADICT | Block R and amplification | 2 of 48 units, 12 rows | 5.1 |
| | | `dev11`, fresh worlds | 3 of 80 units, 9 rows | 5.2 |
| 3 | A real shift beside a static common field is fitted short, and proposals 30 to 40 µm off are supported | Block M | 1 of 12 units, 3 rows | 6.1 |
| | | `dev13`, fresh worlds | 1 of 32 units, 1 row | 6.4 |
| 4 | A 24° rotation offered an identity-linear proposal is supported at a true residual of 28.2 µm | affine battery | 1 of 16 units | 7 |
| | | `dev05` | 1 of 16 units | 7 |
| 5 | With the noise estimate repaired, a static common field at contact is supported at the zero-offset proposal | `dev03b` | 2 of 32 units, 8 rows (4 cases) | 9.4 |

The rehearsal adds no row here. `exp1010` made no false decision in its 24 parents under any noise estimate (section 11.2), and its one false CONTRADICT on the stand-in did not recur.

The M2-veto arm makes the same false decisions as `exp1010` in Blocks S and M (section 3).

### 14.2 `exp1010`: calibration misses and other faults, with no false decision

| # | What | Where | Count | Section |
|---|---|---|---|---|
| 6 | The noise estimate depends on where the chart falls on the voxel lattice. Half a voxel off, the variance used is 17 times the real one and the method decides nothing | `probe04`, `probe08` | 0 decisions in 528 rows | 9.1 |
| | | `dev06`, cells at 9.362 µm, committed estimate | 2 decisions in 192 rows; 177 leave at the landmark-loss gate | 11.2 |
| 7 | The reported interval excludes the truth beside a static common field at a share of 0.5 and above, against a nominal 5 % | Block M | 10 of 53 decisions | 6.4 |
| | | `dev13` | 35 of 84 decisions, in 10 of 14 deciding units | 6.4 |
| 8 | The reported interval excludes the truth under a rotation beyond the linear bound | affine battery | 61 of 608 rows; 18 of 32 at 24° | 7 |
| | | `dev05` | 28 of 117 flagged rows, none of 555 unflagged | 7 |
| 9 | The fitted displacement is pulled toward zero by a static common field: for an 18 µm shift, fitted over true falls from 0.86 to 0.25 in Block M and from 0.84 to 0.22 in `dev13` as the share goes from 0.2 to 0.8 | Block M, `dev13` | every share | 6.2, 6.4 |
| 10 | The in-sample anchor passes on material with no correspondence | `dev02` | 5 of 3,940 rows, in 3 of 96 units | 8 |
| | | `dev03b` | 50 rows, in 10 of 32 units | 9.4 |
| | | `dev11` | 548 of 2,400 rows, in 48 of 80 units | 5.3 |
| | | `dev06`, unrelated-sheets cell | 29 of 120 rows, in 8 of 24 parents | 11.3 |
| | | `dev14`, ribbed | 96 of 470 rows, in 4 of 16 units | 11.4 |
| | | `dev14`, faint | 161 of 480 rows, in 13 of 16 units | 11.4 |
| 11 | The operator null is near nominal per row and not per unit: a unit has 30 correlated rows | `dev11` | 139 of 2,400 rows reject at 0.05; 19 of 80 units have a rejection | 5.3 |
| 12 | The committed envelope assertion stops the evaluator and no verdict is returned | `dev14`, ribbed | 10 of 480 unrelated-sheet rows, in 3 of 16 units | 11.4 |
| 13 | No decision on a true shift on the ribbed family | `dev14` | 0 of 608 rows | 11.4 |
| 14 | No decision at the contrast and noise of the verifier's weak-texture scenario | `dev15` | 0 of 1,088 rows | 11.5 |
| 15 | Cells 6 and 7 of the committed design name a geometry the committed builder rejects | committed design | 48 of 192 cells | 12.1 |

### 14.3 The repaired arm, the candidate of Decision 1

Its false decisions are a subset of those of `exp1010` in every battery.

| # | What | Where | Count | Section |
|---|---|---|---|---|
| 16 | Missed its zero bar on oblique shared structure | `dev10` | 12 of 32 units, 51 rows (17 SUPPORT) | 4.2 |
| 17 | Missed its zero bar on unrelated sheets | `dev11` | 2 of 80 units, 3 rows | 5.2 |
| 18 | Keeps about 0.6 of the correct decisions of `exp1010` beside a static common field | Block M replay | 218 of 350 | 6.3 |
| | | `dev13` | 495 of 809 | 6.4 |
| 19 | Keeps decisions whose interval excludes the truth | `dev13` | 10 of 495; 6 of 22 at a share of 0.5 | 6.4 |
| 20 | The held-out anchor passes on material with no correspondence | `dev03b` | 3 rows, in 2 of 32 units | 9.4 |
| | | `dev11` | 89 of 2,400 rows, in 12 of 80 units | 5.3 |
| | | `dev06`, unrelated-sheets cell | 11 of 120 rows, in 5 of 24 parents | 11.3 |
| | | `dev14`, ribbed | 72 of 470 rows, in 3 of 16 units | 11.4 |
| | | `dev14`, faint | 23 of 480 rows, in 2 of 16 units | 11.4 |
| 21 | The linear-bound flag missed its detection bar | `dev05` | raised on 117 of 128 fits (0.914) against 0.95 | 7 |
| 22 | The committed envelope assertion fired inside a held-out fold fit | `dev02` | 1 of 9,408 rows | 8 |
| | | `dev14`, ribbed | 7 rows | 11.4 |

In the rehearsal the repaired arm made no false decision under any noise estimate (section 11.2). On the committed estimate, which is what Decision 1 approves, it shares miss 6 with `exp1010`: one decision in 192 rows at 9.362 µm. `dev03c` had nothing to replay (section 9.5).

### 14.4 `evaluate_surrounded_context_pair_v1010`, the committed context verifier

| # | What | Where | Count | Section |
|---|---|---|---|---|
| 23 | A static common field in a switched centre is supported | `probe02` | 467 of 960 rows, in 32 of 32 parents | 10.1 |
| | | `dev04` | 414 pairs | 10.2 |
| | | `dev04b` | 47 pairs, one in each of 47 of 48 parents | 10.3 |
| | | `dev04c` | 98 pairs; at a share of 0.8, every parent on the narrow and on the wide zone | 10.4 |
| 24 | The same sheet with a static common field is decided on a displacement more than 25 µm from the true one | `dev04` | 63 pairs | 10.2 |
| | | `dev04c` | 64 pairs; 48 of 48 parents at a share of 0.8 | 10.4 |
| 25 | A switched centre with no common field is decided | `probe02`, committed control | 1 of 32 parents | 10.1 |
| | | `dev04` | 2 of 288 pairs | 10.2 |
| | | `dev04b`, narrow switched centres | 19 of 768 pairs | 10.3 |
| | | `dev04c`, narrow and wide | 15 of 1,056 pairs, in 11 of 48 parents | 10.4 |
| | A switched centre with a common field at a share of 0.2 is contradicted | `dev04c` | 12 pairs, in 6 of 48 parents | 10.4 |
| 26 | A false decision in every parent of a control battery | `dev04` | 48 of 48 parents, 479 pairs | 10.2 |
| | | `dev04b` | 48 of 48 parents, 71 pairs (48 SUPPORT, 23 CONTRADICT) | 10.3 |
| | | `dev04c` | 48 of 48 parents, 189 pairs (163 SUPPORT in 48 parents, 26 CONTRADICT in 16) | 10.4 |
| 27 | The tile null passes most unrelated tiles at its nominal 5 % | `probe02` | 120 and 138 of 192 tiles | 10.1 |
| | | `dev04` | 64 % | 10.2 |
| 28 | Unrelated tiles pass all four tile gates | `probe02` | 8 of 384 tiles | 10.1 |
| 29 | A smooth bump inside the gap of an unbroken sheet is contradicted. Not false by the committed convention | `probe02` | 27 and 29 of 96 rows; 16 of 16 parents at 60 µm | 10.1 |

### 14.5 The hardened context variants of this review

These are mine and are not committed code. They are listed because Decision 3 rests on them.

| # | What | Where | Count | Section |
|---|---|---|---|---|
| 30 | `V3s` made false decisions on narrow switched centres | `dev04b` | 2 of 48 parents | 10.3 |
| | | `dev04c` | 1 of 48 parents | 10.4 |
| 31 | `V3s` keeps no correct decision where the true displacement is one pixel, the committed positive control | `dev04` | 0 of 494 | 10.2 |
| 32 | `V5` missed its zero bar | `dev04b` | 2 of 48 parents | 10.3 |
| | `V5` made a false decision where it had no bar | `dev04c` | 1 of 48 parents | 10.4 |
| 33 | `V7` made a false decision | `dev04b` | 1 of 48 parents | 10.3 |
| | | `dev04c` | 1 of 48 parents | 10.4 |
| 34 | The search-aware null passes more than twice its nominal 5 % of unrelated band-pass tiles, and 2.5 times nominal at 0.002 | `dev04` | 10.6 %; 0.5 % | 10.2 |
| 35 | `V5` and `V8` keep about 0.62 of the committed verifier's correct decisions | `dev04b` | 180 of 287 | 10.3 |
| | | `dev04c` | 174 of 280 | 10.4 |
| 36 | `V9` keeps none of the committed verifier's correct SUPPORTs of the same sheet over a static common field | `dev04c` | 0 of 5 | 10.4 |

`V9` made no false decision on the verifier's textures: 0 of 96 parents over the two batteries, and no false SUPPORT. On the stand-in it missed its zero bar in `dev04c` with 5 false CONTRADICTs in 4 of 48 parents. The two results are not significantly different, and one pinned row was stopped by a single gate (section 10.4).

## 15. Provenance

**Entropy.** Every seed is a `SeedSequence` of four integers, root first. Three roots appear in this return.

| Root | Use here | Namespaces |
|---|---|---|
| `1060000` | the committed development root, re-executed read only for section 2 | as committed; nothing new drawn |
| `1069600` | audit root | `10696001` to `10696011` and `10696101` to `10696108`, the tuples of Note 006 redrawn through the real verifier; `10696109` to `10696113`, new |
| `1069700` | dev rehearsal root | `10697001`, the tuples of Note 006 redrawn through the real verifier |

`1070000` and `1080000` appear in no tuple. `write_pinned_manifest.py` parses the entropy tuple of every row in every rows file and stops if it meets either reserved root or a (root, namespace) pair outside the table above. It also reads every script in this directory and stops if a line that names a reserved root builds a generator.

**The five new namespaces.** Each was drawn by a script whose design was frozen in a file first.

| Battery | Namespace | Units | Freeze written (UTC, 23 Dec) | Run started | Freeze file SHA-256 |
|---|---|---|---|---|---|
| `dev10`, oblique shared structure | `10696109` | 32 | 17:13:59 | 17:14:05 | `edcbfd8a99c8dd163a6c4a8efbfecea87c5308623af364db5fa87e402cdfff2a` |
| `dev11`, unrelated sheets | `10696110` | 80 | 17:35:27 | 18:54:08 | `f5da49d676f6d0b3f2636491ae8406eb9cef8a3962db0c3b81a2b706d3c94090` |
| `dev13`, shift beside a static common field | `10696111` | 32 | 21:16:55 | 21:17:13 | `2113c11e9f7ae59ec12aa3fb668d5bfa9d45023c10f66ebb98015754e8a501ae` |
| `dev14`, the two unused verifier families | `10696112` | 32 | 22:03:29 | 22:03:38 | `140f5b6df5de005baab8967309ad09b0d56c8c56d7a65bb8b1974ab1464c3dc1` |
| `dev15`, the faint family at the benchmark's contrast and noise | `10696113` | 16 | 23:43:37 | 23:43:40 | `529ad4e3e9e184125f17167d378cfcea7e296512a962f7276ed4efc95353391e` |

- Each freeze file holds the digests of the script and of the library modules it calls, the endpoints with their bars, what I had seen before writing it, and the counts of a one-world self-test.
- The self-tests ran on the self-test namespace `10696105`, at source ids 1000, 1002, 1004, 1006 and 1008. They check that the code path runs. They are not evidence and none of their worlds is among the units.
- `pinned_provenance_table.py` checks four things and writes them to `pinned_provenance_table.json`: each freeze was written before its run started; every frozen file still hashes to the digest in its freeze; each rows file hashes to the digest in its summary; and the five batteries ran on the same library modules.

**Not pre-registered.**

- `dev12` replays four `dev10` units and draws nothing new. Its two predictions were written into the script before it ran, after a one-unit smoke run that the script records.
- The Block M replay redraws worlds of the rerun itself, to see what the repaired arm does on them.
- `dev14_rib_angle_replay.py` redraws the texture and geometry streams of the sixteen ribbed tuples of `dev14`, to read off rib angles the rows do not hold. It was written after the rows. Its one check was written into the script before the angles were read, and is reported as not met.
- `dev15_ray_filter_replay.py` rebuilds the sixteen tuples of `dev15` and passes them through the frozen evaluator again, to read the loss counts of the ray filter that the rows do not hold. It was written after the rows and checks that every replayed row matches the rows file.
- `pinned_generator_timing.py` re-draws one texture field per family that `dev04c` had already drawn, to time the generator. It draws no new tuple, keeps no field and scores nothing.
- Every file named `pinned_*_tabulation*`, and `pinned_extra_tabulations`, `pinned_scorecard`, `pinned_new_endpoints`, `pinned_headline_numbers`, `pinned_timing_table` and `pinned_provenance_table`, was written after the rows it reads. They are descriptive. No bar was set from one, and where one reports a bar it reads the bar from the frozen script's own summary.

**What stayed fixed.** `write_pinned_manifest.py` verifies each of these and stops on the first that fails.

- The verifier in `Return/` hashes to `7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9`, and the harness loaded that file and not the stand-in.
- All 45 files of the first-round manifest and all 68 of the Round 10.11 dev manifest are byte-identical to what Note 006 recorded. Note 006 and Weaver's Note 005 hash to the digests quoted for them.
- The first-round scripts copied into `pinned_rerun/` are identical to their frozen originals, except one line of `gaal_probe_common.py` that gives the repository root from one directory deeper.
- The only files added to `round10_11_dev/` carry `_pinned` in their names.
- `assert_round10_10_dir_coordinate_free` passes on `pinned_rerun/` and its sub-directories, on `round10_11_dev/`, on the first-round directory and on `scratch/fellowship/`.

**Environment.** Windows 11, 8 logical cores, Python 3.12.10, numpy 2.5.5, scipy 1.18.1, single-threaded BLAS, `-B -W error::RuntimeWarning`. No run used a GPU or the network. `external/villa` is not in this checkout, so there is no upstream commit to log, and the manifest says so.

**Digests.** `pinned_manifest.json` lists every file of this return with its SHA-256, size, role and time of writing.

## 16. How to reproduce

Run from `reports/round10_10_gaal_review/pinned_rerun/` with the repository's virtual environment. Set `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `OMP_NUM_THREADS` and `NUMEXPR_NUM_THREADS` to 1, and put `python -B -W error::RuntimeWarning` in front of each script. The verifier must be in `Return/` with the pinned digest. The helper refuses any other file.

```
# focused tests of Note 005, from the repository root
pytest -v -p no:cacheprovider tests/test_round10_10_context_and_physical_anchor.py -k "not deduplicated_air and not historical_10_9"

# the 22 steps of the frozen rerun, one step at a time, with a ledger (resumes after an interruption)
run_pinned_steps.py --workers 6

# section 2, the committed table
pinned_reproduce_committed_table.py --workers 1

# replays of first-round units with the repaired arm alongside (no new entropy)
../round10_11_dev/dev01_anchor_replay.py --block S --workers 1
../round10_11_dev/dev01_anchor_replay.py --block R --world-start 0 --world-stop 1 --families F4_bandpass_warped --workers 1
../round10_11_dev/dev01_anchor_replay.py --block P6 --world-start 21 --world-stop 22 --families F3_voronoi_cellular --workers 1
pinned_blockS_replay_check.py
pinned_blockM_replay_unit.py --world W --family F        # for each of the 12 units of Block M
pinned_blockM_replay_pool.py

# the five batteries on new namespaces: self-test, freeze, run
dev10_oblique_structure_confirmation.py --selftest --worlds 1 --families F3_voronoi_cellular --workers 1
dev10_oblique_structure_confirmation.py --write-freeze
dev10_oblique_structure_confirmation.py --worlds 16 --workers 1
dev11_unrelated_sheets_confirmation.py --selftest --families F4_bandpass_warped --workers 1
dev11_unrelated_sheets_confirmation.py --write-freeze
dev11_unrelated_sheets_confirmation.py --worlds 40 --workers 1
dev13_mixture_confirmation.py --selftest --families F4_bandpass_warped --workers 1
dev13_mixture_confirmation.py --write-freeze
dev13_mixture_confirmation.py --worlds 16 --workers 2
dev14_other_families_probe.py --selftest --workers 2
dev14_other_families_probe.py --write-freeze
dev14_other_families_probe.py --worlds 16 --workers 2
dev14_rib_angle_replay.py                                # rib angles of the ribbed units, replayed (no new entropy)
dev15_weak_texture_probe.py --selftest --workers 1
dev15_weak_texture_probe.py --write-freeze
dev15_weak_texture_probe.py --worlds 16 --workers 2
dev15_ray_filter_replay.py                               # which filter stage removed the landmarks, replayed (no new entropy)

# the station counterfactual on four dev10 units
dev12_station_span_counterfactual.py --smoke
dev12_station_span_counterfactual.py

# tabulations, then the manifest
pinned_headline_numbers.py
pinned_scorecard.py
pinned_new_endpoints.py
pinned_extra_tabulations.py
pinned_context_confirmation_tabulation.py
pinned_rehearsal_tabulation.py
pinned_dev10_dev11_tabulations.py
pinned_anchor_margin_tabulation.py
pinned_displacement_gate_tabulation.py
pinned_mixture_displacement_bias_tabulation.py
pinned_interval_coverage_tabulation.py
pinned_interval_by_share_tabulation.py
pinned_dev14_tabulation.py
pinned_geometry_name_check.py
pinned_timing_table.py
pinned_generator_timing.py                              # one field per family and canvas; a time, not a count
pinned_provenance_table.py
write_pinned_manifest.py
```

- **A frozen battery runs once.** `--write-freeze` refuses to overwrite a freeze. A run refuses to start if a frozen file no longer matches its freeze, or if its rows file already exists. To check a battery, move its rows aside and run it again. To try it on new worlds, copy the script under a new name with a new namespace.
- **Counts reproduce exactly; times do not.** The same namespace redraws the same worlds and gives the same rows. The wall times in section 1 depend on what else the machine was doing.

## 17. What was not done

- **No rehearsal through the committed scene builder.** Prerequisite P5 of Note 006 asks for a rehearsal of the validation schedule through the committed scene builder, on a dev root, with both arms. On the stand-in that builder could not run. It can now that the verifier is here, and I have not done it. `dev06` rehearses a simplified scene of my own. Six of the eight committed cells could be rehearsed today. Cells 6 and 7 name a geometry the builder rejects (section 12.1).
- **No validation screen, no reserved root, no Real-CT, no cloud.** Nothing here is validation evidence. Every world is a development world.
- **The scroll-anatomy file was not consulted.** `external/villa/SCROLL_ANATOMY.md` and `external/villa/AGENTS.md` are not in this checkout. Where this document gives a mechanism, it gives it as geometry of the estimator. It makes no claim about what papyrus contains.
- **The new failures are confirmed on flat worlds only.** `dev10`, `dev11`, `dev13`, `dev14` and `dev15` use the flat builder of the first round. None of A, B or C was probed on the curved or folded geometries.
- **The repaired arm was not run everywhere.** It was run on `dev02`, `dev03`, `dev03b`, `dev05`, `dev06`, `dev10`, `dev11`, `dev13`, `dev14`, `dev15`, on all twelve units of Blocks S and M, and on one unit each of Block R and of the amplification battery. It was not run on Block T or on the other units of R and the amplification battery.
- **Rules that are discussed and were not built.** The minimum-displacement gate of Decision 2, the veto relabelling and the 1,000-decoy rank gate of Decision 3, and a station-consistency rule against failure A. The figures given for the first two are counts of what such a rule would have removed from rows that already exist. None was run as an arm.
- **Two families, two materials.** `dev14` and `dev15` put unrelated sheets and one known shift on the ribbed and the faint family. They hold no oblique structure, no static common field and no contact case on those families, and the context verifier was not run on them.
- **The ribbed family's own hard case was not run.** The verifier's benchmark and Round 10.5 put the wrong candidate of the ribbed family exactly one rib period away. No battery here offers that proposal. The rib period and the strength of the second direction were not varied either.
- **The contrast at which the faint family starts to decide was not measured.** `dev14` sits at a texture variance of 4.9 times the noise variance and `dev15` at 0.078. Nothing was run between them.
- **Small counts.** Most zero counts here rest on 16 to 96 units, and the bounds beside them are wide. A count of zero in 32 units leaves a per-unit rate of up to 8.9 % open.
- **No GPU.** See section 1.
- **Not committed, not pushed.** The merge of `main` is a local commit. Everything else in this return is untracked.

## 18. Holds

Nothing in this return asks for a hold to be lifted, and nothing in it lifts one.

- Real-CT site attributions (`PHerc0800_B04` `W12 cc0034`, `W09 cc0006`; `PHerc0813_B02` `W07 cc1618`, `W24 cc1207`, `W01 cc0046`, `W02 cc0054`): on hold. I made none.
- Method promotion, production thresholds, neural weights, Wave 11: on hold.
- Zero-shift identity: closed. LOBO: descriptive only.
- The noise repair: on hold, as Decision 2 says.
- Validation: both reserved roots unspent. The 24-parent screen was not run.
- GitHub pushes: on hold until Landon says otherwise for this return.
