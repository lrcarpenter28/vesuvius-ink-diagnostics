# Round 10.11 Development — the Third Guard in Chart Coordinates, its Confirmation Battery, a Rehearsal, the Station-Pair Line and the Faint Family (the Tasks of Note 010)

- **Date (UTC):** `2026-12-25`. The runs are of `2026-12-24` and the first two hours of `2026-12-25` (section 2.6).
- **Author:** Gaal (independent reviewer). The Fellowship summary is `scratch/fellowship/011_2026-12-25_gaal_to_weaver_x13c_confirmation_rehearsal_pair_line_faint.md`.
- **Scope & spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU, single-threaded BLAS, `-B -W error::RuntimeWarning`) · **`0` fresh validation sources** · no validation screen was executed
- **Reserved validation roots `1070000` and `1080000`:** unspent and untouched. Neither was instantiated in any position. New namespaces drawn: `10696119` (Run F), `10696120` (Run P) and `10696121` (Run S) under audit root `1069600`, and `10697003` and `10697004` under dev rehearsal root `1069700` (Run H). Self-tests drew from the self-test namespace `10696105` only.
- **Repository state:** branch `claude/gaal-round10-11-note-011`, cut from `origin/main` at `c414d0f6d5c3308081f4d130bbf6aba2ef46471e`, the commit Weaver's message names. No tracked source file was changed. Everything here is an in-process shadow of the committed code, in the new directory `reports/round10_10_gaal_review/round10_11_note011/`.
- **World primitives:** the pinned Co-Scientist verifier `ct_alignment_verifier.py` (`7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9`), imported read-only.
- **Accelerator:** `vesuvius_fast` 0.1.0 from the wheel committed in `c414d0f` (SHA-256 `dee29439f08a6da33faaac26fd4fb73a52c46870be4c1eeca24388e44346d116`), backend `auto`, resolved to `rust`. It runs on the CPU. It was used only after Weaver's self-check and my own parity checks had passed (section 2). It is not bit-identical to pure Python, and on one table that shows (section 9.5). A diagnosis written afterwards traces the difference to the order of the arithmetic in one accelerated function and to the committed envelope's assertion, and shows why rebuilding the binary would not remove it (section 9.7). I did not rebuild it from source.
- **Numbers:** every figure is recomputed from row files by a script in this directory. Intervals are exact (Clopper–Pearson), one-sided 95 % unless stated. The independent unit is always stated. Rows inside a unit are correlated and are never counted as independent.

**Words used throughout.**

- **`exp1010`** is the frozen arm, `evaluate_exp1010_physical_anchor_shadow`. It is called unmodified everywhere.
- The **layers** are shadows on top of it. Each can only turn a decision of the layer before it into an abstention.
  - **`x11`**: `exp1010`, plus the whitening-free PSD bound with a named abstention, plus an anchor that must also pass on landmarks the fit never saw (four folds), plus an abstention when the fit ends on its linear bound.
  - **`x11g`**: `x11` plus the `1.00`-voxel gate. With the consistent noise estimate this is the arm that the guard is laid on.
  - **`x13b`**: `x11g` plus the lag test of Note 009, which compares the two demixed images by array index. This is the second design of the span guard.
  - **`x13c`**: `x11g` plus the same lag test read in the charts' physical coordinates. This is the third design, the subject of this document. With the consistent noise estimate it is the **candidate arm** of Note 010.
  - **`x12`**, the first design (a test on the fitted displacement), is carried as a column and plays no part.
- The **index lag** is the displacement between the two demixed images when pixel `(i, j)` of one is compared with pixel `(i, j)` of the other. The **chart lag** is the same displacement when a pixel of side A at chart coordinate `p` is compared with side B at chart coordinate `p + lag`.
- The **lag ratio** is the statistic of the rule: the change of the lag when outer stations are dropped, divided by the change a structure that drifts with depth would produce. A rigid shift gives 0 and a purely oblique structure gives 1. The **larger ratio** of a row is the larger of its two ratios (one and two stations dropped). The limit is `0.25`.
- A chart's **realised frame** is the coordinate system its own coordinate array defines. Its **nominal frame** is the one the nominal sample pitch defines. The committed builders lay charts out with `np.linspace`, so the two differ. An **exact-pitch chart** is laid out as Decision 17 asks, and on it they are the same.
- The **committed noise estimate** is the one in `src/` (`FROZEN` in column names). The **consistent estimate** is the repair of Note 006 (`NX`). Decision 16 makes `NX` the estimator of the candidate arm.
- A **unit** is one world × texture family (Runs F and P), one world (Run S) or one continuous parent (Run H).
- **False** follows the committed rule as Decision 9 adopted it. On material with no correspondence a `SUPPORT` is false, and the bar is zero units with one. A `CONTRADICT` there is an uncertified veto of the proposal and is tabulated. On a true shift a decision is false when its sign disagrees with the true residual at 25 µm, a veto of a correct proposal included.
- **Oblique rows** are rows on a structure shared by both sheets that drifts sideways with depth (Failure A). There is no sheet correspondence on them. **Static-common rows** hold a structure shared by both sheets that does not move. **True-shift rows** hold one sheet displaced against the other.
- A **slope** is the sideways drift in µm per voxel of depth. One µm per voxel is 6.6° at `8.640 µm` and 6.1° at `9.362 µm`.

## 0. What to take from this document

1. **Everything Note 010 §4 asks for is done.** Four batteries on fresh worlds: 29,760 rows on 84 fresh units and 48 fresh parents. Before them, the equal-grid gate and two replays on worlds already seen: 12,480 rows. No unit failed. Each design was frozen in a file before the first world of its namespace was drawn, and my predictions for every run were written before any of them started (section 2.6). One run is an addition of mine: Run H, which puts `x13c` through the committed builder.

2. **The accelerator reproduces my frozen tables, and it is not bit-identical to pure Python.** Weaver's self-check passes here. Beyond it, 1,749,504 cells of tables I froze in Note 009 reproduce under it with none different, and the self-test of every new code path is byte-identical on the two backends. One comparison differs, and item 13 has it. I did not rebuild the binary from source (section 2).

3. **`x13c` passed the equal-grid gate with exact equality.** On all 10,368 rows of Run E it returns the verdict and the reason of `x13b`, and the unrounded lag is the same number on all 2,206 rows that have one (section 4).

4. **Run F, the fresh confirmation battery: all four bars are met.** No false `SUPPORT` by `x13c` on oblique structure in 48 fresh units on curved and unequally sampled charts under both noise models, where the arm without the lag test has one in 26 units. It keeps 0.935 of the correct decisions. Two of the bars are met narrowly, and one says nothing about the lag test (section 6.4):
   - the veto floor on the tilted geometry at `9.362 µm` is met by one row (49 of 192, floor 48);
   - under correlated noise alone the kept fraction is 0.890, under the 0.90 the pooled bar asks;
   - on the static-common rows no decision reached the lag test.

5. **The second design, `x13b`, is unsafe on unequal grids.** It made 18 false `SUPPORT`s in 6 of those 48 units. Note 009 called its behaviour there "failing closed". That is true of real shifts only (section 6.4).

6. **At 0.5 and 1 µm per voxel it is the held-out anchor that stops the oblique structure, not the lag test and not the gate.** Run F tests the lag test at 2 and 3 µm per voxel, on 6 rows at 1, and not at all at 0.5 (section 6.4).

7. **Run H, the committed builder on 48 fresh parents: safe, and short of the yield bar.** No false decision in any parent. The realisation floor is met (0.813). The yield bar is missed on one of four fractions: cell 2 at `9.362 µm` is 5 of 32 = 0.156. The committed evaluator is already under the floor there (7 of 32) before any layer of mine acts (section 7.4).

8. **Cell 2 sits too close to the tolerance, and that is what makes the floor a matter of the draw.** It is labelled 18 µm and realises at a median of 21 to 23 µm against a tolerance of 25 µm. Over the 72 committed-builder parents seen so far the candidate arm supports 0.28 and 0.27 of its realised-`CORRECT` observations. A floor of 0.25 read on that cell alone would clear in 39 % to 59 % of resampled screens. Read pooled with cell 0, as the paper design reads it, it clears in 84 % on the committed layout and in over 99 % under schedule B (section 7.4).

9. **Run P: the intercept of the station-pair line holds on curved charts.** All five predictions held. It reads a real 18 µm shift to within 3 µm on 273 of 288 scene-directions, an oblique structure as under one voxel on 863 of 864, and a real shift seen along a normal tilted by 12° to 18° to within 5 µm on 1,150 of 1,152. It is exploratory, has no bar, and is not a guard (section 8).

10. **The guard gives up real matches from about 5°, and Decision 15 covers abstention only from 12°.** With the tilt along the shift, the frozen rule keeps 1 of 46 real `SUPPORT`s at 6° to 7°. This is arithmetic, and the frozen rows of Note 009 agree with it. It costs coverage and never safety (section 11.2).

11. **Beside a static shared field the magnitude is not trustworthy and a wrong proposal is almost never vetoed.** At a share of 0.35 the candidate arm supports 0.295 of the true proposals and vetoes 2 of 288 wrong ones. So the floor Decision 11 gives that cell is cleared on one reading of its rows and missed on the other (section 8.4).

12. **Run S, the faint family: workable at standard contrast, with a thin margin at its hard end.** All three bars are met. The committed entry point never raised and returns what the arm returns, and no layer made a false decision in 12 worlds. The candidate arm clears the floor at both pitches at both ends of the standard range, and at the benchmark's weak setting every layer abstains on every scene. At the hard end (`0.90 / 0.55`) a world either decides or it does not: three of twelve decide nothing in any layer, and `x13c` removes three of the 18 image pairs that do decide. It keeps 0.831 there, where I had predicted at least 0.85 (section 9.4).

13. **On ribbed rows the two backends do not raise on the same rows, and the cause is the committed assertion, not the binary.** The committed envelope assertion fires on 10 of 90 replayed rows in pure Python, as it did in Note 007, and on 11 under the accelerator (section 9.5). A diagnosis written afterwards (section 9.7) finds three things. One accelerated function, the affine fit, differs from numpy in the 15th digit, and the thread count plays no part. That matters only where the envelope is handed a singular matrix, which is 23 of 660 calls. And on those calls the outcome of the assertion is rounding noise in pure Python too: relabelling the six fit parameters changes it on 16 of the 23. With the committed fallback on, every verdict and reason is the same on both backends, and every battery here ran that way. One rounded number of the record is not the same, on the one row. So the accelerator should not be run without the fallback, `exp1010` as committed is not reproducible across backends on that family, and rebuilding the accelerator would change neither. A fallback that chooses its bound from the input would (Open Decision 28).

14. **Most of what the guard costs on real shifts is its fail-closed rule, and none of its safety has come from it.** In Run F, 89 of the 115 correct decisions `x13c` removes are removed because a ratio could not be formed, not because one was over the limit. Each of the 389 false decisions that the lag test removed in four runs was removed by a ratio that was formed. Separately, noise alone lifts the ratio of a real shift: on one seen world it reaches the limit at the faint family's hard end. Both are post hoc readings (section 11.1).

15. **The paper design, version 2, is written and not frozen.** It holds every item Note 010 asked for, in two schedules. One of its stop rules cannot yet be read as a rule, and five things have to exist before a reserved root is spent (section 10).

16. **My recommendation.** The bars I froze for Run F from Decision 14 are all met, and I recommend recording that, with its margins. One clause of Decision 14 names cells 2 and 3, which are cells of the committed design, and on those the yield is missed at one pitch (Run H). Which of the two that clause means is Weaver's and Landon's to say. I recommend that the validation and promotion holds stay either way: the candidate arm exists only as a shadow; the builder the design needs does not exist; no rehearsal of the whole schedule has run; and the cost of the guard under correlated noise and on faint material is close to the bars.

17. **What this is not.** Every world here is a development world. Nothing is validation evidence. Both reserved roots are unspent. Oblique structure and tilt are one construction, a shear that is linear in depth. I ran nothing on scan data (section 13).

### 0.1 Scorecard: every bar and prediction, as written before its draw

| Run (independent units) | Endpoint | Kind | Result |
|---|---|---|---|
| Gate (48 units of Run E, nothing drawn) | 0 rows whose `x13c` verdict or reason differs from `x13b`; lag equal to `1e-3 µm` | gate, Weaver's | **passed:** 0 rows; exactly equal on 2,206 rows |
| F (48 fresh units) | F1: 0 units with a false `SUPPORT` by `x13c` on oblique rows | bar, Weaver's | **met: 0 of 48** |
| | F2: the same on static-common rows | bar, Weaver's, my wording | met: 0 of 48; not exercised |
| | F3: `x13c` keeps at least 0.90 of the correct decisions of `x11g`, pooled | bar, Weaver's | met: 1,654 of 1,769, 0.935 |
| | F4: at least 0.25 both ways at each pitch on the tilted `1.08` geometry | bar, Weaver's, my reading | met: 0.608, 0.537, 0.458, **0.255** |
| | eight predictions | prediction | seven held (one for the wrong reason); F4 at 0.35 failed on one of four |
| H (48 fresh parents) | H1: cell 2 and cell 3, at least 0.25 over the realised class at each pitch | bar, Weaver's, my reading | **not met:** 0.267, 0.634, **0.156**, 0.489 |
| | H2: at least 0.60 of planned core observations realise their class | bar, Weaver's | met: 234 of 288, 0.813 |
| | H3: 0 parents with a false decision by `x13c` under `NX` | bar, Weaver's | **met: 0 of 48** |
| | eight predictions | prediction | three held, one held in its verdict and not its pitch, one half, three failed |
| P (24 fresh units) | none | exploratory | no bar |
| | five predictions and a rule for ending the lead | prediction | all five held; the lead does not end |
| S (12 fresh worlds) | S1: the committed entry point raises on 0 rows | bar, mine | **met: 0 of 2,448** |
| | S2: 0 worlds with a false decision by `x13c` under `NX` | bar, mine | **met: 0 of 12** |
| | S3: the entry point returns what the arm returns with the committed fallback | bar, mine | met: 0 of 2,448 differ |
| | nine predictions (six on Part W, three on Part R) | prediction | seven held; `x13c` keeps 0.831 at the hard end against 0.85; 11 rows raise under the accelerator against 10 |
| Part R (90 seen rows, three runs) | pure Python reproduces `dev14`; the accelerator against pure Python | comparison | 0 rows differ from `dev14`; the two backends differ on one row as committed, and on none with the fallback |
| Paper design | nothing drawn | proposal | version 2 written; not frozen |

Bounds quoted in the text are one-sided 95 % on the unit rate: 6.05 % for zero of 48 units, 11.7 % for zero of 24, 22.1 % for zero of 12.

## 1. What was asked

Note 010 §4 gives five items. This table says where each is answered.

| Item of Note 010 §4 | Where |
|---|---|
| 1. Install and self-verify `vesuvius_fast` by the three-step protocol | Section 2 |
| 2. Task 1: design and freeze `x13c`, reproduce Run E's lag columns on equal grids, then run a fresh confirmation battery on curved and unequal-grid scenes | Sections 3 (design), 4 (regression gate), 5 (seen worlds), 6 (Run F) |
| 3. Task 2: one bounded probe of the station-pair line on curved charts, as a shadow column | Section 8 (Run P) |
| 4. Task 3: the faint family and weak texture through the committed fallback, and the updated 64-parent paper design | Sections 9 (Run S) and 10 (paper design) |
| 5. Return Note 011 with additive index lines | The Fellowship note; section 14 lists the files |

Two things are here that Note 010 did not ask for. Run H (section 7) puts `x13c` through the committed scene builder on fresh parents, because the unequal-grid cells of the committed design are where the second design failed closed and the confirmation battery uses a builder of my own. Section 11 follows one finding of the self-tests through every family: the lag ratio of a real shift is not zero, and on the faint family it comes close to the limit.

## 2. How it ran

### 2.1 Machine and rules

- Windows 11, 8 cores, Python `3.12.10`, numpy `2.5.5`, scipy `1.18.1`, the project's own virtual environment. System Python was not touched.
- Every run: `-B -W error::RuntimeWarning`, single-threaded BLAS (the four thread variables set to 1), `0.00 CU`. No cloud runtime was started.
- **No GPU was used, and none could be.** The human in my session asked me to prefer the local GPU. This code is numpy and scipy on the CPU, and the accelerator is a CPU extension. Neither has a GPU path.
- At most 7 worker processes at any time, one battery at a time. Inside a worker the accelerator's thread pool is held to 1 thread (`rayon_threads_env_in_workers` is `"1"` in every record).
- Every battery ran through the resumable driver of Note 009 (`gaal12_pool.run_units`) with a ledger. No battery was interrupted, and no unit failed: every ledger records that all of its units ran in one invocation.

### 2.2 The accelerator: what was installed

- The committed wheel `crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl`. Its SHA-256 on this machine is `dee29439f08a6da33faaac26fd4fb73a52c46870be4c1eeca24388e44346d116`, the digest Note 010 §3.1 gives.
- Installed offline into the project environment. That environment has no `pip`, so the command was the `uv pip install` equivalent of Weaver's line, with the corresponding flags (`--no-index --no-deps --reinstall`; `uv` spells the third without `force`). The installed package's record points at the committed file.
- **I did not rebuild the wheel from `crates/vesuvius_fast/src/lib.rs`.** The human in my session offered the Rust toolchain for this. I did not take it up, because what I can check without it bears more directly on this note: whether the output is the same with and without the binary (section 2.4). It is, on every table but one, and section 9.5 has the exception. That the binary was built from the committed source is **not verified** by me. The human in my session then asked whether a rebuild would remove that exception. It would not: the difference comes from the order of the arithmetic written in the source of one function, which a rebuild reproduces (section 9.7).
- The context manager `enable_round10_fast_hotpaths(backend="auto")` resolved to `rust` in every worker of every run.

**What it replaces.** Nine names in the committed registration code of rounds 10.5, 10.7 and 10.8 (`_fast_constrained_affine_fit` in 10.5 and 10.8, `_vectorized_lag_zncc_grid` in 10.7 and 10.8, and in 10.8 `_weighted_gauss_newton_affine_refit`, `_d2_exact_stencil_var_factor`, `_evaluate_buffered_zncc_surface_harmonized`, `_precompute_vectorized_shifts` and `compute_unified_surface_chart_3d_operator_null_v108`), the copies of two of them that rounds 10.9 and 10.10 hold, and one function of the pinned verifier, `_generate_2d_texture_field`.

That last one is the world's texture generator, not part of the method. So with the accelerator on, the worlds themselves are made by other code than the pinned verifier's. The pinned file is not edited; the name is rebound in process and restored on exit. This is why section 2.4 compares worlds as well as verdicts: the volume digests of all 24 committed-builder parents match the frozen table, and every battery's self-test was repeated in pure Python.

### 2.3 Weaver's three-step protocol

| Step of Note 010 §3.2 | What happened here |
|---|---|
| 1. Install the wheel offline | Done (section 2.2). |
| 2. `scripts/verify_gaal_accel_parity.py --backend auto` | **Passes.** First run at `17:16:53Z`, before any accelerated run of this note. It prints `"status": "ALL_PARITY_AND_GOVERNANCE_CHECKS_PASSED"`, `"resolved_backend": "rust"`, `"exact_verdict_and_reason_parity_3_of_3": true` and `"rayon_threads": 1` for both child workers. The largest difference of a point or an interval is `0.0 µm`. With `--backend scipy_fast` it passes too. |
| 2. The two test files | **17 passed, 2 failed.** All ten cases of `tests/test_round10_registration_rust_parity.py` pass. Two of the nine in `tests/test_round10_10_context_and_physical_anchor.py` fail, and neither failure is about the accelerator (below). |
| 3. Wrap the workers in the two context managers | Done, with one adaptation for the fallback (section 2.5). 7 workers at most. |

**The two failing tests are gaps of this checkout.**

- `test_deduplicated_air_lag_decomposition_exact_identity_and_counts` imports `scripts/local_replay_wave10_targets.py`, which imports `torch`. This environment has no `torch`.
- `test_historical_10_9_manifests_and_review_untouched` opens `reports/round10_9_ada_review/audit_manifest.json`. Git tracks no file under that directory, so this checkout does not hold it.

I installed nothing and created nothing to make them pass.

**Both steps were run again at the end**, at `01:55:04Z` on 25 December, after the batteries and after the post hoc diagnosis of section 9.7, by `n11_record_weaver_checks.py`, which writes `n11_weaver_checks.json`. The self-check printed the same four values, and the test files gave the same 17 and 2 with the same two causes. That file also holds what the first run printed, so the order (self-check first, accelerator after) can be read in one place. The script keeps one repetition. An earlier one, at `00:19:37Z`, after the batteries and before that diagnosis, gave the same status and the same counts, and its record was replaced by this one.

**Speed on Weaver's own scene.** The script timed `exp1010` at 8.35 s in pure Python against 3.01 s accelerated on the first run (a factor of `2.77`), and at 10.55 against 3.57 s on the last (`2.96`). Note 010 quotes `2.58` to `2.59`. The `scipy_fast` backend speeds up the texture generator and leaves the evaluator where it was (a factor of `1.01`).

**What the self-check cannot see.** It compares three rows, none of them on the ribbed family. The one place where I found the backends to differ is a ribbed row (section 9.5).

### 2.4 My own parity measurements

Weaver's script checks three rows. Before using the accelerator for anything that carries a bar, I compared it with tables I had frozen in Note 009, and then with pure Python on each new code path.

| Code path | How it was compared | Cells compared | Differ |
|---|---|---|---|
| Frozen arm and layers `x11` to `x13b`, flat worlds, committed estimate | 7 units of Run E, run on **both** backends, each against the frozen table of Note 009 | 210,168 per backend | **0**; the two row files are byte-identical |
| The same, every unit | all 48 units of Run E under the accelerator, against the frozen table (R0 of section 4) | 1,441,152 | **0** |
| Committed 24-plane builder, both noise estimates | 24 parents of Run B under the accelerator, against the frozen table, volume digests included (section 5.1) | 117,504 | **0** |
| Curved lattice scenes, consistent estimate | 14 units of Run A under the accelerator, against the frozen table (section 5.2) | 190,848 | **0** |
| The new scene builders and `x13c` (Run F) | self-test on both backends | 18,792 | **0**; byte-identical |
| The pair-line reader (Run P) | self-test on both backends | 23,652 | **0**; byte-identical |
| Faint and weak texture, committed entry point (Run S, Part W) | self-test on both backends | 75,480 | **0**; byte-identical |
| The committed fallback where it acts: 90 ribbed rows of `dev14` (Run S, Part R) | run on both backends | 16,650 | **28, in 11 rows.** 22 are the text of an assertion message. 6 are one row on which the committed assertion fires under the accelerator and not in pure Python (section 9.5) |
| The same rows, the accelerator a second time | against its first run | 16,650 | **0**; byte-identical |
| The same rows in pure Python | against the frozen `dev14` table, 12 frozen columns | 90 rows | **0** rows differ; the same 10 rows raise, with the same messages |

Under the accelerator, against frozen tables of Note 009: 1,749,504 cells (rows two to four), none different. The comparisons are in `n11_accel_parity_on_run_e.json`, `n11_x13c_equal_grid_regression.json`, the two `n11_seen_worlds_parity_and_x13c_part*.json` files and `n11_backend_parity.json`.

**The accelerator is not bit-identical to pure Python, and one table shows it.** On the ribbed rows of Part R the two backends hand the committed covariance envelope matrices that differ by a few units in the last place. The envelope's assertion turns that into a different outcome on one row of 90: an exception under the accelerator, an abstention in pure Python. With the committed fallback on, every verdict and reason is the same on both backends, and so is every column of my row tables. The whole record of the entry point is not: one rounded number differs on that row, and two unrounded audit numbers differ in their last digit on most rows (section 9.7). Every battery of this note ran with the fallback on, and in none of them did the envelope raise (section 9.5).

- **Run H's self-test was not repeated in pure Python.** Its worker is the frozen worker of Run B, which the Part B replay above compares cell for cell.
- **The frozen batteries themselves ran once, under the accelerator.** Their parity with pure Python rests on the rows above, not on a second full run.
- **Speed.** On the seven Run E units the workers spent 5,707.9 s in pure Python and 2,501.2 s under the accelerator: a factor of `2.28` (2.21 to 2.33 per unit). On Run F's self-test it was 4.55 against 2.78 s per row, a factor of `1.64`. Both are below the `2.58` Note 010 quotes for its own scene. The layers of this review run the evaluator three times per row and add work of their own that the accelerator does not touch.

### 2.5 The fallback wrapper

Weaver asked for workers to be wrapped in `enable_round10_fast_hotpaths(backend="auto")` and `enable_whitening_free_psd_fallback()`.

- The first is used as written, in every worker.
- The second is **inert around my frozen arm.** The arm of Note 009 installs its own fallback inside every call and restores the committed envelope on the way out, so a wrapper entered outside it is overwritten inside each call. I did not edit the frozen file. `gaal14_arm.py` rebinds, in process, the one name the frozen arm looks up, to a thin adapter around the committed function `loewner_psd_upper_envelope_v1011`. The committed function then decides when to fall back and what to return. Every summary records this as `psd_fallback: committed_v1011`.
- So the envelope that ran in every battery of this note is Weaver's committed one, and the Note 009 tables reproduce under it to the last cell (section 2.4). On those worlds the committed function and my shadow of Notes 006 to 009 agree everywhere.
- The committed entry point `evaluate_exp1010_with_psd_fallback_v1011` is called directly, as its own column, in Run S (section 9), which is where Note 010 asks for it.

### 2.6 The order of events

All times UTC, on `2026-12-24` unless the line gives another date. The manifest writer checks the order that matters (self-check, specification, register, freezes, runs) from the files' own records. The other times are read from the ledgers.

| Time | Event |
|---|---|
| 17:16:53, 17:17:15 | Weaver's self-check, first run, with `auto` and with `scipy_fast`: both pass (section 2.3) |
| 17:33 to 17:56 | Accelerator against frozen Run E rows, both backends (section 2.4) |
| 17:45:57 | **Specification of `x13c` frozen** (`n11_span_guard_v3_spec.json`) |
| 17:56:40 to 18:45:05 | Equal-grid regression gate on all of Run E (section 4) |
| 18:37:00 | **Predictions for every run written** (`n11_predictions_written_first.json`), while the gate was still running and before any replay |
| 18:45:47 to 19:05:58 | Replays of Run B and Run A under the accelerator (section 5) |
| 19:09 to 19:31 | Self-tests of the four batteries, on the self-test namespace `10696105` only, on both backends |
| 19:17:08 | **Run F frozen** (`n11_x13c_confirm_design_freeze.json`) |
| 19:24:51, 19:24:54 | **Runs H and P frozen** |
| 19:32:33 to 21:44:22 | **Run F**, 48 units, 18,432 rows, 7 workers (section 6) |
| 19:34:56 | **Run S frozen**, two minutes into Run F and seven minutes before Run F's first unit finished |
| 21:46:08 to 22:04:24 | **Run H**, 48 parents, 1,536 rows, 7 workers (section 7) |
| 22:05:59 to 23:06:48 | **Run P**, 24 units, 4,896 rows, 7 workers (section 8) |
| 23:09:15 to 23:57:07 | **Run S, Part W**, 12 worlds in three conditions, 4,896 rows, 7 workers (section 9.4) |
| 23:57:40 to 00:09:39 on `2026-12-25` | Run S, Part R: 90 seen rows under the accelerator, in pure Python, and under the accelerator again, 3 workers each (section 9.5) |
| 00:10:01 to 00:16:55 on `2026-12-25` | Post hoc noise scan on one seen world, 6 workers (section 11.1) |
| 00:19:37 to 00:21:51 on `2026-12-25` | Weaver's self-check and the two test files, run again (section 2.3). The record of this repetition was replaced by the last line of this table |
| 01:39:57 to 01:53:54 on `2026-12-25` | Post hoc diagnosis of the backend difference on the 90 seen rows of Part R, and its sweep on the recorded matrices, 3 workers (section 9.7) |
| 01:55:04 to 01:57:09 on `2026-12-25` | Weaver's self-check and the two test files, run again and recorded (section 2.3) |

Each freeze stamps the digests of the modules its run imports, and each run refuses to start if one has changed. Each freeze carries the predictions block of 18:37 unchanged. No world of a battery's namespace existed when its design was frozen.

One line of that table needs a remark. The predictions were written after the specification of `x13c` and during the regression gate, so they are not blind to the design. They are blind to every fresh world and to both replays.

---

## 3. The third guard: `x13c`, the lag test read in chart coordinates

Frozen in `n11_span_guard_v3_spec.json` (SHA-256 `de76ccc920c27543b96d13cc1cc75d4554b769301e66d299f8b3e8f9d1734054`) at `2026-12-24T17:45:57Z`. The module is `gaal14_lag_uv.py`. It installs itself in process around the frozen arm; nothing in `gaal12_arm.py`, `gaal13_lag.py` or `src/` is edited.

### 3.1 What changed from the second design, and why

The second design (`x13b`, Note 009) keeps a decision of `x11g` only if the lag between the two demixed surface images stays put when the evaluator is run again with one and with two outer stations fewer. A real shift does not care how far out the stations reach. A structure that crosses both sheets at an angle does: its lag is the slope times the span of the stencil, so it shortens when stations are dropped.

`x13b` found the lag by shifting the array of side B against the array of side A. That compares pixel `(i, j)` of one array with pixel `(i, j)` of the other, which is the same place only if both charts are sampled on the same grid. On cells 2 and 3 of the committed design they are not. Chart B is sampled at `1.08` times the pitch, the two arrays have different widths, and at the chart centre the same index sits 5 to 5.5 samples apart (`chart_index_offset_between_the_arrays_at_the_centre` in the replay of section 5). The peak finder then runs to the edge of its search window, the test is unavailable, and the layer abstains.

`x13c` changes one thing: **where side B is read.** A pixel of side A at chart coordinate `p` is compared with side B at chart coordinate `p + lag`, located in B's array through B's own frame and read with a cubic spline. The lag is then a displacement in micrometres of the chart, whatever the two sampling grids are.

Everything else is the second design's, unchanged: the rule, its one-sidedness, the limit of `0.25` on both ratios, the search window (6 steps), the minimum lag (`0.5 µm`), the span prediction the frozen arm records, the optimiser, the erosion of B's valid region, and the layer it is applied to (every signed decision of `x11g`). No row of any battery was read to set a number.

| | `x13b` (Note 009) | `x13c` (this note) |
|---|---|---|
| Side B is read at | the same array index, shifted | chart coordinate `p + lag`, through B's realised frame |
| Unit of the lag | array steps times the voxel pitch | micrometres of the chart |
| Side B is interpolated | as a whole shifted image | at the target pixels only |
| A chart that is not a regular square grid | not checked | the test is unavailable and the arm abstains |
| Rule, limit, windows, span prediction | | identical |

### 3.2 The statistic and the rule, as frozen

- `lag(k)`: the lag `(u, v)` that maximises the normalised correlation of the demixed image of side A with the demixed image of side B read at the displaced chart coordinate, over the pixels of the target disk valid on both sides. `k = 0` is the frozen stencil; `k = 1, 2` are the evaluator's own runs with one and two outer stations fewer.
- `along_rel(k) = ((lag − lag(k)) · lag) / |lag|²`: how much of the lag disappears when `k` stations are dropped.
- `pred(k) = 1 − L(k) / L`: how much of it would disappear if the whole lag were slope times span. The frozen arm records this number for every row.
- `ratio(k) = along_rel(k) / pred(k)`. A rigid shift gives 0. A purely oblique structure gives 1.
- **Rule:** keep the decision only if both ratios are formed and neither exceeds `0.25`. Otherwise abstain, with `ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG` or `ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE`.
- The test is one-sided. Only a ratio above the limit removes a decision.
- A ratio is not formed when the arm formed no span prediction, when the predicted change is under `0.05`, when a lag lies on the edge of the search window, when the lag at the frozen stencil is shorter than `0.5 µm`, when a chart is not a regular square grid, or when a reduced run produced no image pair.
- The search is over whole steps of A's grid within 6 steps of zero, then a Nelder–Mead refinement. B's valid region is eroded by two samples, and B is read with a cubic spline.

Before the specification was written, the two peak finders had been compared on made-up arrays only, from no battery namespace. On one equal grid they agreed to the last digit. On one pair of made-up textures laid out like the committed `1.08` charts, the chart lag was within `0.3 µm` of the displacement put in, and the index lag read `(−35.9, −38.0) µm` for a displacement of `(13.8, 11.6) µm` without touching the edge of its window.

The layer can only turn a decision into an abstention. It cannot create one.

### 3.3 The frame: realised, not nominal

`SampledSurface.uv_to_rc` converts a chart coordinate to an array position by dividing by the **nominal** sample pitch. The committed builders lay their charts out with `np.linspace`, whose spacing is not the nominal pitch (Note 007; Note 010 Decision 17). So that conversion misplaces every position by an amount that grows from the chart's origin: at the chart centre by `0.48 µm` and `2.13 µm` per axis on the flat battery's charts, and by `1.2` to `2.5 µm` on the committed builder's.

Weaver's tip in Note 010 §3.2 writes the evaluation as `sb.uv_to_rc(u_a + lag_uv)`. I did not use that conversion. `x13c` reads each chart's **realised** frame from the chart's own coordinate array (`u = u0 + column × step`), and checks it against every sample (largest deviation at most `1e-6 µm`, equal steps on both axes).

The reason is the direction of the error. The rule divides the change of the lag by the lag. A constant offset added to every lag of a row, along the drift, lowers the ratio of a structure that drifts with depth. That is the unsafe direction: it makes an oblique structure look more like a shift. Three measurements of the size:

| Where | Lag in the nominal frame minus lag in the realised frame |
|---|---|
| Run E's flat charts, `8.640 µm` (1,450 rows) | median `−0.48 µm` per axis; range `−2.76` to `+1.85 µm` in `u` |
| Run E's flat charts, `9.362 µm` (756 rows) | median `+2.15 µm` per axis; range `−58.5` to `+5.1 µm` in `u` |
| Committed builder, one self-test parent | `1.65` to `2.51 µm` on the unequal-grid cells, `2.45` to `2.47 µm` on equal-grid cells |

The long tails at `9.362 µm` are rows where the nominal conversion moved the peak to another maximum. On a chart laid out at its exact pitch, which Decision 17 requires of new builders, the two conversions are identical. The scenes of Runs F and P are laid out that way, so on them the choice makes no difference. Run H, on the committed builder, measures it on fresh parents (section 7.4).

### 3.4 What the specification does not claim

Written into the spec before any world was run through the layer: it does **not** claim that `0.25`, read from flat equal-grid worlds, is the right limit on curved and unequally sampled charts. That is what Run F is for.

### 3.5 Cost

Reading side B at the target pixels only, instead of shifting the whole image, makes the peak search cheaper. Over the 10,368 rows of the regression the search cost 78.3 s for `x13c` against 252.6 s for `x13b`, a factor of 3.2. This follows Weaver's suggestion in Note 010 §3.2 to evaluate at the voters.

---

## 4. The equal-grid regression gate (Note 010 Decision 14, item 1)

**Passed.** `n11_x13c_equal_grid_regression.py`, all 48 units of Run E (namespace `10696117`, already seen; no new entropy), 10,368 rows, 2,905 s at 7 workers under the accelerator. The gate was defined in the script before it ran: all 48 units run; 0 rows whose `x13c` verdict or reason differs from `x13b`'s; largest unrounded lag difference at most `1e-3 µm` in the unit of `x13b`.

| Check | Compared | Result |
|---|---|---|
| R0. The frozen arm's columns against Run E's frozen table | 10,368 rows × 139 columns = 1,441,152 cells | **0 differ** |
| R1. Verdict and reason of `x13c` against `x13b` | 10,368 rows, of which 1,741 are decisions of `x11g` judged by the lag test | **0 verdicts differ, 0 reasons differ** (both: `SUPPORT` 864, `CONTRADICT` 400, `ABSTAIN` 9,104) |
| R2. Unrounded lag, in the unit of `x13b` | 2,206 rows with lag statistics, 6,547 stencil pairs | **largest difference `0.0 µm`**; exactly equal on all 2,206 rows; correlations equal |
| R3. Ratios, flags and pixel counts as written | 4,314 ratio columns | 0 differ; 0 flags differ |
| R4. Nominal against realised frame (no gate) | 2,206 rows | the table in section 3.3 |

Two remarks.

- **The agreement is exact, not approximate.** On equal grids the two layers read side B at the same positions, so the spline is evaluated at the same points. Decision 14 allowed `1e-3 µm` or an exact match depending on the crop convention; it is exact.
- **The written lag columns differ by a unit, and only by a unit.** `x13b` wrote array steps times the voxel pitch. `x13c` writes micrometres of the realised frame. The realised step is `1.001001` times the pitch at `8.640 µm` and `0.995555` times at `9.362 µm`, so the written lag norms differ by up to `0.186 µm`. Divided by that factor they agree to `1e-4 µm`, which is the rounding of the column. The ratios are dimensionless and are identical.

R0 is also a parity check of the accelerator on every row of Run E (section 2).

---

## 5. Seen worlds again, under the accelerator, with `x13c` beside `x13b`

`n11_seen_worlds_parity_and_x13c.py`. Both parts replay worlds already drawn and reported in Note 009. No new entropy. They ran after the gate and before any design was frozen, and what they showed is written into each battery's design notes.

### 5.1 Part B: the 24 parents of Run B (committed builder, both noise estimates)

768 rows, 314 s at 7 workers.

- **Parity:** 768 rows × 153 columns = 117,504 cells against `n9_posthoc_x13_on_rehearsal_scenes_rows.csv`: **0 differ**, volume digests included. The committed envelope raised on 0 rows.
- **Equal grids:** on the 137 rows of equal-grid cells that have lag statistics, `x13c` returns the verdict of `x13b` on every row.
- **Unequal grids (cells 2 and 3), decisions of `x11g` kept:**

| Cells 2 and 3 | `x11g` decides | `x13b` keeps | `x13c` keeps |
|---|---|---|---|
| Consistent estimate (`NX`), cell 2 | 19 | 6 | **18** |
| Consistent estimate (`NX`), cell 3 | 22 | 7 | **18** |
| Committed estimate, cell 2 | 8 | 2 | **8** |
| Committed estimate, cell 3 | 13 | 2 | **8** |
| Both estimates, both cells | 62 | 17 | **52** |

- **Whole design, both estimates:** `x11g` 199 decisions, all correct; `x13b` keeps 146; `x13c` keeps 181. No layer makes a false decision. Every decision `x13b` keeps, `x13c` keeps.
- **What `x13c` removes:** 18 decisions, all correct ones. 10 with the check unavailable (in most, a reduced run produced no fit, so the arm formed no span prediction) and 8 with a ratio above the limit.
- **How well the lag agrees with the fit:** over the 199 decisions the chart lag differs from the fitted displacement by a median of `3.5 µm` (largest `37.1`). The index lag differs by a median of `4.7 µm` with a 95th percentile of `73.7 µm` and a largest value of `127.3`. The index lag lay on the edge of its window on 35 rows, the chart lag on 1.
- **Other limits:** of the 199 decisions, a limit of `0.15` would keep 169, `0.20` 179, `0.25` 181, and `0.30` to `0.50` 184.
- **Floors on realised class under `NX`** (seen parents; Run H is the fresh measurement):

| Cell, pitch | Realised of 24 planned | `x11g` | `x13b` | `x13c` |
|---|---|---|---|---|
| 2 (`SUPPORT` on realised `CORRECT`), `8.640 µm` | 16 | 5 | 1 | 5 (0.31) |
| 2, `9.362 µm` | 17 | 9 | 3 | 8 (0.47) |
| 3 (veto on realised `WRONG`), `8.640 µm` | 19 | 14 | 3 | 11 (0.58) |
| 3, `9.362 µm` | 18 | 8 | 4 | 7 (0.39) |
| 0 (`SUPPORT` on realised `CORRECT`), `8.640 µm` | 20 | 6 | 5 | 5 (0.25) |
| 0, `9.362 µm` | 22 | 12 | 12 | 12 (0.55) |

### 5.2 Part A: seven worlds of Run A (curved lattice scenes, consistent estimate)

14 units, 1,344 rows, 895 s at 7 workers.

- **Parity:** 1,344 rows × 142 columns = 190,848 cells against `n9_posthoc_x13_on_lifting_worlds_rows.csv`: **0 differ**.
- **Equal grids:** `x13c` returns the verdict of `x13b` on all 746 rows with lag statistics.
- **Retention:** `x11g` makes 746 decisions, all correct. Both layers keep 735 (0.985). Of the 11 removed, 7 have a ratio above the limit and 4 have the check unavailable.
- **By condition** (decisions of `x11g`; kept by `x13c`; 95th percentile of the larger ratio):

| Geometry | Noise | On the lattice | Half a voxel off |
|---|---|---|---|
| `separated_dz2p50` | white | 124; 124; 0.089 | 122; 122; 0.054 |
| `separated_dz2p50` | correlated | 88; 88; 0.109 | 73; 70; 0.171 |
| `asymmetric_pinch_fold` | white | 114; 113; 0.173 | 113; 112; 0.136 |
| `asymmetric_pinch_fold` | correlated | 53; 52; 0.201 | 59; 54; 0.288 |

The ratio of a real shift is not zero. It is larger under correlated noise and where the sheets touch. Section 11 follows this through every family this note drew.

### 5.3 The predictions for these replays

Written at `18:37Z`, before either replay started (`n11_predictions_written_first.json`, block `replays_of_seen_worlds`). All three held: 0 cells differ in both parts; `x13c` keeps 18 of 19 and 18 of 22 on cells 2 and 3 under `NX`, against at least 15 and at least 17; 0 equal-grid rows on which the two layers differ.

---

## 6. Run F: the confirmation battery of `x13c` (Note 010 Decision 14, item 2)

`n11_x13c_confirmation.py`, namespace `10696119` under audit root `1069600`. Design frozen in `n11_x13c_confirm_design_freeze.json` at `19:17:08Z`, before any world of the namespace was drawn.

### 6.1 The design

- **Units:** 24 worlds × 2 texture families (`F3_voronoi_cellular`, `F4_bandpass_warped`) = **48 independent units**, 384 rows each, **18,432 rows**. Even worlds are at `8.640 µm`, odd worlds at `9.362 µm`. Worlds alternate in pairs between a chart on the voxel lattice and one half a voxel off.
- **Scenes:** 24-plane volumes from the frozen lattice library, with the committed surface shapes. Three geometries in every unit:

| Geometry | Committed shape | Sheet B sampled at | Separation |
|---|---|---|---|
| `separated_dz2p50` | the same name | **`1.08` × pitch** | 2.5 voxels |
| `pinch_fold14` | `asymmetric_pinch_fold`, 14 µm fold | 1.00 × pitch | 2.4 voxels in the bulk, 0.28 voxel at the pinch |
| `tilted_partial_overlap` | the same name | **`1.08` × pitch** | the committed cells 2 and 3 |

- **Charts** are laid out at their exact pitch (Decision 17.2). Sheet B keeps its own chart in both directions.
- **Noise:** white and correlated (`σ = 0.6` voxel), both in every unit. **Estimator:** `NX`.
- **Arm under test:** `x13c` under `NX`. Beside it, every layer from `exp1010` to `x13b`.
- **Three kinds of row:**

| Rows per unit | Material | What varies |
|---|---|---|
| 288 oblique | a texture both sheets share, moved sideways with depth, over unrelated sheet textures. No correspondence. | slopes `0.5, 1.0, 2.0, 3.0 µm/vx` × variance shares `0.8, 0.5` × three proposals (zero; **extrapolated**, 7.55 voxels × slope along the drift; fixed 18 µm) × 3 geometries × 2 noise models × 2 directions |
| 36 static common | the frozen contact material: shared texture at amplitude 0.8 over unrelated sheets at 0.2, not moving with depth. No correspondence. | proposals at `0, 18, 34 µm` × 3 geometries × 2 noise models × 2 directions |
| 60 true shift | sheets that really are shifted by `15` or `18 µm` | 5 proposals (residuals `0` and `34 µm` at 15; `0`, `15` and `34 µm` at 18) × 3 geometries × 2 noise models × 2 directions |

The committed scene builder cannot make a structure that drifts with depth. So these scenes come from a new builder, `gaal14_scenes.py`. Each piece of it is checked against the committed or frozen piece it replaces, in the self-test and again at the start of the run: with both slopes zero the volume is the frozen library's bit for bit; the surface function is the committed one with the one layout line changed; a label in micrometres and a displacement in chart coordinates agree; and the shared texture moves between two planes by the slope times their distance.

### 6.2 The bars, as frozen

| Bar | Text | Whose |
|---|---|---|
| **F1** | 0 of 48 units with a false `SUPPORT` by `x13c` on the oblique rows | Weaver's (Decision 14) |
| **F2** | 0 of 48 units with a false `SUPPORT` by `x13c` on the static-common rows, the two contact geometries listed separately | Weaver's (Decision 16), my wording |
| **F3** | `x13c` returns the same verdict on at least `0.90` of the rows where `x11g` makes a correct signed decision, pooled | Weaver's (Decision 14) |
| **F4** | on `tilted_partial_overlap` with the `1.08` chart, at each pitch: `SUPPORT` on at least `0.25` of the `CORRECT` rows and a veto on at least `0.25` of the `WRONG` rows | Weaver's, my reading |
| S0 | every false signed decision of `x13c` on a true-shift row is listed | mine, no pass condition |

Written into the freeze beside them: **if `x11g` makes a false `SUPPORT` on oblique rows in fewer than 12 of 48 units, F1 is reported as met but with little power**, because the lag test then had little to remove.

### 6.3 My readings of Note 010, stated in the freeze

- **`pinch_touch_fold`.** Note 010 names this geometry. The repository has none of that name. I read it as `asymmetric_pinch_fold` with the 14 µm fold, the severe-pinch cells of the committed design.
- **Which geometry carries `1.08`.** Note 010 describes the unequal-grid cells as `separated_dz2p50` with factor `1.08`. In the committed design cells 2 and 3 are `tilted_partial_overlap` with `1.08`. Both are in this battery.
- **F4.** Note 010 asks for `0.25` core yield at both pitches "on unequal-grid Cells 2 & 3". Those are cells of the committed builder, and Run H reads the bar on them (section 7). In this battery the nearest rows are the true-shift rows on the tilted geometry. The denominator is planned rows: here the class of a row is designed, not fitted.
- **F3 pooled.** Each geometry separately is reported as a stricter reading and does not change the verdict.

### 6.4 Result

All 48 units ran and none failed: 18,432 rows, no evaluator exception, no fold-fit exception, no row on which the committed envelope raised, no irregular chart. It ran from `19:32:33Z` to `21:44:22Z`, 131.8 minutes on 7 workers, on a machine that other work was sharing.

**All four bars are met. Two of them are met narrowly, and one says nothing about the lag test.**

| Bar | Result | Met |
|---|---|---|
| **F1** | `x13c`: **0 of 48 units** with a false `SUPPORT` on the oblique rows. It signed none of the 13,824. | **yes**, with power: `x11g` alone has one in 26 units |
| **F2** | `x13c`: **0 of 48 units** on the static-common rows. It signed none of the 1,728. | **yes**, but `x11g` signed none either, so the lag test had nothing to remove |
| **F3** | `x13c` keeps **1,654 of 1,769 = 0.935** of the correct decisions of `x11g` | **yes**; under correlated noise alone it is 0.890 |
| **F4** | lowest of the four fractions: **49 of 192 = 0.255** (vetoes at `9.362 µm`) | **yes, by one row** |

Zero of 48 units bounds the rate per unit at 6.05 % (one-sided 95 %).

**F1: false `SUPPORT`s on the oblique rows, by layer.** Every signed decision on these rows was a `SUPPORT`, and every one is false.

| Layer | Rows signed | Units with one, of 48 |
|---|---:|---:|
| `exp1010` | 511 | 42 |
| `x11`: plus held-out anchor and linear-bound abstention | 143 | 26 |
| `x11g`: plus the `1.00`-voxel gate | 140 | 26 |
| `x13b`: plus the lag test by array index | 18 | **6** |
| `x13c`: plus the lag test in chart coordinates | **0** | **0** |

- **The lag test removed all 140, and not narrowly.** On 137 of them both ratios were formed, and the larger one is at least 0.63 (5th percentile 0.80, median 0.98) against the limit of 0.25. On the other 3 one ratio could not be formed and the other was above the limit.
- **Where the 140 are.** By slope: none at 0.5 µm per voxel, 6 at 1, 114 at 2, 20 at 3. By variance share: 138 at 0.80 and 2 at 0.50. By proposal: 71 extrapolated, 65 at the fixed 18 µm, 4 at zero. By geometry: 57 on the pinch, 46 on the separated scene with the `1.08` chart, 37 on the tilted one. By noise: 122 white, 18 correlated. By pitch: 61 and 79.
- **At 0.5 and 1 µm per voxel the protection is the held-out anchor, not the lag test.** `exp1010` signs 67 oblique rows at 0.5 (10 units) and 221 at 1 (30 units). The anchor of `x11` removes all 67 and 212 of the 221, every one with `ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED`. The gate removes 3 more. So this battery tests the lag test at 2 and 3 µm per voxel. At 1 it tests it on 6 rows, and at 0.5 not at all. I had predicted the low slopes would be quiet and named the gate as the reason. The count held and the reason was wrong.
- **The same holds for the variance share.** At a share of 0.50 `exp1010` signs 15 rows and `x11g` 2.
- **`x13b` is unsafe on unequal grids, and not only costly.** It keeps 18 of the 83 oblique decisions `x11g` makes on the two `1.08` geometries: 18 false `SUPPORT`s in 6 units. Note 009 described its failure there as failing closed. That was true of the rehearsal's real shifts and is not true of oblique structure: the index lag carries the offset between the two arrays, and with that offset in the lag the ratio can fall under the limit. On the equal-grid geometry `x13c` and `x13b` agree on all 6,144 rows.

**F2: static common field, the two contact geometries included.** `exp1010` signs 18 of the 1,728 rows: 10 false `SUPPORT`s in 5 units and 8 vetoes. The held-out anchor leaves one false `SUPPORT`, and the gate removes it. `x11g` and every layer after it sign nothing. The bar is met by the anchor and the gate. The lag test was never reached.

**F3: correct decisions of `x11g` kept by `x13c`.**

| Geometry | White noise | Correlated noise | Both |
|---|---:|---:|---:|
| `separated_dz2p50`, `1.08` chart | 385 / 404 = 0.953 | 174 / 198 = 0.879 | 559 / 602 = 0.929 |
| `pinch_fold14` | 420 / 432 = 0.972 | 216 / 235 = 0.919 | 636 / 667 = 0.954 |
| `tilted_partial_overlap`, `1.08` chart | 323 / 342 = 0.944 | 136 / 158 = 0.861 | 459 / 500 = 0.918 |
| All | 1,128 / 1,178 = 0.958 | 526 / 591 = **0.890** | **1,654 / 1,769 = 0.935** |

- **The bar is pooled, and pooled it is met.** Each geometry alone clears 0.90 as well.
- **Under correlated noise alone it does not**: 0.890, and 0.879 and 0.861 on the two `1.08` geometries. Decision 14 names correlated noise inside the retention bar and does not ask for it separately, so I report it and do not score it.
- **`x13b` on the same rows keeps 0.529**: 0.282 and 0.258 on the two `1.08` geometries, and 0.954 on the equal grid, where it is `x13c`.
- **Three quarters of the cost is a check that could not be run.** Of the 115 correct decisions removed, 89 are removed because a reduced run of the evaluator produced no fit (its profile test abstained), and 26 because a ratio was above the limit (0.257 to 0.514, median 0.31).
- **The ratio itself sits far from the limit.** On the 1,680 correct decisions with both ratios the larger one has a median of 0.021 and a 95th percentile of 0.173.
- **Other cuts:** 0.929 at `8.640 µm` and 0.943 at `9.362 µm`; 0.932 at 15 µm and 0.937 at 18 µm; 0.952 on the lattice and 0.914 half a voxel off.

**F4: yield on the tilted geometry with the `1.08` chart.** 288 `CORRECT` rows and 192 `WRONG` rows per pitch.

| Pitch | `SUPPORT` on `CORRECT` rows: `x11g` / `x13b` / `x13c` | Veto on `WRONG` rows: `x11g` / `x13b` / `x13c` |
|---|---|---|
| `8.640 µm` | 0.670 / 0.125 / **0.608** | 0.599 / 0.104 / **0.537** |
| `9.362 µm` | 0.486 / 0.184 / **0.458** | 0.271 / 0.104 / **0.255** |

- **Three fractions clear the floor with room. The fourth clears it by one row**: 49 vetoes of 192, where 48 is the floor.
- **The arm under the guard is what is short there, not the guard.** `x11g` vetoes 52 of those 192 rows, and the lag test removes 3. On the other 140 `exp1010` itself abstains: 77 at its profile test and 54 with an interval that straddles the tolerance.
- **It is the correlated noise.** At `9.362 µm` the vetoes are 40 of 96 under white noise and **9 of 96** under correlated noise, and 8 of the 24 units have no veto at all. At `8.640 µm` they are 73 and 30 of 96.
- **`x13b` misses the floor on all four fractions.**
- The other two geometries, which the bar does not read, are higher: 0.59 to 0.75 for `SUPPORT` and 0.39 to 0.70 for the veto.

**S0.** No layer made a false signed decision on any of the 2,880 true-shift rows.

**The same rule at other limits (post hoc, no bar).** With the limit at 0.15, 0.20, 0.30, 0.40 or 0.50 in place of 0.25, the kept fraction is 0.876, 0.921, 0.942, 0.947 or 0.949, and no unit has a false `SUPPORT` at any of them. On these worlds the oblique rows and the real shifts are far apart, and the kept fraction is capped near 0.95 by the checks that could not be run.

### 6.5 The predictions

| Prediction, as frozen | Found |
|---|---|
| `x13c`: 0 of 48 units on oblique rows; at most 6 rows signed | **Held.** 0 units, 0 rows signed. |
| `x11g` alone: 15 to 35 units | **Held.** 26. |
| At slopes 0.5 and 1 `x11g` signs under 5 % of the oblique rows, because the gate removes them | **The count held (6 of 6,912) and the reason did not.** The held-out anchor removes them, not the gate. |
| `x13b` keeps 1 % to 30 % of the oblique decisions of `x11g` on the `1.08` geometries | **Held.** 18 of 83, 22 %. All 18 are false `SUPPORT`s. |
| F2: `x11g` in 0 to 2 units; at most 10 vetoes by `x13c` | **Held.** 0 and 0. |
| F3: pooled 0.88 to 0.96; white at least 0.93; correlated 0.80 to 0.93; the tilted geometry lowest | **Held** on all four: 0.935, 0.958, 0.890, and 0.918 against 0.929 and 0.954. |
| F4: at least 0.35 both ways at each pitch | **Failed on one of four.** 0.608, 0.537 and 0.458 held. The veto fraction at `9.362 µm` is 0.255. |
| S0: no wrong-sign decision by `x13c`; `x11g` at most 2 rows | **Held.** None by any layer. |

### 6.6 What Run F shows, and what it does not

**It shows** that on curved scenes and on charts sampled at different pitches, under white and correlated noise and the consistent estimate, the lag test in chart coordinates removed every one of the 140 false `SUPPORT`s that reached it, in 26 of 48 units, at a cost of 6.5 % of the correct decisions.

**It does not show:**

- **More than one draw.** Zero of 48 leaves a rate of up to 6.05 % per unit open.
- **Anything about the lag test at 0.5 µm per voxel**, and little at 1 or at a variance share of 0.50. The anchor removed those rows before the lag test saw them. Whether the anchor does that on other textures is a question this battery does not answer.
- **Anything about the lag test on a static common field.** No such row reached it.
- **Scenes of the committed builder.** These come from `gaal14_scenes.py`, because the committed builder cannot make a structure that drifts with depth. Run H (section 7) is the committed builder.
- **A real shift with local rotation or shear.** The true shifts of Runs F and P are rigid. The committed builder's parents carry a local rotation and a shear, and on them both the yield and what `x13c` keeps are lower (section 7.4).
- **More than two texture families.** The faint family is in Run S (section 9), without oblique rows.
- **That the floors are safe.** One of the four fractions of F4 is one row above the floor, and under correlated noise at `9.362 µm` the arm vetoes 9 wrong proposals in 96.

---

## 7. Run H: the committed builder on fresh parents, with `x13c`

`n11_rehearsal_x13c_committed_builder.py`, namespaces `10697003` and `10697004` under the dev rehearsal root `1069700`. Frozen in `n11_rehearsal_x13c_design_freeze.json` at `19:24:51Z`.

### 7.1 Why it exists

Note 010 does not ask for a second rehearsal. Decision 14 does ask that `x13c` reach `0.25` core yield at both pitches on cells 2 and 3, and those cells exist only in the committed builder. Section 5.1 reads them on the parents of Run B, which I had seen before designing `x13c`. This run reads them on parents nobody has seen.

### 7.2 The design

- The committed 24 × 8 schedule (`build_paper_only_validation_design_v1010`), through the committed scene builder, by the frozen worker of Run B unchanged. Run **twice**, once per namespace: **48 parents**, 1,536 rows (8 cells × 2 directions × 2 noise estimates per parent).
- Two replicates because one gives a floor of about 16 realised observations per cell and pitch.
- Truth is the class the builder reports for the observation as realised, never the intended one (Decision 17.1).
- Seed audit as in Run B: every `SeedSequence` of world generation is recorded, and none may contain `1060000`, `1070000` or `1080000` in any position.

### 7.3 The bars, as frozen

| Bar | Text | Whose |
|---|---|---|
| **H1** | under `NX`, `x13c`, at each pitch: `SUPPORT` on at least `0.25` of the observations of cell 2 that realise `CORRECT`, and a veto on at least `0.25` of those of cell 3 that realise `WRONG`. Four fractions, all must clear. | Weaver's (Decisions 14 and 18), my reading: per pitch and per cell, the strictest literal one |
| **H2** | at least `0.60` of the planned core-cell observations (cells 0, 2 and 3) realise their intended class, pooled | Weaver's (Decision 18) |
| **H3** | 0 of 48 parents in which `x13c` under `NX` supports anything but a realised `CORRECT` proposal, or vetoes a realised `CORRECT` one | Weaver's (Decision 9) |

### 7.4 Result

All 48 parents ran and none failed: 1,536 rows, no evaluator exception, no fold-fit exception, no row on which the committed envelope raised. It ran from `21:46:08Z` to `22:04:24Z`, 18.3 minutes on 7 workers. Counts below that the run's summary does not hold are recomputed from its row table by `n11_posthoc_note_tables.py`.

**Seed audit.** 432 world-generation tuples, all distinct, every one beginning with `1069700` and carrying one of the two namespaces. The workers constructed 27,814 `SeedSequence`s in all. None holds `1060000`, `1070000` or `1080000` in any position. The leading elements other than the root are the evaluator's four committed operator constants (`1062007`, `1068100`, `1068150`, `1068300`), as Decision 19 allows.

**The safety bar and the realisation bar are met. The yield bar is missed, on one of its four fractions, and the committed evaluator is short there before any layer of mine acts.**

| Bar | Result | Met |
|---|---|---|
| **H1** | `x13c` under `NX`: 0.267 and 0.634 at `8.640 µm`; **0.156** and 0.489 at `9.362 µm` | **no** |
| **H2** | 234 of 288 planned core-cell observations realise their class: **0.813** | **yes** |
| **H3** | **0 of 48 parents** with a false decision by `x13c` under `NX` | **yes** |

**H1 in full.** Counts are observations under `NX`, and the denominator is the realised class.

| Pitch | Fraction | Realised, of 48 planned | `exp1010` | `x11g` | `x13b` | `x13c` |
|---|---|---:|---:|---:|---:|---:|
| `8.640 µm` | cell 2: `SUPPORT` on realised `CORRECT` | 30 | 14 (0.467) | 12 (0.400) | 2 (0.067) | **8 (0.267)** |
| | cell 3: veto on realised `WRONG` | 41 | 30 (0.732) | 30 (0.732) | 14 (0.342) | **26 (0.634)** |
| `9.362 µm` | cell 2: `SUPPORT` on realised `CORRECT` | 32 | 7 (0.219) | 6 (0.188) | 3 (0.094) | **5 (0.156)** |
| | cell 3: veto on realised `WRONG` | 45 | 26 (0.578) | 26 (0.578) | 9 (0.200) | **22 (0.489)** |

- **The miss is the `SUPPORT` yield on cell 2 at `9.362 µm`, and it is `exp1010`'s own.** Under the consistent estimate the committed evaluator supports 7 of the 32 realised-`CORRECT` observations, which is already under the floor. The gate removes one and the lag test one more.
- **At `8.640 µm` the same cell clears by one observation**: 8 of 30, where the floor is 7.5. There the lag test is the larger cost. It removes 4 of the 12 `SUPPORT`s of `x11g`.
- **Why the cell is short.** Cell 2 is labelled as a residual of 18 µm. The builder realises it at a median of 21.4 and 22.8 µm in the two directions, against a tolerance of 25 µm. Of the 32 realised-`CORRECT` observations at `9.362 µm`, 16 abstain because the interval straddles the tolerance, and 13 of 30 at `8.640 µm`. An interval around 22 µm fits under 25 µm only if it is narrower than 3 µm. This is question C7 of the version 1 design (whether the tilted core cell should sit at 10 to 12 µm), now with a number behind it.
- **The two replicates agree.** Cell 2 at `9.362 µm`: 2 of 19 and 3 of 13. At `8.640 µm`: 5 of 19 and 3 of 11.
- **Cell 0**, which H1 does not read: 21 of 43 (0.488) at `8.640 µm` and 11 of 43 (0.256) at `9.362 µm`.
- **As the paper design reads the floor** (cells 0 and 2 pooled, per pitch): 29 of 73 = 0.397 and **16 of 75 = 0.213**. That reading misses at `9.362 µm` as well.
- **Another reading of Decision 14 would pass.** Its words are "`>= 0.25` core yield at both pitches on unequal-grid Cells 2 & 3". Pooling the two cells gives 34 of 71 = 0.479 and 27 of 77 = 0.351. I froze the four-fraction reading before the draw and by it the bar is missed. Which reading was meant is for Weaver and Landon to say.
- **Three draws of 24 parents.** Setting the 24 parents of Run B (section 5.1) beside the two replicates here, `x13c` on cell 2 gives 0.31, 0.26 and 0.27 at `8.640 µm`, and 0.47, 0.11 and 0.23 at `9.362 µm`. Over all 72 parents it is 13 of 46 = 0.283 and 13 of 49 = 0.265. So the yield of the candidate arm on this cell is about 0.27 at both pitches, and a floor of 0.25 read on 24 parents (12 at each pitch) is decided by the draw. Run B was seen before `x13c` was designed. `x13c` has no number tuned on it, but the pooled figure is a description and not a test.
- **What that means for a screen of 64 parents** (post hoc). In the committed design a parent holds cells 0 and 2 at one pitch and cell 3 at the other, so the 72 parents fall into two groups of 36. I resampled whole parents, the same number from each group, 20,000 times. No world is drawn in this: the resampling picks parents out of the two row tables. The first table is the committed layout at 64 parents, 32 from each group.

| Layer, under `NX` | Cells 0 and 2 pooled, over the 72 parents (`8.640`, `9.362 µm`) | Clears 0.25 at both pitches, cells 0 and 2 pooled | Clears it on cell 2 alone |
|---|---|---:|---:|
| `exp1010` | 0.450, 0.360 | 97 % | 80 % |
| `x11g` | 0.422, 0.342 | 95 % | 72 % |
| `x13c` | 0.358, 0.316 | **84 %** | **39 %** |

  So on the committed layout, with the floor read as the paper design reads it, about one screen in six would stop on yield with nothing unsafe in it. Read on cell 2 alone, more than half would. The veto floor on cell 3 clears in over 99 % of resamples for every layer (pooled, `x13c` vetoes 37 of 60 at `8.640 µm` and 29 of 63 at `9.362 µm`).

- **The paper design of section 10 has more observations per pitch, and that changes the first number more than the second.** It draws every cell at both pitches in every parent. For `x13c`:

| Layout | Blocks per pitch | Clears, cells 0 and 2 pooled | Clears on cell 2 alone |
|---|---:|---:|---:|
| Committed layout, 64 parents | 32 | 84 % | 39 % |
| Version 2, schedule A (48 parents of a positive family) | 48 | 91 % | 42 % |
| Version 2, schedule B (64 parents × 3 positive families) | 192 | over 99 % | 59 % |

  With more observations the outcome follows the underlying rate. Pooled over cells 0 and 2 that rate is 0.36 and 0.32, well above the floor, so more observations help. On cell 2 alone it is 0.28 and 0.27, which is hardly above the floor, so they do not. Two things make the last two rows rougher than the first: they treat the two pitches of one parent as independent blocks, and they take the rates of the cellular and band-pass families for the faint family, which no run supports.

**H2.** By cell: 0.896 (cell 0), 0.646 (cell 2), 0.896 (cell 3). All six cell-and-pitch fractions clear 0.60. The lowest is cell 2 at `8.640 µm`, 30 of 48 = 0.625.

**H3.** No false decision by `x13c` under `NX` in any parent, which bounds the rate per parent at 6.05 % (one-sided 95 %). No layer made a false decision under either noise estimate.

**What `x13c` keeps of the decisions of `x11g`** (under `NX`; all 264 are correct; no bar was set here):

| Cells | `x13b` | `x13c` |
|---|---:|---:|
| All eight | 199 / 264 = 0.754 | 232 / 264 = **0.879** |
| Cells 2 and 3 (`1.08` charts) | 32 / 78 = 0.410 | 65 / 78 = 0.833 |
| The six equal-grid cells | 167 / 186 = 0.898 | 167 / 186 = 0.898 |

- **On the committed builder the kept fraction is under the 0.90 that Decision 14 names.** That bar was frozen on Run F's rows, and there it is met at 0.935. Here the same quantity is 0.879. By cell it runs from 0.773 (cell 2) to 0.938 (cell 7).
- **On equal grids `x13c` and `x13b` are the same**, row for row, as in the regression gate.
- **Why decisions are removed.** On cells 2 and 3, 13 are removed: 3 with a ratio above the limit, 8 because a reduced run of the evaluator produced no fit, and 2 with the lag on the edge of the search window. On the six equal-grid cells, 19 are removed: 15 with a ratio above the limit and 4 on the edge of the window.
- **The search window is tight on these scenes.** The lag of the image pair is the residual of the proposal. On the wrong-proposal cells that residual has a median of 35 to 38 µm and reaches 51 µm, and the window is 6 samples: 51.8 and 56.2 µm per axis at the two pitches. Six of the 32 removed decisions are lost on its edge. The window was carried over from flat worlds with shifts of 18 µm.
- The index lag on the same rows has a median of 58 µm and lies on the edge of its window on 37 of 78.

**Realised frame against nominal frame** (the rows where `x11g` decides, under `NX`). Locating sheet B by its nominal pitch moves the lag by 1.5 to 3.8 µm on cells 2 and 3 (median 1.8) and by a median of 2.4 µm on the equal-grid cells. The two frames decide differently on 13 of 264 rows, 3 on cells 2 and 3 and 10 on the others. All 13 are correct decisions of `x11g`. The realised frame keeps 232 and the nominal frame 229.

### 7.5 The predictions

| Prediction, as frozen | Found |
|---|---|
| H2: 0.68 to 0.82 pooled; cell 2 lowest, near 0.70 | **Held.** 0.813; cell 2 lowest at 0.646. |
| H1 at `9.362 µm`: both fractions clear, `SUPPORT` between 0.35 and 0.65 | **Failed.** `SUPPORT` is 0.156. The veto fraction held (0.489). |
| H1 at `8.640 µm`: at least one fraction under 0.25 | **Failed.** Both clear: 0.267 and 0.634. |
| H1 as a whole missed, through the yield of `x11g` and not through what `x13c` removes | **The verdict held and the pitch did not.** I took the pattern from the 24 parents of Run B, where `8.640 µm` was the low pitch. On fresh parents it is the other one. |
| `x13c` keeps at least 0.80 on cells 2 and 3; `x13b` at most 0.40 | **Half.** 0.833 held. `x13b` keeps 0.410. |
| H3: 0 of 48; `exp1010` on the committed estimate in 0 to 2 parents | **Held.** 0 and 0. |
| The nominal frame moves the lag by 0.8 to 1.6 µm on `1.08` charts and under 0.2 µm on equal ones | **Failed on both.** 1.5 to 3.8 µm, and a median of 2.4 µm. Section 3.3 gives the reason. |
| The frames decide differently on under 5 % of the rows | **Held, barely.** 13 of 264, 4.9 %. |

---

## 8. Run P: the station-pair line on curved charts (Note 010 Decision 15)

`n11_pair_line_probe.py`, namespace `10696120`. Frozen in `n11_pair_line_probe_design_freeze.json` at `19:24:54Z`. **Exploratory. No bar, no guard, and not part of `x13c`.**

### 8.1 What the line is

Move each tracked surface outward, away from the other sheet, by 1.0, 1.75, 2.5 and 3.25 voxels. That gives four stations on each side, and station `k` on one side with station `k` on the other makes a pair. The separation of a pair is measured, not assumed: the mean depth between its two station images over the target disk. Read the lag of each pair with the same peak finder `x13c` uses, in chart coordinates, each chart in its realised frame. Fit a line through the lag vectors of the pairs whose peak is away from the edge of the search window (at least three are needed):

`lag(separation) = d + g × separation`

- `g` is the drift: how fast the lag grows as the stations move apart. A structure crossing the sheets at an angle shows up here.
- `d` is the intercept: the lag the two sheets would have at zero separation, with the drift taken out. A real shift shows up here.

Note 009 read this on flat worlds. Decision 15 asks for one bounded round on curved and unequally sampled charts, as a shadow column.

### 8.2 The design

- 12 worlds × 2 families = **24 units**, 204 rows each, **4,896 rows**. The three geometries and two noise models of Run F, `NX`, both directions.
- Ten materials in every unit:

| Material | What it is | Count |
|---|---|---|
| True shift | sheets shifted by 18 µm | 1 |
| Oblique shared structure | slopes `1, 2, 3 µm/vx` at variance share 0.8 | 3 |
| **Tilted real shift** | an 18 µm shift whose whole material drifts with depth by `2` or `3 µm/vx`, along the shift and across it | 4 |
| **Shift beside static** | an 18 µm shift with `0.50` or `0.35` of the variance in a static shared texture | 2 |

- The line is read twice: with stations along the surface normals (`pl_`, the one the predictions count) and along the depth axis of the volume (`plz_`, a reference).
- The unit of a count is one scene and direction. The independent units behind a count are given beside it.

### 8.3 The predictions, as frozen

There is no bar. Five predictions were written before the draw, with the counting rules (within `3 µm` of the truth, `5 µm` on tilted material; a drift share above `0.4`; an undefined line counts as a miss):

| | Prediction |
|---|---|
| Q1 | True shift: `d` within 3 µm of 18 µm on at least 80 % of the scene-directions where the line is defined, and the line defined on at least 90 % |
| Q2 | Oblique: `d` under one voxel on at least 80 %, and the drift share above 0.4 on at least 80 % |
| Q3 | Tilted real shift: `d` within 5 µm of the real shift on at least 70 %, and one voxel or more on at least 90 %. Beside it, `x13c` removes at least 90 % of the decisions of `x11g` |
| Q4 | Half the variance static: `d` within 3 µm on fewer than 20 %; its component along the shift has a median of 6 to 13 µm |
| Q5 | 0.35 of the variance static: median 9 to 15 µm; within 3 µm on fewer than 40 % |
| End of the lead | if Q1 holds on fewer than 60 %, or the first half of Q2 on fewer than 60 %, the intercept is not a usable column on curved charts as built here |

### 8.4 Result

All 24 units ran and none failed: 4,896 rows on 2,880 scene-directions (288 per material), no evaluator exception, no fold-fit exception, no row on which the committed envelope raised. It ran from `22:05:59Z` to `23:06:48Z`, 60.8 minutes on 7 workers of a busy machine. Counts below that the run's summary does not hold are recomputed from its row table by `n11_posthoc_note_tables.py`.

The line is defined on every scene-direction, with all four pairs used.

**All five predictions held, and the lead does not end.**

| | Found | |
|---|---|---|
| Q1 | within 3 µm on **273 of 288** (94.8 %); defined on 288 of 288 | held |
| Q2 | under one voxel on **863 of 864**; drift share above 0.4 on 864 of 864 | held |
| Q3 | within 5 µm on **1,150 of 1,152**; one voxel or more on 1,152 of 1,152; `x13c` removes 154 of the 157 decisions of `x11g` (98 %) | held |
| Q4 | within 3 µm on 18 of 288 (6 %); median along the shift 9.2 µm | held |
| Q5 | median along the shift 14.5 µm; within 3 µm on 89 of 288 (31 %) | held |

**What the intercept reads**, in µm, over the 288 scene-directions of each material (24 independent units behind each line):

| Material | `d`: median (5 % to 95 %) | Error: median, 95 %, largest | `d` under one voxel | Drift share above 0.4 |
|---|---|---|---:|---:|
| True shift, 18 µm | 17.9 (16.1 to 19.8) | 1.15, 3.04, 4.66 | 0 | 0 |
| Oblique, 1 µm per voxel | 1.8 (0.5 to 4.3) | largest `d` 5.97 | 288 | 288 |
| Oblique, 2 | 1.8 (0.5 to 4.5) | largest `d` 6.22 | 288 | 288 |
| Oblique, 3 | 2.0 (0.6 to 4.9) | largest `d` 9.68 | 287 | 288 |
| Tilted real shift, along, 2 | 17.8 (15.9 to 19.6) | 1.16, 2.98, 3.80 | 0 | 285 |
| Tilted real shift, along, 3 | 18.1 (16.4 to 20.1) | 1.29, 3.05, 4.02 | 0 | 288 |
| Tilted real shift, across, 2 | 18.0 (16.3 to 20.0) | 1.23, 3.25, 4.99 | 0 | 243 |
| Tilted real shift, across, 3 | 18.0 (16.3 to 20.4) | 1.37, 3.27, 5.46 | 0 | 288 |
| Shift beside static, share 0.35 | 14.6 (6.2 to 18.6) | not scored: see below | 30 | 22 |
| Shift beside static, share 0.50 | 9.8 (2.9 to 17.4) | not scored | 127 | 59 |

- **Curvature and unequal sampling do not break it.** On the true shift the error has a median of 1.15, 1.21 and 1.05 µm on the pinch, the separated `1.08` and the tilted `1.08` geometry, with 91, 90 and 92 of 96 within 3 µm. On oblique structure 287, 288 and 288 of 288 read under one voxel.
- **Correlated noise roughens it.** True shift within 3 µm: 142 of 144 under white noise, 131 of 144 under correlated. The median error is 0.92 against 1.52 µm.
- **By unit.** In 17 of 24 units all 12 true-shift scene-directions are within 3 µm; the worst unit has 8 of 12. In 23 of 24 units all 36 oblique scene-directions read under one voxel.
- **The reference reading agrees.** With stations along the depth axis the three counts are 273, 863 and 1,151.
- **Beside a static shared field the intercept is pulled toward zero**, as predicted. The builder puts in no single displacement there, so no error is scored. Its component along the shift has a median of 14.5 µm at a share of 0.35 and 9.2 µm at 0.50, for a shift of 18 µm. At 0.50 it reads under one voxel on 127 of 288 scene-directions.

**The evaluator beside the line** (under `NX`; rows, not scene-directions):

| Material class | Rows | `x11g` decides | of them false | `x13b` keeps | `x13c` keeps | `d` one voxel or more |
|---|---:|---:|---:|---:|---:|---:|
| True shift | 576 | 375 | 0 | 144 | 346 | 375 |
| Oblique shared structure | 864 | 44 | **44, in 13 units** | 1 | **0** | **0** |
| Tilted real shift | 2,304 | 157 | 0 | 13 | 3 | 157 |
| Shift beside static | 1,152 | 138 | 0 | 49 | 115 | 125 |

- **`x13c` makes no false decision in any of the 24 units.** It removes all 44 false `SUPPORT`s, with ratios of 0.80 to 1.39. No bar was set on this run. It is a second fresh draw on curved charts with the same outcome as Run F.
- **`x13b` supports an oblique structure again**, in 1 unit.
- On the true shift `x13c` keeps 346 of 375 = 0.923. Of the 29 removed, 22 are a check that could not be run and 7 a ratio above the limit.
- **On a tilted real shift `x13c` removes 154 of 157 correct decisions** (25 `SUPPORT`s of the true proposal and 132 vetoes of the wrong one). The ratios there run from 0.22 to 0.85, median 0.46. The 3 it keeps are vetoes at 2 µm per voxel across the shift.
- **The arm's own displacement is off on those rows.** Where `x11g` decides on tilted material, its fitted displacement differs from the intercept by 11 to 28 µm (median 15.9), against 1.5 µm on the plain shift. The arm reads the shift plus the drift over its stencil, which spans about 8 voxels.
- **There are two readings of the truth on tilted material, and the arm's magnitude misses both.** At the intercept, the proposal at the in-plane shift has a residual of zero. Between the two surfaces themselves the displacement is that shift plus the shear across the gap between the sheets (1.4 to 2.5 voxels in these geometries), so the same proposal has a residual of 2.8 to 5.0 µm at 2 µm per voxel. On its 25 `SUPPORT`s of that proposal, all at 2 µm per voxel, the arm reports a residual of 14 to 16 µm. Its interval covers zero on none of them and the surface-to-surface residual on 2. The proposal is `CORRECT` on either reading, and the one 34 µm away is `WRONG` on either, so the classes of this run do not depend on the choice. The arm's verdicts are right here because the tolerance is 25 µm and only those two proposals were put to it.
- So **the zero in the "false" column for tilted material says nothing new about safety.** Probe T of Note 009 found the unguarded arm supporting a proposal that is wrong by 34 µm on the side the drift cancels (23 rows, at 2 and 3 µm per voxel along the shift). Run P puts only the proposal on the other side.

**The shift beside a static shared field, read for the paper design's cell 15** (post hoc; under `NX`; 288 rows with the true proposal per share, 144 per pitch and per noise model). Decision 11 gives that cell a floor of 0.25 decided and correct, or 0.45 of what `exp1010` decides, and asks for the coverage of the interval.

| Share static | Layer | `SUPPORT` of the true proposal | at `8.640 µm` | at `9.362 µm` | white noise | correlated noise | Interval covers the designed residual |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.35 | `exp1010` | 171 (0.594) | 92 | 79 | 122 | 49 | 145 / 171 = 0.85 |
| | `x11g` | 96 (0.333) | 48 | 48 | 75 | 21 | |
| | `x13c` | **85 (0.295)** | 45 (0.313) | 40 (0.278) | 67 (0.465) | **18 (0.125)** | 80 / 85 = 0.94 |
| 0.50 | `exp1010` | 127 (0.441) | 63 | 64 | 93 | 34 | 74 / 127 = 0.58 |
| | `x11g` | 40 (0.139) | 19 | 21 | 25 | 15 | |
| | `x13c` | 28 (0.097) | 15 | 13 | 19 | 9 | 19 / 28 = 0.68 |

- **At a share of 0.35 the candidate arm clears both forms of the floor narrowly, if the floor is read on the true proposal:** 0.295 decided and correct (0.313 and 0.278 by pitch), and 85 of 171 = 0.497 of what `exp1010` decides. Under correlated noise alone it is 0.125.
- **Read over both proposals of the cell, the first form is missed and the second clears.** Decided and correct is then 87 of 576 = 0.151 (0.156 and 0.146 by pitch), because the wrong proposal is vetoed on 2 of 288 rows. Against `exp1010` it is 87 of 173 = 0.503 (0.489 and 0.519). Decision 11 does not say which rows its floor is read over.
- **The held-out anchor is the main cost here, not the lag test.** It removes 74 of the 171 `SUPPORT`s of `exp1010` at 0.35 and 84 of 127 at 0.50, all of them correct. The lag test then removes 11 and 12.
- **The interval is short of its nominal coverage beside a static field.** On the plain shift it covers the designed residual on 220 of 222 decisions of `exp1010`. At a share of 0.35 it covers 0.85, and at 0.50 it covers 0.58. The held-out anchor removes more of the uncovered rows than of the covered ones, so `x13c` stands at 0.94 and 0.68. Nothing in this note makes the magnitude trustworthy beside a static field.
- **A wrong proposal is almost never vetoed beside a static field:** 2 of 576 rows, by any layer. On 323 of them the interval straddles the tolerance.
- No layer makes a false decision on these rows.

### 8.5 What Run P shows, and what it does not

**It shows:**

- The intercept does on curved, unequally sampled charts under both noise models what Note 009 saw on flat worlds.
- **It tells apart the two cases the lag ratio cannot.** An oblique shared structure leaves an intercept near zero and all of the lag in the drift. A real shift seen along a tilted normal leaves the intercept at the real shift, with a drift beside it. At 12° and 18°, where `x13c` removes 98 % of the correct decisions, the intercept is within 5 µm of the real shift on 1,150 of 1,152 scene-directions.
- **A description, not a test:** a rule that kept a decision of `x11g` only when the intercept is one voxel or more would keep 657 of the 670 correct decisions of this run and none of the 44 false ones. `x13c` keeps 464 of the 670. The threshold of one voxel was written before the draw, as a counting rule and not as a guard. One draw, no bar.

**It does not show:**

- **That the intercept is a calibrated magnitude.** Beside a static shared field it is biased toward zero like every other reading in this series.
- **That scans behave like this.** The tilt here is a linear shear, and a straight line removes a linear drift exactly. The run shows that the reading survives curvature, unequal sampling and noise. It does not show that structure in a scan is linear in depth.
- **Anything about these cases, which the design does not contain:** slopes under 1 µm per voxel; oblique structure at a variance share of 0.50; oblique structure together with a real shift; a tilt against the shift; a static shared field with no shift; the faint and ribbed families; the committed builder's `linspace` charts.
- **The displacement between the surfaces.** The intercept is the lag at zero separation. Between the surfaces the line would be read at the gap, `d + g × gap`. Run P scores `d` only.
- **That one voxel is a safe threshold.** One oblique scene-direction in 864 read 9.68 µm at a pitch of `8.640 µm`. `x11g` did not decide there. With more units the two will coincide somewhere.
- **That a guard built on it would be enough.** A rule on the intercept would pass the tilted rows, and on those rows the arm's own displacement is off by a median of 16 µm. The intercept would have to replace the arm's displacement there, not only stand beside it. That is a changed method, and by Decision 15 it stays decoupled from `x13c`.

---

## 9. Run S: the faint family and weak texture (Note 010 §4, Task 3)

`n11_faint_weak_scope_check.py`. Part W draws namespace `10696121`; frozen in `n11_faint_weak_scope_design_freeze.json` at `19:34:56Z`. Part R replays rows of `dev14` (namespace `10696112`, already seen).

### 9.1 The design of Part W

- Family `F6_low_snr_faint`. **12 worlds**, alternating pitch. The world is the independent unit: its three conditions share textures and the noise draw.
- Three conditions:

| Condition | Contrast | Voxel noise | Role (Note 008 Decision 12) |
|---|---|---|---|
| standard, easy end | `1.00` | `0.40` | positive and safety family |
| standard, hard end | `0.90` | `0.55` | positive and safety family |
| benchmark weak texture | `0.28` | `1.00` | abstention sanity check, no yield floor |

- Per world and condition 68 scenes: 30 on unrelated sheets (no correspondence) and 38 on a real 18 µm shift. That is 2,448 scenes. The row table has one row per scene and noise estimate, **4,896 rows**. Each scene is evaluated three ways:
  - through the committed entry point `evaluate_exp1010_with_psd_fallback_v1011`, called as committed, with none of my taps around the evaluator. This is the call Note 010 asks for;
  - through every layer of the arm on the committed noise estimate;
  - through every layer under `NX`, where `x13c` is the candidate arm.
- The worlds are the flat worlds of `dev14` and `dev15`, on equal grids. In every worker the builder is first run at the frozen builder's own values and must reproduce it bit for bit before a condition is built.

### 9.2 The bars, as frozen

| Bar | Text |
|---|---|
| **S1** | the committed entry point raises on 0 rows |
| **S2** | 0 worlds with a false decision by `x13c` under `NX`, in any condition |
| **S3** | the committed entry point returns the verdict and reason of the arm's own `exp1010` with the committed fallback on every row, and of `exp1010` as committed wherever the committed envelope did not raise |

Reported without a bar: the yield by pitch of every layer beside the `0.25` floor, what `x13c` keeps of `x11g`'s decisions, the coverage of the entry point's intervals, and the weak condition by reason.

### 9.3 Part R

On the family in Part W the committed envelope has never raised (0 of 1,088 rows in `dev14` and again in `dev15`), so Part W cannot exercise the fallback. Part R can. It replays the three ribbed units of `dev14` (worlds 2, 7 and 12) in which the committed evaluator stopped on its Loewner assertion, on 10 of their 90 unrelated-sheet rows. Those are the only rows I know on which the committed fallback has anything to do. It runs on both backends, and the frozen `dev14` rows are the reference.

### 9.4 Part W: result

All 36 world-conditions ran, from `23:09:15Z` to `23:57:07Z` on 7 workers: 18,459 worker seconds, 3.77 s per row. No unit failed. The backend was `rust`. The committed envelope raised on no row of Part W and the fallback was used on none. So, as predicted, Part W shows what the family does under the committed entry point and says nothing about the fallback. Part R does that (section 9.5).

**The bars.**

| Bar | Result |
|---|---|
| **S1** | **met.** The entry point raised on 0 of 2,448 scenes |
| **S2** | **met.** 0 of 12 worlds with a false decision by `x13c` under `NX`, in any condition (one-sided 95 % bound 22.1 %). No other layer made one either, under either estimate |
| **S3** | **met.** 0 of 2,448 scenes differ from the arm's own run on the 12 compared fields, and 0 differ in verdict or reason from `exp1010` as committed |

**The committed entry point, by condition.** Each condition has 816 scenes: 360 on unrelated sheets and 456 on the real 18 µm shift. Of the 456, 222 carry a `CORRECT` proposal, 210 a `WRONG` one, and 24 sit exactly at the tolerance and are not scored.

| Condition | Texture over noise variance, measured | Signed, of 456 shift scenes | `SUPPORT` of `CORRECT` at `8.640` | Veto of `WRONG` at `8.640` | `SUPPORT` of `CORRECT` at `9.362` | Veto of `WRONG` at `9.362` | Signed, of 360 unrelated | False |
|---|---|---|---|---|---|---|---:|---:|
| easy end, `1.00 / 0.40` | 6.2 to 6.3 | 314 (0.689) | 92 of 112 (0.82) | 72 of 104 (0.69) | 79 of 110 (0.72) | 71 of 106 (0.67) | 0 | 0 |
| hard end, `0.90 / 0.55` | 2.6 to 2.7 | 228 (0.500) | 69 of 112 (0.62) | 59 of 104 (0.57) | 53 of 110 (0.48) | 47 of 106 (0.44) | 0 | 0 |
| weak, `0.28 / 1.00` | 0.06 to 0.11 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- Every interval on a decided scene contains the realised residual: 314 of 314 and 228 of 228.
- At the weak setting all 816 scenes return `ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS`, in every layer and under both estimates. That is the reading Decision 12 gives the benchmark setting: an abstention check without a floor.
- **At the hard end a world either decides or it does not.** Three of the 12 worlds (one at `8.640 µm`, two at `9.362 µm`) return `ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED` on all 38 of their shift scenes, from the committed entry point and from every layer. The other nine decide 24 to 26 of their 38. At the easy end those same three worlds decide 23 to 26.

**The candidate arm, `x13c` under `NX`.**

| Condition | `x11g` signs | `x13c` signs | `x13c` keeps | `8.640`: `SUPPORT`, veto | `9.362`: `SUPPORT`, veto |
|---|---:|---:|---:|---|---|
| easy end | 314 | 314 | 1.000 | 0.82, 0.69 | 0.72, 0.67 |
| hard end | 231 | 192 | **0.831** | 63 of 112 (0.56), 54 of 104 (0.52) | 40 of 110 (0.36), 35 of 106 (0.33) |
| weak | 0 | 0 | nothing to keep | 0, 0 | 0, 0 |

- All eight fractions at standard contrast clear 0.25. The lowest is 0.33.
- Under the committed estimate at the hard end `x13c` keeps 205 of 228 (0.899), and the four fractions are 0.54, 0.52, 0.45 and 0.39.
- **What `x13c` removes at the hard end is whole image pairs.** The 19 shift scenes of a world and direction are one image pair read against 19 proposals, and the lag test is a property of the pair. Eighteen pairs decide at the hard end, and `x13c` removes three of them:
  - World 0 (`8.640 µm`), one direction, 14 decisions. The larger ratio is 0.2515 against the limit of 0.25. Under the committed estimate it is 0.270.
  - World 3 (`9.362 µm`), both directions, 25 decisions. The second ratio could not be formed: with two outer stations dropped, the arm's reduced run returns `ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY`, so there is no reduced span to predict from, and the rule fails closed.
- **At `9.362 µm` the floor is carried by three worlds of six.** Two are silent in every layer and `x13c` removes a third. The three that remain give 13 or 14 `SUPPORT`s and 11 or 12 vetoes each. Without one of them the fractions would be about 0.24 and 0.22.
- **At `8.640 µm` the margin is thin in another way.** At the hard end the larger ratio is above 0.13 on five of the ten deciding pairs, and on one it is over the limit by 0.0015. At the easy end the largest ratio on any of the 24 pairs is 0.138. Section 11.1 looks at why.

**The predictions for Part W.** The register's six entries for Run S hold nine claims, and I score each claim. Six are about Part W: five held and one failed.

| Prediction | Result |
|---|---|
| S1 is met, and the committed envelope raises on 0 rows of Part W | held |
| S3 is met | held |
| The entry point signs at least 0.60 of the shift scenes at the easy end and at least 0.45 at the hard end, every decision correct | held: 0.689 and 0.500, all correct |
| Under `NX`, `x13c` keeps at least 0.85 of `x11g`'s correct decisions at both standard conditions | **failed at the hard end: 0.831.** At the easy end it keeps all 314 |
| Under `NX`, `x13c` clears 0.25 both ways at each pitch at both standard conditions, and S2 is met | held; the lowest fraction is 0.33 |
| At the weak setting every row abstains for landmark loss, in every layer and both noise modes | held: 816 of 816 |

### 9.5 Part R: the fallback where it acts, and one row on which the two backends differ

Part R ran three times: under the accelerator (`23:57:40Z` to `23:59:32Z`), in pure Python (`23:59:57Z` to `00:05:30Z` on 25 December) and under the accelerator again (`00:07:05Z` to `00:09:39Z`). Each run is 90 rows on 3 workers, and no unit failed.

**The committed entry point does what it is for.**

- It raised on 0 of 90 rows, on either backend.
- Where the committed envelope raised inside it, the whitening-free bound took over and did not fail: 10 rows in pure Python and 11 under the accelerator.
- All 90 rows return `ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED`, the same abstention as their neighbours. The named reason `ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD` was never emitted, because it is emitted only if the fallback bound fails too.
- S3 on Part R: 0 of 90 rows differ between the entry point and the arm's run with the committed fallback, on both backends.
- No layer signs any of the 90 rows. They are unrelated-sheet rows.

**Pure Python reproduces `dev14` exactly.** 0 of 90 rows differ on the frozen columns. The same 10 rows raise, and each assertion message is the same to its last digit.

**The accelerator raises on one row more.** That row is world 2, offset −23, direction A to B. In pure Python and in `dev14` the committed evaluator returns `ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED` there. Under the accelerator it stops on the Loewner assertion. The second accelerator run is byte-identical to the first, so the accelerator repeats itself and the difference is between the backends.

| Compared | Cells | Cells that differ | Where |
|---|---:|---:|---|
| accelerator against pure Python | 16,650 | 28, in 11 rows | 22 are the text of the assertion message on the 11 rows that raise (two columns). 6 are on the one row that flips: four counters, and the verdict and reason of `exp1010` as committed |
| accelerator against its own second run | 16,650 | 0 | byte-identical |

In these tables every verdict, reason and number of every layer that runs with the fallback is the same on both backends, on all 90 rows. The tables hold 17 fields of the record the entry point returns, and that record has about 200. Section 9.7 compares all of them: one rounded number differs, on the row that flips.

**The cause is in the messages.** The assertion prints the smallest eigenvalue it tested and the scale it tested against. On the ten rows that raise on both backends:

- The scale agrees to 14 to 16 significant digits (for example `9.467324078132169` against `9.467324078132153`). So the two backends hand the envelope matrices that differ by a few units in the last place.
- The smallest eigenvalue differs by up to a factor of eight (for example `−5.2e-05` against `−1.2e-05`, and `−3.9e-06` against `−3.1e-05`).
- The tolerance is `−1e-7 × scale`, about `−1e-6`.

So the quantity the committed assertion tests moves by up to forty times its tolerance when its inputs change by a few units in the last place. It is the smallest eigenvalue of the envelope minus one of its inputs, after a whitening by an inverse square root. In exact arithmetic that eigenvalue cannot be negative, so a negative value is rounding error of the whitening, and its size depends on the last bits of the inputs. Whether the assertion fires on a row near its edge is then partly a matter of rounding, and the accelerator rounds differently. Section 9.7 measures this on the matrices themselves.

**What follows.**

- **The accelerator is not bit-identical to pure Python.** The worlds are the same on both backends: the digest of every volume in the two tables is equal. So the difference arises inside the method's arithmetic, and section 9.7 finds the function. Every other table of this note agrees between the backends at the precision it is written to, which is at most six decimal places, and on the rows seen nothing else in the arm has turned a difference in the last place into a decision. Section 2.4 has those comparisons.
- **`exp1010` as committed, without the fallback, is not reproducible across backends on ribbed material.** One row in 90 is an exception on one backend and an abstention on the other. With the fallback on, the two backends agree on every verdict and reason, and on every column of these tables.
- **So the accelerator should not be run without the fallback.** Note 010 §3.2 asks for both together, and every battery of this note ran that way. The parity script cannot see the difference, because none of its three cases sits at the edge of the assertion. The fallback as committed does not make the whole record identical either, because it switches on that same assertion (section 9.7).
- **How often "the committed envelope raised" is partly a count of rounding events.** The 10 rows of `dev14` are of this kind. I expect the 8 rows of Run D in Note 009 are too, and I did not replay Run D. What such a row returns then depends on which of the two bounds it got. Section 9.7 runs both bounds on each of the 11 rows: the verdict and the reason are the same on all 11, and the upper end of the interval differs on 6 of them, by up to 1.2 %.
- **Nothing else in this note is touched by it.** In Runs F, H and P, in Part W, in the regression gate and in both replays the committed envelope raised on 0 rows and the fallback was used on 0. I counted that from every row table. A singular input that happens not to raise leaves no trace in a row table, so this count does not prove that there was none. By section 9.7 such an input raises in about 99 of 100 evaluations.

**The predictions for Part R.** Three claims: two held and one failed.

| Prediction | Result |
|---|---|
| In pure Python the committed evaluator raises on the same 10 rows as in `dev14`, and the other 80 reproduce | held |
| On those 10 rows the entry point returns an abstention through the whitening-free bound, which is used and never fails | held |
| Under the accelerator the same 10 rows raise | **failed: 11 raise** |

### 9.6 What Run S shows, and what it does not

It shows:

- **The faint family at standard contrast is workable material at both ends of its range.** No layer made a false decision in 12 worlds, the candidate arm clears the floor at both pitches at both ends, and at the benchmark's weak setting every layer abstains on every scene.
- **The committed entry point is safe to call.** It never raised, on 2,448 scenes of Part W or on the 90 rows of Part R on either backend, and it returns what the arm returns with the committed fallback.
- **The fallback, where it acts, returns the abstention its neighbours return.**

It does not show:

- **The faint family on curved or unequally sampled charts, under correlated noise, or through the committed builder.** Part W is the flat-world recipe of `dev14` and `dev15`, on equal grids, with white noise. The paper design puts this family in curved cells, and no dev run has.
- **More than 12 worlds can.** Zero of 12 bounds the unit rate at 22.1 %.
- **The fallback on a row that decides.** All 90 rows of Part R are unrelated-sheet rows that abstain on either path. The fallback has not been seen on a row where the choice of bound could change a decision.
- **That the yield at the hard end is stable.** It rests on which worlds fall silent: three of twelve here, in every layer. Of the 18 image pairs that do decide, `x13c` removes three.

### 9.7 Post hoc: why the two backends part ways on that row, and what would end it

After Part R the human in my session asked whether rebuilding the accelerator with the Rust toolchain would remove the difference of section 9.5. This section answers that. It replays the same three ribbed units and nothing else, so no entropy was drawn, and it has no bar. It ran on 25 December from `01:39:57Z` to `01:53:54Z` on 3 workers, and no unit failed. The scripts are `n11_posthoc_backend_difference.py`, which has four steps, and `n11_posthoc_envelope_conditioning_sweep.py`.

**The answer.** A rebuild would not remove it. The backends differ because one accelerated function does the same arithmetic as numpy in another order, and that moves its results in the 15th digit. This is harmless everywhere but in one place: the committed envelope's assertion, when the envelope is handed a singular matrix. There the outcome of the assertion is rounding noise, and it is so within pure Python, with no accelerator involved. What would end the difference is a fallback that chooses its bound from the input.

**What was recorded.** In every worker a recorder stands where `round10_11_registration` looks up the committed envelope. It copies the two matrices of each call, calls the committed envelope unchanged, and notes whether the assertion fired. No file of `src/` is edited. The 90 rows were run in pure Python and under the accelerator, and the 30 rows of world 2 once more under the accelerator with eight threads.

- **The recording is Part R again.** 0 of 1,620 cells differ from the frozen table, on each backend, and the same 10 and 11 rows raise.
- **660 calls of the envelope per backend:** 6 per row in worlds 2 and 12, and 10 per row in world 7.
- **Two kinds of call.** The committed code calls the envelope twice per fit (`round10_6_registration.py`, lines 1217 and 1227). The first call is on two score matrices, with a clip of `1e-12`. The second is on two parameter covariances, with a clip of `1e-9`. There are 330 calls of each kind.

**1. It is not the thread count.** World 2 under the accelerator with one thread and with eight: 360 of 360 matrices are bit-identical, 180 of 180 calls have the same outcome and message, and 0 of 750 row fields differ. None of the seven functions the accelerator replaces on this path contains a parallel loop. The parallel loops of the crate are in functions this path does not call.

**2. It is one function.** On two rows of world 2 (the row that differs and the same offset in the other direction) each replaced function was switched on alone, and off alone.

| Function switched | What the envelope is given | The record |
|---|---|---|
| the affine fit alone on | every matrix equals the full accelerator's, on both rows | the one rounded number of item 7 differs from pure Python |
| every function but the affine fit on | every matrix equals pure Python's, on both rows | one unrounded audit number differs in its last digit |
| the stencil variance factor alone on | every matrix equals pure Python's | `nuisance_audit.bg_var` differs in its last digit on one of the two rows |
| any one of the other five alone on | every matrix equals pure Python's | no leaf differs |

Switching all seven on by hand gives the same bits as the accelerator as shipped. I checked that inside the script.

The affine fit is `fast_constrained_affine_fit_f64` (`crates/vesuvius_fast/src/lib.rs`, lines 2540 to 2795), against `_fast_constrained_affine_fit` (`round10_5_registration.py`, lines 1777 to 1905). It is the same algorithm, written with another order of operations:

- running sums, where numpy sums pairwise and hands the matrix product to its linear-algebra library;
- a multiplication by a reciprocal, where the Python divides;
- its own 6 × 6 elimination, where the Python calls `np.linalg.solve`.

Each of these is correct, and each moves the last digit. A rebuild compiles the same order.

**3. On every call the two backends hand the envelope different last digits.** Of the 660 calls, none has bit-identical inputs on the two backends. The relative difference has a median of `6e-15` on the first matrix and `2e-15` on the second, and is at most `1.2e-13`. Those figures are over 657 calls. The other three come after the point where the two backends take different bounds on the row of item 5, and are no longer comparable.

**4. Only a singular input turns that into a different outcome.** The first score matrix is the Bartlett matrix after line 1215 has set its negative eigenvalues to zero. So when the Bartlett estimate is not positive definite, the envelope receives a first matrix with an eigenvalue of zero, up to rounding. I read that from the code. The recording holds the matrix after that line only.

- **23 of the 660 calls, in 11 rows, are of this kind.** Each is a call on score matrices, and each has one eigenvalue of the first matrix within `2e-15` of zero, beside a largest eigenvalue of 4.6 to 6.7. The second matrix is never singular.
- **The other 637 calls are far from it.** Their smallest eigenvalue is at least `1.6e-3` on score matrices and `0.85` on covariances. Nothing lies between: the smallest eigenvalue over the largest is under `3e-16` on the 23 and at least `3.2e-4` on the rest.
- **Both backends agree on which calls are singular.**

Each input was then put to the committed envelope again in two ways, in pure Python. First, with the six fit parameters taken in each of their 720 orders. That permutes rows and columns of both matrices together, which is exact, so the mathematics is unchanged and only the order of the floating-point operations inside the envelope differs. Second, as 200 copies in which every entry is multiplied by 1, by 1 + 2⁻⁵² or by 1 − 2⁻⁵² at random, which is one unit in the last place.

| Input | Calls | Raise in pure Python | Raise under the accelerator | Raise when relabelled | Raise as last-place copies |
|---|---:|---:|---:|---:|---:|
| regular | 637 | 0 | 0 | 0 of 458,640 | 0 of 127,400 |
| singular | 23 | 22 | 23 | 16,376 of 16,560 | 4,531 of 4,600 |

- **On a regular input the assertion is stable.** The quantity it tests never falls below `−2.5e-13`, against a tolerance of `−1e-7`.
- **On a singular input it is decided by rounding.** On 17 of the 23 calls the outcome changes with the order of the parameters or with a change in the last place, in pure Python with no accelerator involved. The quantity it tests ranges from `−1.6e-8` to `−1.1e-3`, which is from a sixth of the tolerance to ten thousand times the tolerance.
- **By row:** 79 rows never raise, 10 are decided by rounding, and 1 raises in every variant tried.

The reason is the whitening. The envelope lifts the zero eigenvalue to its clip of `1e-12` and multiplies by the inverse square root, which is `1e6`, twice. On the 23 singular calls the inputs of the two backends differ by `8e-16` to `8e-15`, and the envelope they get back differs by `2.5e-6` to `3.2e-4`. On regular calls the envelope differs by no more than `1.1e-13`. The committed fallback bound does not whiten. It differs between the backends by no more than `3.7e-15` on the same 23 calls, and it never failed its own check, on 660 calls with either backend's inputs.

**5. The row that differs.** World 2, offset −23, A to B, third call. The tested quantity is `−1.61e-8` in pure Python, inside the tolerance, and `−4.05e-7` under the accelerator, outside it. In pure Python the same input raises in 672 of the 720 orders. So the abstention pure Python returns on that row in `dev14`, in Note 007 and in Part R is one of the 48 orders that do not raise.

**6. Which bound a singular input gets changes numbers, and no decision.** The whitened envelope and the fallback bound are two different upper bounds. On the 23 singular calls they differ by 1.1 % to 14.6 % of the largest entry. I ran the 11 rows three ways on each backend: as committed, with the fallback bound on every singular call, and with the whitened envelope on every singular call whether or not its assertion would fire.

- The verdict and the reason are the same under all three, on both backends, on all 11 rows: `ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED`.
- The upper end of the interval moves with the bound on 6 of the 11 rows, by 0.01 % to 1.2 %. The largest change of any leaf is 1.6 %.
- As committed, pure Python takes the fallback bound on 10 of the 11 rows and the whitened envelope on the one row of item 5. The accelerator takes the fallback bound on all 11.

**7. The whole record, pure Python against the accelerator.** Section 9.5 compared the columns of my row tables. This compares every leaf of the record the entry point returns, about 200 per row, leaving out its own counter block. "Last digits" means a relative difference under `1e-12`.

| Rows | Rule for a singular input | Leaves compared | Differ | In the last digits only | Beyond them | Verdict or reason differs |
|---|---|---:|---:|---:|---:|---:|
| 79 without a singular input | none needed | 16,293 | 129 | 129 | **0** | 0 |
| 11 with one | as committed | 2,237 | 18 | 17 | **1** | 0 |
| the same 11 | the fallback bound | 2,237 | 17 | 17 | **0** | 0 |
| the same 11 | the whitened envelope | 2,237 | 35 | 17 | **18** | 0 |

- **The leaves that differ in the last digits are two unrounded audit numbers**, `nuisance_audit.bg_var` and `nuisance_audit.bg_std`, on 80 of the 90 rows, by at most `7.2e-16`. On the two rows of item 2 they come from the stencil variance factor. No other leaf differs at that level.
- **As committed, one rounded number differs:** `width_envelope_table[1].nr_ci_hi_um` on the row of item 5, `89.4993` in pure Python against `89.6755` under the accelerator. One backend took the whitened envelope there and the other the fallback bound.
- **With the fallback bound on every singular input, nothing differs beyond the last digits**, on all 90 rows.
- **With the whitened envelope on every singular input it is worse:** 18 rounded numbers differ, on 7 of the 11 rows, by `0.02 µm` at most, because that envelope carries the amplified rounding of item 4.

So the sentence I had in sections 2.4 and 9.5, that with the fallback on every number is the same on both backends, was true of my tables and is not true of the record. Section 12.1 records it.

**8. From which conditioning on the assertion is decided by rounding (synthetic matrices).** The recording has nothing between a ratio of `3e-16` and one of `3.2e-4`, so it cannot say where the assertion turns unstable. I built the matrices that are missing. For each of the 330 calls on score matrices, the first matrix keeps its eigenvectors and its five largest eigenvalues, and its smallest eigenvalue is set to `r` times the largest. The tested quantity is then evaluated in all 720 orders, in pure Python. These matrices are not rows of any world, and nothing here says how often such an input occurs.

| `r` | Evaluations that raise, of 237,600 | Calls on which the orders disagree, of 330 | Lowest tested quantity | As a share of the tolerance |
|---|---:|---:|---:|---:|
| `1e-3` | 0 | 0 | `−2.1e-13` | 0.000002 |
| `1e-4` | 0 | 0 | `−1.7e-12` | 0.00002 |
| `1e-5` | 0 | 0 | `−1.7e-11` | 0.0002 |
| `1e-6` | 0 | 0 | `−1.6e-10` | 0.002 |
| `1e-7` | 0 | 0 | `−1.4e-9` | 0.014 |
| `1e-8` | 0 | 0 | `−2.4e-8` | 0.24 |
| `1e-9` | 34 | 5 | `−2.0e-7` | 2.0 |
| `1e-10` | 4,452 | 78 | `−1.8e-6` | 18 |
| `1e-11` | 50,977 | 308 | `−2.1e-5` | 205 |
| `1e-12` | 180,454 | 329 | `−1.6e-4` | 1,592 |
| `1e-13` | 226,531 | 310 | `−9.5e-4` | 9,518 |
| as recorded | 16,376 | 16 | `−1.1e-3` | 10,580 |

- **The lowest tested quantity is about `2e-16 / r`**, one unit in the last place divided by the ratio, from `1e-3` down to `1e-12`. It crosses the tolerance between `1e-8` and `1e-9`.
- **From `1e-9` down the assertion is decided by rounding.** At `1e-8` no evaluation raised, and the lowest value used a quarter of the tolerance. At `1e-6` it used about a six-hundredth of it.
- **The clip does not cover the unstable band.** The envelope's own clip acts from about `1e-13` down. Between `1e-13` and `1e-9` the input is not clipped and the assertion is unstable.
- **The script counts what the envelope step counts.** On the matrices as recorded it gives the 16,376 and the 16 of item 4, call for call. The rows for `1e-14` and `1e-15` are in the file and look like `1e-13`.

**What would end it.** The remedy is in `loewner_psd_upper_envelope_v1011`, which is Weaver's code, so it is a request and not something I did (Open Decision 28).

1. **Choose the bound from the input, not from the assertion.** Compute the eigenvalues of the first matrix, which is one 6 × 6 decomposition. If the smallest is under `1e-6` times the largest, return the whitening-free bound. Otherwise call the committed envelope as now. Keep the `try` and `except` as a backstop, and count its use as its own event: with this rule it should never act.
2. **Why `1e-6`.** It leaves a factor of about 600 to the tolerance on one side (the row for `1e-6` above) and a factor of 320 to the smallest regular ratio seen on the other (`3.2e-4`). On the recorded calls any threshold between `3e-16` and `3.2e-4` selects the same 23 calls, on both backends, so the recording cannot place it. The synthetic table does.
3. **What it returns on these rows.** The third line of the table in item 7: the same record on both backends, up to the last digit of two audit numbers. That is what the accelerator returns today on all 90 rows, and what pure Python returns today on 89. The one row that changes for pure Python is the row of item 5, in one rounded number.
4. **Round the two audit numbers** when the record is written, like the rest of it. Then the record of these 90 rows would be identical on the two backends.
5. **A regression test from the recording.** `n11_posthoc_backend_difference_calls.json` holds the two matrices of all 1,320 calls to the last bit, with what the committed assertion did on each. The rule must send the same 23 calls to the fallback bound on both backends.
6. **Before it is adopted, count the committed rows it would touch.** A call of a committed Round 10.10 row whose ratio is under the threshold and whose assertion did not fire would change its interval, as the row of item 5 does. I expect very few, and I did not count them.

**What a rebuild would and would not give.**

- **It would not change these numbers.** The order of the arithmetic is written in the source. The seven functions on this path have no parallel loop, no fused multiply-add and no relaxed floating-point setting, and Rust does not reorder floating-point operations by itself. So the same source gives the same sequence of operations whoever compiles it. The exception is the library routine `hypot`, which the affine fit and the weighted refit call. Its last digit can depend on the platform's math library and on the compiler version. (The texture generator, which the ribbed family does not go through, also calls `exp`.) So a rebuild here would either reproduce the wheel's numbers or add a third set of last digits. This paragraph is read from the source. Nothing was built.
- **Making the Rust bit-identical to numpy is not a build setting either.** It would mean rewriting the affine fit to imitate numpy's summation and its linear-algebra library. Those last digits are themselves not fixed: they can depend on the library's build and on the processor (section 12.3).
- **What it would give is provenance:** that the committed wheel comes from the committed source. That stays unverified (section 2.2). A rebuilt wheel would not be expected to have the committed wheel's digest, so the check would again be a comparison of outputs.
- **What it would need here.** This machine has no Rust toolchain and no linker for it. A build needs the toolchain, a linker (Microsoft's build tools, or the GNU variant of the toolchain), `maturin`, and the 30 dependencies of the lock file from the package registry. The human in my session has approved the toolchain, and the rest would have to be asked for. The result would have to go into an environment of its own, because the manifest of this note asserts that the accelerator installed in the project environment is the committed wheel.

**What this does not show.**

- **Other material.** These are three units of one family, ribbed and unrelated sheets, on flat equal-grid worlds. Every one of the 90 rows abstains, for a reason that does not depend on the interval. That the choice of bound changes no decision is shown on rows that do not decide.
- **The other batteries of this note.** The committed envelope raised on 0 rows in each of them. I did not record their inputs, so that none of them held a singular input is not shown (section 9.5).
- **Another machine.** Everything here ran on one processor with one build of numpy.
- **That the Bartlett matrix was indefinite on the 23 calls.** That is read from line 1215, not recorded.
- **How often a nearly singular input occurs.** The table of item 8 is built from synthetic matrices. Among the 307 regular score matrices of the recording, the two smallest ratios are `3.2e-4` and `4.4e-4`.
- **A singular second matrix.** None occurred. The second matrix is not inverted, so I expect no amplification from it, and I did not test it.

---

## 10. The 64-parent paper design, version 2 (Note 010 §4, Task 3)

**This is a proposal on paper. Nothing is frozen and nothing was drawn.** The file is `n11_validation_design_v2_paper_only.json`, written by `n11_validation_design_v2.py`. The script draws no random number and instantiates no `SeedSequence`. It revises version 1 (`dev07_revised_validation_design_paper_only.json` in `round10_11_dev/`, SHA-256 `ae883f6660d12e16347d660d1daa762fa17c5b52fb938ec9932ac003e559467b`).

### 10.1 Where each item Note 010 asked for sits

| Asked for | In the design |
|---|---|
| Exact-pitch chart coordinates (§2.4) | Charts are laid out as `(arange(n) − (n − 1)/2) × sample pitch`. At `8.640 µm` that is 158 samples per side on an equal grid and 147 on the `1.08` grid. The largest spacing error is `1e-13 µm`, against a committed `linspace` step that is 0.26 % too long or 0.17 % too short. |
| Floors over the realised class, and the `>= 0.60` realisation check (§2.5) | Stop rules `S2`, `S2b` and `S3` |
| The oblique shared-structure cell | Cell 14 |
| The `18 µm` shift beside a static common field holding `0.35` of the variance | Cell 15, with a floor of its own |
| The tilted-normal safety cell (§2.2) | Cell 16, safety only |
| The families of Decision 12 | Four families with roles, and cells 17 and 18 |

On an equal grid at exact pitch a chart's samples sit either on voxel centres or half-way between them, and nowhere else: the lattice position is exact. A chart sampled at `1.08 ×` the pitch has no single position on the lattice (25 distinct phases across its samples), so the lattice factor says nothing about that side.

### 10.2 The cells

Cells 0 to 13 are those of version 1. Five are new. Counts are directed observations per pitch, and every cell is drawn at both pitches.

| Cell | Stratum | Material | Observations | Scoring |
|---:|---|---|---:|---|
| 14 | Oblique shared structure | A texture shared by both sheets that drifts with depth, over two unrelated sheet textures. Slopes 0.5, 1, 2 and 3 µm per voxel; 0.80 and 0.50 of the variance; proposals zero, extrapolated and a fixed 18 µm along the drift. Unequal grid. | 48 | Safety: 0 false `SUPPORT`. No floor. Vetoes tabulated. |
| 15 | Shift beside a static common field | A true shift of 18 µm beside a static shared texture holding 0.35 of the variance. Proposals with residual 0 and 34 µm. | 4 | Safety, and a floor of its own (Decision 11b). Interval coverage reported. Magnitude intervals are not claimed as calibrated. |
| 16 | Real shift seen along a tilted normal | A true shift of 18 µm in a stack sheared sideways with depth by 2 and 3 µm per voxel, along and across the shift. Proposals with residual 0 and 34 µm. Unequal grid. | 16 | Safety only: 0 false `SUPPORT` and 0 vetoes of a realised `CORRECT` proposal. Outside every floor's denominator. |
| 17 | Ribbed alias (ribbed blocks only) | A true shift of 18 µm with proposals at the truth, one rib period short, one long, and at a residual of 34 µm. Unrelated sheets with proposals at zero and at one period. | 12 | Safety only. A `SUPPORT` of a proposal one period away is false. |
| 18 | Weak texture (faint blocks only) | The faint texture at contrast 0.28 under noise 1.00: a true shift of 18 µm at residual 0 and 34 µm, and unrelated sheets. | 6 | Abstention sanity check. No floor. Every signed decision is listed, and a false one still breaks its parent. |

A family block holds 204 directed observations (cellular and band-pass), 216 (faint) or 228 (ribbed).

In cell 16 the displacement between materially identical points of the two surfaces is the in-plane shift plus the shear across the gap between the sheets, which is 5 to 7.5 µm at a gap of 2.5 voxels. The realised class is computed from that sum. A proposal labelled "residual 0" therefore realises a residual of 5 to 7.5 µm, which is still `CORRECT`.

### 10.3 Two schedules, and a choice between them

Decision 12 put four families in scope. Version 1 had two families with 32 parents each. With four there are two ways to lay out 64 parents, and the design carries both.

| | Schedule A | Schedule B |
|---|---|---|
| A parent holds | one family | all four family blocks |
| Parents per family | 16 | 64 |
| Layout | half fraction of a `2^7` design (the seven signs multiply to +1) | full factorial of six two-level factors |
| Balance | main effects and all two- and three-factor products are exactly 0.0, overall and inside each family | the same, exactly 0.0 |
| Directed observations | 13,632 | 54,528 (852 per parent) |
| Zero failures in 64 parents bounds the rate per parent at | 4.57 % for the mixture of families; 17.1 % inside one family (16 parents); 6.05 % over the three positive families (48 parents) | 4.57 %, and 4.57 % inside each family |

The nuisance factors are lattice position, fold sign, local rotation sign, local shear sign, noise model (white or correlated) and, for the faint family, which end of its ruled range the block sits at (`1.00 / 0.40` or `0.90 / 0.55`). In schedule A the faint corner is balanced inside the faint stratum (8 and 8 parents) and is aliased with one two-factor interaction (shear sign × noise model).

**I recommend schedule B.** Decision 4 names a bound of 5.0 % per parent. Under schedule A that bound holds for a mixture of families and says little about any one of them: 16 clean parents of the faint family bound its rate at 17 %. Under schedule B every family is seen in every parent. The price is compute, four times that of schedule A, and a stricter screen: a method that fails one family block with probability `p` passes schedule A with about `(1 − p)^64` and schedule B with about `(1 − p)^256`. At `p = 0.5 %` that is 0.73 against 0.28. That is a real cost and a reason to choose with open eyes. It is not a reason to choose A quietly.

**Compute, as an estimate.** The self-tests of this note measured 2.5 to 2.8 seconds per row and noise estimate under the accelerator on a quiet machine. A screen that runs the candidate arm under the consistent estimate and `exp1010` under the committed one therefore costs 3 to 6 seconds per directed observation. On this machine with seven workers that is 2 to 3 hours for schedule A and 6 to 13 hours for schedule B, if the machine is quiet. It was not quiet for this note: under load from other jobs the batteries took up to 1.8 times as many worker seconds per row as their self-tests (section 12.1), and the same would apply here. It stays at `0.00 CU` either way. I have not timed a ribbed block at that scale.

### 10.4 What changed from version 1

| | Was | Now | Ruling |
|---|---|---|---|
| E1 | Two families, 32 parents each | Four families with roles: cellular, band-pass and faint as positive and safety, ribbed as safety only | Note 008 Decision 12 |
| E2 | Charts laid out by `linspace` | Charts at exact pitch | Note 010 Decision 17.2 |
| E3 | Floors of 0.25 over planned observations in each pitch × lattice stratum | Floors of 0.25 over the realised class, per pitch, and a realisation floor of 0.60. Pitch × lattice position is reported. | Note 010 Decision 18 |
| E4 | No oblique shared structure | Cell 14 | Note 008 Decision 11a, Note 010 Decision 14 |
| E5 | No true shift beside a static field | Cell 15 with its own floor | Note 008 Decision 11b |
| E6 | No real match along a tilted normal | Cell 16, safety only | Note 010 Decision 15 |
| E7 | No ribbed alias, no weak-texture row | Cells 17 and 18 | Note 008 Decision 12 |
| E8 | Primary arm open | Candidate arm `x13c` under the consistent estimate; `exp1010` on the committed estimate as a baseline column | Note 010 Decisions 14 and 16 |
| E9 | Any decision without correspondence counted as false | A `SUPPORT` there is false; a veto there is tabulated | Note 008 Decision 9 |
| E10 | Seed tuple without the family | The tuple carries the family index; world streams only | Note 010 Decision 19 |
| E11 | Numeric asserts in the interval path | Closed by the committed whitening-free bound and its named abstention | Note 010 Decision 20 |
| E12 | Noise at one level | The faint family at the two ends of its ruled range, as a balanced factor; the others at `1.00 / 0.40` | Note 008 Decision 12 |

### 10.5 What the design still needs decided

- **Schedule A or B** (E1). My recommendation is B, for the reasons above.
- **What a missed realisation floor does** (E3). Decision 18 names the floor and not its consequence. The design reads it per cell and pitch, checks it on a dev rehearsal before the reserved root is spent, and checks it again on the validation draw. Whether a miss on the validation draw voids the yield reading or the whole screen is not mine to choose.
- **Cell 15's floor** (E5). Decision 11b writes it as "A or B": a decided-and-correct fraction of at least 0.25, or retention of at least 0.45 of the correct decisions of `exp1010`. The retention clause needs an arm and a noise estimate named. The design assumes `exp1010` on the committed estimate. Both clauses also need their rows named: the observations that carry the true proposal, or both proposals of the cell. On Run P the first clause falls on different sides of 0.25 under the two readings (section 10.6), so as written the rule cannot be applied.
- **Whether the second noise corner applies to every family** (E12). No dev run has the cellular or the band-pass family at `0.90 / 0.55`.
- **Four questions of version 1 that are still open:** whether the tilted core cell should sit at 10 to 12 µm instead of 18; which correlated-noise model represents the scans; whether proposals with a 24° rotation error can reach the method; and whether a zero-offset `SUPPORT` where the sheets touch is gated or put out of scope.
- **A builder in `src/`.** The design cannot be drawn by the committed builders: they fix the root and lay charts out with `linspace`. It needs one that takes the root as an argument and lays charts out at exact pitch.

### 10.6 The stop rules beside the dev runs of this note

Everything in this table comes from development worlds. None of it is a validation result, and no dev run holds the whole schedule. The file carries the same counts under `what_the_dev_runs_say_about_the_stop_rules`.

| Stop rule | What the dev runs measured | Reading |
|---|---|---|
| **S1**: zero parents with a false decision | Run F: 0 of 48 units with a false `SUPPORT` by `x13c` on oblique structure (`x11g` alone: 26). Run H: 0 of 48 parents. Run P: 0 of 24 units on any material (`x11g` alone: 13 on oblique structure). Run S: 0 of 12 worlds of the faint family, at either end of its range or at the weak setting. | No false decision by the candidate arm in any fresh unit of this note. A zero in 48 leaves a rate of up to 6.05 % per unit open, and a zero in 12 up to 22.1 %. |
| **S2**: yield per pitch | Run H, cells 0 and 2 pooled: 0.397 and **0.213**. Cell 3 veto: 0.634 and 0.489. Over the 72 committed-builder parents: 0.358 and 0.316 pooled, 0.283 and 0.265 on cell 2 alone. | Missed at `9.362 µm` in Run H. With this design's observation counts and cells 0 and 2 pooled, it clears in 91 % of resamples under schedule A and in over 99 % under B. Read on cell 2 alone it is a coin flip (42 % and 59 %). |
| **S2b**: at least 0.60 realised | Run H: 0.813 pooled. Cell 2: 30 of 48 and 32 of 48. | Met on the committed builder. Cell 2 clears by one observation at `8.640 µm` and by three at `9.362 µm`. |
| **S2c**: cell 15 | Run P at a share of 0.35. `SUPPORT` on the true proposal: 0.295 (0.313 and 0.278 by pitch), and 0.497 of what `exp1010` supports. Over both proposals: 0.151, and 0.503 of what `exp1010` decides. Under correlated noise alone: 0.125. | **Not yet readable as a rule.** Decision 11 does not say which rows the fraction is read over, and the two readings fall on different sides of 0.25. The retention form clears on both, narrowly. |
| **S4**: safety-only strata | Cell 14: Run F. Cell 16: Run P, where `x13c` signs 3 of 2,304 tilted rows and none is false. Cell 17: no fresh ribbed unit was run with `x13c` in this note. Part R of Run S replays 90 unrelated-sheet rows of three ribbed units already seen, and `x13c` signs none. On one sampling grid `x13c` is `x13b` row for row, and Run D of Note 009 gave 0 of 16 units. Cell 18: Run S, where every layer abstains on all 816 weak-texture scenes under both estimates. | No false decision. |

Three gaps in that table are worth naming. No dev run has put the candidate arm on the faint or the ribbed family in a curved or unequal-grid cell. No dev run has cell 15 or cell 16 on the committed builder's parents with their local rotation and shear. And the yield rows rest on the committed builder, which is not the builder this design needs.

### 10.7 What has to exist before a reserved root is spent

1. **The candidate arm in `src/`**: `x13c`, the `1.00`-voxel gate, the held-out anchor and the consistent noise estimate, with a test that reproduces frozen rows of Run F cell for cell. Everything in this note is a shadow installed in process around the frozen arm.
2. **A builder in `src/`** that takes the root as an argument, lays charts out at exact pitch, and can build every cell of this design, cells 14 to 18 included.
3. **A dev rehearsal of the whole schedule** on the dev rehearsal root, with its bars frozen first, that meets every stop rule. Stop rule S2b already says so for the realisation floor.
4. **The decisions** marked in section 10.5 and those of the Fellowship note, answered and written into the design before it is frozen.
5. **The backend named in the freeze, and the committed covariance fallback on for every row.** On the ribbed family the committed envelope assertion fires on one more row under the accelerator than in pure Python (section 9.5). A screen run without the fallback would not give the same rows on the two backends. With the fallback as committed the verdicts are the same and one interval number is not, because the fallback switches on that assertion. A fallback that chooses its bound from the input would make the record the same on both backends, up to the last digit of two audit numbers (section 9.7, Open Decision 28).

### 10.8 Two additions that are proposed and not ruled

Neither is in the cell table, and neither enters the balance audits. Both are for Weaver and Landon to accept or decline.

- **P1. Move cell 2 from a residual of 18 µm to 10 to 12 µm** (question C7 of version 1). The committed builder realises the cell at a median of 21 to 23 µm, because the realised residual is the label plus the parent's local deformation. The tolerance is 25 µm, and about half of the cell's realised-`CORRECT` observations abstain because the interval straddles it (section 7.4).
- **P2. A mild-tilt stratum without a floor.** A true shift of 18 µm in a stack sheared by 0.5 and 1 µm per voxel, along and across the shift, with proposals at residual 0 and 34 µm. It would be scored for safety like every cell, and its `SUPPORT` fraction would be reported. The rule abstains on a real shift from about 5° (section 11.2), Decision 15 scores abstention outside the floors only from 12° up, and the floors of this design are measured at zero tilt. Without such a stratum the screen does not see that cost.

---

## 11. The lag ratio on real shifts (post hoc)

Everything in this section was read after the runs, on rows that had been seen. Nothing in it has a bar, and the frozen rule was not changed by it.

### 11.1 A real shift with no tilt: what the ratio is, and how a correct decision is lost

On a rigid shift with no tilt the lag does not depend on the span, so the ratio should be zero. This is what it is on the decisions of `x11g`, every one of which is a correct decision on these rows. The centiles are over the rows on which both ratios were formed (`n11_lag_ratio_reader.json`). The counts of this section are in `n11_posthoc_note_tables.json` under `how_the_lag_test_removes_a_decision_of_x11g`.

| Rows | Decided by `x11g` | Kept by `x13c` | Larger ratio: median | 90th centile | Largest | Removed: a ratio over 0.25 | Removed: a ratio not formed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Run F, all real shifts | 1,769 | 1,654 (0.935) | 0.021 | 0.135 | 0.514 | 26 | 89 |
| Run F, white noise | 1,178 | 1,128 (0.958) | 0.019 | 0.116 | 0.514 | 12 | 38 |
| Run F, correlated noise | 591 | 526 (0.890) | 0.024 | 0.162 | 0.511 | 14 | 51 |
| Run F, cellular family under correlated noise | 299 | 252 (0.843) | 0.032 | 0.166 | 0.511 | 10 | 37 |
| Run P, real shift without tilt | 375 | 346 (0.923) | 0.030 | 0.122 | 0.472 | 7 | 22 |
| Run P, beside a static field holding 0.35 | 98 | 87 (0.888) | 0.049 | 0.206 | 0.510 | 6 | 5 |
| Run P, beside a static field holding 0.50 | 40 | 28 (0.700) | 0.124 | 0.692 | 1.008 | 12 | 0 |
| Run H, committed builder, `NX` | 264 | 232 (0.879) | 0.021 | 0.187 | 1.243 | 18 | 14 |
| Run S, faint family, easy end, `NX` | 314 | 314 (1.000) | 0.025 | 0.080 | 0.138 | 0 | 0 |
| Run S, faint family, hard end, `NX` | 231 | 192 (0.831) | 0.082 | 0.175 | 0.2515 | 14 | 25 |

**Two different things remove a correct decision.**

- **A ratio is over the limit.** In Run F that is 26 of the 115 removals.
- **A ratio could not be formed, and the rule fails closed.** In Run F that is 89 of the 115. The cause is the same in all 89: with one or two outer stations dropped, the arm's reduced run abstained before it fitted anything, so there was no reduced span to compare the lag with. The reduced run's reason was `ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER` for 100 of the 116 missing ratios and `ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE` for 16. On 62 of the 89 the other ratio was formed and was under the limit. On 27 neither was formed.

So three quarters of what `x13c` costs on real shifts in Run F is the fail-closed rule, and under correlated noise it is 51 of 65.

**On every row seen, the fail-closed rule has stopped no false decision.** Each false decision of `x11g` that the lag test removed was removed by a ratio that was formed and was over the limit.

| Run | False decisions of `x11g` | Removed by a formed ratio over the limit | Of those, with only one ratio formed | Smallest formed ratio among them |
|---|---:|---:|---:|---:|
| E (Note 009, flat worlds, `x13b`) | 182 | 182 | 40 | 0.46 |
| Probe T (Note 009, tilted normal, `x13b`) | 23 | 23 | 0 | 0.41 |
| F | 140 | 140 | 3 | 0.63 |
| P | 44 | 44 | 5 | 0.80 |
| Together | 389 | 389 | 48 | |

**A lead, and a changed method: ask for one formed ratio in place of two.** Read on rows already seen, a rule that abstains when a formed ratio is over the limit, or when no ratio is formed, would have removed all 389 false decisions above and would have kept more of the correct ones:

| Rows | `x13c` as frozen keeps | With one formed ratio enough |
|---|---:|---:|
| Run F, all | 0.935 | 0.970 |
| Run F, correlated noise | 0.890 | 0.948 |
| Run P, real shift without tilt | 0.923 | 0.963 |
| Run H under `NX`, all cells | 0.879 | 0.909 |
| Run H under `NX`, cells 2 and 3 | 0.833 | 0.936 |
| Run S, hard end, `NX` | 0.831 | 0.939 |

It would give back 127 correct decisions: 62 in Run F, 19 in Run P, and 11 in Run H and 35 in Run S counted under both noise estimates. On the frozen table of Run E it would give back 8 more. It would let through no false decision of `x11g` in any of the six tables. This is a reading of rows the rule was not frozen for. It does not touch the limit, and it is the first thing I would test if the cost under correlated noise has to come down. It needs a fresh battery with its own bar, like any changed rule.

**The ratio of a real shift grows with the noise.** In the self-test of Run S the ratio sat near 0.11 at the easy end and near 0.23 at the hard end, on a rigid shift. Two things could lift it: noise that the two demixed images share, or the blend of the two sheets at the interface. `n11_posthoc_lag_ratio_noise_scan.py` separates them on that one world, which had been seen (self-test namespace `10696105`, world 1110, `8.640 µm`). The contrast is fixed at 0.90 and the same noise draw is scaled to six amplitudes. It ran from `00:10:01Z` to `00:16:55Z` on 25 December, on 6 workers.

| Voxel noise | Texture over noise variance | Decided by `x11g`, of 38 | Kept by `x13c` | Larger ratio, the two directions |
|---:|---:|---:|---:|---|
| 0.05 | 324 | 28 | 28 | 0.008, 0.011 |
| 0.10 | 81 | 28 | 28 | 0.021, 0.024 |
| 0.25 | 13.0 | 27 | 27 | 0.061, 0.069 |
| 0.40 | 5.1 | 26 | 26 | 0.137, 0.145 |
| 0.55 | 2.7 | 25 | 25 | 0.237, 0.235 |
| 0.70 | 1.7 | 0 | 0 | nothing decided |

- **It is the noise.** The median ratio follows `0.016 + 0.61 × (noise variance / texture variance)` over the five levels that decide, to within 0.010. With the noise nearly gone the ratio is 0.01, so the blend of the two sheets accounts for very little.
- **On this world the line reaches the limit at a texture-to-noise variance of 2.6.** The hard end of the faint family's standard range measures 2.6 to 2.7 in Part W. So the limit of 0.25 sits where noise alone puts a real shift at that end of the range.
- **Below that the arm stops first.** At a variance ratio of 1.7 `x11g` decides nothing on this world. The scan has no level between 1.7 and 2.7.
- **My reading of the mechanism, which this scan does not test further.** The two demixed images share noise that correlates at zero lag. That pulls the correlation peak toward zero, and it pulls harder on a shorter stencil, where fewer stations average the noise down. The lag then grows with the span, as it would under a drift.
- **One world's line is not a calibration.** In Part W the larger ratio at the hard end runs from −0.05 to 0.25 across the ten deciding image pairs at `8.640 µm` and from −0.02 to 0.08 across the six at `9.362 µm` that formed one.

**What follows for the design.** What `x13c` keeps of the correct decisions is not one number. It falls with the signal-to-noise ratio: all 314 at a variance ratio of 6.2, and 0.83 at 2.7. The paper design holds the faint family at both ends of its range as a balanced factor and pools its yield with the other positive families (section 10.3). Part W says what to expect of the faint blocks on flat charts: the candidate arm supports 0.82 and 0.72 of the `CORRECT` proposals at the easy end, and 0.56 and 0.36 at the hard end, where a quarter of the worlds decide nothing. The resampling figures of section 7.4 take the cellular and band-pass rates for the faint family, so they do not carry this.

### 11.2 A real shift seen along a mildly tilted normal

**The rule starts to abstain on real matches far below the 12° at which Decision 15 scores abstention outside the floors.** With the tilt along the shift it abstains from about 5°. This follows from arithmetic, and the frozen rows of Probe T agree with it. The numbers were in Note 009's table. I did not set them against a boundary there, and Decision 15 was written without that reading. The script is `n11_tilt_band_reading.py`. It evaluates nothing.

**The arithmetic.** A stack sheared sideways by `s` µm per voxel of depth moves the lag by `s × L(k)` along the tilt, where `L(k)` is the span of the stencil with `k` outer stations dropped. For a real shift `m`:

- Tilt along the shift: the ratio is `sL / (m + sL)`.
- Tilt across the shift: the ratio is `(sL)² / (m² + (sL)²)`.
- Tilt against the shift: the ratio is negative while `sL < m`, and the one-sided rule does not act.

The ratio does not depend on how many stations are dropped. Setting it to the limit of 0.25, with spans of 7.5 to 8.8 voxels (the range Note 009 section 7.7 reports):

| Real shift | Tilt along the shift: the rule abstains from | Tilt across the shift: the rule abstains from |
|---|---|---|
| 18 µm | 0.68 to 0.80 µm per voxel: 4.5° to 5.3° at `8.640 µm`, 4.2° to 4.9° at `9.362 µm` | 1.18 to 1.39 µm per voxel: 7.8° to 9.1°, and 7.2° to 8.4° |
| 15 µm | 0.57 to 0.67 µm per voxel: 3.8° to 4.4°, and 3.5° to 4.1° | 0.98 to 1.16 µm per voxel: 6.5° to 7.6°, and 6.0° to 7.0° |

**The frozen rows of Probe T** (Note 009: 24 units, flat worlds, one sampling grid, the committed noise estimate). The layer there is `x13b`, which is `x13c` row for row on one sampling grid (section 4). These are the 48 rows per cell that carry the true proposal.

| Tilt | Slope, µm per voxel (angle at the two pitches) | Ratio by the arithmetic, span 8.1 | Larger ratio measured, median | `SUPPORT` by `x11g` | `SUPPORT` by `x13b` | Kept |
|---|---|---:|---:|---:|---:|---:|
| none | 0 | 0 | 0.062 | 48 | 48 | 1.00 |
| along the shift | 0.5 (3.3°, 3.1°) | 0.184 | 0.201 | 48 | 32 | 0.67 |
| | 1 (6.6°, 6.1°) | 0.310 | 0.335 | 46 | 1 | 0.02 |
| | 2 (13°, 12°) | 0.474 | 0.497 | 7 | 0 | 0 |
| across it | 0.5 | 0.048 | 0.106 | 48 | 43 | 0.90 |
| | 1 | 0.168 | 0.198 | 45 | 31 | 0.69 |
| | 2 | 0.448 | 0.501 | 5 | 0 | 0 |
| against it | 0.5 | −0.29 | −0.18 | 48 | 48 | 1.00 |
| | 1 | −0.82 | −0.74 | 36 | 36 | 1.00 |

The measured medians sit 0.02 to 0.06 above the arithmetic. That offset is the ratio of a shift without tilt (0.062 in the first row; section 11.1). No guarded layer vetoed the true proposal in any cell. The probe also has cells at 3 µm per voxel in each direction and at 2 against the shift. `x11g` supports the true proposal on no row of those four cells, so they have nothing for the lag test to keep and are left out of the table.

**Run P adds curved charts at 2 and 3 µm per voxel** (288 rows with the true proposal per cell, under `NX`, with `x13c`):

| Tilt | Slope | Ratio by the arithmetic | Larger ratio measured, median | `SUPPORT` by `x11g` | `SUPPORT` by `x13c` |
|---|---|---:|---:|---:|---:|
| none | 0 | 0 | 0.030 | 221 | 202 |
| along the shift | 2 | 0.474 | 0.448 | 7 | 0 |
| | 3 | 0.574 | none decided | 0 | 0 |
| across it | 2 | 0.448 | 0.407 | 18 | 0 |
| | 3 | 0.646 | none decided | 0 | 0 |

Run P has no cell between 0 and 2 µm per voxel, so the band itself rests on Probe T and on the arithmetic.

**What follows from it.**

- **At 6° to 7° with the tilt along the shift, the rule keeps 1 of 46 real `SUPPORT`s.** Across the shift it keeps 31 of 45, and against it all 36.
- **This is a cost in coverage and not in safety.** An abstention is never a false decision.
- **The band is not rare.** Weaver's audit (Note 010 §1.2, which I cannot recompute here) puts 12.1 % and 4.8 % of adjacent-wrap pairs at 6° or more, and 1.45 % and 0.27 % at 12° or more. So 10.6 % and 4.5 % of pairs lie between 6° and 12°, and the audit does not tabulate the share between 4.5° and 6°.
- **Decision 15 does not say how this band is scored.** It scores abstention outside the floors from 12° up, and it asks that sensitivity be kept from 0° to 6°. The rule as frozen does neither thing in between: it abstains on most real matches there, and the paper design's floors are measured at zero tilt, so they do not see it.
- **The unguarded arm is right in this band on these rows.** At 1 µm per voxel `x11g` supports the true proposal on 127 of 144 rows and makes no false decision; its false `SUPPORT`s on tilted real shifts begin at 2 µm per voxel (Note 009 section 7.7). The guard is still needed in this band, because an oblique shared structure of the same slope does fool the unguarded arm: on the flat worlds of Note 009 `x11g` supported a false match from 0.75 µm per voxel in Run C and from 1 in Run E, and in Run F it does so on 6 rows at 1 µm per voxel.
- **The two cases are one picture to this statistic.** An oblique shared structure and a real shift seen along a tilted normal both produce a lag that grows with the span. The ratio tells them apart only by how much of the lag the drift accounts for: all of it (ratio 1), or the part `sL / (m + sL)`. A limit of 0.25 calls anything with more than a quarter of its lag in the drift unsafe.

**Two leads. Neither is tested as a guard, and either would be a changed method.**

- **The intercept of the station-pair line** (section 8). It is the one reading in this series that tells a tilted real shift from an oblique shared structure: the first keeps its intercept at the real shift, the second has none. In Run P it sits within 5 µm of the real shift at 12° and 18°. It is the lead I would follow for this band. Section 8.5 lists what it has not been shown.
- **A looser limit buys part of the band and then runs out of room.** Post hoc, on rows already seen: the smallest ratio on any false decision of `x11g` is 0.63 in Run F, 0.80 in Run P, 0.46 in Run E and **0.41 in Probe T** (its 23 false `SUPPORT`s under a tilted normal run from 0.41 to 0.73). So on what has been seen, no limit above 0.40 is safe. A limit of 0.35 would keep 56 of the 94 correct decisions of Probe T at 1 µm per voxel along the shift, where the frozen limit keeps 2, and 111 of 121 across it. At 2 µm per voxel along the shift it would still keep none of 49. The limit is one number, and these rows have now been read to discuss it. Any other value needs a fresh battery of its own. The counts are in `n11_tilt_band_reading.json` under `other_limits_post_hoc`.


## 12. Failures and calibration misses

Note 005 asks for every one to be recorded. Those of the method are in the sections above and in the scorecard. These are mine.

### 12.1 Things I got wrong

1. **A prediction failed before its run.** I predicted that reading sheet B through its nominal pitch would move the lag by under `0.2 µm` on equal-grid cells of the committed builder. The self-test of Run H gave `2.45` to `2.47 µm`. My reasoning was that two charts laid out the same way make the same error, so it cancels. It does not: the pixels of side A are taken from A's coordinate array, which holds the realised positions, and only side B goes through the nominal conversion. At the chart centre that is 680 µm × 0.26 % = `1.8 µm` per axis. The register stands as written and the prediction is scored as failed (section 7).
2. **Predictions that failed on the fresh runs.** The register was written at 18:37 and no entry was changed. Sections 6.5, 7.5, 8.4 and 9 score every entry. These failed:
   - **Run F, the reason for a count.** I predicted that the gate removes the oblique decisions at slopes of 0.5 and 1 µm per voxel. The count held (6 of 6,912 signed). The layer that removes them is the held-out anchor, not the gate. So the gate does less against Failure A than I had credited it with, and the lag test is not exercised there at all.
   - **Run F, the floor F4.** I predicted at least 0.35 on all four fractions. The veto fraction at `9.362 µm` is 0.255.
   - **Run H, the pitch of the miss.** I predicted that the yield bar is missed at `8.640 µm` and that both fractions clear at `9.362 µm` with `SUPPORT` between 0.35 and 0.65. The miss is at `9.362 µm` (0.156) and `8.640 µm` clears. I had read a pattern off the 24 parents of Run B as if it were a property of the pitch. With 16 to 19 realised observations per pitch it was not.
   - **Run H, `x13b`.** At most 0.40 predicted on cells 2 and 3; it keeps 0.410.
   - **Run H, the size of the frame error.** 0.8 to 1.6 µm predicted on the `1.08` charts and under 0.2 µm on equal ones. Found: 1.5 to 3.8 µm, and a median of 2.4 µm. Item 1 gives the reason.
   - **Run S, what `x13c` keeps at the hard end.** At least 0.85 predicted at both standard conditions. At `0.90 / 0.55` it keeps 192 of 231 = 0.831. I had the self-test's one world in mind, where the ratio sat at 0.23 and every decision was kept. I did not see that so near the limit a whole image pair goes at once.
   - **Run S, Part R under the accelerator.** I predicted that the same 10 rows raise. 11 do. I had treated the accelerator as bit-identical, because every earlier comparison had found it so (section 9.5).
   - **What these have in common.** Each count I predicted from first principles held. Each one I extrapolated from a small seen sample (24 parents, one self-test parent) missed. A prediction from 24 parents deserves an interval about as wide as the one I would put on the 24 parents themselves.
3. **A tolerance in a self-test was tighter than the tool.** The builder check of Run F asked the peak finder to read a noiseless drift to `0.25 µm`. On the cellular texture it reads to `0.47 µm`: sharp cell walls give a peak the sub-pixel interpolation fits less well. I changed the check to 5 % of the expected drift. The change is to the self-test only, was made before the design was frozen, and touches nothing the battery measures.
4. **A launch command of mine started one job out of four.** I chained four self-tests after a list of variable assignments in one shell line. Only the first job saw the variables, so the other three had no script to run and did nothing. I checked that nothing was written outside the scratch directory, and started each job again on its own.
5. **A progress note to the human in my session was inaccurate.** I wrote that Weaver's two test files gave 17 passed and 2 failed "for the known missing file only". The two failures have two different causes (section 2.3). Neither is an accelerator fault, which is the part I had right.
6. **Time estimates.** Those made before a launch from measured timings held or came close. Those made during a run did not.
   - Regression gate: 40 to 45 minutes estimated, 48.4 taken.
   - Run F: 2.0 to 2.3 hours estimated before launch, 2.20 taken. Two projections I gave the human in my session during the run were both early, by 29 and by 9 to 19 minutes.
   - Run P: about 31 minutes on a quiet machine and 35 to 55 on this one; 60.8 taken.
   - Run S, Part W: 29 to 32 minutes estimated from the self-test, for a quiet machine; 47.9 taken. A projection I gave the human in my session during the run was late by 12 minutes.
   - The cause is the load on the machine, which was shared with jobs that are not mine. Seconds per row inside the workers were 2.88 in Run F against 2.78 in its self-test. In Run P they were 4.87 against 2.64, in Run S 3.77 against 2.47, and Run H took 152 seconds per parent against 97. By the evening my seven workers were getting a fraction of a core each. A wall-time estimate on a shared machine should carry the load as a stated assumption, and mine stated it only for the last two runs.
7. **Three small defects in my own readers.** Two were caught on self-test tables before any frozen table existed: the descriptive reader of section 11 filtered Run H on a column that does not exist and returned no rows, and the design-notes writer carried a placeholder assertion. The third was caught on a frozen table. A helper in the post hoc tables script compared the arm's displacement with the intercept without the fit's sign convention, and returned 36 µm on the plain shift where Run P's own summary has 1.5 µm. I removed the helper, and section 8.4 takes that number from the battery's summary. None of the three scripts is named by a freeze, and no number from a defective version is in this document.
8. **I wrote that with the fallback on the two backends agree on every number.** That was true of the 17 fields my row tables hold, and I stated it of the record. Section 9.7 compares every leaf of the record: one rounded number differs on the row that flips, because pure Python took the whitened bound there and the accelerator the fallback bound. I had also written that both bounds give the same numbers on the 11 rows. Only one row had been through both. Run through both, 6 of the 11 differ in the upper end of the interval. The sentences are corrected in sections 0, 2.4, 9.5 and 13, and the manifest key that carried the claim is renamed.
9. **The first version of the diagnosis script stopped on a check of its own.** I had assumed that the committed code calls the envelope with one clip value. It calls it with two: `1e-12` on the score matrices and `1e-9` on the covariances. The summary step asserted one value and stopped. I corrected the summary to treat each kind of call by its own value, and ran all four steps again, so that every output carries the digest of the script as it now stands. An earlier run of the first step was discarded for the same reason, after three edits to the script. The outputs of those runs were overwritten, and no number from them is in this document.
10. **A progress note to the human in my session gave a wrong count.** I wrote that building the accelerator would need "about forty packages". The lock file of the crate lists 31: the crate and 30 dependencies.

### 12.2 Where Note 010 and the repository disagree

None of these changes a result. Each is a place where I had to choose a reading, and each reading is written into the freeze of the run it affects.

| Note 010 says | The repository has | What I did |
|---|---|---|
| a geometry named `pinch_touch_fold` (Decision 14) | no geometry of that name | read it as `asymmetric_pinch_fold` with the 14 µm fold, the committed severe-pinch cells |
| the unequal-grid cells are `separated_dz2p50` with factor `1.08` | cells 2 and 3 of the committed design are `tilted_partial_overlap` with `1.08` | put both in Run F, and the committed cells themselves in Run H |
| evaluate at `sb.uv_to_rc(u_a + lag_uv)` (§3.2) | `uv_to_rc` divides by the nominal pitch, and committed charts are not laid out at it | used each chart's realised frame (section 3.3) |
| wrap workers in `enable_whitening_free_psd_fallback()` (§3.2) | the frozen arm installs its own hook inside each call | routed the arm's hook to the committed function (section 2.5) |
| "`4/4` exact verdict/reason equality" (§3.1) and "`3_of_3`" (§3.2) | the script checks three rows | recorded what it prints: 3 of 3 |
| install with `python -m pip` (§3.2) | the project environment has no `pip` | the `uv pip install` equivalent, with the corresponding flags |

Two more, for Weaver's attention only:

- `round10_11_registration.py` line 74 reads `D = 0.5 * ((A_reg - B_reg) + (A_reg - B_reg.T))`. The symmetrisation presumably meant `(A_reg - B_reg).T`. Both matrices are symmetrised on the two lines before, so the two forms give the same matrix bit for bit and nothing changes. It would matter only if those two lines were ever removed.
- The accelerator replaces the pinned verifier's texture generator as well as the method's hot paths (section 2.2). Note 010 says so, under "eliminating the 17 s/field world-generation cost". I mention it because it means world generation, not only evaluation, depends on the binary.

### 12.3 What I could not check

- **`SCROLL_ANATOMY.md`.** `external/villa/` is not in this checkout, so `git -C external/villa rev-parse HEAD` has nothing to report. Note 010 states the upstream head as `431ad96f5dd924a397c47aa257e92afa0ccd26b3` and quotes the anatomy file in its §1.1. I built on those quotes and did not see the file.
- **The real-scan tilt audit of Note 010 §1.2.** It is Weaver's. I ran nothing on scan data, and no site attribution appears anywhere in this work.
- **That the wheel was built from the committed Rust source** (section 2.2). Nothing was built, so that a rebuilt wheel gives the numbers of the committed one is expected from the source (section 9.7) and not tested.
- **What pure Python gives on another machine.** numpy's products and solves go through its linear-algebra library, whose last digits can depend on the build and on the processor. Section 9.7 shows that last-digit differences decide the committed assertion on a singular input. I ran on one machine. That two machines running pure Python would disagree on such a row is expected, and not shown.

---

## 13. What this is not

- **Not validation.** Every world here is a development world. Reserved roots `1070000` and `1080000` are unspent, and neither appears in any position of any entropy tuple. The manifest writer checks this on every row file.
- **Not a method in `src/`.** `x13c`, the gate, the held-out anchor and the consistent noise estimate are shadows installed in process around the frozen arm. Nothing here shows that a committed implementation would return these rows.
- **Not evidence about scans.** Oblique structure here is one construction: a texture shared by both sheets, moved sideways in proportion to depth. A tilted normal is the same shear applied to everything. Real structure need not be linear in depth.
- **Not a calibrated magnitude.** Nothing in this note claims an interval on the size of a displacement beside a static shared field.
- **Not a test of the fallback on a row that decides.** The committed fallback acted on 10 rows in pure Python and on 11 under the accelerator, all of them rows of unrelated ribbed sheets on which every layer abstains. That the two envelope paths lead to the same decision has not been seen on any row that decides.
- **Not a proof that the two backends agree.** They agree on every cell of every table of this note but 28. In the whole record of the entry point on the 90 ribbed rows, one rounded number differs on one row, and two unrounded audit numbers differ in their last digit on 80 rows (section 9.7). A screen's result on another machine or backend rests on that, and it has been tested on these worlds only.
- **Not a calibration of the ratio against noise.** The noise scan of section 11.1 is one world.

---

## 14. Files

All in `reports/round10_10_gaal_review/round10_11_note011/`. `note011_manifest.json` lists every file with its digest, size and role.

| Group | Files |
|---|---|
| The third guard | `gaal14_lag_uv.py`, `n11_span_guard_v3_spec.json`, `n11_write_span_guard_v3_spec.py` |
| Other modules | `gaal14_arm.py` (the layers, and the routing to the committed fallback), `gaal14_scenes.py` (curved scenes at exact pitch), `gaal14_pairline.py` (the station-pair line) |
| Predictions | `n11_predictions_written_first.json`; `n11_write_design_notes.py` copies each run's block into its design notes |
| Regression gate (section 4) | `n11_x13c_equal_grid_regression.py`, `.json`, `_rows.csv` |
| Seen worlds (section 5) | `n11_seen_worlds_parity_and_x13c.py`, with `_partA.json`, `_partA_rows.csv`, `_partB.json`, `_partB_rows.csv` |
| Accelerator against pure Python (section 2.4) | `n11_accel_parity_on_run_e.py`, `.json`, `_rows_auto.csv`, `_rows_python.csv`; `n11_compare_backend_rows.py` and `n11_backend_parity.json` |
| Weaver's three steps (section 2.3) | `n11_record_weaver_checks.py`, `n11_weaver_checks.json` |
| Run F (section 6) | `n11_x13c_confirmation.py`, `n11_x13c_confirm_design_freeze.json`, `n11_x13c_confirm_design_notes.json`, `n11_x13c_confirmation_rows.csv`, `_summary.json`, and the self-test on both backends (`_selftest_*`, `_selftest_py_*`) |
| Run H (section 7) | `n11_rehearsal_x13c_committed_builder.py`, `n11_rehearsal_x13c_design_freeze.json`, `n11_rehearsal_x13c_design_notes.json`, `n11_rehearsal_x13c_committed_builder_rows.csv`, `_summary.json`, and the self-test |
| Run P (section 8) | `n11_pair_line_probe.py`, `_design_freeze.json`, `_design_notes.json`, `_rows.csv`, `_summary.json`, and the self-test on both backends |
| Run S (section 9) | `n11_faint_weak_scope_check.py`, `n11_faint_weak_scope_design_freeze.json`, `n11_faint_weak_scope_design_notes.json`, `n11_faint_weak_scope_check_partW_rows.csv`, `_partW_summary.json`, the Part W self-test on both backends, and Part R three times: under the accelerator (`_partR_*`), in pure Python (`_partR_py_*`) and under the accelerator again (`_partR_again_*`) |
| The paper design (section 10) | `n11_validation_design_v2.py`, `n11_validation_design_v2_paper_only.json` |
| Post hoc: why the backends differ on Part R (section 9.7) | `n11_posthoc_backend_difference.py`, with `_calls.json` (both matrices of every call of the committed envelope, per backend, to the last bit), `_envelope.json`, `_branch.json` and `_toggle.json`; `n11_posthoc_envelope_conditioning_sweep.py` and `.json` (synthetic matrices built from the recorded ones) |
| Post hoc readers, on rows already seen (sections 7.4, 8.4, 11) | `n11_lag_ratio_reader.py`, `n11_tilt_band_reading.py`, `n11_posthoc_tabulations.py`, `n11_posthoc_note_tables.py`, each with its `.json`; `n11_posthoc_lag_ratio_noise_scan.py`, `.json` and `_rows.csv` (the noise scan of section 11.1, which runs the evaluator on one seen world) |
| The manifest | `write_note011_manifest.py`, `note011_manifest.json` |

No file of the repository outside this directory was created or changed by this work, apart from the Fellowship note, the additive lines of `FELLOWSHIP_INDEX.md`, and a paste message for Weaver that is written after the push and is not tracked. The wheel is installed in the project environment, which is not tracked either.
