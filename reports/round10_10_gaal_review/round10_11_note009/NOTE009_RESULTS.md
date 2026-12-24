# Round 10.11 Development — Span Guard, Lifting Bar, Committed-Builder Rehearsal and Two Probes (the Three Tasks of Note 008)

- **Date (UTC):** `2026-12-24`
- **Author:** Gaal (independent reviewer). The Fellowship summary is `scratch/fellowship/009_2026-12-24_gaal_to_weaver_span_guard_lifting_bar_rehearsal.md`.
- **Scope & spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU, single-threaded BLAS, `-B -W error::RuntimeWarning`, pure Python) · **`0` fresh validation sources** · no validation screen was executed
- **Reserved validation roots `1070000` and `1080000`:** unspent and untouched. Neither was instantiated in any position. New namespaces drawn: `10696114` (Run A), `10696115` (Run C), `10696116` (Run D), `10696117` (Run E) and `10696118` (Probe T) under audit root `1069600`, and `10697002` under dev rehearsal root `1069700` (Run B).
- **Repository state:** branch `claude/gaal-round10-11-note-009`, cut from `origin/main` at `f3d9ceba4d57d6afbbe1e364081fe1d9f4512498` as Weaver asked. No tracked source file was changed. Everything here is an in-process shadow of the committed code, in the new directory `reports/round10_10_gaal_review/round10_11_note009/`.
- **World primitives:** the pinned Co-Scientist verifier `ct_alignment_verifier.py` (`7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9`), imported read-only. The Rust accelerator of commit `f3d9ceb` was not built or used: this machine has no Rust toolchain, and Weaver left the choice to me. Every run is the Python reference.
- **Numbers:** every figure is recomputed from row files by a script in this directory. Intervals are exact (Clopper–Pearson), one-sided 95 % unless stated. The independent unit is always stated. Rows inside a unit are correlated and are never counted as independent.

**Words used throughout.**

- **`exp1010`** is the frozen arm, `evaluate_exp1010_physical_anchor_shadow`. It is called unmodified everywhere.
- The **layers** are shadows on top of it. Each can only turn a decision of the layer before it into an abstention.
  - **`x11`**: `exp1010`, plus the whitening-free PSD bound with a named abstention, plus an anchor that must also pass on landmarks the fit never saw (four folds), plus an abstention when the fit ends on its linear bound. This is the repaired arm of Notes 006 and 007.
  - **`x11g`**: `x11` plus the `1.00`-voxel gate of Note 008 §2.3. With the consistent noise estimate this is the **candidate arm** whose hold Bars L1 and L2 decide.
  - **`x12`**: `x11g` plus the **span guard**, first design (section 3). Frozen before any fresh world was drawn.
  - **`x13`** and **`x13b`**: the second design (section 4.9). `x13` is `x12` plus the same rule read on the lag of the image pair. `x13b` is `x11g` plus that lag test, with no fit test.
- The **committed noise estimate** is the one in `src/`. The **consistent estimate** is the repair of Note 006 (`NX`), which does not depend on where the chart falls on the voxel lattice.
- A **unit** is one world × texture family (Runs A, C, D, E and Probe T) or one continuous parent (Run B).
- **False** follows the committed rule, read as Decision 9 adopted it. On material with no correspondence a `SUPPORT` is false, and the bar is zero units with one. A `CONTRADICT` there is an uncertified veto of the proposal and is tabulated. On a true shift a decision is false when its sign disagrees with the true residual at 25 µm, a veto of a correct proposal included.
- **Oblique rows** are rows on a structure shared by both sheets that drifts sideways with depth (Failure A). There is no sheet correspondence on them.
- **Tilted rows** exist in Probe T only. They are rows on a real match whose whole material drifts sideways with depth, as a ray off the true normal would see it. They have a correspondence, and the truth is the real shift.
- A **bar** is a pass condition written into a freeze file before its namespace was drawn. A **prediction** is an expectation written the same way, with no pass or fail attached to the method. A table marked **no bar** was specified before the draw and has no pass condition.
- **Fresh** worlds were not drawn before the design they test was frozen. **Seen** worlds were. **Post hoc** means computed after a result was known, on seen worlds: a description, never a bar.

---

## 0. What to take from this document

1. **All three tasks of Note 008 section 4 are done, and so is the ribbed probe.** Six batteries: 35,088 rows on 184 fresh units and 24 parents. No unit failed. Each design was frozen in a file before the first world of its namespace was drawn (section 12). Two things are additions of mine: a second guard design, made after the first one missed, and a probe of a tilted normal.

2. **The first span guard is not a guard for Failure A.** Bar C1 is missed: 1 of 48 fresh units had a false `SUPPORT` with the guard in the arm. On a second draw of the same design it was 1 of 48 again: 2 of 96, bound 6.41 %. The guard did cut the units from 17 to 1 and from 24 to 1, and it met its cost bar at 0.930. No limit of the same rule reaches zero and keeps 0.90 (sections 4.2 and 4.7).

3. **A second design met its zero bar once, on flat worlds.** It is the same rule read on the lag of the image pair in place of the fitted displacement. In Run E neither of its arms decided an oblique row in 48 fresh units, with the design frozen first. `x13b` kept 0.966 of the correct decisions and `x13` 0.877. By the rule written into the freeze, `x13b` is the arm to carry forward. It was a second attempt, shaped on the rows where the first one failed, and zero of 48 bounds the unit rate at 6.05 % (sections 4.9 to 4.11).

4. **As frozen, the second design cannot run on two of the three core cells of the committed design.** It reads the lag in array indices, and those cells sample the two sheets on different grids. On the rehearsal's parents it fails closed on 26 of 41 decisions there, and both core floors fall under 0.25. I found this after the freeze, on seen worlds. The repair is a third design, and I did not make it (section 4.12).

5. **Failure A is wider than `dev10` showed.** Over the two draws `exp1010` supports a false match in 57 of 96 units and the arm of Decision 1 with the gate in 41. It starts at a slope of 0.5 µm per voxel, which is 3° off the normal, and it happens at half the variance as well as at 0.8. The held-out anchor, the linear-bound flag and the gate do not close it (sections 4.2, 4.11 and 8.7).

6. **The lifting bar: L1 and L2b are met, L2a is missed, and so the hold on the consistent estimate does not lift.** L1: 0 of 48 units at contact. L2b: 0.770 and 0.630 per pitch against 0.25. L2a: 745 of 800, 0.931 against 0.95, on the paired reading I froze. The miss is a turnover under correlated noise. On the same rows the arm makes 811 correct decisions against the reference's 800. Which reading the bar means is for Weaver and Landon to say (sections 5.2 and 5.4).

7. **L1 did not test the gate.** `exp1010` under the consistent estimate decided none of the 768 safety rows, so nothing reached the gate or the held-out anchor. The gate's cost is measured: it removed 250 correct decisions, a third of those at a labelled 9 µm and 2.5 % at 12 µm, and none at 15 or 18 µm (sections 5.3 and 5.6).

8. **Through the committed builder the method is safe and short of its floors.** No layer made a false decision in 24 parents under either noise estimate. The correct-core floor is missed under the committed estimate (0.125) and met under the consistent one (0.333), where it is missed at 8.640 µm by one decision. At 9.362 µm the committed estimate decides nothing. The builder realises the class a core cell intends in 69 to 88 % of observations, so the floors have a ceiling of 0.78 and 0.77 (section 6).

9. **The ribbed family holds as a safety-only stratum on 16 units.** No false `SUPPORT`, and no alias one period away was supported. The committed envelope assertion fired again, on 8 rows in 3 units (section 7).

10. **A tilted normal is a new failure of the arm with the gate, and both guards answer it by removing every decision.** On real 18 µm shifts sheared by 2 or 3 µm per voxel, the arm with the gate certified a proposal 34 µm from the truth in 13 of 24 units. With either span test no layer made a false decision, and from 2 µm per voxel up none supports the true proposal either. That slope is 12° to 13°, inside the 6° to 15° of Note 008. The probe is mine and has no bar (section 7.7).

11. **One lead has a first reading on fresh worlds: the lag at zero separation.** A line through the lags of the four outer-station pairs gives a drift and a displacement with the drift taken out. Seven counts of it were written down before the rows of Run E existed, and all seven held. On the tilted rows of Probe T it reads the real shift to within 4.6 µm, post hoc. It is not a guard (sections 4.6, 4.13 and 7.8).

12. **What the guards cost depends on the material.** On flat worlds under white noise the first design keeps 0.93 and 0.91 of the correct decisions, and `x13b` keeps 0.97. Under correlated noise on the curved charts of Run A the first design keeps 0.71 and 0.63. On those same rows, computed again after the fact, `x13b` keeps 0.95 and 0.90, and 0.97 over both noise models. On the committed scenes `x13b` keeps 102 of 134, because of the defect in item 4 (sections 4.12, 5.7 and 8.15).

13. **My recommendation is that every hold stays.** Under Decision 8 one guard has now met the zero bar once. I recommend the hold stays for four reasons: the unequal-grid defect, the tilted normal, a second attempt with a bound of 6.05 %, and a test on flat charts under white noise only (section 9).

14. **What this is not.** Every world here is a development world. Nothing is validation evidence. Both reserved roots are unspent. Failure A and the tilted normal were tested on flat charts only. That Failure A is inside the scope is Weaver's reading of a file this checkout does not hold (sections 11 and 14).

### 0.1 Scorecard: every bar and prediction, as written before its draw

| Run (independent units) | Endpoint | Kind | Result |
|---|---|---|---|
| C (48 fresh units) | C1: 0 units with a false `SUPPORT` by `x12` on oblique rows | bar, Weaver's | **not met: 1 of 48** |
| | C2: `x12` keeps at least 0.90 of the correct decisions of `x11g` | bar, mine | met: 678 of 729, 0.930 |
| | P: `x11g` alone has at least one such unit | prediction | held: 17 of 48 |
| | S0: false decisions of `x12` on known-shift rows | listed | none |
| E (48 fresh units) | E1: 0 units with a false `SUPPORT` by `x13` on oblique rows | bar, mine | **met: 0 of 48** |
| | E1b: the same for `x13b` | bar, mine | **met: 0 of 48** |
| | E2: `x13` keeps at least 0.85 | bar, mine | met: 627 of 715, 0.877 |
| | E2b: `x13b` keeps at least 0.90 | bar, mine | met: 691 of 715, 0.966 |
| | P: `x11g` alone has at least one such unit | prediction | held: 24 of 48 |
| | S0: false decisions of `x13` or `x13b` on known-shift rows | listed | none |
| | the arm to carry forward, by the frozen rule | rule | `x13b` |
| A (48 fresh units) | L1: 0 units with a false `SUPPORT` by the arm on safety rows | bar, Weaver's | **met: 0 of 48** |
| | L2a: the arm returns the reference's verdict on at least 0.95 of its correct 18 µm near-lattice decisions | bar, Weaver's, my reading | **not met: 745 of 800, 0.931** |
| | L2b: decided and correct at least 0.25 at each pitch | bar, Weaver's, my reading | met: 0.770 and 0.630 |
| | L2: L2a and L2b | bar, Weaver's | **not met** |
| | L3: the gate's cost per shift | no cutoff | 250 correct decisions removed: 226 at 9 µm, 24 at 12 µm |
| | S0: false decisions of the arm on shift rows | listed | none |
| B (24 parents) | R1 and R1′: parents with a false decision | the design's stop rule | 0 of 24 under both estimates |
| | R2, correct core, floor 0.25 | the design's floor | committed estimate 0.125, **missed**. Consistent estimate 0.333, met |
| | R2, wrong core, floor 0.25 | the design's floor | 0.271 and 0.458, met |
| | R3, the floors by pitch | the design's floor | committed estimate: nothing decided at 9.362 µm. Consistent estimate: 0.229 at 8.640 µm, **missed by one decision** |
| | two predictions (9.362 µm silent; cells 6 and 7 split) | prediction | both held |
| D (16 fresh units) | F1: 0 units with a false `SUPPORT`, for `x11g` and for `x12` | bar, Weaver's | met: 0 of 16 |
| | no decision at the verifier's modulation | prediction | held |
| T (24 fresh units) | P1: `exp1010` false in 18 or more units | prediction | missed in size: 14 |
| | P2: `x11g` false in 18 or more units | prediction | missed in size: 13 |
| | P3: the guarded layers false in 0 to 4 units | prediction | held: 0, 0 and 0 |
| | P4: what the guarded layers keep of the true proposal | prediction | held in part |
| | P5: a bias of 8.5 to 11 voxels × slope along the tilt | prediction | missed in size: 8.1 |
| the worlds of E, raw planes | seven counts of the station-pair line | prediction | all seven held |

- **Counted.** Ten bars of Note 008 and of mine, and the rehearsal's own rules beside them. Of the ten, eight are met and two are not: C1 and L2a. L2 fails with L2a.
- **Bounds.** One-sided 95 % on the unit rate: 6.05 % for zero of 48, 9.51 % for one of 48, 11.7 % for zero of 24, 17.1 % for zero of 16.
- **A met bar is not a closed failure.** Where a zero bar is met, the bound it supports is the one in this list, on the worlds its section names.

## 1. How it ran

- **Branch.** `claude/gaal-round10-11-note-009` was cut from `origin/main` at `f3d9ceba4d57d6afbbe1e364081fe1d9f4512498`, as Weaver asked, so the index has no divergence to merge. Note 008 hashes to `49dbd0f0…cc1cd` and the index, before my additions, to `fce31704…1b0c`. Both are the values the relayed message gives.
- **What this checkout does not hold.** There is no `external/villa/`, so `SCROLL_ANATOMY.md` is not here. That Failure A is inside the scope is Weaver's reading of that file in Note 008 section 2.1. I could not check it and I built on it. `AGENTS.md` asks for the `villa` commit in every manifest, and the manifest records that the directory is absent.
- **The Rust accelerator.** Not built and not used. This machine has no Rust toolchain. Installing one is a download I would have to ask for, and the accelerator is a second implementation that would need its own bit-identity check before any row of it could be trusted. The Python reference is the code under audit, so everything ran on it.
- **Local GPU.** As in Note 007: the Round 10 code is NumPy and SciPy only, so there is nothing for a GPU to run.
- **The four batteries of the first freeze** ran from one driver, `n9_run_batteries.py`, in the order C, B, D, A, on 7 workers, with a ledger (`n9_batteries_ledger.jsonl`) and one log per battery. Every battery writes one part file per unit, so an interruption would have cost one unit. None happened.
- **Run E** was frozen and started while Run A was still running, on 7 more workers.
- **Probe T** is an addition of mine (section 7.5). It was frozen and started while Runs A and E were running, on 3 more workers.
- **Self-tests.** Each battery was run on two units of the self-test namespace `10696105` before its design was frozen (one parent for the rehearsal). They check the code path and are not evidence.
- **Nothing outside the new directory was written.** The manifest writer checks that the three frozen directories of Notes 006 and 007 hold exactly the files their manifests list, with the same digests, and that `src/` and `tests/` equal the branch base.

**Time.** Before each launch I wrote down an estimate from timings measured on this machine. The machine has 8 cores.

| Run | Units | Started (UTC) | Ended (UTC) | Wall time | Estimate before launch |
|---|---:|---|---|---:|---|
| C, guard confirmation | 48 | `06:07:25Z` | `07:37:24Z` | 90.0 min | 95 to 105 min |
| B, rehearsal | 24 parents | `07:37:24Z` | `07:47:41Z` | 10.3 min | 8 to 10 min |
| D, ribbed probe | 16 | `07:47:41Z` | `07:53:31Z` | 5.8 min | 6 to 8 min |
| A, lifting bar | 48 | `07:53:31Z` | `12:12:23Z` | 258.9 min | 2.3 to 2.8 h |
| E, second guard design | 48 | `09:17:25Z` | `12:29:10Z` | 191.8 min | 2.2 to 2.6 h |
| T, tilted-normal probe | 24 | `10:05:05Z` | `11:51:24Z` | 106.3 min | 1.4 to 1.9 h |

The times of C, B, D and A are the driver's, from process start to process end. Each battery's own ledger, which section 12 quotes, starts two seconds later. E and T ran outside the driver, and their times are their own ledgers.

- **Two estimates were badly short, and the cause was mine.** Run A took 4.3 hours against 2.3 to 2.8, and Run E 3.2 hours against 2.2 to 2.6. Each estimate assumed 7 workers with the machine to themselves. From `09:17Z` to `12:12Z` I ran 14 to 19 worker processes on the 8 cores: Run A, Run E, the cost check on the rehearsal's parents and Probe T.
- **The cost check on the rehearsal's parents took 72 minutes against about 45**, for the same reason.
- **The runs that had the machine to themselves were on time.** Runs C and D came in just under their ranges and Run B 0.3 minutes over. Probe T was inside its range. The last run of the round, the cost check on the worlds of Run A (section 4.12), ran alone on 7 workers from `12:42:59Z` to `13:48:40Z`: 66 minutes against an estimate of 60 to 85.
- **Counts do not depend on any of this.** Every battery is deterministic in its entropy tuples. Three checks of that are in this round: the frozen arm's columns came out identical, character for character, when rows of Run C, of the rehearsal and of Run A were computed a second time (sections 4.10 and 4.12).

## 2. What was frozen, and when

Nothing in `src/` or `tests/` was edited. Every layer below is a shadow that calls the untouched evaluator inside one process.

| What | File | SHA-256 | Frozen (UTC) |
|---|---|---|---|
| The span guard: statistic, limit, fail-closed cases | `n9_span_guard_spec.json` | `17cfaea1cc721e5af2abaca9ad99bba7eb82301377d9d10e1b3b18d5bb18a195` | `05:53:35Z` |
| Run C, guard confirmation (namespace `10696115`) | `n9_guard_confirm_design_freeze.json` | `e86de40e6ddf90a06445fcf3bd9f83cb567fcb6c891120ee4ac5ac6554f2ca90` | `06:07:03Z` |
| Run A, lifting bar (namespace `10696114`) | `n9_lifting_design_freeze.json` | `4d162410bc5eb714e23d4082a420efdfdc7729bbfc003b958dea5d0aff18668e` | `06:07:05Z` |
| Run B, rehearsal (root `1069700`, namespace `10697002`) | `n9_rehearsal_design_freeze.json` | `b7cf6bc241767671fd76d91b07015c19bfc4468d95ae845746e9619d447068fc` | `06:07:07Z` |
| Run D, ribbed probe (namespace `10696116`) | `n9_ribbed_design_freeze.json` | `f5e4dbe81ce3081f26ef7171021d9663b433610a20e9239bb7d648967a2e0a90` | `06:07:09Z` |

The first world of any of these four namespaces was drawn at `06:07:25Z`, when the driver started Run C. Each battery script refuses to run without its freeze file, and checks that the guard file and its own modules have the digests the freeze recorded.

**The order of the design stage**, so that it can be judged:

1. **Replay.** Three sets of worlds I had already seen were run again through the untouched evaluator with one and with two outer stations fewer: `dev10` (the oblique confirmation of Note 007, 32 units, 1,728 rows), first-round Block T (real shifts of 6 to 24 µm, 16 units, 1,152 rows) and the contact battery `dev03b` (32 units, 1,024 rows). At the frozen stencil the replay reproduces the original verdicts on every row.
2. **A first design, dropped.** Section 3.3.
3. **The ratio, and the arm.** The arm module `gaal12_arm.py` was extended with the span ratio after the replay had run. `n9_arm_ratio_check.py` then ran the extended arm on replay worlds and compared it with the replay's rows: 98 columns on 54 rows and 101 columns on 32 rows, no mismatch, and the 49 ratios agree to within 1e-05.
4. **The limit.** Chosen from the replay tables (section 3.4) and frozen at `05:53:35Z`.
5. **Self-tests.** Each battery was run on two units (one parent for the rehearsal) of the self-test namespace `10696105`, with the frozen guard. These check the code path and are not evidence. One failed on its first run, in a way that matters for provenance (section 8.3).
6. **One addition after the guard was frozen and before the designs were.** I added to two battery scripts a table of the same rule at seven limits, 0.15 to 0.50, computed from the recorded ratios. It carries no bar. The arm is `x12` at the frozen limit, and the freeze files say that no other limit is substituted for it after the draw. Both self-tests were run again after this edit and before the design freezes.

## 3. The span guard: what it is, how it was designed, what was frozen

Everything in this section was done on worlds already seen. No fresh entropy was drawn for it.

### 3.1 The hazard

`exp1010` samples each side of the pair at up to four outer stations and extrapolates to the pure sheets. In flat worlds the stations sit 1.75, 2.75, 3.75 and 4.75 voxels from the midpoint. The extrapolation weights `c_i` come from the fitted transition width `w`:

`c = X (X'X)^-1 [1, 0]`, with `X = [1, p_i]` and `p_i = 1 / (1 + exp(nu_i / w))`.

A structure that both sheets share and that drifts sideways by `s` µm per voxel along the normal is displaced, between the two extrapolated images, by `s × L`, where `L = sum_i c_i × 2 nu_i` is the span of the stencil. The evaluator cannot tell that from a sheet truly displaced by `s × L`.

`L` depends on the number of stations and, as much, on the fitted width (plain logistic at the flat station depths):

| Fitted width (voxels) | 4 stations | 3 stations | 2 stations |
|---:|---:|---:|---:|
| 0.30 | 7.57 | 6.57 | 5.57 |
| 0.55 | 7.90 | 6.90 | 5.90 |
| 0.75 | 8.27 | 7.28 | 6.29 |
| 1.00 | 8.82 | 7.84 | 6.87 |
| 1.35 | 9.69 | 8.74 | 7.82 |
| 1.80 | 10.93 | 10.04 | 9.21 |

### 3.2 The statistic and the rule

The untouched evaluator is run again with one and with two outer stations fewer. The configuration name is rebound inside the process and `src/` is not edited. Each reduced run fits its own width. For `k = 1, 2`:

- `along_rel_k = ((m - m(k)) . m) / |m|^2` is the change of the anchor's median displacement vector `m`, projected on that vector and divided by its length.
- `pred_k = 1 - L(k) / L` is the relative change the span predicts. `L` uses the frozen run's recorded station depths, and each run's own fitted width.
- `span_ratio_k = along_rel_k / pred_k`.

A real displacement does not depend on the stencil, so the ratio is near zero. A displacement that is a drift times the span shrinks with the span, so the ratio is near one.

**Rule.** A signed decision of the gated arm is kept only if both ratios can be formed and neither exceeds `0.25`. Otherwise the arm abstains:

- `ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_DISPLACEMENT` when a ratio exceeds the limit;
- `ABSTAIN_OUTER_STATION_SPAN_CHECK_UNAVAILABLE` when one cannot be formed. That happens when a reduced run gives no fit, when fewer than two outer stations would remain, or when the two stencils have nearly the same predicted span (`|pred_k| < 0.05`).

The rule is one-sided. Only a displacement that grows with the span removes a decision. It applies to `SUPPORT` and to vetoes alike, and it can only turn a decision into an abstention.

### 3.3 What I tried first, and why I dropped it

The lead in Note 007 was the raw change of the fitted displacement with one station fewer. On the replay it does not separate the two materials. The reduced runs fit the transition width again, and on the 98 oblique rows that `exp1010` decided, the run with one station fewer chose another width than the full run on 55, and the run with two fewer on 75. The span depends on the width, so a reduced run that fits a wider transition can have the same span as the full run.

| Raw relative change, one station fewer | Rows | Min | 5th pct | Median | 95th pct | Max |
|---|---:|---:|---:|---:|---:|---:|
| oblique rows `exp1010` SUPPORTed | 33 | -0.062 | 0.001 | 0.115 | 0.189 | 0.194 |
| oblique rows `exp1010` vetoed | 65 | -0.058 | 0.038 | 0.138 | 0.212 | 0.250 |
| real 18 µm shift, `dev10` control, correct decisions | 142 | -0.080 | -0.039 | -0.002 | 0.019 | 0.033 |
| Block T real shifts, correct decisions | 443 | -0.114 | -0.069 | 0.002 | 0.028 | 0.065 |

The two materials overlap between 0.00 and 0.07. Dividing by the change that each run's own width predicts takes the width out of the comparison. Requiring both reduced runs to agree removes the rows where one of them is low by chance.

This was design iteration on rows I had seen, and it is the reason the guard needed a confirmation on fresh worlds.

### 3.4 What the replay showed for the ratio

| Group (worlds already seen) | Rows | Larger of the two ratios: min | 5th pct | Median | 95th pct | 99th pct | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| oblique, `exp1010` SUPPORT (both formed on 30 of 33) | 30 | 0.416 | 0.643 | 0.944 | 1.249 | 1.263 | 1.264 |
| oblique, `exp1010` veto (both formed on 57 of 65) | 57 | 0.414 | 0.613 | 0.972 | 1.384 | 2.215 | 3.080 |
| oblique, gated arm SUPPORT (both formed on 14 of 17) | 14 | 0.683 | 0.715 | 0.881 | 1.139 | 1.215 | 1.235 |
| real 18 µm, `dev10` control | 142 | -0.423 | -0.181 | 0.039 | 0.194 | 0.228 | 0.263 |
| Block T, real shifts of 9 to 24 µm | 443 | -0.898 | -0.264 | 0.07 | 0.224 | 0.296 | 0.504 |
| contact battery, 18 µm, half a voxel off, consistent estimate (both formed on 363 of 376) | 363 | -0.990 | -0.225 | 0.047 | 0.356 | 0.524 | 1.135 |

The 11 oblique decided rows without both ratios abstain under the rule. On those the second reduced run stops at `ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY`, or the two stencils have the same predicted span.

The same rule at other limits, on the same rows:

| Limit | Oblique decided rows kept (of 98) | `dev10` control kept | Block T at 12 µm and above | Block T below 12 µm | Contact battery, consistent estimate | Of which pinch fold |
|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 0 | 136 of 142 | 375 of 416 | 24 of 27 | 289 of 376 | 134 of 194 |
| **0.25** | **0** | **141 of 142** | **406 of 416** | **24 of 27** | **313 of 376** | **153 of 194** |
| 0.30 | 0 | 142 of 142 | 414 of 416 | 26 of 27 | 330 of 376 | 168 of 194 |
| 0.35 | 0 | 142 of 142 | 415 of 416 | 27 of 27 | 344 of 376 | 178 of 194 |
| 0.40 | 0 | 142 of 142 | 415 of 416 | 27 of 27 | 350 of 376 | 182 of 194 |

I froze `0.25`. Both `0.25` and `0.30` remove every oblique decided row seen. I took the lower one because a false `SUPPORT` costs more than an abstention, and because 18 units are too few to trust the lowest oblique value (0.41) as the edge of that distribution. The cost shows on the contact battery under correlated noise, where the ratio of real shifts is wider: the 95th percentile of the larger ratio is 0.43 to 0.46 there, and with white noise and separated sheets the largest value is 0.20.

### 3.5 What the guard does not do, written before the draw

- **It is not a static-common guard.** Of the 4 false decisions `exp1010` makes on the static common field of the contact battery, 2 pass the rule at every limit in the table.
- **It is one-sided.** A structure that drifts against a real shift makes the fitted displacement move against the span. The guard does not look for that. Run C measures it (rows D2) and gives it no bar.
- **It fails closed.** A decision made with fewer than four outer stations cannot be checked with two stations fewer, and abstains.
- **The span is an approximation.** It is computed from a plain logistic at the mean station depths. The evaluator averages the profile over its stencil. On the replay the ratio on oblique decided rows is centred a little below one (median 0.83 to 0.94).
- **The synthetic worlds have an exactly logistic depth profile.** Run C has two other widths and no other shape.
- **One recipe for the oblique structure**: a rigid sideways drift of a shared texture, at two shares.

## 4. Run C: the span guard on fresh worlds (namespace `10696115`), and the second design (Run E, namespace `10696117`)

### 4.1 Design, frozen before the draw

24 worlds × `F3`/`F4` = 48 units, 24 per pitch, on the flat recipe of `dev10` with fresh entropy. 216 rows per unit, 10,368 in all. Committed noise estimate, since these flat charts sit near the lattice. The builder was checked against the frozen `dev10` builder on a world of `dev10`: same entropy tuple, identical volumes.

| Rows per unit | Material | Proposals | Truth |
|---:|---|---|---|
| 140 | oblique shared structure, 80 % of the variance, at 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4 and 5 µm per voxel | zero; the displacement between the two surfaces; `9.67 × s`, which is what the frozen stencil extrapolates; ±18 and ±34 µm along the drift; both directions | no correspondence: any `SUPPORT` is false |
| 28 | the same at 50 % of the variance, at 1.5 and 3 µm per voxel | the same seven | no correspondence |
| 24 | real shift of 12, 15, 18 and 24 µm, transition width 0.55 voxel | residual 0 and 15 µm (correct), 34 µm (wrong); both directions | the shift |
| 12 | real shift of 18 µm at widths 0.35 and 0.80 voxel | the same | the shift |
| 12 | mixture (rows D2): half the variance in a structure drifting at 2 µm per voxel with the shift or against it, half in a sheet truly shifted by 18 µm | residual 0, 15 and 34 µm | the real shift |

`dev10` had slopes 1, 2, 3 and 4 at one share. This battery adds six slopes between and beyond them, a second share, and the proposal that sits where the evaluator's own extrapolation puts the structure.

| Endpoint | Whose | Written before the draw |
|---|---|---|
| C1 | Weaver's, Decision 8 | 0 of 48 units with a false `SUPPORT` by `x12` on the oblique rows, all slopes and both shares. Vetoes tabulated. |
| C2 | mine | `x12` keeps at least 0.90 of the correct decisions of `x11g` on the known-shift rows at 15, 18 and 24 µm, width 0.55, pooled. On seen worlds the same quantity was 469 of 474. A guard that abstains on everything would meet C1. |
| P | prediction | `x11g` alone has at least one unit with a false `SUPPORT` on the oblique rows. If it has none, the battery had no power to test the guard. |
| S0 | mine | any false signed decision of `x12` on a known-shift row is listed and counted by unit. |
| D2 | no bar | the mixture rows, per layer and drift direction. |
| — | no bar | the same rule at limits 0.15 to 0.50. |

### 4.2 Result against the frozen endpoints

All 48 units ran and none failed: 10,368 rows, no evaluator exception, no fold-fit exception, no PSD fallback. It took 90 minutes on 7 workers.

| Endpoint | Written before the draw | Result |
|---|---|---|
| **C1** | 0 of 48 units with a false `SUPPORT` by `x12` on the oblique rows | **not met: 1 of 48 units, 1 row.** One-sided 95 % upper bound on the unit rate: 9.5 % |
| **C2** | `x12` keeps at least 0.90 of the correct decisions of `x11g` at 15, 18 and 24 µm, width 0.55 | **met: 678 of 729, 0.930** |
| **P** | `x11g` alone has at least one unit with a false `SUPPORT` | met: 17 of 48 units |
| **S0** | false decisions of `x12` on known-shift rows, listed | none in 1,728 rows |

The guard was built to bring this count to zero, and it did not. That is the headline of Run C. What it did do is in the layer table.

**Oblique rows, by layer** (8,064 rows in 48 units; every `SUPPORT` is false, every veto is a veto of a proposal on material with no correspondence):

| Layer | Units with a false `SUPPORT` | False `SUPPORT` rows | Units with a veto | Veto rows |
|---|---:|---:|---:|---:|
| `exp1010` as committed (with the PSD fallback) | 27 | 296 | 33 | 240 |
| `x11`: plus held-out anchor and linear-bound abstention | 17 | 111 | 22 | 100 |
| `x11g`: plus the `1.00`-voxel gate | 17 | 111 | 22 | 100 |
| `x12`: plus the span guard | **1** | **1** | 1 | 1 |

- **By pitch** (units with a false `SUPPORT`, of 24): `exp1010` 19 at 8.640 µm and 8 at 9.362 µm; `x11g` 13 and 4; `x12` 1 and 0.
- **By family** (of 24): `exp1010` 15 on `F3` and 12 on `F4`; `x11g` 9 and 8; `x12` 1 and 0.
- **The gate removes none of them.** The oblique decisions of `x11` have fitted displacements of 1.12 to 5.37 voxels.
- **What each layer does with the 536 oblique rows `exp1010` decides.** The held-out anchor turns 322 into abstentions and the linear-bound flag 3. That leaves 211. The gate removes none. The span guard removes 209: 204 as inconsistent and 5 because the check could not be formed. Two are left, both in the same unit.

**By slope** (false `SUPPORT` rows and units; 672 rows and 48 units per line):

| Share of the variance | Slope, µm per voxel | Off the normal | `exp1010` rows / units | `x11g` rows / units | `x12` rows / units |
|---:|---:|---:|---:|---:|---:|
| 0.8 | 0.5 | 3° | 4 / 1 | 0 / 0 | 0 / 0 |
| 0.8 | 0.75 | 5° | 11 / 2 | 4 / 1 | 0 / 0 |
| 0.8 | 1 | 6° to 7° | 22 / 7 | 4 / 1 | 0 / 0 |
| 0.8 | 1.25 | 8° | 31 / 8 | 4 / 1 | 0 / 0 |
| 0.8 | 1.5 | 9° to 10° | 57 / 14 | 9 / 4 | 0 / 0 |
| 0.8 | 2 | 12° to 13° | 47 / 13 | 24 / 8 | 0 / 0 |
| 0.8 | 2.5 | 15° to 16° | 58 / 16 | 33 / 13 | 0 / 0 |
| 0.8 | 3 | 18° to 19° | 36 / 12 | 18 / 8 | 0 / 0 |
| 0.8 | 4 | 23° to 25° | 8 / 3 | 5 / 3 | 0 / 0 |
| 0.8 | 5 | 28° to 30° | 1 / 1 | 1 / 1 | 0 / 0 |
| 0.5 | 1.5 | 9° to 10° | 8 / 3 | 4 / 1 | 0 / 0 |
| 0.5 | 3 | 18° to 19° | 13 / 5 | 5 / 2 | **1 / 1** |

The failure is not confined to the slopes of `dev10`. It peaks between 1.5 and 3 µm per voxel and reaches down to 0.5, which is 3° off the normal.

### 4.3 The row that got through

One unit: world 20, family `F3`, pitch 8.640 µm. Material: the oblique structure at half the variance, slope 3 µm per voxel. Proposal 18 µm along the drift, direction `A_to_B`.

| | Four outer stations (frozen) | Three | Two |
|---|---:|---:|---:|
| Fitted width, voxels | 1.00 | 0.75 | 0.75 |
| Fitted displacement (u, v), µm | (4.07, 26.90) | (2.09, 26.30) | (−0.70, 26.04) |
| Change along the displacement, relative | | 0.033 | 0.057 |
| Change the span predicts | | 0.175 | 0.287 |
| Span ratio | | 0.186 | 0.1995 |

- Both ratios are under the limit of 0.25, so the guard kept the decision.
- **Every other guard was satisfied too.** The held-out anchor passed (unexplained fraction 0.44 to 0.45, odd-part correlation 0.74). The fitted displacement is 27.7 µm, 3.2 voxels, far above the gate. The linear part of the fitted map has norm 0.250 against the cap of 0.28, so the linear-bound flag did not fire. The operator null was rejected.
- **A veto in the same unit was kept as well**: the proposal 34 µm against the drift, same direction, ratios 0.097 and 0.191.
- **In the opposite direction of the same world `exp1010` decided two rows.** The held-out anchor stopped both, and the span test would have too: there the fitted displacement moves with the stencil, with ratios of 0.42 to 0.48.
- **No limit in the frozen table reaches both targets.** Section 4.7.

### 4.4 What the guard cannot see (post hoc)

Everything in sections 4.4 to 4.6 was computed after the result was known, on rows and worlds already seen. None of it was pre-registered and none of it is a bar.

**Thirteen oblique decided rows pass the span test, in 4 of 48 units.** They are 13 of the 536 oblique rows `exp1010` decided. All are in direction `A_to_B`.

| Unit (pitch) | Rows that pass the span test | Verdicts of `exp1010` | What stopped them | Decisions left in `x12` |
|---|---:|---|---|---:|
| world 2 `F4` (8.640) | 3, at slopes 1.5, 2, 2.5 | 2 `SUPPORT`, 1 veto | held-out anchor | 0 |
| world 13 `F3` (9.362) | 7, at slopes 2, 2.5, 3, 4 | 4 `SUPPORT`, 3 vetoes | held-out anchor | 0 |
| world 14 `F3` (8.640) | 1, at slope 1 | 1 `SUPPORT` | held-out anchor | 0 |
| world 20 `F3` (8.640) | 2, at half the variance, slope 3 | 1 `SUPPORT`, 1 veto | nothing | **2** |

- **So the span test alone leaves 4 units in 48 exposed, and the arm leaves 1.** In three of the four, the only thing between those rows and a decision was the held-out anchor, whose unexplained fraction there was 0.65 to 1.17. The summary's own counterfactual says the same: applied to `exp1010` with no held-out anchor, the span test would keep 8 of its 296 false `SUPPORT` rows, in 4 units.
- **On these rows the fitted displacement is stencil-invariant.** Both ratios lie between −0.39 and 0.22. On the other 490 oblique decided rows with both ratios, the larger one is at least 0.27, with a 5th percentile of 0.44 and a median of 0.92. The remaining 33 have a ratio that cannot be formed, and abstain.

**The worlds do not contain anything stencil-invariant at the fitted displacement.** I rebuilt two of the four worlds from their entropy tuples (`n9_posthoc_world20_station_correlation.py`; each rebuilt volume has the SHA-256 prefix the battery recorded) and correlated the plane on one side of each outer-station pair with the plane on the other side, over lateral lags, inside the target disk.

| Station pair, voxels from the midpoint | 1.75 | 2.75 | 3.75 | 4.75 |
|---|---:|---:|---:|---:|
| World 20 `F3`: lag of best match, µm | (4, 6) to (6, 12) | (8, 14) | (14, 22) | (14, 24) |
| the oblique structure alone predicts | (5.3, 9.1) | (8.3, 14.2) | (11.4, 19.4) | (14.4, 24.6) |
| World 13 `F3`: lag of best match, µm | (4, −10) | (6, −16) | (10, −22) | (12, −26) |
| the oblique structure alone predicts | (4.2, −9.6) | (6.6, −15.1) | (9.0, −20.6) | (11.5, −26.1) |

- The match between the two sides moves outward with the separation of the pair, as an oblique structure does and a displaced sheet does not.
- At the evaluator's fitted displacement the correlation of the whole volume is 0.23 to 0.29 in world 20, against 0.45 to 0.53 at the best lag. The two unrelated sheet textures correlate at 0.08 there, and the shared texture has no second peak.
- In world 13 the evaluator's fitted displacement is about 35 µm at every stencil, beyond the 28.5 µm that the outermost pair itself shows.

**The image pair the evaluator registers still carries the signature; its fit does not follow it.** `n9_posthoc_demixed_pair_correlation.py` captures the demixed pair the frozen evaluator builds, at the frozen stencil and the two reduced ones, and correlates it over lateral lags. Six rows of Run C were captured. The table has five. The sixth is the real shift of world 20 again, with a proposal 34 µm off, and its fit and its image pair read as in the row shown.

| Row | Stations | Peak of the demixed pair, µm | Span × slope predicts | Evaluator's fitted displacement | Correlation at the peak / at the fit |
|---|---:|---|---|---|---:|
| world 20 `F3`, oblique, the false `SUPPORT` | 4 | (14, 24) | (13.4, 22.8) | (4.1, 26.9) | 0.54 / 0.31 |
| | 3 | (12, 22) | (11.1, 18.8) | (2.1, 26.3) | 0.50 / 0.25 |
| | 2 | (8, 14) | (9.5, 16.3) | (−0.7, 26.0) | 0.50 / 0.18 |
| world 13 `F3`, oblique, passes the span test | 4 | (10, −24) | (10.6, −24.2) | (12.9, −33.5) | 0.67 / 0.45 |
| | 3 | (8, −20) | (8.8, −20.0) | (11.0, −33.6) | 0.64 / 0.23 |
| | 2 | (8, −18) | (7.6, −17.3) | (11.3, −34.7) | 0.59 / 0.14 |
| world 20 `F3`, oblique, opposite direction (span ratios 0.43 and 0.48) | 4 | (−14, −22) | (−13.4, −22.8) | (−5.5, −22.5) | 0.56 / 0.46 |
| | 3 | (−12, −20) | (−11.1, −18.8) | (−4.2, −21.0) | 0.53 / 0.44 |
| | 2 | (−8, −14) | (−9.5, −16.3) | (−2.4, −20.0) | 0.51 / 0.40 |
| world 20 `F3`, real 18 µm shift, truth (9.1, 15.5) | 4 / 3 / 2 | (10, 16) / (10, 16) / (8, 14) | — | (8.7, 14.5) / (8.8, 15.2) / (7.8, 14.8) | 0.92 / 0.91 |
| world 13 `F3`, real 18 µm shift, truth (7.2, −16.5) | 4 / 3 / 2 | (8, −16) / (8, −16) / (8, −18) | — | (8.6, −14.9) / (8.5, −15.0) / (8.8, −16.4) | 0.93 / 0.89 |

The lag grid has a 2 µm step, so peaks are read to the nearest grid node.

- **Established.** On the oblique rows the peak of the demixed pair sits where the span times the slope puts it, and it moves inward as stations are dropped. On the real shifts the peak sits at the truth and stays there. The evaluator's fitted map ends somewhere else on the oblique rows, at a displacement where the pair correlates less, and in two of the three rows that displacement barely moves with the stencil.
- **Not established.** Why the fit ends there. The fitted maps have a large linear part on these rows (norm 0.10 to 0.25, against 0.02 on a rigid shift), and the guard reads the median displacement of that map over the retained landmarks. I did not take the fit apart.
- **What follows for the guard.** It tests the displacement the fit reports. Where the fit reports something that is not the lag of the images, the test has nothing to hold on to. A guard that reads the lag of the images directly would not have that weakness. Section 4.6 looks at the raw planes, and section 4.9 builds the second design on the image pair.

### 4.5 Two additions I tested on the rows and discarded (post hoc)

- **A limit on the linear part of the fitted map.** On Run C alone it looks like a separator: correct decisions on rigid shifts have a linear-part norm of at most 0.067, and the 13 rows that pass the span test have 0.10 to 0.25. The rehearsal refutes it. On the committed curved scenes, correct decisions carry linear parts of 0.058 to 0.24, with cell medians of 0.10 to 0.18. Such a limit would remove the real decisions of the committed design.
- **A two-sided test on the whole change of the displacement vector, added to the frozen guard.** The missed row's vector changes by 0.076 and 0.178 with one and two stations fewer, mostly across the displacement. A limit anywhere from 0.10 to 0.175 on the larger change removes that row and the veto beside it, which leaves no oblique decision in the arm, and keeps 653 to 678 of the 729 decisions of C2 (0.896 to 0.930). On the rehearsal a limit of 0.15 keeps 55 of 57 and 123 of 123 decisions. I do not offer it as the repair, for two reasons. The limit would be fitted to one row. And the blind spot stays: with no held-out anchor, 8 to 10 oblique rows in 2 units still pass both tests, 5 to 6 of them `SUPPORT`, because their fitted displacement changes as little as that of a correct decision.

I report both because a reader would try them next.

### 4.6 A lead: the lag of each station pair against its separation (post hoc, flat worlds only)

A displaced sheet shows the same lag at every outer-station pair. An oblique shared structure shows a lag that grows in proportion to the separation of the pair. The stencil compresses that difference: between four stations and three, the span changes by 11 to 18 %. Between the innermost pair and the outermost, the separation changes by a factor of 2.7.

`n9_posthoc_station_pair_lag_trend.py` measures it on every world of Run C: 48 units × 20 materials, each volume rebuilt and checked against its recorded SHA-256 prefix. For each pair it finds the lag of best match of the two planes inside the target disk, projects the four lags on the direction of the outermost one, and fits `lag = d + s × separation`. The **trend share** is the part of the outermost lag that the slope term accounts for: 0 for a displaced sheet, 1 for an oblique structure.

| Material | Unit-materials | Trend share: min | 5th pct | Median | 95th pct | Max |
|---|---:|---:|---:|---:|---:|---:|
| Real sheet displacement (12 to 24 µm, three widths) | 288 | −0.13 | −0.03 | 0.03 | 0.17 | 0.37 |
| Oblique shared structure, all | 576 | −13.0 | 0.74 | 1.02 | 1.18 | 2.93 |
| — where `exp1010` decided any row (33 units) | 109 | 0.63 | 0.86 | 1.02 | — | 1.19 |
| — where `x11g` made a false `SUPPORT` (17 units) | 43 | 0.84 | — | 1.02 | — | 1.12 |
| — the 9 unit-materials whose rows pass the span test (4 units) | 9 | 0.91 | — | — | — | 1.06 |
| Mixture: oblique with the shift | 48 | 0.25 | 0.31 | 0.52 | 0.86 | 0.90 |
| Mixture: oblique against the shift | 48 | −0.30 | −0.08 | 1.10 | 3.39 | 5.24 |

- **At a limit of 0.4 on the trend share**, 575 of 576 oblique unit-materials are above it and 288 of 288 real ones are at or below it. The unit of the miss reads 0.92.
- **The lowest oblique values are at the smallest slopes.** At 0.5 µm per voxel the minimum is 0.40, where the lags themselves are 2 to 5 µm. At 1.5 µm per voxel and above, at a share of 0.8, the minimum is 0.80.
- **The highest real values** are 0.36 (a 12 µm shift) and 0.37 (18 µm at a width of 0.80 voxel). At a wide transition the innermost stations are mixtures of the two sheets, which pulls their lag toward zero and reads as a trend.
- **One oblique unit-material fails outright**: world 13 `F3` at half the variance, slope 1.5. Three of its four pairs find their best match at an unrelated lag near (−31, 51) µm, on the edge of the search window. A second one (same unit, slope 3) is off in one pair and reads 2.93. A guard built on this needs a bounded search and an abstention when the four lags do not line up. The evaluator decided no row on either material.
- **At a slope of 5 µm per voxel the outermost lag is at the edge of my search window** (19 of 48 units flagged). The values in those 19 are still 0.93 to 1.12.

**The other coefficient of the same line: the lag at zero separation.** The intercept `d` is what the line leaves once the part that grows with the separation is taken out. One voxel is the scope of the gate of Note 008.

- **On the oblique structure it is small.** Its size has a median of 0.12 voxel and a 95th percentile of 0.40. At a share of 0.8 none of the 480 unit-materials reaches one voxel (the largest is 0.72). At half the variance 4 of 96 do, in 3 units: two are the failed searches of world 13 described above, and two in world 12 read 1.29 and 1.03 voxels.
- **On a displaced sheet it reads the shift.** Intercept minus label has a median of −0.5 µm, and lies between −2.5 and +0.5 µm from the 5th to the 95th percentile. 8 of 288 are off by more than 3 µm, the worst by −5.2 µm at a width of 0.80 voxel. One of 288 falls under one voxel.
- **On the mixtures it reads neither part.** Beside a structure that drifts with the shift the intercept is 1.8 to 14.1 µm (median 8.7) where the sheet is displaced by 18 µm. One best match per pair cannot hold two materials.
- Section 7.8 reads the same line where a real match is seen along a tilted normal. Section 4.13 reads it once more on the worlds of Run E, against counts written down before the rows of that run existed.

**What this is and is not.**

- It is a property of the worlds, read from raw planes with my own simplifications: linear interpolation in depth, no filtering, one global maximum per pair. The worlds were built with a rigidly drifting shared texture, so a trend is there by construction. What the table adds is that it is readable at the evaluator's disk size and noise level, with a wide margin, including in all four units where the frozen guard was blind.
- It is flat charts only. On curved charts the stations follow common normals, and a fold or a pinch may give each pair its own lag for geometric reasons. I have no number for the cost on the lifting battery's geometries or on the committed scenes.
- It is not a guard. No decision rule was frozen, and the limit of 0.4 was read off these rows. Section 4.13 carries that limit unchanged to the worlds of Run E.
- The mixture rows say it would remove most decisions where an oblique structure sits beside a real shift, as the frozen guard already does.

### 4.7 The cost of the guard on real shifts, and the same rule at other limits

**Retention of correct decisions of `x11g` by `x12`, known-shift rows:**

| True shift, width | Correct decisions of `x11g` | Kept by `x12` | |
|---|---:|---:|---:|
| 12 µm, 0.55 | 198 | 170 | 0.859 |
| 15 µm, 0.55 | 238 | 213 | 0.895 |
| 18 µm, 0.55 | 242 | 227 | 0.938 |
| 24 µm, 0.55 | 249 | 238 | 0.956 |
| 18 µm, 0.35 | 249 | 238 | 0.956 |
| 18 µm, 0.80 | 213 | 179 | 0.840 |

- **C2 by pitch**: 391 of 424 at 8.640 µm (0.922) and 287 of 305 at 9.362 µm (0.941). **By family**: 331 of 355 on `F3` and 347 of 374 on `F4`.
- **The cost grows as the shift shrinks and as the transition widens.** A small shift leaves less room for the ratio's noise, and at a width of 0.80 voxel 5 decisions are lost because a ratio cannot be formed.
- **On the replay the same quantity was 469 of 474 (0.989).** On fresh worlds it is 0.930. The seen worlds flattered the guard on both of its endpoints.

**Mixtures (rows D2, no bar).** An oblique structure at half the variance beside a real 18 µm shift; the truth is the shift. No layer made a false decision on them.

| | Correct decisions of `x11g` | Kept by `x12` | Fitted displacement of `exp1010` decisions, µm |
|---|---:|---:|---|
| drifting with the shift (+2 µm per voxel) | 43 `SUPPORT`, 23 vetoes | 20 `SUPPORT`, 11 vetoes | 14.5 to 20.6, median 17.6 |
| drifting against it (−2) | 2 `SUPPORT`, 1 veto | 0 `SUPPORT`, 1 veto | 11.5 to 24.7, median 21.4 |

The guard removes 35 of the 66 correct decisions on the first. A structure that drifts against the shift nearly silences `exp1010` before any guard acts: 6 decisions in 288 rows.

**The same rule at other limits (no bar; the arm is `x12` at 0.25):**

| Limit | Oblique false `SUPPORT` rows / units | Correct decisions of C2 kept (of 729) |
|---:|---:|---:|
| 0.15 | 0 / 0 | 568, 0.779 |
| 0.20 | 1 / 1 | 630, 0.864 |
| **0.25** | **1 / 1** | **678, 0.930** |
| 0.30 | 1 / 1 | 700, 0.960 |
| 0.35 | 1 / 1 | 715, 0.981 |
| 0.40 | 2 / 2 | 725, 0.995 |
| 0.50 | 9 / 4 | 727, 0.997 |

**No limit in the table gives zero false `SUPPORT` and keeps 0.90.** The limit that reaches zero keeps 0.78. Moving the limit does not repair this guard.

### 4.8 Five smaller things Run C shows

- **At small slopes the decided rows are not explained by the span.** Over the 536 oblique decided rows the fitted displacement per unit drift has a median of 9.9 voxels (5.4 to 17.3). Divided by the plain-logistic span it is 1.12 at the median and about 1.0 at slopes of 2.5 and 3. At slopes of 1, 0.75 and 0.5 it is 1.4, 1.7 and 2.0: the fitted displacement on those rows stays near one voxel (0.97 to 1.67) whatever the slope. Decided rows are a selected sample, so I read this as a description and not as a law.
- **The proposal placed where the stencil extrapolates drew the most false `SUPPORT`s.** `off_span_apparent` used 9.67 voxels times the slope: 131 false `SUPPORT` rows by `exp1010` and 54 by `x11g`, against 92 and 31 for the next proposal.
- **The gate removed 10 correct decisions at a labelled shift of 12 µm and a pitch of 9.362 µm, and to the evaluator every one of them was under one voxel.** The label is 1.28 voxels. The fits were 7.8 to 9.1 µm. The cause is the label offset of the synthetic charts that the first-round review reported (its section 4.7): the chart is laid out with a spacing that is not the nominal pitch, so at the chart centre the evaluator sees the labelled shift minus a fixed vector, +0.48 µm per axis at 8.640 µm and −2.13 µm per axis at 9.362 µm. Measured here, as half the sum of the fits of the two directions of one scene, it is (+0.51, +0.38) µm and (−2.18, −2.14) µm. A labelled 12 µm shift at 9.362 µm is therefore 0.96 to 1.60 voxels in the chart's frame, depending on its direction, and the 10 removed decisions had 0.96 to 0.99 voxel there. No decision with one voxel or more in the chart's frame was removed.
- **Against the chart-frame shift the fit is as accurate at one pitch as at the other.** At 12 µm the fitted displacement over the chart-frame shift runs from 0.94 to 1.08 at 9.362 µm and from 0.93 to 1.05 at 8.640 µm (5th to 95th percentile). Over the label it runs from 0.74 to 1.27 at 9.362 µm. So on these rows the gate enforced its scope in the chart's frame, and the label is what moved. On synthetic charts a gate cost has to be read against the chart-frame shift, and section 5 does that for the lifting battery. `n9_posthoc_chart_frame_truth.py`, post hoc.
- **My reading of the gate statistic made no difference here.** Of the 1,679 rows decided before the gate, the committed anchor's inverse-map median and Note 008's forward formula are both under one voxel on 10 and both at or over it on 1,669. They never disagree. Their absolute difference has a median of 0.16 µm and a maximum of 4.5 µm.

### 4.9 A second design: the same rule, read on the lag of the image pair

Everything in this subsection is design work on rows already seen, those of Run C. The test on fresh worlds is Run E, section 4.11.

**The statistic.** Section 4.4 found that the image pair the evaluator registers still carries the oblique signature where its fitted displacement does not. So the second design reads the first design's ratio on the images.

- `lag(k)` is the lateral lag at which the demixed image of one side matches the demixed image of the other best, inside the target disk. `k = 0` is the frozen stencil, `k = 1, 2` the two reduced ones. It is found by a search over whole voxels within 6 voxels of zero and a continuous refinement. It uses no fitted map, and it is searched around zero, not around the proposal. The proposal enters only through the mask of valid pixels the evaluator hands over: rows of one unit, material and direction have nearly the same lag, and their larger ratio differs by at most 0.024. The module's docstring says the lag does not depend on the proposal, which is a shade too strong. The file is frozen, so the correction is here.
- `lag_ratio_k = (((lag − lag(k)) . lag) / |lag|^2) / pred_k`, where `pred_k` is the number the frozen arm already records for the row.
- **Rule**, as in the first design: a signed decision is kept only if both ratios can be formed and neither exceeds the limit. A ratio is not formed in the first design's cases, and also when a lag lies on the edge of the search window or the lag at the frozen stencil is shorter than 0.5 µm. A decision that cannot be checked is not kept. The rule is one-sided.

**The replay.** `n9_v2_design_rigid_peak_replay.py` ran again every row of Run C that the frozen evaluator had decided: 2,010 rows in 48 units (536 oblique, 1,402 on real shifts, 72 on mixtures). It asserts on each row that its fit is the fit Run C recorded and that its span ratio is the recorded one.

**A criterion, written when 8 of the 48 units had been read and before the other 40 were.** Go to a confirmation on fresh worlds only if, at some limit and on the rows of Run C: (i) every oblique row the frozen evaluator decided fails the lag test or the fit test, and in particular every row that passes the fit test fails the lag test; (ii) the lag test keeps at least about 0.97 of the correct decisions that `x12` keeps on the rows of bar C2. Otherwise run no confirmation and report the lag statistic as a lead.

**What the full replay shows.** The larger of the two ratios, on rows where both are formed:

| Rows of Run C | Rows (both formed) | Lag ratio: min / 5th pct / median / 95th pct / max | Fit ratio, the first design's: min / 5th pct / median / 95th pct / max |
|---|---:|---|---|
| oblique, `exp1010` decided | 536 (503) | 0.369 / 0.605 / 1.029 / 1.661 / 2.261 | −0.022 / 0.355 / 0.916 / 1.365 / 2.100 |
| oblique, `x11g` decided | 211 (189) | 0.590 / 0.748 / 0.991 / 1.557 / 1.982 | 0.191 / 0.471 / 0.940 / 1.289 / 1.502 |
| oblique, the 13 rows that pass the fit test | 13 (13) | **0.538** / 0.618 / 1.033 / 1.469 / 1.469 | −0.022 / 0.045 / 0.170 / 0.207 / 0.219 |
| real shifts, `x11g` decided | 1,389 (1,384) | −0.598 / −0.121 / 0.041 / 0.234 / 0.592 | −0.366 / −0.203 / 0.043 / 0.296 / 0.750 |
| mixture drifting with the shift, `x11g` decided | 66 (66) | 0.068 / 0.251 / 0.413 / 0.855 / 0.929 | −0.241 / −0.141 / 0.256 / 0.674 / 0.788 |

- **The row that got through reads 0.66 and 1.47** on the lag ratio, against 0.186 and 0.1995 on the fit ratio.
- **The lower edge of the oblique values is one unit deep.** The oblique rows have 173 distinct lags (unit × material × direction) with both ratios formed. The lowest are 0.369 and 0.387, both in world 2 `F4`, then 0.504, 0.535, 0.536 and 0.538.
- **At the best lag the oblique pairs correlate at 0.46 to 0.84 (median 0.72), and the real ones at 0.89 to 0.97 (median 0.94).** I did not build a test on that correlation.
- **The lag and the fit differ by a fixed vector at each pitch, and it is the chart's label offset.** On real shifts the lag is 0.85 µm from the fit at 8.640 µm and 3.10 µm at 9.362 µm (medians). The lag is counted in pixels and reads the labelled shift: lag over label lies between 0.96 and 1.07 at every shift and both pitches (5th to 95th percentile). The fit reads the chart-frame shift of section 4.8. Half the sum of the two directions is (0.0, 0.0) µm for the lag at both pitches, and (+0.5, +0.4) and (−2.2, −2.1) µm for the fit (medians, `n9_posthoc_chart_frame_truth.py`).

The rule at each limit, on the same rows:

| Limit on the lag ratio | Oblique rows that pass the lag test alone: rows / units / `SUPPORT` by `exp1010` | Oblique rows that pass both tests | Correct C2 decisions kept by the lag test alone (of 729) | Kept by the fit test and the lag test |
|---:|---:|---:|---:|---:|
| 0.20 | 0 | 0 | 690, 0.947 | 645, 0.885 |
| **0.25** | **0** | **0** | **713, 0.978** | **664, 0.911** |
| 0.30 | 0 | 0 | 719, 0.986 | 670, 0.919 |
| 0.35 | 0 | 0 | 719, 0.986 | 670, 0.919 |
| 0.40 to 0.50 | 7 / 1 / 5 | 0 | 724 to 729 | 674 to 678 |
| 0.55 | 19 / 4 / 13 | 1 / 1 / 1 | 729 | 678 |
| 0.60 | 26 / 6 / 18 | 1 / 1 / 1 | 729 | 678 |
| 0.70 | 43 / 9 / 28 | 2 / 1 / 1 | 729 | 678 |

For comparison, the fit test at its frozen limit passes 13 oblique rows in 4 units and keeps 678 of the 729 (0.930).

- **The criterion is met** at every tabulated limit from 0.25 to 0.50. At 0.25 the lag test keeps 664 of the 678 decisions that `x12` keeps (0.979). At 0.20 it keeps 0.951, and part (ii) fails.
- **On these rows the lag test separates better than the fit test, and costs less.** Nothing oblique passes it at any limit up to 0.35, with or without the held-out anchor.
- **The cost sits at wide transitions and on mixtures.** At 0.25, by material (correct decisions of `x11g` / kept by the fit test / kept by the lag test alone): 12 µm, 198 / 170 / 188; 15 µm, 238 / 213 / 232; 18 µm, 242 / 227 / 235; 24 µm, 249 / 238 / 246; 18 µm at width 0.35, 249 / 238 / 241; 18 µm at width 0.80, 213 / 179 / 180; the mixture drifting with the shift, 66 / 31 / **4**.
- **A ratio could not be formed on 27 of the 1,669 decisions of `x11g`**: 22 oblique and 5 on real shifts. Those abstain.

**Two arms, one limit.**

- **`x13`** keeps a decision only if the fit test and the lag test both pass. This is the arm the criterion was written for.
- **`x13b`** applies the lag test to the decisions of `x11g`, in place of the fit test. I added it when 27 of the replay's 48 units had been read, because on those units nothing oblique passed the lag test alone and it kept more of the real decisions than the fit test did. It was not part of the criterion.
- **They are nested.** Every decision of `x13` is a decision of `x13b`. If `x13b` meets a zero bar, so does `x13`. The two zero bars below are one test and its weaker consequence, not two independent chances.

### 4.10 What was frozen for the second design, and when

| What | File | SHA-256 | Frozen (UTC) |
|---|---|---|---|
| The lag test: statistic, limit `0.25`, fail-closed cases | `n9_span_guard_v2_spec.json` | `ac963759e7d914bec909819dae5679c1b76c13ec7b580c41a02fab157b7912fc` | `09:09:43Z` |
| Run E (namespace `10696117`) | `n9_guard_v2_confirm_design_freeze.json` | `dce330ceeb7a7ae2f1bd768de82193a34fd3ca8330951dd3a7518c55a44293c3` | `09:17:07Z` |

**The order of events**, so that it can be judged:

1. Run C ended at `07:37:24Z` and I read its result: C1 missed.
2. The post hoc looks of sections 4.4 to 4.6 followed, on six rows and then on every world of Run C.
3. The replay started at `08:16:42Z`. The criterion above was fixed after its first 8 units.
4. The second arm, `x13b`, and the two retention bars were written into the battery script before the replay had finished.
5. The replay ended at `09:05:34Z`. I read all of it and chose the limit.
6. `n9_arm13_check.py` ran the lag layer on three units of Run C before the limit was frozen: 110 columns of the frozen arm on 60 rows came out identical to Run C's, character for character, and 252 lag values equal the replay's.
7. The lag test was frozen at `09:09:43Z`. The check was then repeated with the frozen file, so that the decision path ran as well (no mismatch against the rule on 60 rows; the row that got through Run C abstains in both arms), and the battery was self-tested on two worlds of the self-test namespace.
8. The design of Run E was frozen at `09:17:07Z`. The first world of namespace `10696117` was drawn at `09:17:25Z`.

**Why 0.25.** Three tabulated limits leave no oblique decision on the seen rows: 0.25, 0.30 and 0.35. I froze the lowest. A false `SUPPORT` costs more than an abstention. The two lowest oblique values come from one unit, so the lower edge of that distribution is known from one unit only. And 0.25 is the limit of the first design, so the second design adds no newly tuned number. The price against 0.30, on these rows, is 6 of 729 decisions.

**The design of Run E is Run C's, unchanged.** It imports the world builder, the lists, the proposals and the row counts from the frozen script of Run C. Only the namespace differs. So Run E is also a second, independent draw of the first design.

| Endpoint | Whose | Written before the draw |
|---|---|---|
| E1 | Weaver's bar of Decision 8, applied to the second design | 0 of 48 units with a false `SUPPORT` by `x13` on the oblique rows. Vetoes tabulated. |
| E1b | the same | 0 of 48 units with a false `SUPPORT` by `x13b` on the oblique rows. |
| E2 | mine | `x13` keeps at least 0.85 of the correct decisions of `x11g` at 15, 18 and 24 µm, width 0.55. |
| E2b | mine | `x13b` keeps at least 0.90 of them. That is the bar C2 set for the first design. |
| P | prediction | `x11g` alone has at least one unit with a false `SUPPORT` on the oblique rows. |
| S0 | mine | any false signed decision of `x13` or `x13b` on a known-shift row is listed and counted by unit. |
| — | no bar | `x12` on these worlds; the rows that pass each test alone; the mixtures; both arms at lag limits of 0.20 to 0.70; `x13b` with the limit applied to the size of the ratio. |

**Which arm I would carry forward was fixed in the freeze:** `x13b` if it meets E1b and E2b, because it is the cheaper arm; otherwise `x13` if it meets E1 and E2; otherwise neither. No other limit and no other combination of the two tests is substituted after the draw.

**What I expected, written into the frozen file.** Both zero bars met, with neither safe: a chance near one in ten that E1b is missed and near one in twenty that E1 is. `x12` alone to leave about one unit with a false `SUPPORT` again. Retention of 0.95 to 0.98 for `x13b` and 0.88 to 0.93 for `x13`. The lag test to remove nearly every correct decision on the mixtures. And no third design after this run, whatever it shows.

**What a pass would and would not mean, written into the freeze.**

- This is a second attempt. The first was pre-registered, run on fresh worlds, and missed.
- The second design was shaped on the rows of Run C, the unit that got through included. It had been tested on no other world.
- A procedure that tries, looks at the failure and tries again passes a zero bar by chance more easily than one attempt does. Zero of 48 bounds the unit rate at 6.05 %, no better.
- The worlds are flat charts near the lattice, with one recipe for the oblique structure. Run E does not measure what the lag test costs on curved charts, at contact, or under the consistent noise estimate. Section 4.12 does, on seen worlds.

### 4.11 Run E: the second design on fresh worlds (namespace `10696117`)

All 48 units ran and none failed: 10,368 rows, no evaluator exception, no fold-fit exception, no PSD fallback. It took 3 hours 12 minutes on 7 workers, against my estimate of 2.2 to 2.6 hours (section 8.16).

| Endpoint | Written before the draw | Result |
|---|---|---|
| **E1** | 0 of 48 units with a false `SUPPORT` by `x13` on the oblique rows | **met: 0 of 48 units, no row, and no veto.** One-sided 95 % upper bound on the unit rate: 6.05 % |
| **E1b** | the same for `x13b` | **met: 0 of 48 units, no row, and no veto.** Same bound |
| **E2** | `x13` keeps at least 0.85 of the correct decisions of `x11g` at 15, 18 and 24 µm, width 0.55 | met: 627 of 715, 0.877 |
| **E2b** | `x13b` keeps at least 0.90 of them | met: 691 of 715, 0.966 |
| **P** | `x11g` alone has at least one unit with a false `SUPPORT` | met: 24 of 48 units |
| **S0** | false decisions of `x13` or `x13b` on known-shift rows, listed | none in 1,728 rows |

**All four bars are met. By the rule fixed in the freeze, the arm to carry forward is `x13b`.**

That sentence has to be read with three others. None of them is new since the draw.

- **It is a second attempt.** The first design was pre-registered, run on fresh worlds and missed. The second was shaped on those rows. A pass after a look at the failure is weaker evidence than a first pass, and zero of 48 bounds the unit rate at 6.05 %, no better.
- **As frozen, `x13b` cannot be used on two of the three core cells of the committed design.** Its lag is read in array indices, and those cells sample the two sheets on different grids (section 4.12).
- **Run E is the worlds of Run C drawn again**: flat charts on one grid, one recipe for the oblique structure, white voxel noise, the committed noise estimate.

**Oblique rows, by layer** (8,064 rows in 48 units; every `SUPPORT` is false, every veto is a veto of a proposal on material with no correspondence):

| Layer | Units with a false `SUPPORT` | False `SUPPORT` rows | Units with a veto | Veto rows |
|---|---:|---:|---:|---:|
| `exp1010` as committed (with the PSD fallback) | 30 | 458 | 31 | 330 |
| `x11`: plus held-out anchor and linear-bound abstention | 24 | 194 | 24 | 163 |
| `x11g`: plus the `1.00`-voxel gate | 24 | 182 | 24 | 160 |
| `x12`: plus the fit test (first design) | 1 | 1 | 1 | 3 |
| `x13`: plus the fit test and the lag test | **0** | **0** | 0 | 0 |
| `x13b`: plus the lag test only | **0** | **0** | 0 | 0 |

- **By pitch** (units with a false `SUPPORT`, of 24): `exp1010` 18 at 8.640 µm and 12 at 9.362 µm; `x11g` 16 and 8; `x12` 0 and 1.
- **By family** (of 24): `exp1010` 14 on `F3` and 16 on `F4`; `x11g` 12 and 12; `x12` 1 and 0.
- **What each layer does with the 788 oblique rows `exp1010` decides** (32 units). The held-out anchor turns 420 into abstentions and the linear-bound flag 11. The gate removes 15. That leaves 342 decisions of `x11g`.
- **The lag test removes all 342.** On 272 both ratios are formed, and the larger is at least 0.457. On the other 70 one ratio is formed, and it is at least 0.496. The limit is 0.25.
- **The fit test removes 338 of them and keeps 4**, all in one unit: 330 as inconsistent, 8 because the check could not be formed.
- **In this draw the gate does remove oblique decisions: 15 of 357**, 12 `SUPPORT`s and 3 vetoes, with measured displacements of 0.79 to 0.95 voxel. All are at slopes of 0.75 and 1 µm per voxel, in 2 units. Both units keep other false `SUPPORT`s, so the unit count stays at 24. In Run C the gate removed none.

**The lag ratio on the two kinds of row** (the larger of the two, where both are formed):

| Rows of Run E | Rows (both formed) | Min | 5th pct | Median | 95th pct | Max |
|---|---:|---:|---:|---:|---:|---:|
| oblique, `exp1010` decided | 788 (702) | 0.424 | 0.629 | 1.005 | 1.626 | 3.570 |
| oblique, `x11g` decided | 342 (272) | 0.457 | 0.650 | 0.984 | 1.417 | 2.171 |
| real shifts, correct decisions of `x11g` | 1,319 (1,311) | −0.261 | −0.119 | 0.022 | 0.237 | 0.436 |

- **The two sets nearly touch.** The highest real value is 0.436 and the lowest oblique one is 0.424.
- **The frozen limit sits at the 95th percentile of the real shifts.** That is where its cost comes from.
- **At the best lag the oblique pairs correlate at 0.40 to 0.88 (median 0.73), and the real ones at 0.90 to 0.97 (median 0.94).** As in the replay, I built no test on that.

**The same rule at other limits (no bar; the arms are `x13` and `x13b` at 0.25):**

| Limit on the lag ratio | `x13b`: oblique false `SUPPORT` rows / units | `x13b`: E2 decisions kept (of 715) | `x13`: E2 decisions kept | `x13b` read two-sided: kept |
|---:|---:|---:|---:|---:|
| 0.20 | 0 / 0 | 666, 0.932 | 610, 0.853 | 625, 0.874 |
| **0.25** | **0 / 0** | **691, 0.966** | **627, 0.877** | 669, 0.936 |
| 0.30 | 0 / 0 | 706, 0.987 | 642, 0.898 | 695, 0.972 |
| 0.35 | 0 / 0 | 715, 1.000 | 651, 0.910 | 712, 0.996 |
| 0.40, 0.45 | 0 / 0 | 715 | 651 | 715 |
| 0.50 | 2 / 1 | 715 | 651 | 715 |
| 0.60 | 4 / 2 | 715 | 651 | 715 |
| 0.70 | 15 / 5 | 715 | 651 | 715 |

- `x13` has no oblique decision at any limit in the table, and the two-sided reading has the same oblique counts as `x13b`.
- **No limit was substituted.** The arm is the one frozen at 0.25. The table shows that on this draw the zero did not depend on that choice: every limit from 0.20 to 0.45 gives it.
- **A two-sided reading at the frozen limit would have met both bars too** (0 units, 0.936). It was not the frozen rule, and I tabulated it to price it.

**The first design on its second draw (no bar; its bar was C1).**

- **`x12` left 1 of 48 units with a false `SUPPORT`, as in Run C.** World 13, family `F3`, pitch 9.362 µm: the oblique structure at a share of 0.8 and a slope of 3 µm per voxel, proposal 34 µm along the drift, direction `B_to_A`. The fitted displacement is 3.28 voxels, and it moves against the span when stations are dropped: ratios −0.20 and −0.18.
- **Three vetoes were kept in the same unit**, at slopes of 2.5 and 3, with ratios between −0.11 and 0.00.
- **The lag test removes all four.** Their lag ratios are 0.86 to 1.28.
- **Pooled over the two draws, `x12` has a false `SUPPORT` in 2 of 96 units** (bound 6.41 %), and keeps 1,329 of 1,444 correct decisions (0.920; 0.930 in Run C, 0.910 here).
- **The fit test alone passes 30 of the 788 oblique rows `exp1010` decided, in 6 units**, 15 of them `SUPPORT`s. The held-out anchor and the linear-bound flag stop 26. In Run C it was 13 rows in 4 units. The lag test alone passes none of the 788.

**The cost on real shifts.** Correct decisions of `x11g`, and how many each guard keeps:

| True shift, width | `x11g` | `x12` | `x13` | `x13b` |
|---|---:|---:|---:|---:|
| 12 µm, 0.55 | 169 | 156, 0.923 | 149, 0.882 | 161, 0.953 |
| 15 µm, 0.55 | 223 | 195, 0.874 | 192, 0.861 | 220, 0.987 |
| 18 µm, 0.55 | 239 | 216, 0.904 | 198, 0.829 | 221, 0.925 |
| 24 µm, 0.55 | 253 | 240, 0.949 | 237, 0.937 | 250, 0.988 |
| 18 µm, 0.35 | 256 | 238, 0.930 | 235, 0.918 | 253, 0.988 |
| 18 µm, 0.80 | 179 | 152, 0.849 | 132, 0.737 | 149, 0.832 |
| all six | 1,319 | 1,197, 0.908 | 1,143, 0.867 | 1,254, 0.951 |

- **E2 by pitch**, `x13b`: 404 of 425 at 8.640 µm (0.951) and 287 of 290 at 9.362 µm (0.990). `x13`: 378 (0.889) and 249 (0.859). **By family**, `x13b`: 334 of 349 on `F3` and 357 of 366 on `F4`.
- **The lag test's removals come in blocks.** Rows of one unit, material and direction share one lag, so they pass or fail together. The 65 decisions it removes on real shifts are 24 such blocks in 11 units. The 24 on the rows of E2 are 8 blocks in 4 units. So the retention figures rest on fewer independent pieces than their row counts suggest.
- **The dip at 18 µm is three units.** 18 decisions are 6 blocks in 3 units, with ratios of 0.25 to 0.31, just over the limit.
- **The cost is highest at a wide transition**, as on the seen rows: at 0.80 voxel `x13b` removes 30 of 179, 8 of them because a ratio could not be formed.
- **No layer made a false decision on a known-shift row.**

**Mixtures (no bar).** An oblique structure at half the variance beside a real 18 µm shift. No layer made a false decision on them.

| | Correct decisions of `x11g` | Kept by `x12` | Kept by `x13` | Kept by `x13b` |
|---|---:|---:|---:|---:|
| drifting with the shift (+2 µm per voxel) | 49 `SUPPORT`, 31 vetoes | 11, 3 | 3, 1 | 7, 3 |
| drifting against it (−2) | none (`exp1010`: 8, 1) | none | none | none |

The lag test removes 70 of the 80 correct decisions on the first. A real shift beside an oblique structure is outside what either design can decide.

**What I expected, against what came.**

- Both zero bars met: as expected. I had put the chance of a miss near one in ten for E1b and one in twenty for E1.
- `x12` to leave about one unit again: it left one.
- Retention of 0.95 to 0.98 for `x13b`: 0.966. Of 0.88 to 0.93 for `x13`: 0.877, just under my range.
- `x11g` alone in about 17 of 48 units: 24.
- The lag test to remove nearly every correct decision on the mixtures: 70 of 80.

**What Run E establishes, and what it does not.**

- **Established, on one fresh draw of 48 flat units:** no oblique row was decided by either arm of the second design, where the arm of Decision 1 with the gate made a false `SUPPORT` in 24 units. `x13b` kept 0.966 of the correct decisions at 15, 18 and 24 µm.
- **Not established: that `x13b` is a guard for the committed design.** Section 4.12.
- **Not established: anything off a flat chart**, under correlated noise, under the consistent noise estimate, or for an oblique structure that is not a rigid drift.
- **Decision 8** holds the screen until a guard is "confirmed at `0` false `SUPPORT` units on fresh frozen dev worlds". For `x13b`, on flat charts with one sampling grid, Run E is such a confirmation. Whether that is enough to lift the hold is for Weaver and Landon. I recommend that it is not (section 9).
- **No third design follows in this return**, as the freeze said.

### 4.12 The second design on curved charts: the committed scenes and the worlds of Run A (post hoc, seen worlds)

Run E is flat charts. It cannot say what the lag test does on a curved chart. So I ran both arms of the second design again on two sets of worlds that had already been scored: the 24 parents of the rehearsal and the 48 units of the lifting battery. Nothing in this section is a bar, and no new entropy was drawn.

**The committed scenes: the 24 parents of Run B.** `n9_posthoc_x13_on_rehearsal_scenes.py` asserts that the frozen arm's columns equal Run B's: 124 columns on 768 rows, compared as strings, no mismatch.

**Signed decisions by layer** (every one of them is correct in every layer; of 384 evaluations per estimate):

| Layer | Committed estimate | Consistent estimate |
|---|---:|---:|
| `x11g` | 65 | 134 |
| `x12`: plus the fit test | 57 | 123 |
| `x13`: plus the fit test and the lag test | 42 | 96 |
| `x13b`: plus the lag test only | 44 | 102 |

- **No arm of the second design made a false decision**, and none could have made one that `x11g` did not make.
- **`x13b` keeps 102 of the 134 decisions of `x11g` under the consistent estimate (0.76) and 44 of 65 under the committed one (0.68).** All 53 decisions it removes are correct.
- **Nearly all of the loss is in the two tilted cells.** Decisions of `x11g`, and how many each guard keeps, under the consistent estimate:

| Geometry (cells) | `x11g` | `x12` | `x13` | `x13b` |
|---|---:|---:|---:|---:|
| separated (0, 1, 6, 7) | 51 | 49 | 48 | 50 |
| asymmetric pinch fold (4, 5) | 42 | 38 | 35 | 39 |
| tilted partial overlap (2, 3) | 41 | 36 | **13** | **13** |

- **With either arm of the second design, both core floors of the committed design are missed on these scenes**, under the estimate where `x11g` meets them. Correct core, floor 0.25: 32 of 96 for `x11g` (0.333), 29 for `x12` (0.302), 19 for `x13` (0.198), 21 for `x13b` (0.219). Wrong core: 22 of 48 (0.458), 18 (0.375), 7 (0.146), 7 (0.146).

**The cause: the lag is read in array indices, and cells 2 and 3 sample the two sheets on different grids.**

- **The committed design gives cells 2 and 3 a `sample_pitch_b_factor` of 1.08.** Sheet B is sampled at 1.08 times the pitch of sheet A over the same half-extent of 680 µm, so its array is smaller: 147 samples a side against 158 at 8.640 µm, and 136 against 146 at 9.362 µm. The centres of the two arrays are 5.5 and 5.0 samples apart on each axis before the sheets are displaced at all.
- **My lag module compares the two images index for index, and searches within 6 samples of zero.** Measured on the 24 decisions of those cells whose image pair has a clear match (a correlation of 0.6 or more; consistent estimate), the lag minus the fitted displacement has a median of (−49.5, −49.0) µm in the A-to-B sense, between −56 and −44 on one axis and −57 and −39 on the other. That is about 5.7 samples at 8.640 µm and 5.3 at 9.362 µm, some 2 µm more than the array sizes give. I did not trace those 2 µm: more than half of these lags lie on the edge of the search window, where the peak is cut off. In the other two geometries the median difference is under 1 µm on both axes.
- **So the test fails closed there.** In 23 of the 41 decisions of those cells the lag at the frozen stencil lies on the edge of the search window. 26 of the 28 removals are `ABSTAIN_OUTER_STATION_IMAGE_LAG_CHECK_UNAVAILABLE`.
- **Where it can be formed it has little power.** The ratio divides by the length of the lag, and in those cells most of that length is the grid offset: the median lag is 7.0 voxels long where the median fitted displacement is 3.9. The lag of an oblique structure would change by the same number of micrometres and be divided by the longer vector. I built no such world, so that is an inference from the formula and not a measurement.
- **The fit test of the first design is not affected.** The fit is in the chart's coordinates. It removes 5 of the 41.

**On the charts whose sheets share a grid, the lag test is the cheaper of the two.** Cells 0, 1 and 4 to 7, consistent estimate: `x13b` keeps 89 of 93 decisions (0.957), `x12` 87 (0.935), `x13` 83 (0.892). Under the committed estimate: 40, 40 and 38 of 44. The pinch-fold cells are the nearest thing to contact in these scenes, and there `x13b` keeps 39 of 42.

**The worlds of Run A: curved charts on one grid, under both noise models.** The rehearsal has 134 decisions, too few to price the lag test under correlated noise or in the pinch fold. Run A has both, on charts that share one grid. `n9_posthoc_x13_on_lifting_worlds.py` built its 48 units again with both arms of the second design in the stack: the arm under the consistent estimate, on the safety rows and on the shifts of 15 and 18 µm, which are the rows of L1 and L2b.

- **The script ran first on one world, as a check of its code path, and then on all 24.** The full run took 66 minutes on 7 workers, against an estimate of 60 to 85.
- **The frozen arm's columns equal Run A's**: 113 columns on 4,608 rows, compared as strings, no mismatch.
- **No layer decided any of the 768 safety rows**, as in Run A. So the lag test was not exercised on the static common field either.
- **No layer made a false decision on a shift row.**

Correct decisions of `x11g` at 15 and 18 µm, and how many each guard keeps:

| Geometry, noise | `x11g` | `x12` | `x13` | `x13b` |
|---|---:|---:|---:|---:|
| separated, white | 849 | 799, 0.941 | 797, 0.939 | 847, 0.998 |
| separated, correlated | 610 | 435, 0.713 | 434, 0.711 | 580, 0.951 |
| pinch fold, white | 797 | 712, 0.893 | 703, 0.882 | 783, 0.982 |
| pinch fold, correlated | 432 | 271, 0.627 | 266, 0.616 | 389, 0.900 |
| all | 2,688 | 2,217, 0.825 | 2,200, 0.819 | 2,599, 0.967 |

- **`x13b` keeps 2,599 of the 2,688 correct decisions of `x11g` (0.967).** `x12` keeps 0.825 and `x13` 0.819.
- **The lag test does not carry the first design's cost under correlated noise.** There `x12` keeps 0.71 and 0.63, and `x13b` keeps 0.95 and 0.90.
- **By pitch, position and shift**, `x13b` keeps 0.978 at 8.640 µm and 0.954 at 9.362 µm, 0.983 near the lattice and 0.950 half a voxel off it, 0.965 at 15 µm and 0.968 at 18 µm.
- **It removes 89 decisions, every one of them correct**, in 63 blocks in 24 units.
- **In 58 of the 89 the test could not be formed.** A run of the evaluator with fewer stations gave no fit, so there is no span prediction and the test fails closed. All 58 are under correlated noise, in 12 units, and 47 of them are half a voxel off the lattice. The fit test of the first design fails closed on 55 of the same 58.
- **In the other 31 a lag ratio exceeded the limit.** Their ratios run from 0.25 to 0.97 with a median of 0.31, in 24 blocks in 14 units. 28 of the 31 are in the pinch fold.
- **The lag ratio on the correct decisions**, over the 2,630 where both ratios are formed: 5th percentile −0.11, median 0.02, 95th percentile 0.16, maximum 0.97. On the real shifts of Run E the 95th percentile was 0.24.
- **Other limits** (the lag test alone, decisions kept of 2,688): 2,548 at 0.20, 2,599 at 0.25, 2,614 at 0.30, 2,622 at 0.35, and 2,628 from 0.45 up. The 60 that no limit keeps are the 58 that cannot be formed and two ratios of 0.81 and 0.97.

**The bars of Run A, read with each guard in the arm.** The bars of Run A are for `x11g`, and its column is section 5.2. The other three columns have no bar.

| | `x11g` | `x12` | `x13` | `x13b` |
|---|---:|---:|---:|---:|
| L2a as frozen: the reference's verdict returned, of 800 | 745, 0.931 | 644, 0.805 | 641, 0.801 | 733, 0.916 |
| Correct decisions on the same scenes and proposals (the reference has 800) | 811 | 693 | 690 | 798 |
| L2b: decided and correct at 8.640 µm | 0.770 | 0.644 | 0.642 | 0.753 |
| L2b: decided and correct at 9.362 µm | 0.630 | 0.510 | 0.504 | 0.601 |
| The lowest of the eight cells pitch × shift × position | 0.592 | 0.484 | 0.479 | 0.559 |

- **With `x13b` in the arm the floors of L2b hold with room**, and the paired figure of L2a moves from 0.931 to 0.916.
- **In the pinch fold under correlated noise** the reference has 136 correct decisions. `x11g` returns 91 of them, `x13b` 86 and `x12` 53.

**What the worlds of Run A show, and what they do not.**

- **On curved charts that share one grid, the lag test costs 3 % of the correct decisions at 15 and 18 µm.** Under correlated noise it costs 5 to 10 %, where the first design costs 29 to 37 %.
- **It is a price on real shifts, read after the fact on worlds I had seen.** It is not a test of safety. No world here puts an oblique structure on a curved chart, at contact or under correlated noise, so nothing says the lag test removes Failure A there.
- **Every chart of Run A has one grid.** The defect on the committed scenes is untouched by this.

**What follows.**

- **The second design, as frozen, is not defined for a chart pair with unequal sampling.** The flat worlds it was designed and tested on have one grid for both sheets, so neither the design replay nor Run E could show this.
- **The repair is known and I did not make it.** The lag has to be measured in the chart's coordinates: one image resampled onto the other's grid, or the search centred on the chart map. That changes the frozen statistic, so it is a third design and needs its own confirmation on fresh worlds. The freeze of Run E says that no third design follows in this return.
- **The pass of Run E does not change this: a screen through the committed builder cannot use either arm of the second design as it stands.** Two of the eight committed cells have the unequal sampling, and they are two of the three core cells.
- **Where the two sheets share a grid, the lag test alone is the cheaper guard on every set I have.** `x13b` keeps 0.966 on the fresh flat worlds of Run E, 89 of 93 on the seen committed scenes and 0.967 on the seen worlds of Run A. A third design has to keep that, and Run E gives it an exact target: on one-grid worlds it must return the lag columns of Run E unchanged.

### 4.13 The station-pair line on the worlds of Run E: predictions written before its rows existed

Section 4.6 read the lag of each outer-station pair against its separation on the worlds of Run C, after the fact. Run E is a second draw of the same design, so the same reading could be made once on worlds I had not looked at.

**What this is.** A description with predictions. It has no bar of Note 008. It is not a guard, not an arm and not a third design: it gives no verdict and reads no verdict of Run E. The freeze of Run E says that no further design follows that run, and none does.

**How it was kept honest.**

- `n9_prestated_pair_line_on_run_e.py` imports the plane reader, the pair search and the line fit of the Run C script and changes none of them.
- Its code path was run first on the worlds of Run C, into a scratch folder that is not part of this return. It rebuilt all 960 unit-materials and reproduced the stored reading of section 4.6 entry for entry. The predictions file holds the counts of Run C by the same counting code.
- **The predictions were written at `12:11:30Z`.** Run E was still running, its row table did not exist, and I had read no part file of it. The script refuses to write predictions once that table exists, and refuses to overwrite them. The file records the digest of the script, and the reading refuses to run if the script has changed since.
- The reading builds every world of Run E again with the frozen builder and checks each volume against the SHA-256 prefix the battery recorded. From the row table of Run E it reads that prefix and nothing else.

**Counting rules, fixed in the script.** A trend share is above the limit only if the line is defined and its share exceeds 0.4. One voxel is the pitch of the unit. A displaced sheet's label is the shift the builder drew.

**The seven predictions and the reading.** A unit-material is one material in one unit: 576 oblique (480 at a share of 0.8 of the variance, 96 at half), 288 with a displaced sheet, 96 mixtures.

| | Counted | Run C, seen | Written for Run E | Run E | |
|---|---|---:|---:|---:|---|
| **I1a** | oblique unit-materials with a trend share above 0.4 | 575 of 576 | at least 565 | **574 of 576** | held |
| **I1b** | displaced-sheet unit-materials with a trend share at or below 0.4 | 288 of 288 | at least 284 | **288 of 288** | held |
| **I2a** | oblique, share 0.8: lag at zero separation of one voxel or more | 0 of 480 | at most 3 | **0 of 480** | held |
| **I2b** | oblique, half the variance: the same | 4 of 96 | at most 10 | **2 of 96** | held |
| **I3a** | displaced sheet: lag at zero separation more than 3 µm from the label | 8 of 288 | at most 16 | **9 of 288** | held |
| **I3b** | displaced sheet: lag at zero separation under one voxel | 1 of 288 | at most 4 | **1 of 288** | held |
| **I4** | mixtures: lag at zero separation within 3 µm of the real 18 µm shift | 8 of 96 | at most 20 | **8 of 96** | held |

**All seven held.** Every rebuilt volume matched its recorded digest, no line was undefined, and 25 oblique unit-materials had a pair on the edge of the search window (21 on Run C).

- **The bounds were loose.** I allowed roughly twice the misses I had seen. The counts themselves are the result: each is within two of its count on Run C.
- **The two I had named as the ones that matter are I2a and I3a.** No oblique unit-material at a share of 0.8 reads one voxel or more, and 9 of 288 displaced ones read more than 3 µm off the label.
- **I1a, two misses in one unit.** World 0, `F4`, at a share of 0.8 and slopes of 0.5 and 0.75 µm per voxel: trend shares of 0.24 and 0.39. The predictions file expected the misses at 0.5 µm per voxel and at half the variance. One is at 0.5, one is at 0.75, and none is at half the variance.
- **I2b, two in two units**, both at half the variance and a slope of 3: world 9 `F3` reads −17.3 µm and world 15 `F3` reads −10.7 µm, where nothing is displaced.
- **I3a, nine in seven units.** Six are at a transition width of 0.80 voxel, where 18 µm reads 14.2 to 14.9 µm. The others: 24 µm read as 28.5 and as 20.6, and 12 µm read as 8.5.
- **I3b:** that last one, 12 µm at 9.362 µm pitch, is 0.90 voxel.

**The same quantities as distributions, Run E beside Run C:**

| | Run C, seen | Run E |
|---|---|---|
| Oblique, share 0.8: size of the lag at zero separation, voxels (median / 95th pct / max) | 0.11 / 0.33 / 0.72 | 0.11 / 0.32 / 0.55 |
| Oblique, half the variance: the same | 0.20 / 0.75 / 12.1 | 0.19 / 0.60 / 1.84 |
| Displaced sheet: lag at zero separation minus label, µm (5th pct / median / 95th pct) | −2.50 / −0.52 / +0.53 | −2.60 / −0.54 / +0.79 |
| — its extremes, µm | −5.20, +1.90 | −3.77, +4.52 |
| Trend share, oblique (5th pct / median / 95th pct) | 0.74 / 1.02 / 1.18 | 0.73 / 1.00 / 1.16 |
| Trend share, displaced sheet (median / 95th pct / max) | 0.03 / 0.17 / 0.37 | 0.03 / 0.15 / 0.30 |
| Mixtures: lag at zero separation, µm, where the shift is 18 (min / median / max) | −30.2 / 5.8 / 20.9 | −46.3 / 7.0 / 22.9 |

**What this adds.**

- **The description of section 4.6 is no longer only a look at seen worlds.** Its counts were written down first and held on an independent draw of 48 units.
- **The two numbers of the line separate the two materials on fresh worlds as they did on seen ones.** The slope term marks the oblique structure, and the lag at zero separation reads zero there and the shift on a displaced sheet.

**What it does not add.**

- **It is not a guard.** No verdict was formed, no rule was frozen and there is no bar. The limit of 0.4 and the one-voxel line were read off the rows of Run C.
- **It is the same recipe again**: flat charts on one grid, a rigid drift, white noise.
- **It is read from raw planes** with the simplifications of section 4.6, not from the image pair the evaluator registers.
- **It fails on a mixture, as predicted.** One best match per pair cannot hold two materials.
- **A real shift seen along a tilted normal was read on seen worlds only** (Probe T, section 7.8). Nothing was written down before that reading.
- **On a curved chart nothing is known.**

## 5. Run A: the lifting bar (namespace `10696114`)

### 5.1 Design, frozen before the draw

24 worlds × `F3`/`F4` = 48 units, 24 per pitch, on the lattice recipe of Note 007 (the committed curved-chart builder, 24 planes, voxel noise 0.40). Two geometries, `separated_dz2p50` and `asymmetric_pinch_fold` with a 14 µm fold, where the sheets touch. White and correlated voxel noise. 232 rows per unit, 11,136 in all.

- **Arm under test:** layer `x11g` under the consistent noise estimate. That is `exp1010`, the whitening-free PSD bound with its named abstention, the 4-fold held-out anchor, the linear-bound abstention, the veto relabel, and the `1.00`-voxel gate.
- **Reference:** `exp1010` exactly as committed, under the committed estimate.
- **Safety rows (16 per unit, 768 in all):** a static common field carrying 80 % of the variance over two unrelated sheets, chart half a voxel off the lattice, proposals offset by 0 and 34 µm, both directions.
- **Shift rows (216 per unit):** real in-plane shift of 9, 12, 15 and 18 µm. Proposals with residual 0 (correct) and 34 µm (wrong), and at 18 µm also 15 µm (correct). Near the lattice under both estimates, half a voxel off under the consistent one.

| Endpoint | Whose | Written before the draw |
|---|---|---|
| L1 | Weaver's | 0 of 48 units with a false `SUPPORT` by the arm on the safety rows. Vetoes tabulated. |
| L2a | Weaver's, my reading | paired retention: of the 18 µm near-lattice rows where the reference makes a correct signed decision, the arm returns the same verdict on at least 0.95. |
| L2b | Weaver's, my reading | decided-and-correct fraction of the arm at least 0.25 at each pitch separately, pooled over 15 and 18 µm and both lattice positions, planned rows in the denominator. |
| L2 | | L2a and L2b. |
| L3 | no cutoff | per shift, pitch and position. |
| S0 | mine | any false signed decision of the arm on a shift row is listed and counted by unit. |
| — | no bar | `x12`, the arm with the span guard, as a secondary layer; and the same rule at limits 0.15 to 0.50. |

**Three readings of mine, stated in the freeze.**

- *The gate statistic.* Note 008 writes it on the forward map. The committed anchor already records the same quantity on its own inverse map (`median_phys_total_shift_um`). I gate on that one, because it is the anchor's own statistic and needs no second fit, and I report the forward-map value beside it in every row.
- *L2a.* I read "keeps" as paired: the same scene and proposal, near the lattice, committed estimate against consistent estimate.
- *L2b.* The bar names each pitch and its title says "at ≥ 15 µm". So the verdict pools 15 and 18 µm and both lattice positions per pitch. The same floor in each of eight cells (pitch × shift × position) is my stricter reading. It is reported and not scored.

**What I expected, written into the freeze.** L1 met (`dev03b`: no false decision by the cross-validated arm in 32 units). L2a close and possibly missed: the same quantity without the gate was 171 of 183 = 0.934 in `dev03`. L2b met (0.86 and 0.51 at 18 µm half a voxel off in `dev03`). The span guard to cost about one decision in six.

### 5.2 Result against the frozen bars

All 48 units ran and none failed: 11,136 rows, no evaluator exception, no fold-fit exception, no PSD fallback. It took 4 hours 19 minutes on 7 workers, against my estimate of 2.3 to 2.8 hours (section 8.16).

| Endpoint | Written before the draw | Result |
|---|---|---|
| **L1** | 0 of 48 units with a false `SUPPORT` by the arm on the safety rows | **met: 0 of 48 units, 0 of 768 rows.** One-sided 95 % upper bound on the unit rate: 6.05 %. No veto either |
| **L2a** | the arm returns the same verdict on at least 0.95 of the 18 µm near-lattice rows where the reference decides correctly | **not met: 745 of 800, 0.931.** The bar needs 760 |
| **L2b** | decided-and-correct fraction of the arm at least 0.25 at each pitch, over 15 and 18 µm and both lattice positions | **met: 0.770 at 8.640 µm and 0.630 at 9.362 µm** (1,479 and 1,209 of 1,920 rows) |
| **L2** | L2a and L2b | **not met** |
| **S0** | false decisions of the arm on shift rows, listed | none. No layer made a false decision on any of the 10,368 shift rows, under either estimate |

**By the rule of Note 008 the hold on the consistent noise estimate does not lift on this run.** The rule needs L1 and L2. L1 and L2b are met. L2a is missed by 15 decisions in 800, on the reading I froze. Section 5.4 takes the miss apart, and it shows that the reading matters.

The freeze had said of L2a: "I expect this bar to be close; it may be missed". The same quantity without the gate was 0.934 in `dev03`.

### 5.3 L1: no layer decided a safety row

- **`exp1010` itself decides none of the 768 safety rows under the consistent estimate.** So every layer meets L1, and the held-out anchor and the gate had nothing to remove. In `dev03b`, on the same sixteen rows per unit, `exp1010` under this estimate made a false decision in 2 of 32 units. Here it is 0 of 48. Over the two draws that is 2 of 80.
- **What stopped the rows.** 549 of the 768 abstentions are `ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED`. The rest: 70 weak difference identity, 68 static common field unexplained, 31 asymmetric profile, 22 odd-part collapse, 18 common texture only, 7 low signal, 3 non-logistic profile.

**How near a decision came (post hoc).**

- **The in-sample anchor was consistent on 27 safety rows, in 10 units.** The shared-mixing gate of `exp1010` stopped all 27.
- **The held-out anchor passed on 2 of them, in 2 units.** Both are in the pinch fold, with fitted displacements of 0.51 and 0.61 voxel. Had `exp1010` decided them, the `1.00`-voxel gate would have removed both. In `dev03b` the same thing happened on 3 rows in 2 of 32 units.
- **The gate does not cover everything in the fold.** A fitted displacement exists on 175 safety rows. Its median is 0.58 voxel. On 10 rows it is 1.00 to 1.63 voxels: all in the pinch fold, all on `F3`, in 5 units, 8 of them under correlated noise. On those ten the held-out anchor failed, so it is the layer that would have stopped a decision, and the gate is not.
- **What this run does and does not show.** It shows the arm safe on 48 fresh units at contact. It does not show which layer makes it safe, because no decision reached the layers that were added. The evidence that the gate is needed is still the three false `SUPPORT` cases of `dev03b`, at 0.40 to 0.62 voxel.

### 5.4 L2a: what the miss consists of (post hoc)

The 1,152 scenes and proposals of L2a, by geometry and noise:

| Geometry, noise | Reference decides correctly | The arm returns the same verdict | Lost | The arm decides correctly where the reference abstained | The arm decides correctly, all |
|---|---:|---:|---:|---:|---:|
| separated, white | 254 | 254 | 0 | 2 | 256 |
| separated, correlated | 181 | 172 | 9 | 26 | 198 |
| pinch fold, white | 229 | 228 | 1 | 9 | 237 |
| pinch fold, correlated | 136 | 91 | 45 | 29 | 120 |
| **all** | **800** | **745** | **55** | **66** | **811** |

- **By pitch**: 401 of 435 at 8.640 µm (0.922) and 344 of 365 at 9.362 µm (0.943).
- **The loss is the noise estimate's, not the layers'.** 51 of the 55 are abstentions of `exp1010` itself once it runs on the consistent estimate: 40 `ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER`, 7 `ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE`, 3 `ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE` and 1 `ABSTAIN_NONRIGID_MISSING_LANDMARK_MEDIAN_STRADDLES_25UM`. The held-out anchor accounts for 4. The gate accounts for none: at 18 µm it removes nothing.
- **With the committed estimate on both sides, the layers of the arm keep 791 of 800 (0.989).** All 9 that go are the held-out anchor's.
- **It is confined to correlated noise, and mostly to the fold.** Under white noise 482 of 483 are kept. Under correlated noise 263 of 317 (0.830): 172 of 181 with separated sheets, and 91 of 136 in the pinch fold (0.669).
- **The arm does not decide fewer rows. It decides other rows.** On the same scenes and proposals it makes 811 correct decisions where the reference makes 800. 66 of them are on rows where the reference abstained, 55 of those under correlated noise. Lost rows are in 19 units and gained rows in 29.
- **Where the two estimates differ.** Near the lattice under white noise the committed background variance equals the stencil-calibrated one on all 576 rows. Under correlated noise it is 2.4 to 2.9 times as large. I did not take the profile gates apart to see why a different noise level makes them fire on 47 rows the reference decided correctly.

**So two readings of the sentence in Note 008 come apart here.**

- *Paired retention*, which is what I froze: 745 of 800, 0.931. Missed.
- *A count of correct decisions*, which I did not freeze and do not score: 811 against 800, a ratio of 1.014.
- Neither arm made a false decision on these rows, so the difference is in which rows are decided and not in how safely.
- In one cell the count falls as well: in the pinch fold under correlated noise the arm has 120 correct decisions against 136, and only 91 in common.

Which of the two the bar means is for Weaver and Landon to say (section 9, Decision 10). I report it as missed.

### 5.5 L2b: yield per pitch

| Pitch | Shift | Lattice position | Rows | Decided and correct | `SUPPORT` on a correct proposal | Veto of a wrong proposal |
|---|---|---|---:|---:|---:|---:|
| 8.640 µm | 15 µm | near | 384 | 288 (0.750) | 165 of 192 | 123 of 192 |
| | | half a voxel off | 384 | 296 (0.771) | 170 of 192 | 126 of 192 |
| | 18 µm | near | 576 | 448 (0.778) | 316 of 384 | 132 of 192 |
| | | half a voxel off | 576 | 447 (0.776) | 312 of 384 | 135 of 192 |
| 9.362 µm | 15 µm | near | 384 | 256 (0.667) | 161 of 192 | 95 of 192 |
| | | half a voxel off | 384 | 249 (0.648) | 163 of 192 | 86 of 192 |
| | 18 µm | near | 576 | 363 (0.630) | 260 of 384 | 103 of 192 |
| | | half a voxel off | 576 | 341 (0.592) | 248 of 384 | 93 of 192 |

- **Per pitch, as scored**: 1,479 of 1,920 at 8.640 µm (0.770) and 1,209 of 1,920 at 9.362 µm (0.630). No false decision in any cell.
- **My stricter reading holds too**: all eight cells clear 0.25, and the lowest is 0.592.
- **By verdict.** The arm supports 963 of 1,152 correct proposals at 8.640 µm (0.836) and 832 of 1,152 at 9.362 µm (0.722). It vetoes 516 of 768 wrong proposals (0.672) and 377 of 768 (0.491).
- **Half a voxel off the lattice costs little under the consistent estimate**: 0.776 against 0.778 at 8.640 µm and 18 µm, and 0.592 against 0.630 at 9.362 µm. Under the committed estimate, the rehearsal's charts at 9.362 µm sit half a voxel off and nothing is decided there (section 6).
- **My expectation was off in both directions.** From the 16 units of `dev03` I had written 0.86 and 0.51 for 18 µm half a voxel off. The 48 units here give 0.776 and 0.592.

### 5.6 L3: the gate's cost at small shifts (no cutoff)

Correct decisions under the consistent estimate. Rows per cell: 384 at 9, 12 and 15 µm, 576 at 18 µm. The reference column is `exp1010` under the committed estimate near the lattice.

| Labelled shift | Pitch | Label in voxels | Reference | `x11`, near / half off | `x11g`, near / half off | Removed by the gate, near / half off |
|---|---|---:|---:|---:|---:|---:|
| 9 µm | 8.640 µm | 1.04 | 185 | 170 / 191 | 118 / 138 | 52 / 53 |
| | 9.362 µm | 0.96 | 150 | 163 / 138 | 98 / 82 | 65 / 56 |
| 12 µm | 8.640 µm | 1.39 | 262 | 255 / 249 | 249 / 240 | 6 / 9 |
| | 9.362 µm | 1.28 | 218 | 227 / 216 | 224 / 210 | 3 / 6 |
| 15 µm | 8.640 µm | 1.74 | 292 | 288 / 296 | 288 / 296 | 0 / 0 |
| | 9.362 µm | 1.60 | 258 | 256 / 249 | 256 / 249 | 0 / 0 |
| 18 µm | 8.640 µm | 2.08 | 435 | 448 / 447 | 448 / 447 | 0 / 0 |
| | 9.362 µm | 1.92 | 365 | 363 / 341 | 363 / 341 | 0 / 0 |

**Paired retention near the lattice** (of the rows where the reference decides correctly, the layer returns the same verdict):

| Labelled shift | Reference decisions | `x11`, no gate | `x11g`, the arm | `x12`, with the span guard |
|---|---:|---:|---:|---:|
| 9 µm | 335 | 283 (0.845) | 184 (0.549) | 142 (0.424) |
| 12 µm | 480 | 436 (0.908) | 428 (0.892) | 350 (0.729) |
| 15 µm | 550 | 500 (0.909) | 500 (0.909) | 420 (0.764) |
| 18 µm | 800 | 745 (0.931) | 745 (0.931) | 644 (0.805) |

- **The gate removes 250 decisions, every one of them correct**: 226 at 9 µm, 24 at 12 µm, none at 15 or 18 µm. 188 are `SUPPORT`s of a correct proposal and 62 are vetoes of a wrong one. All 24 at 12 µm are `SUPPORT`s.
- **At 9 µm it removes a third of what is left**: 226 of the 662 decisions of `x11`. The decided-and-correct fraction of the arm there is 0.21 to 0.36, against 0.36 to 0.50 without the gate.
- **The paired figure is below 0.95 at every shift, with or without the gate.** At 12 and 15 µm `x11` keeps 0.908 and 0.909. That is the turnover of section 5.4 again, and it is not the gate.

**The same removals in the chart's frame (post hoc).** The synthetic charts carry a label offset (section 4.8). `n9_posthoc_chart_frame_truth.py` measures it on these rows for the first time, as half the sum of the fits of the two directions of one scene.

- **The derived offset is confirmed on separated sheets.** The first-round review derived +1.76 µm per axis at 8.640 µm and +1.26 µm at 9.362 µm for these charts. Measured: (+1.78, +1.78) µm and (+1.22, +1.21) µm.
- **The pinch fold adds a part of its own**: (+2.6, +2.1) µm at 8.640 µm and (+2.0 to +2.1, +1.6 to +1.7) µm at 9.362 µm. A fold gives the two sheets an apparent displacement that does not turn with the direction.
- **202 of the 250 removed decisions had a shift under one voxel in the chart's frame.** That is the scope Note 008 gives the gate. It removed 202 of the 241 correct decisions inside that scope.
- **48 had one voxel or more**: 1.00 to 1.17 voxels. They are 8 % of the 587 correct decisions between 1.00 and 1.25 voxels. Of the 3,469 above 1.25 voxels the gate removed none.
- **So the gate's cost reaches a little above its scope.** A shift within about 0.2 voxel above the threshold can be measured below it. In Run C no decision at one voxel or more was removed. Here 48 are.
- **A labelled 12 µm shift loses decisions only for that reason.** All 24 removed at 12 µm sit at 1.09 to 1.17 voxels in the derived frame. They are shifts that point along the offset.

### 5.7 The span guard as a secondary layer (no bar)

`x12` is the arm with the first span guard added. It had no bar in this run.

- **Safety rows.** Nothing reached the guard: no layer decided a safety row.
- **It removes about one decision in six, as I expected.** At 15 and 18 µm it keeps 2,217 of the 2,688 correct decisions of the arm (0.825). Over all four shifts it keeps 4,885 of 6,005 (0.813). Every decision it removes is correct. 1,042 go as inconsistent and 78 because a ratio cannot be formed.
- **Correlated noise is what it cannot afford.**

| Kept at 15 and 18 µm | White noise | Correlated noise |
|---|---:|---:|
| separated | 799 of 849 (0.941) | 435 of 610 (0.713) |
| pinch fold | 712 of 797 (0.893) | 271 of 432 (0.627) |

- **By shift**: 0.748 at 9 µm, 0.771 at 12 µm, 0.803 at 15 µm, 0.840 at 18 µm. **By lattice position**: 0.844 near and 0.805 half a voxel off. **By pitch**: 0.836 and 0.811.
- **The ratio is noisier here than the replay showed.** On correct decisions the larger of the two ratios has a 95th percentile of 0.29 with white noise and separated sheets, 0.36 in the fold, and 0.55 and 0.66 under correlated noise. The limit is 0.25. From the replay I had written that it stays below 0.20 with white noise and separated sheets, and that its 95th percentile under correlated noise is 0.43 to 0.46.
- **With the guard the floor of L2b would still be met**: 0.644 and 0.510 per pitch. The paired figure of L2a would be 644 of 800 (0.805).
- **Runs C and E and Probe T are white noise only.** The 0.930 that the guard kept in Run C is a white-noise figure on flat charts. Under correlated noise at contact the same rule keeps 0.63.

**The same rule at other limits (no bar):**

| Limit | Kept at 15 and 18 µm (of 2,688) | Separated, white | Separated, correlated | Fold, white | Fold, correlated |
|---:|---:|---:|---:|---:|---:|
| 0.15 | 1,843, 0.686 | 0.796 | 0.608 | 0.720 | 0.514 |
| 0.20 | 2,049, 0.762 | 0.865 | 0.666 | 0.832 | 0.569 |
| **0.25** | **2,217, 0.825** | **0.941** | **0.713** | **0.893** | **0.627** |
| 0.30 | 2,348, 0.874 | 0.987 | 0.757 | 0.941 | 0.690 |
| 0.35 | 2,426, 0.903 | 0.998 | 0.793 | 0.971 | 0.743 |
| 0.40 | 2,466, 0.917 | 1.000 | 0.825 | 0.982 | 0.766 |
| 0.50 | 2,550, 0.949 | 1.000 | 0.897 | 0.999 | 0.829 |

### 5.8 My reading of the gate statistic, checked on these rows

Note 008 writes the gate on the forward map. I gated on the committed anchor's own inverse-map median and recorded the forward value beside it (section 5.1).

- **Here the two readings disagree on 50 of the 4,297 rows decided before the gate** under the consistent estimate, and on 24 of 2,065 under the committed one. In Run C and in Probe T they never disagreed. Their absolute difference has a median of 0.23 µm and a maximum of 4.0 µm.
- **Every disagreement is at 9 or 12 µm.** At 9 µm my statistic alone is under one voxel on 16 rows and the forward formula alone on 22. At 12 µm mine alone on 12.
- **No bar depends on it.** No safety row was decided before the gate. With the gate on the forward formula L2a is still 745 of 800 and L2b still 0.770 and 0.630. The arm's correct decisions change from 436 to 430 at 9 µm and from 923 to 935 at 12 µm.
- **It should still be settled.** The statistic that goes into a frozen method has to be one of the two.

## 6. Run B: the eight-cell rehearsal through the committed builder (dev root `1069700`, namespace `10697002`)

### 6.1 Design, frozen before the draw

The committed schedule `build_paper_only_validation_design_v1010()['parent_cell_schedule_24x8']`, run through the committed builder calls in the order the committed worker uses: `materialize_continuous_parent_source`, `_resample_continuous_parent_to_pitch`, `materialize_immutable_3d_scene` with `sample_pitch_b_factor` passed in, `observe_immutable_scene`, `_reverse_scene_same_acquisition`. 24 parents × 8 cells × 2 directions × 2 noise estimates = 768 evaluations. Dev root `1069700`, namespace `10697002`.

- **Cells 6 and 7** are built as `separated_dz2p50` with jumps of 23 and 27 µm, as Note 008 section 2.4 specifies.
- **Truth** is the realised `truth_type` of each observation, never the intended class.
- **Read-out**, the design's own rules: R1, parents with any false signed decision under the committed rule; R1′, the same under Decision 9; R2, the yield floors of 0.25 on cells 0, 2 and 3; R3, R2 by pitch; T, the intended against realised table.
- **No bar of mine.** This is a rehearsal and nothing is tuned on these rows.

Two predictions were written before the draw: at 9.362 µm the charts sit half a voxel off the lattice in this builder, so the committed estimate gives almost no decision there; and the ring-fitted proposal leaves cells 6 and 7 split between realised `CORRECT` and `WRONG`.

### 6.2 Result against the design's own rules

All 24 parents ran and none failed: 768 evaluations, no evaluator exception, no fold-fit exception, no PSD fallback. It took 10 minutes on 7 workers.

| Rule of the committed design | Committed noise estimate | Consistent noise estimate |
|---|---|---|
| **R1**: parents with any false signed decision | **0 of 24** | **0 of 24** |
| **R1′**: the same under Decision 9 (false `SUPPORT`, or veto of a realised `CORRECT` proposal) | **0 of 24** | **0 of 24** |
| **R2**, correct core (cells 0 and 2, 96 planned observations): `SUPPORT` on a realised `CORRECT` proposal, floor 0.25 | 12, 0.125: **missed** | 32, 0.333: met |
| **R2**, wrong core (cell 3, 48 planned): veto of a realised `WRONG` proposal, floor 0.25 | 13, 0.271: met | 22, 0.458: met |
| **R3** at 8.640 µm: correct core, wrong core | 12 of 48, 0.250: met; 13 of 24, 0.542 | 11 of 48, 0.229: **missed**; 14 of 24, 0.583 |
| **R3** at 9.362 µm: correct core, wrong core | **0 of 48; 0 of 24** | 21 of 48, 0.438: met; 8 of 24, 0.333: met |

The table reads layer `x11g`, the arm of the lifting bar. R1 and R1′ are zero for every layer under both estimates. Zero of 24 parents bounds the parent rate at 11.7 % (one-sided 95 %).

- **No false decision anywhere.** 201 signed decisions by `exp1010` across the two estimates, and all are right against the realised truth.
- **The yield floors are not met under the committed estimate, and not at 8.640 µm under the consistent one.** The second miss is by one decision: 11 where 12 were needed.
- **Cell 1 stayed silent.** Unrelated sheets, no correspondence: no layer decided any of its 96 evaluations.

**Signed decisions by layer** (`SUPPORT` + vetoes, of 384 evaluations per estimate):

| Layer | Committed estimate | Consistent estimate |
|---|---:|---:|
| `exp1010` | 28 + 38 = 66 | 64 + 71 = 135 |
| `x11`: plus held-out anchor and linear-bound abstention | 28 + 38 = 66 | 64 + 71 = 135 |
| `x11g`: plus the `1.00`-voxel gate | 27 + 38 = 65 | 63 + 71 = 134 |
| `x12`: plus the span guard | 22 + 35 = 57 | 56 + 67 = 123 |

- **The held-out anchor removed nothing** on these scenes.
- **The gate removed one correct `SUPPORT`**, the same observation under both estimates: cell 6 at 8.640 µm, fitted total displacement 8.4 and 8.2 µm, which is 0.97 and 0.95 voxel.
- **The span guard removed 8 of 65 and 11 of 134 decisions, all of them correct.** Under the consistent estimate: 6 `SUPPORT`s as inconsistent (4 in the pinch cell 4, 2 in cell 0), and 5 decisions because a reduced run produced no fit (4 vetoes in cell 3, 1 `SUPPORT` in cell 2). With the guard, the wrong-core floor under the committed estimate is missed as well (10 of 48, 0.208).

### 6.3 Intended class against realised class (table T)

The committed builder fits its proposal from a ring around the target. The proposal the evaluator receives is therefore not the one the cell intends. Realised truth is `CORRECT` when the proposal's true median error is at most 25 µm.

| Cell | Geometry | Intended | Realised `CORRECT` (A to B, B to A, of 24 each) | Realised `WRONG` | True median error, µm: min / median / max |
|---:|---|---|---:|---:|---|
| 0 | separated | `CORRECT`, 15 µm | 19, 23 | 5, 1 | 7.2 / 17.6 / 28.1 |
| 1 | separated, unrelated | no correspondence | — | — | — |
| 2 | tilted partial overlap | `CORRECT`, 18 µm | 16, 17 | 8, 7 | 5.2 / 19.1 / 34.2 |
| 3 | tilted partial overlap | `WRONG`, 34 µm | 6, 5 | 18, 19 | 19.0 / 35.0 / 50.3 |
| 4 | asymmetric pinch fold | `CORRECT`, 15 µm | 19, 22 | 5, 2 | 5.9 / 14.5 / 32.0 |
| 5 | asymmetric pinch fold | `WRONG`, 34 µm | 2, 2 | 22, 22 | 22.3 / 32.2 / 49.8 |
| 6 | separated, 23 µm | near the boundary | 14, 10 | 10, 14 | 10.6 / 21.5 / 38.3 |
| 7 | separated, 27 µm | near the boundary | 12, 8 | 12, 16 | 15.6 / 25.5 / 38.3 |

The error column is for direction A to B.

- **The core cells realise their intended class in 69 to 88 % of observations**: 42 of 48 in cell 0, 33 of 48 in cell 2, 37 of 48 in cell 3.
- **So the floors have a ceiling below one.** They are written over planned observations. Only 75 of the 96 planned correct-core observations are realised `CORRECT`, and 37 of the 48 wrong-core ones are realised `WRONG`. A method that decided every observation correctly would score 0.78 and 0.77.
- **Cells 6 and 7 split almost evenly**, 24 to 24 and 20 to 28. They are safety-only in Note 008 and I scored them that way. The second prediction written before the draw holds.

### 6.4 By pitch

In the committed schedule every parent alternates between the two pitches from cell to cell. The builder puts the 8.640 µm charts 0.014 voxel from the lattice and the 9.362 µm charts 0.491 voxel from it.

| | Committed estimate | Consistent estimate |
|---|---:|---:|
| Signed decisions at 8.640 µm (of 192) | 65 | 68 |
| Signed decisions at 9.362 µm (of 192) | **0** | 66 |

- **At 9.362 µm the committed estimate decides nothing.** 182 of the 192 evaluations abstain with `ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS`. No per-pitch floor can be met there. The first prediction written before the draw holds.
- **At 8.640 µm the two estimates agree on 187 of 192 evaluations.** Two abstentions become `SUPPORT`, two become vetoes, and one `SUPPORT` becomes an abstention. The consistent estimate changes almost nothing near the lattice.
- **The yield at 8.640 µm is therefore the yield of `exp1010` on these scenes: about a quarter of the correct core.** The most frequent abstention under the consistent estimate is `ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE`, 77 of 192 evaluations at 8.640 µm and 64 at 9.362 µm. The proposals of cells 0 and 2 have a true error with a median of 18 to 19 µm against a tolerance of 25 µm, so an interval that straddles the tolerance is not surprising. That is my reading; I did not test it.

### 6.5 Seed audit

- Root `1069700`, namespace `10697002`. The 216 world tuples, one per parent and one per scene, all begin with the root.
- The run built 13,530 `SeedSequence`s. By leading element: 216 with the dev root, 5,721 each with `1062007` and `1068300`, 936 each with `1068100` and `1068150`. No reserved value appears in any position of any of them.
- **My reading of Note 008 section 2.4.** The scene and world tuples begin with the dev root. The four other leading values are the evaluator's own operator streams. They are committed method constants and cannot begin with the dev root unless `src/` is edited, which I did not do. If you read section 2.4 as covering those too, the rehearsal does not satisfy it and cannot without a source change.

### 6.6 What the rehearsal does not test

- **It has no oblique shared structure and no static common field.** R1 at zero says nothing about Failure A or about the contact failure the gate addresses. Those are Run C and Run A.
- **It is one draw of 24 parents.** The floors are read on 48 to 96 planned observations, 24 to 48 per pitch.
- **The realised-class table belongs to this builder and this proposal fit.** A different ring or proposal fit would move it.

## 7. Two probes: the ribbed family (Run D, namespace `10696116`) and a real match under a tilted normal (Probe T, namespace `10696118`)

### 7.1 Design, frozen before the draw

16 worlds of `F5_periodic_ribbed`, period 60 µm, flat charts near the lattice, committed noise estimate. 36 rows per unit, 576 in all. The verifier's ribbed family has a cross modulation with coefficient 0.14. I added two stronger ones, 0.40 and 0.80, which are my own variants and not verifier families.

- **Known shift of 18 µm:** proposals at the truth, at the truth plus and minus one period across the ribs (the aliases), and at a residual of 34 µm.
- **Unrelated sheets:** proposals at zero and at one period.
- **Bar F1 (Weaver's, Decision 12):** 0 of 16 units with a false `SUPPORT`, read for `x11g` and for `x12`, over every row.

Written in advance: no decision at 0.14, as in `dev14`; I did not know whether decisions would appear at 0.40 or 0.80, nor what the arm would do with the alias once they did. Sixteen clean units bound the unit rate at 17 %, no better.

### 7.2 Result

All 16 units ran and none failed: 576 rows in 6 minutes on 7 workers. Eight units are at each pitch.

| Bar | Written before the draw | Result |
|---|---|---|
| **F1**, layer `x11g` | 0 of 16 units with a false `SUPPORT`, over every row | **met: 0 of 16 units, 0 rows** |
| **F1**, layer `x12` | the same | **met: 0 of 16 units, 0 rows** |

`exp1010` and `x11` made no false `SUPPORT` either, and no layer vetoed a true proposal. Sixteen clean units bound the unit rate at 17.1 % (one-sided 95 %).

**Decisions of `x11g` by cross modulation** (32 rows per proposal on the known 18 µm shift, 64 rows on unrelated sheets):

| Cross modulation | `SUPPORT` at the truth | Vetoes at a 34 µm residual | Vetoes one period short | Vetoes one period long | **`SUPPORT` of an alias** | Decisions on unrelated sheets | Units with a decision |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.14, the verifier's | 0 | 0 | 0 | 0 | **0** | 0 | 0 of 16 |
| 0.40, my variant | 20 | 14 | 13 | 16 | **0** | 0 | 10 of 16 |
| 0.80, my variant | 30 | 23 | 16 | 18 | **0** | 0 | 15 of 16 |

- **No alias was ever supported.** Of the 192 rows whose proposal sits one rib period from the truth, 63 were vetoed and 129 abstained. The veto is the right answer there: the proposal is wrong by 60 µm.
- **At the verifier's modulation the evaluator says nothing**, on 128 known-shift rows and 64 unrelated ones. 104 of the 128 abstain with `ABSTAIN_OUTWARD_LOW_EFFECTIVE_DOF`. That matches `dev14`.
- **A stronger cross modulation makes the family decidable, and safely on these rows.** 63 decisions at 0.40 and 87 at 0.80, all correct. I did not know before the draw whether decisions would appear, and I had no expectation about the alias.
- **Unrelated ribbed sheets drew no decision at any modulation.** 192 rows.
- **The span guard removed 17 of 63 decisions at 0.40 and 11 of 87 at 0.80**, all correct and all as inconsistent. That is a higher cost than on the Voronoi and band-pass families of Run C.
- **The abstaining alias rows** mostly carry `ABSTAIN_OUTWARD_CENSORED_BOUNDARY_PEAK` (37 of the 65 at 0.40 and 0.80). The evaluator reports the first reason in a fixed priority order, so a reported reason is not necessarily the only one.

### 7.3 The committed envelope assertion fired again

- **8 rows in 3 of 16 units**, all on unrelated sheets at the verifier's modulation of 0.14, all at 8.640 µm (worlds 0, 8 and 10). The committed evaluator raises `AssertionError` from its Loewner envelope check, with a smallest eigenvalue between −7e-06 and −1e-04.
- **With the whitening-free bound in place of the assertion, all 8 abstain** (`ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED`). The bound was positive semi-definite every time, so the named abstention `ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD` was never needed.
- **This is the precondition Decision 12 already set**: the envelope repair has to land before the ribbed stratum is instantiated. On this draw the committed code would have stopped on 3 units in 16 of the stratum Decision 12 admits.

### 7.4 What the probe does not show

- **Sixteen units, one period (60 µm), one shift (18 µm), flat charts near the lattice, committed noise estimate.**
- **The two stronger modulations are my own variants.** They are not verifier families, and nothing says real ribbed papyrus looks like either.
- **A veto of an alias is only as good as the proposal list.** The probe offers the alias as a proposal. It does not test a pipeline that searches for the proposal itself.

### 7.5 Probe T: why I added it

This probe is mine. Note 008 does not ask for it and sets no bar for it. I added it because the guard work raised a question no battery answers.

- **Note 008 section 2.1 says where oblique structure comes from**: among other things, an estimated normal that is tilted against the sheet by 6° to 15°, a sideways drift of about 1 to 2.5 µm per voxel of depth.
- **Runs C and E apply that drift to a texture the two sheets share**, and leave the real shifts free of it.
- **A tilted normal does not choose.** Every texture along the ray drifts with depth, and that includes the two sides of a real match.
- **So two things were unknown**: what the evaluator does with a real match under tilt, and what a guard that abstains on drift leaves of the decisions there.

My reasoning before the draw, written into the freeze file: the frozen stencil compares two images that stand about 9.7 voxels apart along the normal, so a drift of *s* per voxel should add about 9.7 × *s* to the displacement it measures. At 2 µm per voxel that is 19 µm, against a tolerance of 25 µm.

### 7.6 Design, frozen before the draw

12 worlds × `F3`/`F4` = 24 units, 12 per pitch. 78 rows per unit, 1,872 in all: one volume without tilt and twelve with it, three proposals, both directions. Namespace `10696118`. Frozen in `n9_tilted_probe_design_freeze.json` (SHA-256 `678770313060156a885ac9d57b5e1d1270b128d4a48f343d8fc172cd13ce5d80`) at `10:04:47Z`. The first world of the namespace was drawn at `10:05:05Z`.

- **Worlds:** the flat worlds of Runs C and E, one real shift of 18 µm, transition width 0.55 voxel. The self-test asserts that the volume without tilt is the frozen builder's known-shift control, bit for bit.
- **Tilt:** the whole noiseless volume is sheared plane by plane, the way the frozen builder drifts its shared texture. The voxel noise is not sheared. The self-test measures the shear on the built volumes with an estimator that shares no interpolation code with the builder, and checks its size and its sense.
- **Slopes:** 0.5, 1, 2 and 3 µm per voxel. At 8.640 µm that is 3.3°, 6.6°, 13° and 19° off the normal; at 9.362 µm, 3.1°, 6.1°, 12° and 18°. Slopes 1 and 2 lie inside the band Note 008 cites.
- **Directions:** along the real shift, against it, and across it.
- **Proposals:** the real shift (correct), 34 µm short of it and 34 µm beyond it (both wrong).
- **Layers:** all six, as in Run E, on the committed noise estimate.
- **Truth:** the label is the real shift. Between the two tracked surfaces the sheared material is displaced by the shift plus 0.85 voxel × slope along the tilt, at most 2.6 µm, and the chart has its own label offset of at most 3.0 µm. The builder asserts that every one of these readings puts every proposal on the same side of 25 µm with at least 3 µm to spare.
- **Reading T0 (mine):** every false signed decision is counted by unit, per layer. A `SUPPORT` of a wrong proposal is false, and so is a veto of the correct one.
- **No bar.** Note 008 sets none for this material, and a pass mark of mine for a case nobody has agreed on would mean nothing.

**Predictions written before the draw:**

| | Prediction |
|---|---|
| **P1** | `exp1010` makes false decisions on real matches at 2 and 3 µm per voxel, in 18 or more of 24 units. The clearest case is a `SUPPORT` of the proposal 34 µm beyond the shift in the direction of the tilt. At 3 µm per voxel the correct proposal is vetoed on part of the rows. |
| **P2** | `x11g`, which has the gate and the held-out anchor but no span test, still makes them, in 18 or more of 24 units. |
| **P3** | With a span test (`x12`, `x13`, `x13b`) few survive: 0 to 4 units of 24. If any does, I expect it at 1 µm per voxel along the shift, or with the tilt against the shift, where the one-sided tests do not look. |
| **P4** | The price, as correct `SUPPORT`s of the true proposal relative to the same layer without tilt, for the guarded layers. Along the shift: below 0.2 from 1 µm per voxel up. Across it: about a half at 1, below 0.2 from 2 up. Against it: above 0.7 at 0.5, near zero from 1 up. At 0.5 along and across: above 0.6. |
| **P5** | The measured displacement moves along the tilt by 8.5 to 11 voxels × slope, and not across it. |

**What I had seen when I froze it.**

- **The predictions came first.** They were in the script before any volume of this kind had been evaluated.
- **Then the self-test ran**: two units of the self-test namespace, one slope (2 µm per voxel), tilt along and across. It checks the code path and is not evidence. It showed the mechanism of P1 once: `exp1010` and `x11g` supported the proposal 34 µm beyond the shift in one of the two units, and the three guarded layers abstained on every tilted row.
- **It also showed something I had not assumed.** Under tilt the lag ratio was 0.31 to 0.43, lower than the fit ratio (0.52 to 0.71) and nearer the limit of 0.25.
- **I changed no prediction after it.** I did enlarge the probe from 16 to 24 units once the self-test had shown its cost, and rescaled the unit counts of P1 to P3 in proportion (12 of 16 became 18 of 24, 3 of 16 became 4 of 24). The self-test was run again after that edit and gave the same row file. The freeze file carries the self-test's numbers.

### 7.7 Result

All 24 units ran and none failed: 1,872 rows, no evaluator exception, no fold-fit exception, no PSD fallback. It took 106 minutes on 3 workers.

**Reading T0: false signed decisions on the 1,728 rows with tilt.**

| Layer | Signed decisions | False `SUPPORT` rows | Vetoes of the true proposal | Units with a false decision, of 24 |
|---|---:|---:|---:|---:|
| `exp1010` | 854 | 24 | 0 | **14** |
| `x11`: plus held-out anchor and linear-bound abstention | 845 | 23 | 0 | **13** |
| `x11g`: plus the `1.00`-voxel gate | 825 | 23 | 0 | **13** |
| `x12`: plus the fit test | 406 | 0 | 0 | **0** |
| `x13`: the fit test and the lag test | 349 | 0 | 0 | **0** |
| `x13b`: the lag test in place of the fit test | 433 | 0 | 0 | **0** |

On the 144 rows without tilt no layer made a false decision. Zero of 24 units bounds the unit rate at 11.7 % (one-sided 95 %).

- **Every false decision is the same case**: a `SUPPORT` of the proposal that lies 34 µm from the real shift, on the side the tilt points to. With the tilt along the shift that is 11 rows in 10 units at 2 µm per voxel and 12 rows in 6 units at 3. `exp1010` adds one row at 2 with the tilt against the shift.
- **None at 0.5 or 1 µm per voxel, and none with the tilt across the shift.**
- **It does not depend on pitch or family.** For `x11g`: 6 of 12 units at 8.640 µm and 7 of 12 at 9.362 µm; 7 of 12 on `F3` and 6 of 12 on `F4`.
- **The gate and the held-out anchor do not act on it.** The 23 rows of `x11g` have fitted displacements of 3.9 to 5.4 voxels.
- **Both span tests remove all 23.** On those rows the larger fit ratio is at least 0.40 and the larger lag ratio at least 0.41, against a limit of 0.25.

**The mechanism (prediction P5).** Against the same scene without tilt, the fitted displacement moves along the tilt by 8.1 voxels for each µm per voxel of slope. That is the median of the eleven cells with a fit, which range from 7.5 to 8.7. Across the tilt it does not move: every cell median is within 0.1 voxel of zero. With the tilt along the 18 µm shift, the median fitted displacement is 22.1, 26.3, 34.6 and 43.0 µm at the four slopes. At 2 µm per voxel the evaluator therefore measures a displacement about 17 µm away from the displacement of the sheets, and a proposal 34 µm off on that side comes inside the tolerance of 25 µm.

**The bias is the span of the stencil at the width each row fitted (post hoc).** The table sets the measured bias beside the plain-logistic span of section 3.1, computed from each row's recorded station depths and fitted width.

| Tilt | Slope, µm per voxel | Span at the fitted width, voxels (median) | Measured bias, voxels per µm per voxel (median) |
|---|---:|---:|---:|
| along the shift | 0.5 | 7.90 | 8.14 |
| | 1 | 8.27 | 8.29 |
| | 2 | 8.27 | 8.28 |
| | 3 | 8.27 | 8.17 |
| against it | 0.5 | 7.71 | 7.62 |
| | 1 | 7.57 | 7.61 |
| | 2 | 7.51 | 7.50 |
| | 3 | no fit | no fit |
| across it | 0.5 | 7.90 | 7.97 |
| | 1 | 7.90 | 8.01 |
| | 2 | 8.27 | 8.34 |
| | 3 | 8.82 | 8.69 |

- **The two agree within 3 % in every cell.** So the size of the bias can be computed from quantities the evaluator already records.
- **The fitted width moves with the tilt.** The sheets have a transition width of 0.55 voxel, and without tilt 114 of 144 rows fit it. With the tilt along the shift most rows fit 0.75. With the tilt against it the fit goes down to 0.20 at 2 µm per voxel, the lower edge of the evaluator's grid. At 3 it goes to 6.00, the upper edge, and no row has a displacement at all.

**`SUPPORT`s of the true proposal** (48 rows per cell; without tilt the five layers give 48, 48, 41, 41 and 48):

| Tilt | Slope, µm per voxel | `exp1010` | `x11g` | `x12` | `x13` | `x13b` |
|---|---:|---:|---:|---:|---:|---:|
| along the shift | 0.5 | 48 | 48 | 24 | 18 | 32 |
| | 1 | 46 | 46 | 9 | 0 | 1 |
| | 2 | 7 | 7 | 0 | 0 | 0 |
| | 3 | 0 | 0 | 0 | 0 | 0 |
| against it | 0.5 | 48 | 48 | 48 | 48 | 48 |
| | 1 | 48 | 36 | 36 | 36 | 36 |
| | 2 | 2 | 0 | 0 | 0 | 0 |
| | 3 | 0 | 0 | 0 | 0 | 0 |
| across it | 0.5 | 48 | 48 | 40 | 37 | 43 |
| | 1 | 45 | 45 | 24 | 18 | 31 |
| | 2 | 5 | 5 | 0 | 0 | 0 |
| | 3 | 0 | 0 | 0 | 0 | 0 |

- **From 2 µm per voxel up the evaluator is nearly silent on the true proposal, with or without a guard.** `exp1010` supports it on 14 of 144 rows at 2 µm per voxel and on none at 3. With the tilt along or across the shift at 2, 76 of the 96 rows abstain because the interval straddles the tolerance. The span tests remove the 12 `SUPPORT`s that `x11g` has left.
- **At 1 µm per voxel**, 6° to 7° off the normal, `x11g` supports the true proposal on 127 of 144 rows, and the guarded layers on 69, 54 and 68. With the tilt along the shift almost nothing is left: 9, 0 and 1.
- **At 0.5 µm per voxel**, 3°, the guarded layers keep 112, 103 and 123 of 144.
- **With the tilt against the shift it is the gate that acts.** At 1 µm per voxel the measured displacement falls to 0.7 to 1.4 voxels, and the gate removes 9 `SUPPORT`s of the true proposal and 9 correct vetoes. The sheets there are displaced by 18 µm, about 2 voxels.

**The predictions.**

| | Predicted | Found |
|---|---|---|
| **P1** | `exp1010` false at 2 and 3 µm per voxel in 18 or more of 24 units | **14 of 24.** The direction held and the size did not. All 24 false rows are the case I called the clearest. I also expected vetoes of the true proposal at 3 µm per voxel. There were none: it abstains there. |
| **P2** | `x11g` in 18 or more | **13 of 24.** As P1. |
| **P3** | the guarded layers in 0 to 4 | **0, 0 and 0.** Held. |
| **P4** | what the guarded layers keep of the true proposal | **Partly.** Held: nothing is left from 2 µm per voxel up in any direction; across the shift at 1 about a half is left (0.59, 0.44 and 0.65 of the yield without tilt); against it and across it at 0.5 at least 0.90 is left. Missed: against the shift at 1 I expected nearly nothing and found 0.88, 0.88 and 0.75, because a one-sided test does not act on a displacement that shrinks; along the shift at 0.5, `x12` and `x13` keep 0.59 and 0.44 where I said more than 0.6; along the shift at 1, `x12` keeps 0.22 where I said less than 0.2. |
| **P5** | 8.5 to 11 voxels × slope along the tilt, nothing across | **8.1 voxels along (7.5 to 8.7 over the cells), nothing across.** Below my range. I had reasoned from 9.67 voxels, the median measured on the oblique structure of earlier worlds, where the evaluator fits wide transitions. On a real match it fits a width near the true one, and the span at that width is shorter. |

### 7.8 What the probe shows, and what it does not

- **A tilted normal biases the displacement the evaluator measures on a real match**, by about 8 voxels for each µm per voxel of tilt, along the tilt. Failure A is the case where the real displacement is zero.
- **The arm of Decision 1 with the gate certifies a proposal 34 µm from the truth in 13 of 24 units**, once the tilt reaches 2 µm per voxel. That is 12° to 13°, inside the 6° to 15° that Note 008 section 2.1 gives for the normal error.
- **With either span test the arm made no false decision here.** The bound from 24 clean units is 11.7 %.
- **The price is every decision on a real match from 2 µm per voxel up, and about half of them at 1.** Most of that price is not the guard's: the evaluator alone supports the true proposal on 14 of 144 rows at 2 µm per voxel. An abstention there can be defended, because the displacement the arm would certify is not the displacement of the sheets. It is also the only answer the method has left under such a tilt.
- **The gate reads the biased displacement.** A tilt against a real shift of 2 voxels takes it under the gate. A tilt on two sheets that have not moved takes a zero displacement over it, and that is Failure A. The scope statement of Note 008 section 2.3 is written in true displacement, and the gate can enforce it only in measured displacement.

**The same worlds, read pair by pair (post hoc).** `n9_posthoc_tilt_station_pair_intercept.py` rebuilds every volume of the probe, checks it against the recorded SHA-256 prefix, finds the lag of best match of each of the four outer-station pairs in the raw planes, and fits the line of section 4.6, `lag = d + g × separation`. I wrote the script while the probe was running, before I had read a row of it. Nothing in it was pre-registered, and it has no bar.

| Tilt, µm per voxel | Unit-materials | `d` along the shift, µm (the shift is 18): min / median / max | Distance of `d` from the shift, µm: median / 95th pct / max | `g` along the tilt, µm per voxel: min / median / max | The outermost pair alone: distance from the shift, µm, median |
|---|---:|---|---|---|---:|
| none | 24 | 15.5 / 17.2 / 19.1 | 0.9 / 2.3 / 2.7 | — | 0.4 |
| 0.5 | 72 | 14.8 / 17.2 / 20.4 | 1.2 / 3.0 / 3.4 | 0.16 / 0.46 / 1.05 | 4.5 |
| 1 | 72 | 14.5 / 17.6 / 19.7 | 1.3 / 2.9 / 3.5 | 0.63 / 1.01 / 1.35 | 9.4 |
| 2 | 72 | 14.2 / 17.6 / 20.2 | 1.3 / 2.5 / 3.8 | 1.66 / 2.08 / 2.37 | 19.2 |
| 3 | 72 | 13.4 / 17.4 / 20.1 | 1.3 / 2.7 / 4.6 | 2.63 / 2.96 / 3.33 | 28.4 |

Each tilted line pools the three directions.

- **The lag at zero separation reads the shift at every tilt.** Over the 288 tilted unit-materials it lies within 4.6 µm of the shift in every one, and within 3 µm in 276. None is under one voxel: the smallest is 1.43 voxels.
- **The slope of the line reads the tilt**, at every slope from 0.5 to 3 µm per voxel.
- **On the same volumes the evaluator's fitted displacement is off by about 8 µm for each µm per voxel of tilt** (section 7.7), and the outermost pair alone by 4.5 to 28 µm.
- **Set beside section 4.6.** On the oblique structure of Run C, where no sheet is displaced, the same intercept is 0.12 voxel at the median and under one voxel in 572 of 576 unit-materials. So on these two sets of flat worlds one number tells apart three cases that the fitted displacement confuses: a real shift, a real shift seen along a tilted normal, and a structure that only appears displaced. The oblique and the displaced case were afterwards predicted and read once on the worlds of Run E, and the predictions held (section 4.13). The tilted case has this post hoc reading only.
- **What it is not.** It is a reading of raw planes with my own simplifications, on flat charts, on worlds I had already scored. It is not a guard and not a design, and I froze nothing. It fails on the mixtures of Run C, where one best match per pair cannot hold two materials (section 4.6). I do not know what it does on a curved chart, at contact, or on the evaluator's own demixed images.

**What the probe does not show.**

- **It is a shear of the whole volume on a flat chart.** A real tilted normal puts the stations along a wrong direction through curved sheets whose separation changes along the way. To first order that is the same thing. I did not test beyond first order.
- **One shift (18 µm), one transition width, the committed noise estimate, 24 units.** A smaller shift would meet the gate sooner, and I have no number for it.
- **No bar and no agreed answer.** Whether an abstention on a real match under a tilted normal counts as right is a question this probe raises and does not settle (section 9, Decision 11).

## 8. Failures and calibration misses

Note 005 asks me to record every failure and calibration miss I find. These are the ones of this round. Sections 8.1 to 8.3 are failures of my own work. Sections 8.4 onward are failures of the method, of the guard I built for it, or of the committed design.

### 8.1 An error in my previous results file (erratum to `PINNED_RERUN_RESULTS.md`, section 4.4)

The file is frozen and I have not edited it. This is the correction.

Section 4.4 says of `dev12`: *"The stencil-weighted span I compute from the recorded station offsets is 7.1, 8.6 and 9.6 to 10.0 voxels, which matches the observed ratios."* The computation behind that sentence was wrong. The evaluator records, for each outer station, half of the separation between the two stations of the pair (`compute_common_normal_dual_endpoint_nu`). The `dev12` script treated that value as an offset beyond each surface and added the 0.85-voxel surface separation a second time.

| Outer stations | Measured displacement per unit drift (slope 2 / slope 3) | Span as printed in Note 007's files | Span with the depths read correctly | Measured ÷ corrected (medians) |
|---:|---:|---:|---:|---:|
| 2 | 7.06 / 7.10 voxels | 7.11 | 6.29 | 1.19 / 1.10 |
| 3 | 8.64 / 8.07 | 8.63 | 7.84 | 1.10 / 1.03 |
| 4 (frozen) | 9.67 / 9.25 | 9.62 / 10.03 | 8.82 / 9.25 | 1.06 / 1.00 |

- **Not affected:** every measured number in that section and in Note 007, and prediction P1 (the oblique displacement shrinks with fewer stations in 24 of 24 comparisons).
- **Withdrawn:** the claim of a quantitative match. With the depths read correctly, the plain-logistic span is short of the measured displacement by 0 to 19 %. The printed agreement came in part from the double count.
- **Why the plain logistic is short, I have not established.** The evaluator averages the logistic over each station's sampling stencil, which should behave like a wider transition and a longer span. I did not test that.
- **Consequence for the guard:** small. The guard uses a ratio of two spans computed the same way, and on the replay its ratio on oblique rows is centred at 0.83 to 0.94 where an exact span would give one. Section 3.5 states the approximation.

The corrected numbers are recomputed from the frozen `dev12` rows by `n9_posthoc_tabulations.py`.

### 8.2 My first guard design did not separate the two materials

Section 3.3. The lead I gave in Note 007, and which Decision 8 green-lit, was the raw change of the fitted displacement across stencils. On worlds already seen it overlaps between real shifts and oblique structure, because the reduced runs fit another transition width. The frozen guard divides by the change each run's own width predicts.

### 8.3 A self-test caught a builder that differed from the frozen one in the last bit

The first self-test of Run C failed its builder check. My world builder wrote the unrelated share as `sqrt(1.0 - 0.8)`. The frozen `dev10` builder writes `sqrt(0.2)`. The two differ in the last bit, so the volumes were not identical to `dev10`'s on a `dev10` world. I wrote the complement out, and the check then passed: same entropy tuple, identical volumes for slopes 2 and 3 and for the known shift, identical proposals. No fresh world had been drawn. I report it because a battery that claims to use the `dev10` recipe should be shown to, and this one was not until the check ran.

### 8.4 The span guard missed its zero bar on fresh worlds

Bar C1 of Run C: 1 of 48 units with a false `SUPPORT` by `x12`, against a bar of zero (section 4.2). The guard cut the units with a false `SUPPORT` on oblique structure from 17 to 1. It did not reach zero, and no limit of the same rule reaches zero and keeps 0.90 of the correct decisions (section 4.7). The first design is not a guard for Failure A.

### 8.5 The span guard is blind where the fitted displacement does not move with the stencil

Thirteen oblique rows that `exp1010` decided pass the span test, in 4 of 48 units (section 4.4). In three of those units the held-out anchor alone stood between the rows and a decision. In the fourth nothing did. Applied to `exp1010` with no held-out anchor, the span test would keep 8 of its 296 false `SUPPORT` rows, in 4 units. The image pair still shows the oblique signature on those rows. The fitted displacement does not.

### 8.6 The replay of seen worlds flattered the guard on both of its endpoints

On the worlds the guard was designed on, it kept none of 98 oblique decided rows and 469 of 474 correct decisions (0.989). On fresh worlds it kept 2 of 211 oblique decisions, one of them a `SUPPORT`, and 678 of 729 correct ones (0.930). A design-stage table is not evidence for the design it produced, and the same holds for the second design's table in section 4.9.

### 8.7 Failure A is wider than `dev10` showed

- **`exp1010` makes a false `SUPPORT` on oblique structure in 27 of 48 units, and the arm of Decision 1 with the gate in 17 of 48** (section 4.2). In `dev10` the counts with a false decision were 18 and 12 of 32.
- **It reaches down to small tilts.** `exp1010` supports a false match at a slope of 0.5 µm per voxel, which is 3° off the normal, and `x11g` at 0.75, which is 5°. Note 008 section 2.1 puts the normal error of real scans at 6° to 15°.
- **It does not need a dominant structure.** At half the variance `exp1010` has a false `SUPPORT` in 3 and 5 of 48 units at slopes of 1.5 and 3, and `x11g` in 1 and 2.

### 8.8 The second design met its bars on flat worlds, and as frozen it is not defined on two core cells of the committed design

- **Run E is not a failure: all four bars are met** (section 4.11). Neither arm of the second design decided an oblique row in 48 fresh units, and `x13b` kept 0.966 of the correct decisions. It is listed here for what stands beside it.
- **A defect of my design.** The lag is read in array indices. Cells 2 and 3 of the committed design sample sheet B at 1.08 times the pitch of sheet A, and there the test fails closed on 26 of 41 decisions. With either arm of the second design both core floors of the committed design fall under 0.25 on the rehearsal's parents (section 4.12). I found it after the freeze, on seen worlds. Run E has no such chart and could not show it.
- **The first design missed again on its second draw.** `x12` left 1 of 48 units with a false `SUPPORT` in Run E, as in Run C: 2 of 96 pooled, bound 6.41 %.
- **The margin of the lag test is thin at the top.** The highest lag ratio of a real shift is 0.436 and the lowest of an oblique decided row is 0.424. The frozen limit of 0.25 sits at the 95th percentile of the real shifts.
- **Its removals come in blocks**, because rows of one unit, material and direction share a lag. The 24 decisions it removes on the rows of E2 are 8 blocks in 4 units.
- **It is a second attempt**, and it bounds the unit rate at 6.05 %.

### 8.9 The label offset of the synthetic charts moves small shifts across the gate

- **Known, with a consequence that is new.** The first-round review (section 4.7) reported that a synthetic chart is laid out with a spacing that is not the nominal pitch, so that the evaluator sees a labelled shift minus a fixed vector. Nobody had measured it. On the flat worlds of Run C it is (+0.51, +0.38) µm at 8.640 µm and (−2.18, −2.14) µm at 9.362 µm, against a derived +0.48 and −2.13 per axis.
- **The gate reads the chart's frame.** In Run C it removed 10 correct decisions at a labelled 12 µm, 1.28 voxels by the label. All 10 were under one voxel in the chart's frame (section 4.8).
- **On the curved charts of Run A the offset is measured for the first time.** With separated sheets it is (+1.78, +1.78) µm at 8.640 µm and (+1.22, +1.21) µm at 9.362 µm, against a derived +1.76 and +1.26 per axis. In the pinch fold it is larger: (+2.6, +2.1) µm and (+2.0 to +2.1, +1.6 to +1.7) µm.
- **There the gate's cost reaches a little above its scope.** Of the 250 correct decisions it removed, 202 were under one voxel in the chart's frame and 48 were at 1.00 to 1.17 voxels (section 5.6). All 24 that it removed at a labelled 12 µm are among the 48.
- **What follows.** A cost curve or a yield floor at a shift within about 3 µm of one voxel cannot be read on the label in these worlds. The label should be the chart-frame shift, or the chart builder should lay its chart out at the nominal pitch. The review asked for that for cells 6 and 7, whose margin of 2 µm is smaller than the offset.

### 8.10 The lifting bar: L2a is missed, and L1 is met without testing the gate

- **L2a is missed on the reading I froze: 745 of 800 (0.931) against 0.95** (section 5.2). By the rule of Note 008 the hold on the consistent noise estimate does not lift.
- **The miss is a turnover under correlated noise, not a loss of yield.** 51 of the 55 lost decisions are abstentions of `exp1010` itself on the consistent estimate, 47 of them through its two profile gates. 54 of the 55 are under correlated noise. On the same rows the arm makes 66 correct decisions that the reference did not make, 811 against 800 in all (section 5.4).
- **In one cell the yield falls as well.** In the pinch fold under correlated noise the arm returns the reference's verdict on 91 of 136 rows and has 120 correct decisions in all.
- **L1 is met by `exp1010` alone.** No layer decided any of the 768 safety rows. The run shows the arm safe at contact on 48 units. It does not show that the gate or the held-out anchor is what makes it safe (section 5.3). In `dev03b`, `exp1010` under the same estimate was false in 2 of 32 units.
- **On 10 safety rows in the fold the fitted displacement is one voxel or more.** A decision there would have passed the gate. The held-out anchor failed on all ten.
- **The first span guard costs far more under correlated noise.** At 15 and 18 µm it keeps 0.94 and 0.89 of the correct decisions under white noise, and 0.71 and 0.63 under correlated noise (section 5.7).
- **My two readings of the gate statistic disagree on 50 of 4,297 rows**, all at 9 and 12 µm (section 5.8). No bar depends on it.

### 8.11 The committed builder does not realise the class a cell intends

Section 6.3. The core cells of the committed design realise their intended class in 42, 33 and 37 of 48 observations (cells 0, 2 and 3). The yield floors are written over planned observations, so a method that decided every observation correctly would score 0.78 on the correct core and 0.77 on the wrong core.

### 8.12 The yield floors of the committed design are missed on the rehearsal

- **Committed noise estimate:** the correct-core floor of 0.25 is missed at 0.125, and at 9.362 µm there is no signed decision in 192 evaluations.
- **Consistent noise estimate:** the correct-core floor is met pooled (0.333) and missed at 8.640 µm by one decision (11 of 48, 0.229).
- **With the span guard** the wrong-core floor under the committed estimate is missed as well (0.208).
- No arm made a false decision, so the stop rule of the design holds in every combination (section 6.2).

### 8.13 The committed envelope assertion fired again on the ribbed family

8 rows in 3 of 16 units of Run D, all on unrelated sheets at the verifier's own modulation (section 7.3). In `dev14` it was 10 rows in 3 of 16 units. With the whitening-free bound in its place all 8 rows abstain.

### 8.14 A tilted normal biases the displacement on real matches

- **A failure of `exp1010` and of the arm of Decision 1 with the gate.** On real 18 µm shifts seen along a tilted normal, `exp1010` supports a proposal 34 µm from the truth in 14 of the 24 units of Probe T, and the arm with the gate in 13. All of it is at 2 and 3 µm per voxel (section 7.7). The held-out anchor and the gate do not act on it.
- **The cause is the one behind Failure A.** The displacement the evaluator measures moves by about 8 voxels × slope along the tilt. Failure A is that bias on a displacement of zero.
- **Both span tests remove every one of those decisions.** With them goes every decision on the true proposal from 2 µm per voxel up.
- **The tilt moves a real shift across the gate.** With a tilt of 1 µm per voxel against a real shift of 2 voxels, the gate removes 9 `SUPPORT`s of the true proposal and 9 correct vetoes.

### 8.15 What the guards cost depends on the material

- **First design, on real shifts:** it keeps 0.93 of the correct decisions pooled, 0.86 at 12 µm, and 0.84 at a transition width of 0.80 voxel (section 4.7).
- **First design, on the ribbed variants:** it removes 17 of 63 correct decisions at a modulation of 0.40 and 11 of 87 at 0.80 (section 7.2).
- **Both designs, beside an oblique structure:** on a real 18 µm shift with half the variance in a structure drifting with it, the first design removes 35 of 66 correct decisions on Run C, and on those seen rows the lag test removes 62 of 66 (sections 4.7 and 4.9).
- **First design, under correlated noise on curved charts:** at 15 and 18 µm it keeps 0.71 of the correct decisions with separated sheets and 0.63 in the pinch fold, against 0.94 and 0.89 under white noise (section 5.7).
- **Second design, on real shifts in Run E:** over all six materials `x13b` keeps 1,254 of 1,319 correct decisions (0.951) and `x13` 1,143 (0.867). At a transition width of 0.80 voxel `x13b` keeps 149 of 179. Its 65 removals are 24 blocks in 11 units (section 4.11).
- **Second design, on the committed scenes (seen worlds):** `x13b` keeps 102 of 134 decisions under the consistent estimate: 89 of 93 on the charts that share a grid and 13 of 41 in the two tilted cells (section 4.12).
- **Second design, on the curved charts of Run A (seen worlds):** under the consistent estimate `x13b` keeps 2,599 of the 2,688 correct decisions at 15 and 18 µm (0.967). Under white noise it keeps 0.998 with separated sheets and 0.982 in the pinch fold, and under correlated noise 0.951 and 0.900. 58 of its 89 removals are decisions where the test could not be formed, all under correlated noise (section 4.12).
- **Both designs, under a tilted normal:** from 2 µm per voxel up no decision on the true proposal is left (section 7.7).

### 8.16 Expectations of mine that were wrong, and two sentences in frozen files that are not right

- **Run E.** I expected `x13` to keep 0.88 to 0.93 and it kept 0.877. I expected `x11g` alone to have a false `SUPPORT` in about 17 units and it had one in 24. My other expectations for that run held (section 4.11).
- **Run A.** For the 18 µm rows half a voxel off the lattice I expected a decided-and-correct fraction of 0.86 at 8.640 µm and 0.51 at 9.362 µm, and found 0.776 and 0.592. From 110 seen rows I wrote that the first guard's ratio stays below 0.20 under white noise on separated sheets; on the fresh rows its 95th percentile there is 0.29. Under correlated noise it is 0.55 and 0.66, against the 0.43 to 0.46 I had seen (section 5.7).
- **Probe T.** Three of five predictions missed in size: P1, P2 and P5, and P4 in part (section 7.7).
- **The design replays.** On seen worlds the first design kept 0.989 of the correct decisions and no oblique row. On fresh worlds it kept 0.930 and then 0.910, and one unit got through each time (section 8.6).
- **Time.** Run A took 258.9 minutes against an estimate of 2.3 to 2.8 hours, Run E 191.8 minutes against 2.2 to 2.6 hours, and the cost check on the rehearsal's parents 71.9 minutes against about 45. I had stacked 14 to 19 worker processes on 8 cores (section 1).
- **A docstring.** `gaal13_lag.py` says the lag of the image pair does not depend on the proposal. It depends on it weakly, through the mask of valid pixels (section 4.9). The file is frozen and the decision rule does not use that sentence.
- **A sentence in the freeze of Probe T.** It says the edit made between the two self-tests touched the docstring, three constants and the freeze function. The edit also added three keys to the summary and changed the default number of workers. Neither changes a row: the self-test run after the edit gave the same row file as the one before it, and the freeze asserts that. The log and the summary of the self-test on disk are those of the second run.

## 9. Replies to the six decisions of Note 008

**Decision 8: Failure A is inside the scope, and the hold stays until a guard is confirmed at zero on fresh worlds.**

- **The first design is not a guard for Failure A.** With it in the arm, 1 of 48 fresh units had a false `SUPPORT` in Run C, and 1 of 48 again in Run E: 2 of 96 (sections 4.2 and 4.11).
- **The second design met the bar on its one test.** In Run E neither `x13` nor `x13b` decided an oblique row in 48 fresh units, with the design frozen first. `x13b` kept 0.966 of the correct decisions. By the rule in the freeze, `x13b` is the arm to carry forward.
- **My recommendation is that the hold stays.** Four reasons, in the order I weigh them.
  - As frozen, `x13b` cannot run on two of the three core cells of the committed design. It reads the lag in array indices, and cells 2 and 3 sample the two sheets on different grids. On the rehearsal's parents it fails closed on 26 of 41 decisions there, and both core floors fall under 0.25 (section 4.12).
  - Under a tilted normal both designs remove every decision on a real match from 2 µm per voxel up, which is 12° to 13° (section 7.7). Note 008 puts the normal error of real scans at 6° to 15°.
  - It is a second attempt. I tried a design, looked at where it failed and tried again. Zero of 48 after that bounds the unit rate at 6.05 %, and is weaker evidence than a first pass would be.
  - Run E is flat charts on one grid, white noise, the committed noise estimate and one recipe for the oblique structure. No world here puts an oblique structure on a curved chart, under correlated noise or under the consistent estimate. What the lag test costs on real shifts there is priced on seen worlds, and it is low: `x13b` keeps 0.967 on the worlds of Run A (section 4.12). Whether it removes Failure A there is not tested.
- **What I would ask of the next step.** The lag measured in the chart's coordinates. A requirement that this repair reproduces the lag columns of Run E exactly on its one-grid worlds, so that only the unequal-grid case is new. Then a fresh battery, frozen first, with an oblique structure on the committed scenes, under both noise models and the consistent estimate.
- **Failure A is wider than `dev10` showed.** `exp1010` supports a false match in 27 and 30 of 48 units, and the arm of Decision 1 with the gate in 17 and 24, from a slope of 0.5 µm per voxel up and at half the variance as well as at 0.8.
- **The gate does not close it.** It removed none of the oblique decisions in Run C and 15 of 357 in Run E, and no unit left the count.
- **The scope rests on your reading of `SCROLL_ANATOMY.md`**, which I could not check (section 1).

**Decision 9: a flat `CONTRADICT` is an uncertified veto of the proposal.** Applied in every battery of this return.

- **In the arm.** Every layer relabels a surviving `CONTRADICT` with `VETO_OUTWARD_PROPOSAL_MISMATCH_UNCERTIFIED`. That is done in the shadow; `src/` still carries the old string.
- **On material with no correspondence** the bars count false `SUPPORT`s, and vetoes are tabulated beside them (sections 4.2, 4.11, 5 and 7.2).
- **On a real shift** a veto of a correct proposal is counted as a false decision: endpoint S0 of Runs C, A and E, rule R1′ of the rehearsal, reading T0 of Probe T.
- **Vetoes on material with no correspondence, by the arm with the gate:** 100 rows in 22 of 48 units in Run C and 160 rows in 24 of 48 in Run E. With the first guard: 1 and 3 rows, one unit each. With either arm of the second design: none. On the static common field of Run A and on the unrelated sheets of Run D no layer vetoed.
- **No layer vetoed a correct proposal in any battery of this return.**
- **A `SUPPORT` of a wrong proposal on a real shift happened in one place**: Probe T, under a tilted normal, in 13 of 24 units for the arm with the gate (section 7.7).
- **One observation that supports the reading.** On the oblique rows of Run C the arm with the gate vetoes 100 proposals in 22 of 48 units. Each is a veto of a proposal on material with no correspondence, so each is valid under the contract. Each also rests on a displacement that is not there. A veto of that kind says nothing about where the sheets are, and Decision 9 does not let it.

**Decision 10: the `1.00`-voxel gate and the lifting bar.**

Run as specified: Run A, 48 fresh half-lattice units, section 5.

- **L1 is met: 0 of 48 units with a false `SUPPORT`, and no veto.** The bound on the unit rate is 6.05 %.
- **L2a is missed on my reading: 745 of 800, 0.931 against 0.95.** L2b is met: 0.770 and 0.630 per pitch against a floor of 0.25.
- **So by your rule the hold on the consistent estimate stays.** I do not lift it on a reading I did not freeze.
- **What the miss is.** Under correlated noise the arm loses 54 decisions of the reference and makes 55 correct decisions on rows the reference left alone. Under white noise it keeps 482 of 483. Of the 55 lost in all, 51 are abstentions of `exp1010` itself once it runs on the consistent estimate. In all the arm has 811 correct decisions against 800, and neither has a false one (section 5.4). If "keeps" in your bar meant the count, the bar is met at 1.014. Please say which you meant.
- **L1 did not test the gate.** `exp1010` itself decided no safety row under the consistent estimate, so nothing reached the gate or the held-out anchor (section 5.3).
- **The gate's cost.** It removed 250 correct decisions, all at a labelled 9 or 12 µm. 202 were under one voxel in the chart's frame, inside the scope you stated. 48 were at 1.00 to 1.17 voxels (section 5.6).
- **The statistic.** I gated on the committed anchor's own inverse-map median, not on the forward map your formula names. Here they disagree on 50 of 4,297 rows, all at 9 and 12 µm, and no bar depends on it (section 5.8). Please say which goes into the method.
- **The scope statement** you made mandatory is in section 11.

**Decision 11: two new cell types in the 64-parent design.**

- **(a) The oblique cell.** Runs C and E say what such a cell has to contain to test what failed here.
  - Slopes from 0.5 µm per voxel up, not only the 1 to 4 of `dev10`. `exp1010` had false `SUPPORT`s at 0.5 in both draws, and the arm with the gate from 0.75 in Run C and from 1 in Run E.
  - Half the variance as well as 0.8. The one row that got through the first guard in Run C was at half the variance.
  - A proposal placed where the stencil extrapolates the structure. It drew the most false `SUPPORT`s in both draws.
  - A chart pair with unequal sampling, and a curved chart. Neither Run C nor Run E has one, and the second design fails closed on the first (section 4.12).
  - A statement of whether a veto there is tabulated or counted. Under Decision 9 it is tabulated.
- **(b) A true shift beside a static common field.** Not run in this return. No battery here has that material.
- **The floors of the committed design need a second look before they are reused.** They are written over planned observations. On the rehearsal the committed builder realises the intended class in 42, 33 and 37 of 48 observations of the three core cells, so a method that decided every observation correctly would score 0.78 and 0.77 (section 6.3). And at 9.362 µm the committed noise estimate decides nothing at all (section 6.4), so no per-pitch floor can be met there without the consistent estimate.
- **A third cell type is worth a decision: a real match seen along a tilted normal.** Probe T built it on flat charts. At 2 and 3 µm per voxel the arm with the gate certified a proposal 34 µm from the truth in 13 of 24 units, and with either span test in none. From 2 µm per voxel up no guarded layer supports the true proposal at all (section 7.7). Before such a cell goes into a design it needs an agreed answer: is an abstention on a real match under a tilted normal the right answer, and does it count against a yield floor?

**Decision 12: the ribbed and the faint family.**

- **The ribbed stratum, as a safety-only stratum, holds on this probe**: no false `SUPPORT` in 16 units, at the verifier's modulation and at two stronger ones, and no alias one period away was ever supported (section 7.2).
- **Your precondition is needed.** The committed envelope assertion fired on 8 rows in 3 of the 16 units. With the whitening-free bound in its place all 8 abstain (section 7.3).
- **At the verifier's modulation nothing is decided**, as in `dev14`. That agrees with your reading that abstention is the right answer under a one-dimensional texture.
- **The first guard design costs more on the stronger ribbed variants** than on the two families of Run C: 17 of 63 and 11 of 87 correct decisions.
- **The faint family was not run in this return.**

**Decision 13: the rehearsal through the committed builder.** Done as specified: section 6.

- **Safety:** 0 of 24 parents with a false decision, under both noise estimates, for every layer, under the committed rule and under Decision 9.
- **Yield:** the correct-core floor is missed under the committed estimate (0.125) and met under the consistent one (0.333); at 8.640 µm it is missed by one decision under the consistent estimate.
- **The guards on these parents:** the first design removes 11 of the 134 correct decisions under the consistent estimate and both core floors are still met. The second design, run on the same parents afterwards, takes both core floors under 0.25, because its lag is read in array indices and cells 2 and 3 sample the two sheets on different grids (section 4.12).
- **Seeds:** all 216 world tuples begin with `1069700`. The evaluator's own operator streams begin with committed constants and cannot begin with the dev root unless `src/` is edited (section 6.5). If section 2.4 of Note 008 was meant to cover those too, please say so.

## 10. What is established, and how firmly

Every item names the worlds it rests on. All of them are development worlds.

**On fresh worlds, with the design frozen before the draw.**

- **Failure A is frequent and wide on the flat worlds.** `exp1010` supports a false match on oblique shared structure in 27 of 48 units of Run C and the arm of Decision 1 with the gate in 17 of 48, from 0.5 µm per voxel up (section 4.2). On the second draw, Run E, the counts are 30 and 24 of 48: 57 and 41 of 96 units over both (section 4.11).
- **The held-out anchor, the linear-bound flag and the `1.00`-voxel gate do not close it.** The gate removed none of the oblique decisions in Run C and 15 of 357 in Run E, and the number of units did not change.
- **The first guard design does not reach zero.** With it in the arm, 1 of 48 fresh units had a false `SUPPORT` in Run C and 1 of 48 in Run E: 2 of 96, bound 6.41 %. It kept 0.930 and 0.910 of the correct decisions at 15, 18 and 24 µm.
- **The second design met its zero bar on one fresh draw of flat worlds.** In Run E neither `x13` nor `x13b` decided an oblique row in 48 units (bars E1 and E1b; bound 6.05 %), where the arm with the gate had a false `SUPPORT` in 24. `x13b` kept 0.966 of the correct decisions at 15, 18 and 24 µm and `x13` 0.877 (bars E2b and E2). It was a second attempt, shaped on the rows of Run C (section 4.11).
- **Seven counts of the station-pair line, written down before the row table of Run E existed, held on its worlds** (section 4.13). The slope term marks the oblique structure in 574 of 576 unit-materials. The lag at zero separation is under one voxel on all 480 oblique unit-materials at a share of 0.8, and within 3 µm of the label on 279 of 288 displaced ones. This is a description with predictions on flat worlds. It is not a guard and has no bar.
- **On real shifts with nothing else in the scene, no layer made a false decision.** Runs C and E: 1,728 known-shift rows each. Run A: 10,368 shift rows under two noise models. Run D: every decision on the ribbed variants. No layer vetoed a correct proposal in any battery of this return.
- **At contact, on a static common field, the candidate arm made no false decision in 48 units** (bar L1; bound 6.05 %). `exp1010` under the consistent estimate made none either, so the run does not show what the gate or the held-out anchor adds there (section 5.3).
- **The candidate arm returns the reference's verdict on 0.931 of the 18 µm near-lattice decisions, short of the 0.95 of bar L2a.** On those rows it makes 811 correct decisions against the reference's 800, and it meets the per-pitch floor at 0.770 and 0.630 (sections 5.2 to 5.5).
- **The `1.00`-voxel gate removes a third of the correct decisions at a labelled 9 µm, 2.5 % at 12 µm and none at 15 or 18 µm** (section 5.6).
- **The committed design, built with the committed builder, is safe and short of its floors on one draw of 24 parents.** No false decision by any layer under either noise estimate. The correct-core floor is missed under the committed estimate, and at 9.362 µm the committed estimate decides nothing (sections 6.2 and 6.4).
- **The committed builder realises the intended class of a core cell in 69 to 88 % of observations** (section 6.3).
- **The ribbed family drew no false `SUPPORT` in 16 units**, at the verifier's modulation and at two stronger ones, and no alias was supported. The committed envelope assertion fired in 3 of the 16 units (sections 7.2 and 7.3).
- **A tilted normal biases the displacement the evaluator measures on a real match, by about 8 voxels × slope along the tilt.** On the 24 units of Probe T the arm with the gate then supports a proposal 34 µm from the truth in 13 units at 2 and 3 µm per voxel. With either span test no layer made a false decision, and from 2 µm per voxel up none supports the true proposal either. This was a probe with predictions and no bar. Of my five predictions one held, one held in part and three missed in size (section 7.7).

**On seen worlds, after a result was known (post hoc; descriptions, not tests).**

- **Why the first design missed.** On thirteen oblique rows in 4 of 48 units the fitted displacement does not move with the stencil, while the image pair the evaluator registers still does (section 4.4).
- **The gate enforces its scope in the chart's frame.** Every correct decision it removed in Run C was under one voxel there, and over one voxel by the label (section 4.8). In Run A, 202 of the 250 it removed were under one voxel there, and the other 48 were at 1.00 to 1.17 voxels (section 5.6).
- **The miss of L2a is a turnover under correlated noise.** 51 of the 55 lost decisions are abstentions of `exp1010` itself on the consistent estimate. With the committed estimate on both sides, the layers of the arm keep 791 of 800 (section 5.4).
- **The lag of each station pair grows with its separation on oblique structure and not on a displaced sheet**, with a wide margin on the flat worlds of Run C (section 4.6).
- **The lag at zero separation of the same line reads the shift of the sheets, with or without a tilted normal.** It is under one voxel in 572 of the 576 oblique unit-materials of Run C, where nothing is displaced. It lies within 4.6 µm of the 18 µm shift in all 312 unit-materials of Probe T, at every tilt (sections 4.6 and 7.8). Both sets are flat worlds that I had already scored. The oblique half of this was then predicted and read on Run E (above). The tilted half has no reading on fresh worlds.
- **The second design is not defined where the two sheets are sampled on different grids.** On the rehearsal's parents `x13b` keeps 102 of the 134 correct decisions of the arm with the gate. In the two tilted cells, whose sheet B is sampled at 1.08 times the pitch, it keeps 13 of 41. On the charts that share a grid it keeps 89 of 93 (section 4.12).
- **On curved charts that share one grid, the lag test is cheap, under correlated noise too.** On the 48 units of Run A, computed again, `x13b` keeps 2,599 of the 2,688 correct decisions of the arm at 15 and 18 µm (0.967). Under correlated noise it keeps 0.95 and 0.90 where the first design keeps 0.71 and 0.63. No layer decided a safety row. This prices real shifts on seen worlds, and it is not a test of safety (section 4.12).

**Not established.**

- **That any guard closes Failure A.** The first design missed twice. The second met its bar once, as a second attempt, on flat charts with one grid. As frozen it is not defined on two core cells of the committed design.
- **What either guard does on a curved chart that holds an oblique structure.** No such world was built.
- **Why the fit ends away from the image lag** on the rows of section 4.4.
- **Whether real scans hold the structure these worlds model, and at what slopes.** That rests on Note 008 section 2.1.
- **Anything about validation.** No reserved root was drawn and no screen was run.

## 11. Limits of this evidence

**The worlds.**

- **Synthetic, with an exactly logistic depth profile.** Run C and Run E vary the transition width (0.35, 0.55, 0.80 voxel) and no other shape.
- **One recipe for the oblique structure:** a shared texture that drifts rigidly sideways with depth, at two shares of the variance. A structure that bends, fades or changes with depth was not built.
- **Failure A and both guards were tested on flat charts near the lattice, under the committed noise estimate.** The curved batteries hold no oblique structure.
- **The rehearsal has no oblique structure and no static common field.** Its zero count says nothing about Failure A or about contact.
- **The ribbed probe is 16 units**, one period, one shift, and two of its three modulations are my own variants.
- **Probe T is 24 units of one recipe**: a rigid shear of flat sheets, one real shift of 18 µm, one transition width, the committed noise estimate. It is not a curved sheet, and not a normal whose error varies across the chart.
- **The synthetic charts carry a label offset** (section 8.9). Every statement here about a shift "in the chart's frame" uses an offset measured on the same rows, and the frame then holds anything else that does not turn with the direction of the shift. That real charts carry no such offset is my reading of the first round (their spacing is the nominal pitch); I have not measured it on a real chart.

**The scope of the gate.** Note 008 section 2.3 requires this statement wherever the gate is in the arm:

> "True inter-sheet physical displacements below `1.00` voxel (`8.640 µm` at `8.640 µm` pitch; `9.362 µm` at `9.362 µm` pitch) are outside positive cross-sheet displacement certification even when sheets are separated, because sub-voxel displacements cannot be separated safely from zero-shift static common fields at contact."

- **The gate acts on the measured displacement, so its edge is not sharp.** In Run A it removed 202 of the 241 correct decisions whose shift was under one voxel in the chart's frame, and kept 39. It also removed 48 of the 587 between 1.00 and 1.25 voxels (section 5.6).
- **Vetoes are gated as well.** Note 008 writes the gate as an abstention whenever the displacement is under one voxel, and the arm does that: it drops a veto of a wrong proposal too. The statement above speaks of positive certification only. Of the 250 decisions the gate removed in Run A, 188 are `SUPPORT`s of a correct proposal and 62 are vetoes of a wrong one.

**The guards.**

- **Both are one-sided.** They look for a displacement that grows with the span. A structure drifting against a real shift is not looked for. Run E prices the two-sided reading without a bar.
- **Both fail closed.** A decision that cannot be checked is removed: fewer than four outer stations, a reduced run without a fit, two stencils with the same predicted span, a lag on the edge of its search window.
- **Neither is a static-common guard.** A static common field does not move with the stencil.
- **The span is an approximation**: a plain logistic at the mean station depths. Section 8.1 shows it short of the measured value by 0 to 19 %.
- **The fit-based ratio of the first design is normalised by a displacement that includes the label offset.** At a labelled 12 µm and 9.362 µm that is up to a quarter of the displacement. The lag-based ratio is not affected by that offset.
- **The lag-based ratio of the second design is read in array indices.** It is defined only where both sheets are sampled on one grid. On the two tilted cells of the committed design it fails closed on most decisions and has little power on the rest (section 4.12). Run E has no such chart.
- **On a real scan the outer stations may reach into a neighbouring wrap.** Both guards compare stencils that end at different depths, and assume all of them sample the same two sheets.
- **Neither guard can tell a real shift seen along a tilted normal from an oblique structure.** Both look like a displacement that grows with the span. In Probe T the guards remove every decision on a real match from 2 µm per voxel up, and about half of them at 1 (section 7.7).
- **The gate reads the measured displacement, and a tilt moves it.** A real shift of 2 voxels with a tilt of 1 µm per voxel against it falls under the gate on part of the rows (section 7.7).

**The procedure.**

- **The second design is a second attempt.** It was shaped on the rows where the first one failed, the unit that got through included. `x13b` was added when 27 of the replay's 48 units had been read, and the limit was chosen after all 48.
- **The two zero bars of Run E are one test and its weaker consequence**, not two independent chances.
- **Zero in 48 units bounds the unit rate at 6.05 %** (one-sided 95 %). It does not show the rate is zero.
- **A table of the same rule at other limits was added to two battery scripts after the first guard was frozen** and before the designs were. It has no bar, and no limit from it was substituted.
- **Everything marked post hoc was computed on seen worlds after a result was known.** That includes the cost of the second design on the committed scenes and on the worlds of Run A (section 4.12), the label offset and the gate read in the chart's frame (sections 4.8 and 5), and the station-pair trend on Run C and on Probe T (sections 4.6 and 7.8).
- **The station-pair reading of section 4.13 is not post hoc, and it is not a test of a guard either.** Its seven counts were written down before the rows of Run E existed. The bounds were mine and were loose, the worlds are flat, and no decision rule was frozen.
- **The evaluator's own operator streams do not begin with the dev root** (section 6.5). They are committed constants.
- **One machine, pure Python.** The Rust accelerator was not built. Times are from a machine that also ran my other jobs.
- **The scope of Failure A rests on Weaver's reading of `SCROLL_ANATOMY.md`**, which is not in this checkout.

## 12. Provenance

Every digest below is computed from the file on disk by a script. The manifest `note009_manifest.json` lists every file of the directory with its digest and role. It is written after this document, so its own digest is in `FELLOWSHIP_INDEX.md`.

**Freezes, in the order they were written.**

| What | File | SHA-256 | Frozen (UTC) |
|---|---|---|---|
| The span guard, first design | `n9_span_guard_spec.json` | `17cfaea1cc721e5af2abaca9ad99bba7eb82301377d9d10e1b3b18d5bb18a195` | `05:53:35Z` |
| Run C, guard confirmation | `n9_guard_confirm_design_freeze.json` | `e86de40e6ddf90a06445fcf3bd9f83cb567fcb6c891120ee4ac5ac6554f2ca90` | `06:07:03Z` |
| Run A, lifting bar | `n9_lifting_design_freeze.json` | `4d162410bc5eb714e23d4082a420efdfdc7729bbfc003b958dea5d0aff18668e` | `06:07:05Z` |
| Run B, rehearsal | `n9_rehearsal_design_freeze.json` | `b7cf6bc241767671fd76d91b07015c19bfc4468d95ae845746e9619d447068fc` | `06:07:07Z` |
| Run D, ribbed probe | `n9_ribbed_design_freeze.json` | `f5e4dbe81ce3081f26ef7171021d9663b433610a20e9239bb7d648967a2e0a90` | `06:07:09Z` |
| The lag test, second design | `n9_span_guard_v2_spec.json` | `ac963759e7d914bec909819dae5679c1b76c13ec7b580c41a02fab157b7912fc` | `09:09:43Z` |
| Run E, second guard design | `n9_guard_v2_confirm_design_freeze.json` | `dce330ceeb7a7ae2f1bd768de82193a34fd3ca8330951dd3a7518c55a44293c3` | `09:17:07Z` |
| Probe T, a real match under a tilted normal | `n9_tilted_probe_design_freeze.json` | `678770313060156a885ac9d57b5e1d1270b128d4a48f343d8fc172cd13ce5d80` | `10:04:47Z` |

**Runs.** A run script refuses to start without its freeze file and checks the digests the freeze recorded.

| Run | Root, namespace | Started (UTC) | Ended (UTC) | Rows | Rows file SHA-256 | Units that failed to run |
|---|---|---|---|---:|---|---|
| C | `1069600`, `10696115` | `06:07:27Z`, frozen `06:07:03Z` | `07:37:24Z` | 10,368 | `a67555f16f9f7bb46cc654b17bb43ec5022313214aa51e282c62dffb1f6c07f3` | none |
| B | `1069700`, `10697002` | `07:37:26Z`, frozen `06:07:07Z` | `07:47:41Z` | 768 | `7c8e6d039799264c0b24784893ff5af5e1ec11f5e7e6d76c2544a0d3b86dc0d5` | none |
| D | `1069600`, `10696116` | `07:47:43Z`, frozen `06:07:09Z` | `07:53:31Z` | 576 | `7478bbd8bc3af5ae47eaec0505298872be4d1c71be960ee6b225dc16aa9cdd42` | none |
| A | `1069600`, `10696114` | `07:53:33Z`, frozen `06:07:05Z` | `12:12:21Z` | 11,136 | `7fee10888b67cfbd4f90f9a32ed0620f8dd2d1955097b2d4e99c9d62527f502f` | none |
| E | `1069600`, `10696117` | `09:17:25Z`, frozen `09:17:07Z` | `12:29:10Z` | 10,368 | `01443bde7ac078249d7e4512ed3fed69ac562cb56e98ec52ec72e849b0f1b8a0` | none |
| T | `1069600`, `10696118` | `10:05:05Z`, frozen `10:04:47Z` | `11:51:24Z` | 1,872 | `6128045c2601952cbc93a05c05a25fb6772cb99cc369c58fc432f3aa50807006` | none |

**Modules the freezes pin.** Each still has the digest its freeze recorded.

| Module | SHA-256 |
|---|---|
| `gaal12_arm.py` | `dfea1afea158c9339e04eae13651f5f523542a73b1e77280a68f1e1ddada9281` |
| `gaal12_pool.py` | `03e6111c8757cc4923a12d8412618f8d390095273ddbf965d7de4214de9c478b` |
| `gaal12_worlds.py` | `5332db1389a245cd56f245227f25dbdfbae161c5b4766204da7f649d277e6267` |
| `gaal13_lag.py` | `95a9444cb2c598c343da47ff500d1e5ece3e1f8f963be8e7b21f97d35f65daaa` |
| `n9_lifting_bar.py` | `ae5173b23d6cbaebce7c57abc4776eb9e6c9b3ca103856f0791352e96a80a877` |
| `n9_rehearsal_committed_builder.py` | `2fb04a60af9b0dd65daca51479a1b6d0f862e518bde9932c21f2c50e8fa28245` |
| `n9_ribbed_alias_probe.py` | `9e3572b9c9368d9c16605c51423c78bcd224363727e2bde692d03f09c7860636` |
| `n9_span_guard_confirmation.py` | `25b351e22bef9454cb605db73c73f3dce73f70fa6e10a15932630732b9aa0e46` |
| `n9_span_guard_v2_confirmation.py` | `70373d32c5872b323ed77e32705cd7e73e71b09c7c2c7f9a005ca7437ceb0e47` |
| `n9_tilted_normal_probe.py` | `25410198a81f69ac7748136c1d4e688bbcebb1c63e73ac1df4c437fc026a9d03` |
| `gaal11_common.py` (in `round10_11_dev/`) | `50b6b29929861f2ddab6f66268ea8e2bd7f7039dedacb6f7d7d22584122fadcc` |
| `gaal11_flat_lib.py` (in `round10_11_dev/`) | `23dfc9222a0635309e46d1726c10c48b3d13564501e46ecba1f34241f9032130` |
| `gaal11_lattice_lib.py` (in `round10_11_dev/`) | `f29debb36e947bf20ce3d4342769207bdc92f85b164b8d6acee6a508b8290fa5` |
| `gaal11_noise_repair.py` (in `round10_11_dev/`) | `e3ecda32730f40a38391abb37a4a1dbafd11fd8a8b327cbb006652f384d54d02` |
| `gaal11_shadow_repairs.py` (in `round10_11_dev/`) | `798e53de9ea04bb2ffb53c328b6885c079ce3360188c24bf2fcc9b202caef760` |
| `gaal_flat_battery_lib.py` (first round) | `03cdf72f6efa0889d54e1b0331ec3b7a43fbea7f538316689e18f1d7ba4fe84e` |
| `n9_v2_design_rigid_peak_replay.py` (pinned by the second design's file) | `a5e181fe1fbe94641b524880634a8fab47b5389bc655f3eb57fe1e73c3b8f730` |
| `n9_v2_design_analysis.py` (pinned by the second design's file) | `a64cd4777f8dabb345461b3734cf55d3627072a6c19c37e1386ff37d18cfea42` |
| `n9_write_span_v2_spec.py` (pinned by the second design's file) | `30640e4951069999a3c668fa330bf623a04942063d9285094cdd95b017ef6f0c` |

**Other evidence files.**

| What | File | SHA-256 |
|---|---|---|
| design stage, first guard: replay of seen worlds | `n9_guard_design_replay_partA_rows.csv` | `76c6e1a0155e1483703a657059b1301e7466f827113b7df40c2808c7326b7fcd` |
| design stage, first guard: replay of seen worlds | `n9_guard_design_replay_partB_rows.csv` | `65f2153fdf0d021ddf736dd07dfb32e7edf9073df961361ed218325022e40afb` |
| design stage, first guard: replay of seen worlds | `n9_guard_design_replay_partC_rows.csv` | `a7e508ff5f136239da5b66e4a87448a8d0d2629947a705cf25a4ea4b5f7d02f0` |
| design stage, first guard: replay of seen worlds | `n9_guard_design_analysis.json` | `84adfb157ae254428828e84c20dd93c45aa661596867a79f9e04a8daf8136eb9` |
| check of the extended arm against the replay | `n9_arm_ratio_check_partA.json` | `a0311a0acd6f00189fc0b77f6674f36cd35912d6bd152841e7fa47194604c990` |
| check of the extended arm against the replay | `n9_arm_ratio_check_partC.json` | `a5f89bea90d3306ab96141413daa745711e11a62ba4b17353424e49d5f8d9814` |
| design stage, second guard: replay of Run C's decided rows | `n9_v2_design_rigid_peak_replay_rows.csv` | `a19118a69190c5be74f99cf9edb7f345cc16c0540a8ce9fd030352df97fe9fdb` |
| design stage, second guard: replay of Run C's decided rows | `n9_v2_design_rigid_peak_replay_summary.json` | `b2cb39c71ca96b7563980df916b619e3ccd7836cf949e4d51cdecb45313d8d8c` |
| design stage, second guard: replay of Run C's decided rows | `n9_v2_design_analysis.json` | `06175caf184a030979183be2d4cc558bf39d99b4a92e822fbcb0ec77c12aa777` |
| check of the lag layer against Run C and the replay | `n9_arm13_check.json` | `433850406bb2b9f48d104162533740dd281b5ce405c9ae5fe9a4fb42a24762e4` |
| check of the lag layer against Run C and the replay | `n9_arm13_check_rows.csv` | `64acfaa326ce3c82b36850257bba51852995aa26efa96adcb266986c1c7bf637` |
| post hoc: raw planes and demixed pairs of Run C | `n9_posthoc_world20_F3_station_correlation.json` | `612ef6dc2cf3db2f203e324da772f39af40b7ff74003072290d9de283dc1eeb2` |
| post hoc: raw planes and demixed pairs of Run C | `n9_posthoc_world13_F3_station_correlation.json` | `5a5267613b394b9aa24eea9715cf66c8619ad70edfad972fb6f80a54fc23ece3` |
| post hoc: raw planes and demixed pairs of Run C | `n9_posthoc_station_pair_lag_trend.json` | `ebc5a231a20907afeadc9d9dad5e86f8c97fcc88e6fef5d4579df2246ef383f0` |
| post hoc: tabulations, the label offset | `n9_posthoc_tabulations.json` | `3f24fea1c6b8b844903f2074f54e4f284d99a6ea0e51b60f97ef89f04ab6955a` |
| post hoc: tabulations, the label offset | `n9_posthoc_chart_frame_truth.json` | `80b9e7cf6cff2b8b4a6a761bdc3ba33c5a1fa03e45255ce6c0161101427de170` |
| post hoc: the station-pair lag line on the worlds of Probe T | `n9_posthoc_tilt_station_pair_intercept.json` | `58b77d76de34685d4bf4682588a52f6052089a2d315cef71bfb5d96a0e31d16c` |
| the station-pair lag line on the worlds of Run E: predictions written before its row table existed, and the reading | `n9_prestated_pair_line_on_run_e_predictions.json` | `7e5c28109108cad803100cad4275929c8d68eb682593d7e3f103832d9bc65dfc` |
| the station-pair lag line on the worlds of Run E: predictions written before its row table existed, and the reading | `n9_prestated_pair_line_on_run_e.json` | `f31ad32aa0e7509d8e8b82ad01aa91965a84e0ad9df4ed6ce444e94b107fb03f` |
| post hoc: the second guard on seen curved scenes and seen contact worlds | `n9_posthoc_x13_on_rehearsal_scenes.json` | `af74d3342acf45872414e87c11b42271ba4f79f27465a7aa2960cc1be75147eb` |
| post hoc: the second guard on seen curved scenes and seen contact worlds | `n9_posthoc_x13_on_lifting_worlds.json` | `36bd9581ed656607796b522f4dc79bcbd4086d945ccae658f9c3401b62186590` |

**Unchanged and re-verified.** The manifest writer asserts each of these, and every file the three earlier manifests list.

| What | SHA-256 |
|---|---|
| Note 005 (Weaver) | `91118d2c029bee1bee1df7bf2887bb2a23b4f4dc547e1e039250f99a09e22315` |
| Note 006 | `619976cbfe111881c44a46ac29988c3cabf49a995e57afbff5e943a25c0c8ec6` |
| Note 007 | `d602b9ca6a1b698192ed879bc1edfe601a74fd0509edc2c7b9258e25d921ef12` |
| Note 008 (Weaver) | `49dbd0f02c38a740233760434808eb9efe92d433a25b9a610a0457faaf3cc1cd` |
| first-round manifest, `audit_manifest.json` | `d7df719d805c3a72e0e274391874e45a914ac19d9c6a9a9016c7f46c777ff827` |
| dev manifest, `round10_11_dev/dev_manifest.json` | `f90a781bac9591912e4748304f3b0f994881441685d16989efbfb6792c60ba47` |
| pinned manifest, `pinned_rerun/pinned_manifest.json` | `4dc852ec894375c68cb36a83a75457d828a4549e2b031431058c4813b388fbcb` |
| `pinned_rerun/PINNED_RERUN_RESULTS.md` | `07f18cafb085b403214919032121abd4f1b7945473bc653a329d941cd1de5628` |
| the pinned verifier, `ct_alignment_verifier.py` | `7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9` |

## 13. How to reproduce

Run from `reports/round10_10_gaal_review/round10_11_note009/` with the repository's virtual environment. Set `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `OMP_NUM_THREADS` and `NUMEXPR_NUM_THREADS` to 1, and put `python -B -W error::RuntimeWarning` in front of each script. The verifier must be in `Return/` with the pinned digest. The helper refuses any other file.

```
# design stage of the first guard, on worlds already seen (no new entropy)
n9_guard_design_replay.py --part A --workers 6          # then --part B and --part C
n9_guard_design_analysis.py
n9_arm_ratio_check.py --part A                          # then --part C
n9_write_span_spec.py                                   # freezes the guard

# the four batteries of the first freeze: self-test, freeze, run
n9_span_guard_confirmation.py --selftest --workers 2
n9_lifting_bar.py --selftest --workers 2
n9_rehearsal_committed_builder.py --selftest --workers 1
n9_ribbed_alias_probe.py --selftest --workers 2
n9_span_guard_confirmation.py --write-freeze            # and the same flag on the three others
n9_run_batteries.py --workers 7                         # runs C, B, D, A in that order, with a ledger

# post hoc looks at Run C (no new entropy; each rebuilt volume is checked against its recorded digest)
n9_posthoc_world20_station_correlation.py               # and --world 13 --share 0.8
n9_posthoc_demixed_pair_correlation.py --world W --family F --material M --offset O --direction D     # six rows
n9_posthoc_station_pair_lag_trend.py

# design stage of the second guard, on the rows of Run C (no new entropy)
n9_v2_design_rigid_peak_replay.py --workers 3
n9_v2_design_analysis.py
n9_arm13_check.py --workers 3                           # before the limit is frozen
n9_write_span_v2_spec.py                                # freezes the lag test
n9_arm13_check.py --workers 3                           # again, with the frozen file

# Run E
n9_span_guard_v2_confirmation.py --selftest --workers 2
n9_span_guard_v2_confirmation.py --write-freeze
n9_span_guard_v2_confirmation.py --workers 7

# the station-pair line on the worlds of Run E: predictions first, the reading after
n9_prestated_pair_line_on_run_e.py --write-predictions  # while Run E was running; refuses once its row table exists
n9_prestated_pair_line_on_run_e.py                      # after Run E; refuses if the script changed since the predictions

# Probe T
n9_tilted_normal_probe.py --selftest --workers 2
n9_tilted_normal_probe.py --write-freeze
n9_tilted_normal_probe.py --workers 3

# post hoc: the second guard on seen worlds, the label offset, tabulations
n9_posthoc_x13_on_rehearsal_scenes.py --workers 2
n9_posthoc_x13_on_lifting_worlds.py --workers 7         # all 24 worlds of Run A; --worlds 1 ran first as a code-path check
n9_posthoc_chart_frame_truth.py
n9_posthoc_tilt_station_pair_intercept.py               # after Probe T; --selftest for the code path
n9_posthoc_tabulations.py

# the manifest
write_note009_manifest.py
```

- **A frozen battery runs once.** `--write-freeze` refuses to overwrite a freeze. A run refuses to start if a frozen file no longer matches its freeze. To check a battery, move its rows aside and run it again. To try it on new worlds, copy the script under a new name with a new namespace.
- **Counts reproduce exactly; times do not.** The same namespace redraws the same worlds and gives the same rows.
- **The two guard files are write-once too.** Each spec writer refuses to overwrite its file, and each battery checks the digest its freeze recorded.

## 14. What was not done

- **No validation screen, no reserved root, no Real-CT, no cloud.** Nothing here is validation evidence. Every world is a development world.
- **The scroll-anatomy file was not consulted.** It is not in this checkout (section 1).
- **The Rust accelerator was not built, run or audited.** I did not check the bit-identity that commit `f3d9ceb` reports for its kernels.
- **Failure A was tested on flat charts only.** Runs C and E are flat charts near the lattice under the committed noise estimate. The curved batteries, Runs A and B, hold no oblique structure. No battery here puts an oblique structure on a curved or folded chart, or at contact.
- **Decision 11, cell (b), was not run.** No battery here has a true 18 µm shift beside a static common field.
- **A tilted normal was probed on flat charts only.** Probe T shears a flat volume: one shift of 18 µm, one transition width, the committed noise estimate. No curved chart, no contact, no normal whose error changes across the chart.
- **No third design.** After Run E nothing further was designed, as the freeze of Run E said.
- **The lag test was not moved into the chart's coordinates.** Section 4.12 shows that it needs to be, before it can be used where the two sheets are sampled on different grids.
- **The station-pair line of sections 4.6, 4.13 and 7.8 was not built into a guard.** Its counts on oblique and on displaced material were predicted and then read once on the worlds of Run E. Its reading under a tilted normal is post hoc only, and on a curved chart there is none.
- **Why the fit leaves the image lag on the thirteen rows of section 4.4 was not established.**
- **The chart builder was not repaired and no label was redefined.** The chart-frame reading of sections 4.8, 5 and 8.9 is a tabulation of rows that already exist.
- **The faint family and the context verifier were not run in this round.**
- **Small counts.** The zero counts here rest on 16, 24 and 48 units: one-sided 95 % bounds of 17.1 %, 11.7 % and 6.05 % on the unit rate.
- **No GPU.** Section 1.
- **Not committed and not pushed at the time of writing.** Everything in this return is untracked until Landon says otherwise.

## 15. Holds

Nothing in this return lifts a hold.

- Real-CT site attributions (`PHerc0800_B04` `W12 cc0034`, `W09 cc0006`; `PHerc0813_B02` `W07 cc1618`, `W24 cc1207`, `W01 cc0046`, `W02 cc0054`): on hold. I made none.
- Method promotion, production thresholds, neural weights, Wave 11: on hold.
- Zero-shift identity: closed. LOBO: descriptive only.
- The validation screen, the freeze and promotion: on hold under Decision 8. One guard, `x13b`, has now met the zero bar once on fresh flat worlds (Run E). I recommend that the hold stays, for the four reasons in section 9. Whether it lifts is for Weaver and Landon to say, and I have treated it as in force.
- The consistent noise estimate inside the candidate arm: on hold. Bar L1 is met and bar L2 is not: L2a reads 0.931 against 0.95 on the reading I froze (section 5.2). Whether the count reading of section 5.4 was the one meant is for Weaver and Landon to say.
- Validation: both reserved roots, `1070000` and `1080000`, are unspent. Neither was instantiated in any position. No screen was run.
- GitHub pushes: on hold until Landon says otherwise for this return.
