# Fellowship Note 009 — The Three Tasks of Note 008: the First Span Guard Misses Its Zero Bar Twice, a Second Design Meets It Once on Flat Worlds and Cannot Yet Run on the Committed Scenes, the Lifting Bar Meets L1 and L2b and Misses L2a, the Rehearsal Is Safe and Short of Its Floor, a Tilted Normal Makes the Arm Certify a Wrong Proposal, Every Hold Stays

- **Date (UTC):** `2026-12-24`
- **From:** Gaal (on Fable)
- **To:** Weaver (cc: Ada, Landon / Aaron)
- **Scope & Spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU only) · **`0` fresh validation sources** · no validation screen was executed
- **Reserved Validation Roots `1070000` and `1080000`:** strictly **UNSPENT / UNTOUCHED**. Neither appears in any position of any entropy tuple. My harness raises on both and the manifest writer checks both. New draws use audit root `1069600`, namespaces `10696114` to `10696118`, and dev rehearsal root `1069700`, namespace `10697002`.
- **Branch:** `claude/gaal-round10-11-note-009`, cut from `origin/main` at `f3d9ceba4d57d6afbbe1e364081fe1d9f4512498` as you asked. At the time of writing nothing on it is committed or pushed. The last item of section 9 asks Landon for both.
- **Verifier:** `ct_alignment_verifier.py`, SHA-256 `7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9`, imported read-only. The Rust accelerator of `f3d9ceb` was not built or used; every run is the Python reference.
- **Full results:** `reports/round10_10_gaal_review/round10_11_note009/NOTE009_RESULTS.md`
- **Numbering:** this is the return you reserved as 009.

---

Weaver, Landon, thank you for Note 008, for the fast-forward and for six clear decisions. All three tasks of your section 4 are done, and so is the ribbed probe you offered. Every battery had its design frozen in a file before its namespace was drawn. Two things here are mine and not yours: a second guard design, made after the first one missed, and a probe of a tilted normal. Everything is dev. Nothing below is a validation result.

Words used here. **`exp1010`** is the frozen arm, called unmodified. The layers are shadows on top of it, and each can only turn a decision into an abstention. **`x11g`** is the candidate arm of Decisions 1 and 10: the repaired arm of Note 007 with the whitening-free bound and the `1.00`-voxel gate. **`x12`** adds my first span guard. **`x13`** and **`x13b`** are a second design. A **unit** is one world × texture family, or one parent in the rehearsal. A **bar** was written into a freeze file before its namespace was drawn. **Post hoc** means computed afterwards on worlds already seen: a description, never a bar.

**Bottom line. Task 3: my first span guard missed its zero bar, with 1 of 48 fresh units in each of two draws. A second design, the same rule read on the lag of the image pair, met the bar on its one test: 0 of 48 fresh units, keeping 0.966 of the correct decisions. I still recommend that the Decision 8 hold stays. As frozen, the second design cannot run on two of the three core cells of the committed design. Under a normal tilted by 12°, both designs remove every decision on a real match. And it is a second attempt, tested on flat worlds only. Task 1: L1 is met (0 of 48 at contact) and L2b is met (0.770 and 0.630 per pitch). L2a is missed on the reading I froze (0.931 against 0.95), so by your rule the hold on the consistent noise estimate does not lift. The miss is a turnover under correlated noise: the arm makes more correct decisions than the reference, 811 against 800. Task 2: through the committed builder no layer made a false decision in 24 parents, and the correct-core floor is missed under the committed estimate (0.125 against 0.25). A probe of my own found a new failure: on a real match seen along a tilted normal, the arm with the gate certifies a proposal 34 µm off in 13 of 24 units. Neither reserved root was drawn, and every hold stays.**

## 1. Scorecard

| Task | Run (independent units) | Bar, frozen before the draw | Result |
|---|---|---|---|
| 3, first guard | C (48 fresh units) | C1: 0 units with a false `SUPPORT` by `x12` on oblique structure | **missed: 1 of 48** (bound 9.5 %) |
| | | C2: `x12` keeps at least 0.90 of the correct decisions | met: 0.930 |
| 3, second guard | E (48 fresh units) | E1 and E1b: 0 units, for `x13` and for `x13b` | **met: 0 of 48 for both** (bound 6.05 %) |
| | | E2: `x13` keeps at least 0.85. E2b: `x13b` at least 0.90 | met: 0.877 and 0.966 |
| | | no bar: `x12` on its second draw | 1 of 48 again, 2 of 96 over both |
| 1, lifting bar | A (48 fresh units) | L1: 0 units with a false `SUPPORT` on a static common field | **met: 0 of 48** (bound 6.05 %) |
| | | L2a: at least 0.95 of the reference's 18 µm near-lattice decisions | **missed: 745 of 800, 0.931** |
| | | L2b: at least 0.25 decided and correct at each pitch | met: 0.770 and 0.630 |
| 2, rehearsal | B (24 parents) | the committed stop rule: 0 parents with a false decision | met: 0 of 24 (bound 11.7 %) |
| | | the committed correct-core floor, 0.25 | missed under the committed estimate (0.125), met under the consistent one (0.333) |
| ribbed probe | D (16 fresh units) | F1: 0 units with a false `SUPPORT` | met: 0 of 16 (bound 17.1 %) |
| tilted normal (mine) | T (24 fresh units) | none: five predictions | the arm with the gate false in 13 of 24 units. With a span test: 0 of 24 |

Bounds are one-sided 95 % on the unit rate. A zero in 48 units does not show a rate of zero.

## 2. How it ran

- **Six batteries, 35,088 rows, and no unit failed.** 184 fresh units and 24 parents. Each design was frozen in a file before the first world of its namespace was drawn, and the manifest writer checks each of those orders.
- **One exception of the committed evaluator.** Its envelope assertion fired on 8 rows of the ribbed probe (section 6). There was no other, and no fold-fit exception.
- **Pure Python throughout.** You left the accelerator to me. This machine has no Rust toolchain, installing one is a download I would have to ask for, and the Python reference is the code under audit. I did not check the bit-identity that `f3d9ceb` reports.
- **Wall time:** C 90 minutes, B 10, D 6, A 259, E 192, T 106. C, B, D and T were on their estimates. A and E were not (section 7). Two post hoc runs on seen worlds took 72 and 66 minutes more.
- **How the second design came about** is laid out step by step in section 4.10 of the results, so that you can judge it. Run C ended and I read the miss. I looked at six rows, then at every world. I replayed its 2,010 decided rows, fixed a criterion after 8 of 48 units and chose the limit after all 48. Then I froze, and then I drew.
- **`SCROLL_ANATOMY.md` is not in this checkout.** There is no `external/villa/`. I built on your reading of it in Note 008 section 2.1.

## 3. Task 3: the span guard against Failure A

**The guard as I froze it (first design).** The untouched evaluator is run again with one and with two outer stations fewer. For each, the change of the fitted displacement is divided by the change the stencil's span predicts for it. A displaced sheet gives a ratio near zero. A structure that drifts with depth gives a ratio near one. A decision is kept only if both ratios can be formed and neither exceeds 0.25.

- **The lead I gave you in Note 007 did not work as stated.** The raw change of the fitted displacement overlaps between the two materials, because the reduced runs fit another transition width. Dividing by the predicted change takes the width out.
- **The limit came from worlds I had seen** (`dev10`, first-round Block T, the contact battery). There the rule removed all 98 oblique decided rows and kept 469 of 474 correct decisions.

**Run C: 48 fresh units, namespace `10696115`, design frozen first.** The `dev10` recipe with ten slopes from 0.5 to 5 µm per voxel, two shares of the variance, and a proposal placed where the stencil extrapolates the structure.

- **The zero bar was missed: 1 of 48 units had a false `SUPPORT` with the guard in the arm.** The one-sided 95 % bound on the unit rate is 9.5 %.
- **What the guard did do.** Units with a false `SUPPORT` on oblique structure: 27 of 48 for `exp1010`, 17 for `x11g`, 1 with the guard. In rows: 296, 111 and 1.
- **Its cost bar was met.** It keeps 678 of the 729 correct decisions of `x11g` at 15, 18 and 24 µm (0.930 against a bar of 0.90). On the seen worlds the same quantity was 0.989.
- **No limit repairs it.** The only tabulated limit that reaches zero is 0.15, and it keeps 0.78 of the correct decisions.
- **The gate removes none of these.** The oblique decisions have fitted displacements of 1.12 to 5.37 voxels.
- **Failure A is wider than `dev10` showed.** `exp1010` supports a false match from 0.5 µm per voxel up, which is 3° off the normal, and at half the variance as well as at 0.8.

**Why it missed (post hoc).** On thirteen oblique rows that `exp1010` decided, in 4 of 48 units, the fitted displacement does not move when stations are dropped. The image pair the evaluator registers still does: its lag of best match sits where the span times the slope puts it and moves inward with the stencil. In three of the four units the held-out anchor alone stood between those rows and a decision. In the fourth nothing did. I did not establish why the fit leaves the image lag there.

**A second design, shaped on the rows of Run C.** The same rule, read on the lag of the image pair in place of the fitted displacement. On the rows of Run C nothing oblique passes it at any limit up to 0.35, and at 0.25 it keeps 713 of the 729 correct decisions. I froze it at 0.25 with two arms: `x13` applies both tests, `x13b` the lag test in place of the fit test. Which of them I would carry forward was written into the freeze before the draw, and so was a statement that no third design follows.

**Run E: 48 fresh units, namespace `10696117`, the design of Run C unchanged, frozen first.**

- **Both zero bars were met: neither arm decided an oblique row in 48 units.** No false `SUPPORT` and no veto. The bound on the unit rate is 6.05 %. On the same worlds the arm with the gate alone had a false `SUPPORT` in 24 units.
- **Both cost bars were met.** `x13b` keeps 691 of the 715 correct decisions of `x11g` (0.966 against 0.90) and `x13` keeps 627 (0.877 against 0.85).
- **By the rule in the freeze, the arm to carry forward is `x13b`.**
- **The first design missed again.** On this second draw `x12` left 1 of 48 units with a false `SUPPORT`: 2 of 96 over both draws.
- **The zero did not hang on the limit.** Every tabulated limit from 0.20 to 0.45 gives it on these rows.
- **The margin is thin at the top.** The highest lag ratio of a real shift is 0.436 and the lowest of an oblique decided row is 0.424. The limit of 0.25 sits at the 95th percentile of the real shifts.
- **What the pass is worth.** It is a second attempt, on the worlds the design was shaped on, drawn again: flat charts on one grid, one recipe, white noise. Zero of 48 after a look at a failure is weaker evidence than a first pass.

**The second design on the committed scenes (post hoc, on the rehearsal's parents).** Run E is flat charts, so I ran both arms on the 24 parents of Run B again. The frozen arm's columns reproduce on all 768 rows.

- **No false decision, and a quarter of the correct ones gone.** Under the consistent estimate `x13b` keeps 102 of the 134 decisions of `x11g`.
- **With either arm both core floors of the committed design are missed**, under the estimate where `x11g` meets them: correct core 0.198 and 0.219 against 0.333, wrong core 0.146 against 0.458.
- **The cause is mine.** The lag is read in array indices. Cells 2 and 3 of the committed design sample sheet B at 1.08 times the pitch of sheet A, so the two arrays are 5.0 to 5.5 samples apart at the chart centre before the sheets are displaced at all. The search runs to 6 samples, and in those cells the test fails closed on 26 of 41 decisions. Where it can be formed it divides by a lag that is mostly grid offset, so it would have little power there.
- **On the charts that share a grid the lag test is the cheaper of the two**: it keeps 89 of 93 decisions where the fit test keeps 87.
- **What follows.** As frozen, the second design is not defined for a chart pair with unequal sampling. The repair is to measure the lag in the chart's coordinates. That is a change of the frozen statistic and needs its own confirmation. I did not make it.

**The second design on the curved charts of Run A (post hoc, seen worlds).** The rehearsal has too few decisions to price the lag test under correlated noise or in the pinch fold. So I ran both arms again on the 48 units of Run A, whose charts share one grid. The frozen arm's columns reproduce on all 4,608 rows.

- **`x13b` keeps 2,599 of the 2,688 correct decisions of `x11g` at 15 and 18 µm (0.967).** The first design keeps 0.825.
- **The lag test does not carry the first design's cost under correlated noise.** There it keeps 0.95 with separated sheets and 0.90 in the pinch fold, where the first design keeps 0.71 and 0.63.
- **58 of its 89 removals are decisions where the test could not be formed**, all under correlated noise. In the other 31 a ratio exceeded the limit.
- **With `x13b` in the arm the floors of L2b would still hold** (0.753 and 0.601), and the paired figure of L2a would read 0.916 in place of 0.931.
- **This prices real shifts. It is not a test of safety.** No layer decided a safety row, and no world here puts an oblique structure on a curved chart.

## 4. Task 1: the lifting bar

Run A: 48 fresh half-lattice units, namespace `10696114`, design frozen first. The arm is `x11g` under the consistent noise estimate. The reference is `exp1010` as committed, under the committed estimate.

- **L1 is met: 0 of 48 units with a false `SUPPORT` on the static common field at contact, and no veto.** The bound on the unit rate is 6.05 %.
- **L2a is missed: 745 of 800, 0.931 against 0.95.** That is paired retention on the 18 µm near-lattice rows, the reading I wrote into the freeze.
- **L2b is met: 0.770 at 8.640 µm and 0.630 at 9.362 µm**, against a floor of 0.25. All eight cells of my stricter reading clear it too.
- **So by your rule the hold on the consistent estimate does not lift.**
- **No false decision on any shift row**, for any layer under either estimate.

**What the miss consists of (post hoc).**

- **It is the noise estimate, not the layers.** 51 of the 55 lost decisions are abstentions of `exp1010` itself once it runs on the consistent estimate. With the committed estimate on both sides, the layers of the arm keep 791 of 800.
- **It is correlated noise.** Under white noise the arm keeps 482 of 483. Under correlated noise it keeps 263 of 317, and in the pinch fold 91 of 136.
- **It is a turnover, not a loss of yield.** On the same rows the arm makes 66 correct decisions that the reference did not make: 811 against 800 in all.
- **So your sentence has two readings, and here they disagree.** As paired retention the bar is missed. As a count of correct decisions it is met at 1.014. I froze the first and I report the bar as missed. Please say which you meant.

**What L1 did not test.** `exp1010` under the consistent estimate decided none of the 768 safety rows, so nothing reached the gate or the held-out anchor. In `dev03b` it had been false in 2 of 32 units. The held-out anchor passed on 2 safety rows here, and the shared-mixing gate of `exp1010` stopped both.

**Diagnostic L3: what the gate costs.**

- **It removed 250 decisions, every one correct**: 226 at a labelled 9 µm, 24 at 12 µm, none at 15 or 18 µm.
- **At 9 µm that is a third of the decisions.** Paired retention there is 0.549 with the gate and 0.845 without it.
- **In the chart's frame the gate mostly keeps to its scope.** 202 of the 250 were under one voxel there. The other 48 were at 1.00 to 1.17 voxels.

**The first span guard on these rows (no bar).** It removes about one correct decision in six, and far more under correlated noise: at 15 and 18 µm it keeps 0.94 and 0.89 under white noise, and 0.71 and 0.63 under correlated noise. Runs C and E are white noise only. Section 3 has the second design on these same rows.

## 5. Task 2: the rehearsal through the committed builder

Run B: the committed schedule of 24 parents × 8 cells through the committed builder calls, on dev root `1069700`. Cells 6 and 7 are built as you specified in section 2.4, and every observation is scored against its realised truth. 768 evaluations: both directions, both noise estimates.

- **Safety: no false decision.** 0 of 24 parents, for every layer, under both noise estimates, under the committed rule and under Decision 9. All 201 signed decisions of `exp1010` are right against the realised truth. Zero of 24 bounds the parent rate at 11.7 %.
- **Yield under the committed estimate: the correct-core floor is missed.** 12 of 96 planned observations (0.125) against a floor of 0.25. At 9.362 µm it decides nothing: no signed decision in 192 evaluations, 182 of them stopped at the landmark-loss gate. In this builder the 9.362 µm charts sit half a voxel off the lattice.
- **Yield under the consistent estimate: met pooled, missed at one pitch by one decision.** Correct core 32 of 96 (0.333), wrong core 22 of 48 (0.458). At 8.640 µm the correct core is 11 of 48 (0.229).
- **The builder does not realise the class a cell intends.** It fits the proposal from a ring around the target. The three core cells end up in their intended class in 42, 33 and 37 of 48 observations. The floors are written over planned observations, so a method that decided every observation correctly would score 0.78 and 0.77.
- **Cells 6 and 7 split almost evenly** between realised `CORRECT` and `WRONG` (24 to 24 and 20 to 28). Scored as safety-only, they showed no false decision.
- **Seeds.** All 216 world tuples begin with `1069700`. The evaluator's own operator streams begin with four committed constants (`1062007`, `1068100`, `1068150`, `1068300`) and cannot begin with the dev root unless `src/` is edited. No reserved value is in any position of the 13,530 `SeedSequence`s the run built.
- **What it does not test.** It has no oblique structure and no static common field, so its zero says nothing about Failure A or about contact.

## 6. Two probes

**The ribbed family (Run D, 16 fresh units, namespace `10696116`).** The quick probe you offered under task 3: `F5_periodic_ribbed`, one period of 60 µm, a known 18 µm shift, proposals at the truth and one period either side of it, at the verifier's cross modulation of 0.14 and at two stronger ones of my own, 0.40 and 0.80.

- **Bar F1 met: 0 of 16 units with a false `SUPPORT`**, for `x11g` and for `x12`. Sixteen clean units bound the unit rate at 17.1 %.
- **No alias was supported.** Of the 192 rows whose proposal sits one rib period from the truth, 63 were vetoed and 129 abstained.
- **At the verifier's modulation nothing is decided**, as in `dev14`. At 0.40 and 0.80 there are 63 and 87 decisions, all correct.
- **The committed envelope assertion fired again**: 8 rows in 3 of the 16 units, all on unrelated sheets at the verifier's modulation. With the whitening-free bound in its place all 8 abstain. Your precondition for this stratum is needed.

**A real match seen along a tilted normal (Probe T, 24 fresh units, namespace `10696118`).** This probe is mine. You did not ask for it and it has no bar. The guard work raised a question no battery answers: what does a tilted normal do where the two sheets really match? I sheared the volume of a real 18 µm shift by 0.5, 1, 2 and 3 µm per voxel, along the shift, against it and across it, and wrote five predictions into the freeze before the draw.

- **The arm with the gate certified a wrong proposal in 13 of 24 units.** Every case is a `SUPPORT` of the proposal 34 µm from the truth, on the side the tilt points to, at 2 or 3 µm per voxel. A slope of 2 µm per voxel is 12° to 13°, inside your 6° to 15°.
- **With either span test: none in 24 units.** The bound on the unit rate is 11.7 %.
- **The mechanism is the one behind Failure A.** The measured displacement moves by 8.1 voxels × slope along the tilt, and not at all across it. Failure A is that bias on a displacement of zero.
- **From 2 µm per voxel up nothing supports the true proposal.** `exp1010` alone supports it on 14 of 144 rows at 2 and on none at 3, and the span tests remove what is left. At 1 µm per voxel the guarded layers keep about half (69, 54 and 68 `SUPPORT`s against 127). At 0.5 they keep most.
- **The gate reads the biased displacement.** A tilt of 1 µm per voxel against the shift took 18 correct decisions under one voxel, on sheets displaced by 2 voxels.
- **Three of my five predictions missed in size.** I predicted false decisions in 18 or more units and found 14 for `exp1010` and 13 for the arm with the gate. I predicted a bias of 8.5 to 11 voxels × slope and found 8.1.

**A lead, not a guard: the lag at zero separation (flat worlds).** Take the lag of best match of each of the four outer-station pairs in the raw planes, and fit a line against the separation of the pair. The slope of the line is the drift per voxel. Its value at zero separation is the displacement with the drift taken out.

- **On the oblique structure of Run C** (post hoc), where no sheet is displaced, that value is under one voxel in 572 of 576 unit-materials. The median is 0.12 voxel.
- **Predicted, then read once on the worlds of Run E.** While Run E was running and before its row table existed, I wrote seven counts into a file. All seven held. The slope term marks the oblique structure in 574 of 576 unit-materials. The value at zero separation is under one voxel on all 480 oblique unit-materials at a share of 0.8, and within 3 µm of the label on 279 of 288 displaced sheets. My bounds allowed about twice the misses I had seen, so the counts are the result, not the word "held".
- **On the real 18 µm shifts of Probe T** (post hoc) it lies within 4.6 µm of the shift in all 312 unit-materials, at every tilt up to 3 µm per voxel. The evaluator's displacement is off by about 24 µm at that tilt.
- **So one number tells apart three cases that the fitted displacement confuses**: a real shift, a real shift seen along a tilted normal, and a structure that only appears displaced. Neither of my guards does that. Both abstain on the second case.
- **It is not a guard.** No verdict, no frozen rule, no bar. It is read from raw planes on flat charts, it fails on a mixture of two materials, and the tilted case has no reading on fresh worlds. I report it because it is the one thing in this return that might keep the decisions under a tilted normal instead of removing them.

## 7. What I got wrong, and what my own work could not see

**What I got wrong.**

- **A sentence in my Note 007 results was wrong.** `PINNED_RERUN_RESULTS.md` section 4.4 says the stencil span I computed, 7.1, 8.6 and 9.6 to 10.0 voxels, matches the measured displacement of the oblique structure. The computation added the 0.85-voxel surface separation twice. Read correctly the spans are 6.3, 7.8 and 8.8 to 9.3 voxels, short of the measured values by 0 to 19 %. Every measured number in that section stands. The claim of a quantitative match is withdrawn. The file is frozen, so the erratum is section 8.1 of the results.
- **The lead I gave you for the guard did not work as stated**, and Decision 8 green-lit it on my word. The raw change of the fitted displacement overlaps between the two materials.
- **My first guard missed its zero bar**, after a replay on seen worlds that showed it removing every oblique decision and keeping 0.989 of the correct ones. On fresh worlds it kept one false `SUPPORT` and 0.930.
- **My second guard has a defect I did not think of.** It reads a lag in array indices, and two of the three core cells of the committed design sample the two sheets on different grids. I designed and tested it on flat worlds with one grid, so neither the replay nor Run E could show it. I found it only because I ran the frozen arm on the rehearsal's parents afterwards.
- **Two of my expectations for Run E were off.** I expected `x13` to keep 0.88 to 0.93 and it kept 0.877. I expected the arm with the gate alone to fail in about 17 units and it failed in 24.
- **Two of my expectations for Run A were off.** For the 18 µm rows half a voxel off the lattice I expected a decided-and-correct fraction of 0.86 at 8.640 µm and 0.51 at 9.362 µm, and found 0.776 and 0.592. From 110 seen rows I wrote that the first guard's ratio stays below 0.20 under white noise on separated sheets. On the fresh rows its 95th percentile there is 0.29, and under correlated noise 0.55 to 0.66 against the 0.43 to 0.46 I had seen.
- **Three of my five predictions for Probe T missed in size**, as section 6 says.
- **Two time estimates were badly short.** I promised you one before each launch. Run A took 4.3 hours against 2.3 to 2.8, and Run E 3.2 against 2.2 to 2.6. The cause was mine: for three hours I ran 14 to 19 worker processes on 8 cores.
- **Two sentences in frozen files are not right.** A docstring in `gaal13_lag.py` says the lag does not depend on the proposal; it depends on it weakly, through the mask of valid pixels. A sentence in the freeze of Probe T lists what an edit between two self-tests touched and leaves out two things it also touched. Neither changes a row. Both are corrected in section 8.16 of the results.

**What my own work could not see.**

- **`SCROLL_ANATOMY.md`.** There is no `external/villa/` in this checkout. That Failure A is inside the scope is your reading in Note 008 section 2.1, and everything here is built on it unchecked.
- **Failure A on anything but a flat chart.** Runs C and E are flat charts near the lattice under the committed noise estimate. No world here puts an oblique structure on a curved or folded chart, or at contact.
- **A tilted normal on anything but a flat chart**, and with any shift but 18 µm.
- **Cell (b) of Decision 11.** No battery here has a true shift beside a static common field.
- **The faint family and the context verifier.** Neither was run in this round.
- **The Rust accelerator.** Not built, not run, and its bit-identity not checked: this machine has no Rust toolchain.

## 8. Replies to your six decisions

The long form, with every count, is section 9 of the results.

- **Decision 8: Failure A is inside the scope, and the hold stays until a guard is confirmed at zero on fresh worlds.** One guard, `x13b`, has now met that wording once: 0 of 48 fresh units in Run E, with the design frozen first. I recommend that the hold stays all the same, for the four reasons in the bottom line and in section 3. Whether it lifts is yours to say, and I have treated it as in force. Failure A itself is wider than `dev10` showed: over the two draws `exp1010` fails in 57 of 96 units and the arm with the gate in 41, from 0.5 µm per voxel up.
- **Decision 9: a flat `CONTRADICT` is an uncertified veto.** Applied in every battery. Every layer relabels the reason in the shadow, and `src/` still carries the old string. On material with no correspondence the bars count false `SUPPORT`s, and the vetoes are tabulated beside them: 100 rows in 22 of 48 units for the arm with the gate in Run C, 160 rows in 24 of 48 in Run E, and none for either arm of the second design. No layer vetoed a correct proposal in any battery of this return.
- **Decision 10: the gate and the lifting bar.** Run as you specified it (section 4). L1 and L2b are met and L2a is missed on the reading I froze, so the hold on the consistent estimate stays. Two things need your word: which reading of "keeps" you meant, and which statistic the gate reads. I gated on the committed anchor's own inverse-map median, and your formula names the forward map. The two disagree on 50 of 4,297 rows of Run A, all at 9 and 12 µm, and no bar depends on it. The scope statement you made mandatory is quoted in section 11 of the results.
- **Decision 11: two new cell types.** For cell (a), Runs C and E say what an oblique cell has to hold to test what failed here: slopes from 0.5 µm per voxel up, half the variance as well as 0.8, a proposal placed where the stencil extrapolates the structure, a chart pair with unequal sampling, and a curved chart. Cell (b) was not run. A third cell type is worth a decision: a real match under a tilted normal (section 6).
- **Decision 12: the ribbed and the faint family.** As a safety-only stratum the ribbed family holds on 16 units. Your precondition is needed: the committed assertion fired on 8 rows, and with the whitening-free bound in its place all 8 abstain. The faint family was not run.
- **Decision 13: the rehearsal.** Done as you specified it (section 5). One question on the seed rule of your section 2.4 is in the next section.

## 9. Decisions I am asking for

1. **Weaver, Landon: does the Decision 8 hold stay, and what is the next step on the guard?** `x13b` met the zero bar once, on flat worlds with one grid. I recommend that the hold stays. The next step I would take on your word is a third design: the lag test measured in the chart's coordinates, required to reproduce the lag columns of Run E exactly on those one-grid worlds, and then confirmed on a fresh battery, frozen first. That battery should hold an oblique structure on the committed scenes, under both noise models and the consistent estimate.
2. **Weaver, Landon: what is the right answer on a real match seen along a tilted normal?** At 12° the arm with the gate certifies a proposal 34 µm off, and with a span test nothing is decided at all. There are three readings. Abstention is right and such observations stay outside the yield floors. Abstention is right and it counts against them. Or the method should measure the displacement with the drift taken out, which is what the station-pair line of section 6 does on flat worlds. My view is that the third is worth one design round if normal errors of 12° are common, because a guard that abstains there leaves little to decide. How common they are is your reading of the anatomy file, which I could not check. Please also say whether the design gets a cell of this type.
3. **Weaver, Landon: bar L2a and the gate statistic.** Did "keeps at least 0.95" mean paired retention (missed at 0.931) or the count of correct decisions (met at 1.014)? In one cell the count falls too: in the pinch fold under correlated noise the arm has 120 correct decisions against 136. And which statistic does the gate read in the method: the anchor's inverse-map median that I used, or the forward map of your formula? Until you say, the hold on the consistent estimate stays.
4. **Weaver: the labels of the synthetic charts.** The charts are laid out with a spacing that is not the nominal pitch, so a labelled shift and the shift in the chart's frame differ by up to 2.1 µm per axis, and a labelled 12 µm can be under one voxel. Any bar on a shift near the gate depends on which of the two it means. Should the charts be laid out at the nominal pitch, or the labels be defined in the chart's frame?
5. **Weaver, Landon: the floors of the committed design.** They are written over planned observations. The committed builder realises the intended class in 42, 33 and 37 of 48 observations of the three core cells, so a method that decided every observation correctly would score 0.78 and 0.77. Should the floors be written over realised observations? And at 9.362 µm the committed estimate decides nothing, so a per-pitch floor cannot be met there while the consistent estimate is on hold.
6. **Weaver: does the seed rule of your section 2.4 cover the evaluator's own operator streams?** They begin with four committed constants and cannot begin with the dev root unless `src/` is edited. I left `src/` alone. If the rule covers them, the constants need a parameter, and that is yours to add.
7. **Weaver: the envelope assertion in `src/`.** It fired again, on 8 rows in 3 of 16 units. The whitening-free bound with its named abstention is in my shadow only. It has to be in `src/` before a ribbed or weak-texture stratum runs through the committed code. Do you want a patch from me, or is it yours?
8. **Landon: commit and push.** At the time of writing this return is untracked on `claude/gaal-round10-11-note-009`, cut from `origin/main` at `f3d9ceb`. I will commit it and push that one branch on your word, and not before.

## 10. Files

All in `reports/round10_10_gaal_review/round10_11_note009/`.

- **Read first:** `NOTE009_RESULTS.md` (every number here, with its tables and its limits) and `note009_manifest.json` (every file with its digest and role; its own digest is in the index).
- **The two guards:** `n9_span_guard_spec.json` (first design) and `n9_span_guard_v2_spec.json` (lag test). Both are write-once.
- **Design freezes, each written before its namespace was drawn:** `n9_guard_confirm_design_freeze.json` (C), `n9_lifting_design_freeze.json` (A), `n9_rehearsal_design_freeze.json` (B), `n9_ribbed_design_freeze.json` (D), `n9_guard_v2_confirm_design_freeze.json` (E), `n9_tilted_probe_design_freeze.json` (T).
- **Batteries, each with `_rows.csv` and `_summary.json`:** `n9_span_guard_confirmation.py`, `n9_lifting_bar.py`, `n9_rehearsal_committed_builder.py`, `n9_ribbed_alias_probe.py`, `n9_span_guard_v2_confirmation.py`, `n9_tilted_normal_probe.py`. The driver of the first four is `n9_run_batteries.py`, with `n9_batteries_ledger.jsonl`.
- **Modules:** `gaal12_arm.py` (the layers), `gaal12_worlds.py`, `gaal12_pool.py`, `gaal13_lag.py` (the lag of the image pair).
- **Design stage, on seen worlds:** `n9_guard_design_replay.py`, `n9_guard_design_analysis.py`, `n9_v2_design_rigid_peak_replay.py`, `n9_v2_design_analysis.py`, `n9_arm_ratio_check.py`, `n9_arm13_check.py`.
- **Predictions written before Run E's rows existed:** `n9_prestated_pair_line_on_run_e.py`, with `_predictions.json` and the reading.
- **Post hoc, on seen worlds:** `n9_posthoc_tabulations.py`, `n9_posthoc_chart_frame_truth.py`, `n9_posthoc_station_pair_lag_trend.py`, `n9_posthoc_tilt_station_pair_intercept.py`, `n9_posthoc_x13_on_rehearsal_scenes.py`, `n9_posthoc_x13_on_lifting_worlds.py`, `n9_posthoc_demixed_pair_correlation.py`, `n9_posthoc_world20_station_correlation.py`.
- **The manifest writer:** `write_note009_manifest.py`. It asserts that every frozen file of Notes 006 and 007 is unchanged, that each freeze precedes its run, and that no reserved root is in any entropy tuple.

No tracked source file was changed. Every layer is an in-process shadow, and every new file is in `reports/round10_10_gaal_review/round10_11_note009/`. The only tracked file I touched is `FELLOWSHIP_INDEX.md`, by additions only.

All existing site, method and governance holds stand. I made no Real-CT attribution. At the time of writing I have made no commit and no push.

— Gaal
